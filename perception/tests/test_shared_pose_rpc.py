"""Tests for cross-container shared GPU pose RPC server, client, and failover."""
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import os
import signal
import tempfile
import threading
import time
import unittest

import numpy as np

from utils.shared_pose_rpc import open_shared_pose_session


class _FakeTrtEngine:
    def __init__(self, dtype="float16"):
        self.input_dtype = np.dtype(dtype)
        self.owner_tid = threading.get_ident()
        self.calls = 0

    def infer(self, blob):
        if threading.get_ident() != self.owner_tid:
            raise AssertionError("CUDA thread affinity violated")
        if blob.shape != (1, 3, 640, 640) or blob.dtype != self.input_dtype:
            raise AssertionError("unexpected blob %r %r" % (blob.shape, blob.dtype))
        self.calls += 1
        out = np.zeros((1, 300, 57), dtype=np.float32)
        out[0, 0, 0] = float(blob[0, 0, 100, 100])
        out[0, 0, 4] = 0.92
        return [out]

    def close(self):
        pass


class _FakeVisionSession:
    def __init__(self, path, dtype="float16", delay_s=0.05):
        if delay_s > 0:
            time.sleep(delay_s)
        self._engine = _FakeTrtEngine(dtype=dtype)
        self.input_size = (640, 640)
        self.output_names = ["output0"]
        self.metadata = {"names": {"0": "person"}}

    def close(self):
        self._engine.close()


def _mp_worker(wid, engine_path, shm_dir, n_frames, q, finished):
    sess = open_shared_pose_session(
        engine_path,
        session_factory=lambda: _FakeVisionSession(engine_path),
        shm_dir=shm_dir,
        timeout_s=15.0,
    )
    val = (wid + 1) * 19 % 250
    frame = np.full((480, 640, 3), val, dtype=np.uint8)
    for _ in range(n_frames):
        outs, meta = sess.infer(frame)
        assert outs[0].shape == (1, 300, 57)
        assert (meta.orig_w, meta.orig_h) == (640, 480)
        assert abs(float(outs[0][0, 0, 0]) - (val / 255.0)) < 0.01
    q.put((wid, sess.role))
    # Keep the fastest process alive until all peers finish. Closing the
    # leader early would turn this election test into a failover test.
    finished.wait(timeout=15)
    sess.close()


def _mp_leader(engine_path, shm_dir, ready_ev):
    sess = open_shared_pose_session(
        engine_path,
        session_factory=lambda: _FakeVisionSession(engine_path, delay_s=0.02),
        shm_dir=shm_dir,
        group="test-reconnect", worker_id=1, min_workers=1,
        timeout_s=10.0,
    )
    assert sess.role == "leader"
    ready_ev.set()
    time.sleep(60.0)


def _mp_leader_with_action(engine_path, shm_dir, ready_ev):
    sess = open_shared_pose_session(
        engine_path,
        session_factory=lambda: _FakeVisionSession(engine_path, delay_s=0.02),
        shm_dir=shm_dir,
        group="test-reconnect", worker_id=1, min_workers=1,
        timeout_s=10.0,
        action_trt_loader=_make_fake_action_trt_loader,
    )
    assert sess.role == "leader"
    ready_ev.set()
    time.sleep(60.0)


class _FakeActionOrRgbTrt:
    def __init__(self, role):
        self.role = role
        self.owner_tid = threading.get_ident()
        self.closed = False

    def infer(self, arr):
        if threading.get_ident() != self.owner_tid:
            raise AssertionError("CUDA thread affinity violated for %s" % self.role)
        out = np.linspace(-1.0, 1.0, 126, dtype=np.float32)
        out[5 if self.role == "action126" else 12] = float(np.mean(arr)) + (3.5 if self.role == "action126" else 4.2)
        return [out.reshape(1, 126)]

    def close(self):
        self.closed = True


def _make_fake_action_trt_loader(role, spec):
    return _FakeActionOrRgbTrt(role)


def _mp_action_worker(wid, engine_path, shm_dir, spec, barrier, q, **election):
    loads = []

    def make_pose():
        loads.append("pose")
        return _FakeVisionSession(engine_path, delay_s=0.01)

    def load_trt(role, spec):
        loads.append(role)
        return _make_fake_action_trt_loader(role, spec)

    # Race all workers at cold start, then keep the leader alive until all
    # participants have verified their own inputs on each of the three engines.
    barrier.wait(timeout=15.0)
    sess = open_shared_pose_session(
        engine_path,
        session_factory=make_pose,
        shm_dir=shm_dir,
        timeout_s=15.0,
        action_trt_loader=load_trt,
        **election,
    )
    try:
        sess.register_action_spec(spec)
        t_end = time.monotonic() + 8.0
        while not sess.is_action_gpu_ready() and time.monotonic() < t_end:
            time.sleep(0.02)
        val = (wid + 1) * 17 % 240
        frame = np.full((480, 640, 3), val, dtype=np.uint8)
        blob = np.full((1, 2, 100, 17, 3), 0.05 * (wid + 1), dtype=np.float32)
        rgb = np.full((1, 8, 3, 32, 32), 0.04 * (wid + 1), dtype=np.float32)
        for _ in range(4):
            outs, _ = sess.infer(frame)
            assert abs(float(outs[0][0, 0, 0]) - (val / 255.0)) < 0.01
            la, rta = sess.infer_action(blob)
            lr, rtr = sess.infer_rgb(rgb)
            assert rta == "tensorrt_gpu" and rtr == "tensorrt_gpu"
            assert abs(float(la[5]) - (0.05 * (wid + 1) + 3.5)) < 1e-4
            assert abs(float(lr[12]) - (0.04 * (wid + 1) + 4.2)) < 1e-4
        q.put((wid, sess.role, sess.is_action_gpu_ready(), tuple(loads)))
        barrier.wait(timeout=15.0)
    finally:
        sess.close()


class SharedPoseRpcTests(unittest.TestCase):
    def test_preload_one_body_session_before_group_build_and_reuse_after_failure(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(max_workers=2) as pool:
            eng = os.path.join(td, "pose.engine")
            events = []

            class Body:
                def __init__(self, *args):
                    events.append("init")

                def infer(self, tensor):
                    events.append("run")
                    return [np.arange(126, dtype=np.float32)]

            def loader(role, spec):
                events.append(role)
                raise RuntimeError("simulated build failure")

            def connect(worker_id):
                return open_shared_pose_session(
                    eng, session_factory=lambda: _FakeVisionSession(eng), timeout_s=4,
                    group="preload", worker_id=worker_id, min_workers=2,
                    action_trt_loader=loader,
                )

            sessions = list(pool.map(connect, (1, 2)))
            leader, client = sorted(sessions, key=lambda s: s.role != "leader")
            try:
                with patch("plugins.official_action._OnnxEngine", Body):
                    spec = dict(action_onnx="body.onnx", rgb_onnx="rgb.onnx", taxonomy_hash="taxonomy",
                                use_tensorrt=True, preload_cpu_action=True)
                    leader.register_action_spec(spec)
                    client.register_action_spec(spec)
                    leader._action_build_thread.join(3)
                    self.assertEqual(events, ["init", "action126", "rgb126"])
                    for session in sessions:
                        session.register_action_spec(spec)
                        y, runtime = session.infer_action(np.zeros((1, 2, 100, 17, 3), np.float32))
                        self.assertEqual(runtime, "onnx_cpu")
                        np.testing.assert_array_equal(y, np.arange(126))
                    self.assertEqual(events, ["init", "action126", "rgb126", "run", "run"])
                    self.assertIsNone(leader._cpu_rgb_engine)
            finally:
                client.close()
                leader.close()

    def test_grouped_client_cannot_trigger_or_replace_leader_build(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "pose.engine")
            builds = []

            def loader(role, spec):
                builds.append(role)
                return _FakeActionOrRgbTrt(role)

            def join(worker_id):
                return open_shared_pose_session(
                    eng, session_factory=lambda: _FakeVisionSession(eng), timeout_s=4,
                    group="validate", worker_id=worker_id, min_workers=2,
                    action_trt_loader=loader,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                sessions = list(pool.map(join, [1, 2]))
                try:
                    leader, = [s for s in sessions if s.role == "leader"]
                    client, = [s for s in sessions if s.role == "client"]
                    spec = dict(action_onnx="expected.onnx", use_tensorrt=True)
                    pending = pool.submit(client.register_action_spec, dict(spec, action_onnx="other.onnx"))
                    leader.register_action_spec(spec)
                    with self.assertRaisesRegex(RuntimeError, "differs"):
                        pending.result(timeout=3)
                    client.register_action_spec(spec)
                    leader._action_build_thread.join(timeout=3)
                    self.assertTrue(leader.is_action_gpu_ready())
                    self.assertEqual(builds, ["action126"])
                finally:
                    for session in sessions:
                        session.close()

    def test_grouped_leader_loss_requires_fresh_quorum_and_single_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "pose.engine")
            loads = []

            def make_pose():
                loads.append(threading.get_ident())
                return _FakeVisionSession(eng)

            def join(i):
                return open_shared_pose_session(
                    eng, group="rejoin", worker_id=i, min_workers=6, timeout_s=4,
                    session_factory=make_pose,
                )

            with ThreadPoolExecutor(max_workers=7) as pool:
                sessions = list(pool.map(join, range(1, 8)))
                try:
                    self.assertEqual(len(loads), 1)
                    leader, = [s for s in sessions if s.role == "leader"]
                    clients = [s for s in sessions if s.role == "client"]
                    leader.close()
                    frame = np.zeros((32, 32, 3), dtype=np.uint8)
                    replies = list(pool.map(lambda s: s.infer(frame), clients))
                    self.assertEqual(len(replies), 6)
                    self.assertEqual(sum(s.role == "leader" for s in clients), 1)
                    self.assertEqual(len(loads), 2)
                finally:
                    for session in sessions:
                        session.close()

    def test_isolation_or_duplicate_workers_never_load_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "pose.engine")
            loads = []

            def join(worker):
                with self.assertRaises(TimeoutError):
                    open_shared_pose_session(
                        eng, group="isolated", worker_id=worker, min_workers=6,
                        timeout_s=0.5, session_factory=lambda: loads.append(worker),
                    )

            with ThreadPoolExecutor(max_workers=10) as pool:
                list(pool.map(join, [1, 2, 3, 4, 5] * 2))
            self.assertEqual(loads, [])
            # A refusal must release the address for the next attempt.
            handle = open_shared_pose_session(
                eng, group="isolated", worker_id=1, timeout_s=1,
                session_factory=lambda: _FakeVisionSession(eng),
            )
            handle.close()

    def test_bind_failure_cannot_start_a_private_server(self):
        from unittest.mock import patch
        import errno
        with patch("socket.socket.bind", side_effect=OSError(errno.EACCES, "denied")):
            with self.assertRaises(PermissionError):
                open_shared_pose_session("pose.engine", session_factory=lambda: self.fail("GPU loaded"))

    def test_ten_process_leader_election_exact_parity_and_single_cuda_thread(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 512)
            shm = os.path.join(td, "shm")
            q = mp.Queue()
            finished = mp.Barrier(10)
            procs = [mp.Process(target=_mp_worker, args=(i, eng, shm, 8, q, finished)) for i in range(10)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=25.0)
            self.assertTrue(all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs])
            rows = [q.get() for _ in range(10)]
            self.assertEqual(sum(r[1] == "leader" for r in rows), 1)
            self.assertEqual(sum(r[1] == "client" for r in rows), 9)

    def test_leader_sigkill_auto_failover_promotes_client(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 512)
            shm = os.path.join(td, "shm")
            ready = mp.Event()
            lp = mp.Process(target=_mp_leader, args=(eng, shm, ready))
            lp.start()
            try:
                self.assertTrue(ready.wait(5.0))
                cli = open_shared_pose_session(
                    eng,
                    session_factory=lambda: _FakeVisionSession(eng, delay_s=0.02),
                    shm_dir=os.path.join(td, "client-shm"),
                    group="test-reconnect", worker_id=2, min_workers=1,
                    timeout_s=10.0,
                )
                try:
                    self.assertEqual(cli.role, "client")
                    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
                    o1, m1 = cli.infer(frame)
                    self.assertEqual((m1.orig_w, m1.orig_h), (640, 480))
                    os.kill(lp.pid, signal.SIGKILL)
                    lp.join(timeout=5.0)
                    o2, _ = cli.infer(frame)
                    self.assertEqual(cli.role, "leader")
                    self.assertTrue(np.allclose(o1[0], o2[0], atol=1e-4))
                    # A promoted process must still own the original group's endpoint.
                    replacement = open_shared_pose_session(
                        eng, session_factory=lambda: self.fail("unexpected pose rebuild"),
                        shm_dir=os.path.join(td, "replacement-shm"),
                        group="test-reconnect", worker_id=3, min_workers=1,
                        timeout_s=5.0,
                    )
                    try:
                        self.assertEqual(replacement.role, "client")
                        o3, _ = replacement.infer(frame)
                        np.testing.assert_allclose(o3[0], o1[0], atol=1e-4)
                    finally:
                        replacement.close()
                finally:
                    cli.close()
            finally:
                if lp.is_alive():
                    os.kill(lp.pid, signal.SIGKILL)
                    lp.join(timeout=5.0)

    def test_load_failure_releases_lock_for_retry(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 128)
            shm = os.path.join(td, "shm")
            with self.assertRaises(RuntimeError):
                open_shared_pose_session(
                    eng,
                    session_factory=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
                    shm_dir=shm,
                    timeout_s=5.0,
                )
            sess = open_shared_pose_session(
                eng,
                session_factory=lambda: _FakeVisionSession(eng, delay_s=0.01),
                shm_dir=shm,
                timeout_s=5.0,
            )
            try:
                self.assertEqual(sess.role, "leader")
                self.assertEqual(sess.class_names(), ["person"])
            finally:
                sess.close()

    def test_pose_plugin_shared_rpc_wires_leader_and_client_and_cleans_up(self):
        from unittest.mock import patch
        from plugins import vision_runtime
        from plugins.pose import PosePerceptionPlugin

        class _StubExec:
            def add_node(self, node): pass
            def remove_node(self, node): pass

        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 256)
            shm = os.path.join(td, "shm")
            constructed = []

            def _make_fake(path):
                constructed.append(path)
                return _FakeVisionSession(path, delay_s=0.01)

            orig_open = open_shared_pose_session

            def _open_in_tmp(*args, **kwargs):
                kwargs["shm_dir"] = shm
                return orig_open(*args, **kwargs)

            with patch.object(vision_runtime, "VisionEngineSession", side_effect=_make_fake), \
                 patch("utils.shared_pose_rpc.open_shared_pose_session", side_effect=_open_in_tmp):
                p1 = PosePerceptionPlugin(
                    {"model": eng, "shared_pose_rpc": True, "serialize_engine_loads": False},
                    "r1", _StubExec(),
                )
                p2 = PosePerceptionPlugin(
                    {"model": eng, "shared_pose_rpc": True, "serialize_engine_loads": False},
                    "r2", _StubExec(),
                )
                try:
                    p1._ensure_model()
                    p2._ensure_model()
                    self.assertEqual(len(constructed), 1)
                    self.assertEqual(p1._model.role, "leader")
                    self.assertEqual(p2._model.role, "client")
                    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
                    o1, _ = p1._model.infer(frame)
                    o2, _ = p2._model.infer(frame)
                    self.assertTrue(np.allclose(o1[0], o2[0], atol=1e-4))
                finally:
                    p2.shutdown()
                    p1.shutdown()

    def test_shared_action_and_rgb_rpc_gpu_promotion_and_single_cuda_thread(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 256)
            shm = os.path.join(td, "shm")
            seen_tids = []
            pose_tids = []

            def _make_pose():
                vs = _FakeVisionSession(eng, delay_s=0.01)
                pose_tids.append(vs._engine.owner_tid)
                return vs

            def _load_trt(role, spec):
                inst = _FakeActionOrRgbTrt(role)
                seen_tids.append((role, inst.owner_tid))
                return inst

            leader = open_shared_pose_session(
                eng, session_factory=_make_pose, shm_dir=shm, timeout_s=10.0, action_trt_loader=_load_trt
            )
            client = open_shared_pose_session(
                eng, session_factory=_make_pose, shm_dir=shm, timeout_s=10.0, action_trt_loader=_load_trt
            )
            try:
                self.assertEqual(leader.role, "leader")
                self.assertEqual(client.role, "client")
                spec = {
                    "action_onnx": os.path.join(td, "action126.onnx"),
                    "action_sha": "a" * 64,
                    "rgb_onnx": os.path.join(td, "rgb126.onnx"),
                    "rgb_sha": "b" * 64,
                    "taxonomy_hash": "c" * 64,
                    "normalization": "fix",
                    "action_shape": [1, 2, 100, 17, 3],
                    "rgb_meta": {"crop_hw": 64, "n_person": 3, "n_hand": 3, "n_ctx": 2},
                    "use_tensorrt": True,
                }
                client.register_action_spec(spec)
                deadline = time.monotonic() + 5.0
                while not leader.is_action_gpu_ready() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(leader.is_action_gpu_ready())
                self.assertEqual(len(pose_tids), 1)
                self.assertEqual({r for r, _ in seen_tids}, {"action126", "rgb126"})
                # Pose, Action, and RGB MUST all share the exact single leader GPU thread!
                self.assertTrue(all(tid == pose_tids[0] for _, tid in seen_tids))

                blob = np.full((1, 2, 100, 17, 3), 0.25, dtype=np.float32)
                rgb = np.full((1, 8, 3, 64, 64), 0.40, dtype=np.float32)
                with self.assertLogs("utils.shared_pose_rpc", level="INFO") as logs:
                    la, rta = leader.infer_action(blob)
                    ca, crta = client.infer_action(blob)
                    lr, rtr = leader.infer_rgb(rgb)
                    cr, crtr = client.infer_rgb(rgb)
                for role in ("action126", "rgb126"):
                    self.assertIn("role=%s runtime=tensorrt_gpu count=2 wait_ms=" % role,
                                  "\n".join(logs.output))
                self.assertEqual((rta, crta, rtr, crtr), ("tensorrt_gpu",) * 4)
                self.assertTrue(client.is_action_gpu_ready())
                self.assertTrue(np.allclose(la, ca, atol=1e-6))
                self.assertTrue(np.allclose(lr, cr, atol=1e-6))
                for handle in (leader, client):
                    self.assertTrue(handle.is_rgb_gpu_ready())
                    logits, runtime = handle.infer_rgb_if_ready(rgb)
                    self.assertEqual(runtime, "tensorrt_gpu")
                    np.testing.assert_array_equal(logits, lr)
                # Pose socket still runs cleanly alongside Action/RGB socket
                frame = np.full((480, 640, 3), 90, dtype=np.uint8)
                o1, _ = leader.infer(frame)
                o2, _ = client.infer(frame)
                self.assertTrue(np.allclose(o1[0], o2[0], atol=1e-4))
            finally:
                client.close()
                leader.close()

    def test_cpu_action_two_slots_one_cold_session_and_exact_results(self):
        from unittest.mock import patch

        state = {"created": 0, "active": 0, "peak": 0}
        lock = threading.Lock()
        both_running = threading.Event()
        release = threading.Event()

        class CpuAct:
            def __init__(self, *args):
                with lock:
                    state["created"] += 1

            def infer(self, blob):
                with lock:
                    state["active"] += 1
                    state["peak"] = max(state["peak"], state["active"])
                    if state["active"] == 2:
                        both_running.set()
                try:
                    if not release.wait(5):
                        raise RuntimeError("concurrent calls did not start")
                    if blob.flat[0] < 0:
                        raise ValueError("simulated inference failure")
                    return [np.arange(126, dtype=np.float32) + blob.flat[0]]
                finally:
                    with lock:
                        state["active"] -= 1

        class CpuRgb:
            def __init__(self, *args):
                pass

            def infer_logits(self, x):
                with lock:
                    if state["active"]:
                        raise AssertionError("legacy RGB overlapped action")
                return np.zeros(126, dtype=np.float32)

        with tempfile.TemporaryDirectory() as td, \
                patch("plugins.official_action._OnnxEngine", CpuAct), \
                patch("plugins.official_segment._RgbOnnxEngine", CpuRgb):
            eng = os.path.join(td, "pose.engine")
            session = open_shared_pose_session(
                eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0),
                shm_dir=td, timeout_s=5.0,
            )
            self.addCleanup(session.close)
            session.register_action_spec({
                "action_onnx": "action.onnx", "rgb_onnx": "rgb.onnx", "taxonomy_hash": "hash"
            })
            blob = np.ones((1, 2, 100, 17, 3), dtype=np.float32)
            with ThreadPoolExecutor(max_workers=11) as pool:
                tasks = [pool.submit(session.infer_action, blob * i) for i in range(10)]
                try:
                    self.assertTrue(both_running.wait(3))
                    spare = session._cpu_action_slots.acquire(blocking=False)
                    if spare:
                        session._cpu_action_slots.release()
                    self.assertFalse(spare)
                    rgb = pool.submit(session.infer_rgb, np.ones((1, 8, 3, 32, 32), dtype=np.float32))
                finally:
                    release.set()
                for i, task in enumerate(tasks):
                    arr, runtime = task.result(timeout=3)
                    self.assertEqual(runtime, "onnx_cpu")
                    np.testing.assert_array_equal(arr, np.arange(126, dtype=np.float32) + i)
                self.assertEqual(rgb.result(timeout=3)[1], "onnx_cpu")
            self.assertEqual(state, {"created": 1, "active": 0, "peak": 2})
            with self.assertRaisesRegex(ValueError, "inference failure"):
                session.infer_action(-blob)
            # A failed call must also return its permit.
            with session._cpu_action_slots:
                self.assertTrue(session._cpu_action_slots.acquire(blocking=False))
                session._cpu_action_slots.release()

    def test_cpu_session_drains_before_promotion_or_reset(self):
        from unittest.mock import patch

        for promote in (True, False):
            with self.subTest(promote=promote), tempfile.TemporaryDirectory() as td:
                running = threading.Event()
                release = threading.Event()
                build = threading.Event()
                retiring = threading.Event()
                sessions = []

                class CpuAct:
                    def __init__(self, *args):
                        sessions.append(self)

                    def infer(self, blob):
                        running.set()
                        if not release.wait(5):
                            raise RuntimeError("CPU call stuck")
                        return [np.ones(126, dtype=np.float32)]

                def loader(role, spec):
                    build.wait(5)
                    return _FakeActionOrRgbTrt(role)

                eng = os.path.join(td, "pose.engine")
                session = open_shared_pose_session(
                    eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0),
                    shm_dir=td, timeout_s=5, action_trt_loader=loader,
                )
                spec = {"action_onnx": "action.onnx", "taxonomy_hash": "hash", "use_tensorrt": promote}
                session.register_action_spec(spec)
                exclusive = session._cpu_exclusive

                def observe_drain():
                    retiring.set()
                    return exclusive()

                try:
                    with patch("plugins.official_action._OnnxEngine", CpuAct), \
                            patch.object(session, "_cpu_exclusive", observe_drain), \
                            ThreadPoolExecutor(max_workers=2) as pool:
                        blob = np.ones((1, 2, 100, 17, 3), dtype=np.float32)
                        active = pool.submit(session.infer_action, blob)
                        try:
                            self.assertTrue(running.wait(3))
                            if promote:
                                build.set()
                            else:
                                reset = pool.submit(session.register_action_spec,
                                                    dict(spec, action_onnx="new.onnx"))
                            self.assertTrue(retiring.wait(3))
                            self.assertIs(session._cpu_action_engine, sessions[0])
                        finally:
                            release.set()
                        self.assertEqual(active.result(timeout=3)[1], "onnx_cpu")
                        if promote:
                            session._action_build_thread.join(timeout=3)
                            self.assertTrue(session.is_action_gpu_ready())
                            # A pending CPU request must recheck promotion on admission.
                            self.assertIsNone(session._infer_action_cpu(blob))
                            self.assertEqual(session.infer_action(blob)[1], "tensorrt_gpu")
                        else:
                            self.assertEqual(reset.result(timeout=3), 0)
                            self.assertEqual(session._action_spec["action_onnx"], "new.onnx")
                        self.assertIsNone(session._cpu_action_engine)
                        self.assertEqual(len(sessions), 1)
                finally:
                    build.set()
                    release.set()
                    session.close()

    def test_slow_optional_rgb_is_discarded_without_losing_the_session(self):
        from unittest.mock import patch

        blocked = threading.Event()
        release = threading.Event()

        class SlowRgb(_FakeActionOrRgbTrt):
            def infer(self, tensor):
                if np.mean(tensor) > 0.5:
                    blocked.set()
                    release.wait(3)
                return super().infer(tensor)

        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "pose.engine")

            def connect():
                return open_shared_pose_session(
                    eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0),
                    action_trt_loader=lambda role, spec: SlowRgb(role),
                    shm_dir=td, timeout_s=5,
                )

            leader, client = connect(), connect()
            try:
                spec = dict(action_onnx="action.onnx", rgb_onnx="rgb.onnx", use_tensorrt=True,
                            rgb_meta={"crop_hw": 32})
                leader.register_action_spec(spec)
                leader._action_build_thread.join(timeout=3)
                client.register_action_spec(spec)
                self.assertTrue(client.is_rgb_gpu_ready())
                rgb = np.ones((1, 8, 3, 32, 32), np.float32)
                with patch("utils.shared_pose_rpc._RGB_WAIT_S", 0.10):
                    self.assertIsNone(client.infer_rgb_if_ready(rgb))
                    self.assertTrue(blocked.is_set())
                    self.assertIsNone(leader.infer_rgb_if_ready(rgb))
                release.set()
                self.assertEqual(client.infer_rgb_if_ready(rgb * 0)[1], "tensorrt_gpu")
                self.assertIsNone(leader._cpu_rgb_engine)
            finally:
                release.set()
                client.close()
                leader.close()

    def test_optional_rgb_independent_readiness_and_gpu_loss_never_calls_cpu(self):
        from unittest.mock import patch

        class UnstableRgb(_FakeActionOrRgbTrt):
            def infer(self, arr):
                if np.mean(arr) > 0.5:
                    raise RuntimeError("simulated GPU loss")
                return super().infer(arr)

        def loader(role, spec):
            if role == "action126":
                raise RuntimeError("action build failed")
            return UnstableRgb(role)

        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "pose.engine")
            def make():
                return open_shared_pose_session(
                    eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0),
                    shm_dir=td, action_trt_loader=loader, timeout_s=5.0,
                )
            leader, client, stale = make(), make(), make()
            try:
                spec = {
                    "action_onnx": "action.onnx", "rgb_onnx": "rgb.onnx",
                    "use_tensorrt": True, "rgb_meta": {"crop_hw": 32},
                }
                leader.register_action_spec(spec)
                leader._action_build_thread.join(timeout=5.0)
                rgb = np.zeros((1, 8, 3, 32, 32), dtype=np.float32)
                for peer in (client, stale):
                    peer.register_action_spec(spec)
                    self.assertFalse(peer.is_action_gpu_ready())
                    self.assertTrue(peer.is_rgb_gpu_ready())
                with patch.object(leader, "_infer_rgb_cpu", side_effect=AssertionError("CPU RGB")) as cpu:
                    self.assertEqual(client.infer_rgb_if_ready(rgb)[1], "tensorrt_gpu")
                    self.assertIsNone(client.infer_rgb_if_ready(rgb + 1))
                    self.assertFalse(client.is_rgb_gpu_ready())
                    self.assertFalse(leader.is_rgb_gpu_ready())
                    self.assertIsNone(leader.infer_rgb_if_ready(rgb))
                    # The other client still thinks RGB is ready. The new opcode
                    # must decline even though its readiness hint is stale.
                    self.assertTrue(stale.is_rgb_gpu_ready())
                    self.assertIsNone(stale.infer_rgb_if_ready(rgb))
                    self.assertFalse(stale.is_rgb_gpu_ready())
                    cpu.assert_not_called()
                # Skips consume their complete response and leave the legacy RPC intact.
                with patch.object(leader, "_infer_rgb_cpu", return_value=np.zeros(126)):
                    self.assertEqual(stale.infer_rgb(rgb)[1], "onnx_cpu")
            finally:
                stale.close()
                client.close()
                leader.close()

    def test_shared_action_cpu_fallback_during_build_then_promotes_and_drops_cpu(self):
        from unittest.mock import patch

        class _FakeCpuAct:
            def __init__(self, path, tax, norm):
                self.created = True
            def infer(self, blob):
                out = np.zeros((1, 126), dtype=np.float32)
                out[0, 5] = float(np.mean(blob)) + 3.5
                return [out]

        class _FakeCpuRgb:
            def __init__(self, path, tax):
                self.created = True
            def infer_logits(self, arr):
                out = np.zeros((126,), dtype=np.float32)
                out[12] = float(np.mean(arr)) + 4.2
                return out

        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 256)
            shm = os.path.join(td, "shm")
            unblock = threading.Event()

            def _slow_trt(role, spec):
                unblock.wait(timeout=10.0)
                return _FakeActionOrRgbTrt(role)

            leader = open_shared_pose_session(
                eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0.01),
                shm_dir=shm, timeout_s=10.0, action_trt_loader=_slow_trt,
            )
            client = open_shared_pose_session(
                eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0.01),
                shm_dir=shm, timeout_s=10.0, action_trt_loader=_slow_trt,
            )
            try:
                with patch("plugins.official_action._OnnxEngine", _FakeCpuAct), \
                     patch("plugins.official_segment._RgbOnnxEngine", _FakeCpuRgb):
                    spec = {
                        "action_onnx": os.path.join(td, "action126.onnx"),
                        "action_sha": "a" * 64,
                        "rgb_onnx": os.path.join(td, "rgb126.onnx"),
                        "rgb_sha": "b" * 64,
                        "taxonomy_hash": "c" * 64,
                        "normalization": "fix",
                        "action_shape": [1, 2, 100, 17, 3],
                        "rgb_meta": {"crop_hw": 32, "n_person": 3, "n_hand": 3, "n_ctx": 2},
                        "use_tensorrt": True,
                    }
                    client.register_action_spec(spec)
                    blob = np.full((1, 2, 100, 17, 3), 0.1, dtype=np.float32)
                    rgb = np.full((1, 8, 3, 32, 32), 0.2, dtype=np.float32)
                    with self.assertLogs("utils.shared_pose_rpc", level="INFO") as logs:
                        for _ in range(5):
                            la1, rt1 = client.infer_action(blob)
                        for handle in (leader, client):
                            self.assertFalse(handle.is_rgb_gpu_ready())
                            self.assertIsNone(handle.infer_rgb_if_ready(rgb))
                        self.assertIsNone(leader._cpu_rgb_engine)
                        lr1, rtr1 = client.infer_rgb(rgb)
                    timings = [line for line in logs.output if "runtime=onnx_cpu" in line]
                    self.assertEqual(len(timings), 4)
                    self.assertTrue(all("wait_ms=" in line and "exec_ms=" in line for line in timings))
                    self.assertIn("role=rgb126 runtime=onnx_cpu count=1", timings[-1])
                    self.assertEqual((rt1, rtr1), ("onnx_cpu", "onnx_cpu"))
                    self.assertFalse(client.is_action_gpu_ready())
                    self.assertIsNotNone(leader._cpu_action_engine)
                    self.assertIsNotNone(leader._cpu_rgb_engine)

                    unblock.set()
                    deadline = time.monotonic() + 5.0
                    while not leader.is_action_gpu_ready() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(leader.is_action_gpu_ready())
                    self.assertIsNone(leader._cpu_action_engine)
                    self.assertIsNone(leader._cpu_rgb_engine)
                    la2, rt2 = client.infer_action(blob)
                    lr2, rtr2 = client.infer_rgb(rgb)
                    self.assertEqual((rt2, rtr2), ("tensorrt_gpu", "tensorrt_gpu"))
                    self.assertTrue(client.is_action_gpu_ready())
                    self.assertEqual(int(la1.argmax()), int(la2.argmax()))
                    self.assertEqual(int(lr1.argmax()), int(lr2.argmax()))
            finally:
                unblock.set()
                client.close()
                leader.close()

    def test_shared_action_rpc_leader_sigkill_failover_re_registers_spec(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 512)
            shm = os.path.join(td, "shm")
            ready = mp.Event()
            lp = mp.Process(target=_mp_leader_with_action, args=(eng, shm, ready))
            lp.start()
            try:
                self.assertTrue(ready.wait(5.0))
                cli = open_shared_pose_session(
                    eng,
                    session_factory=lambda: _FakeVisionSession(eng, delay_s=0.02),
                    shm_dir=os.path.join(td, "client-shm"),
                    group="test-reconnect", worker_id=2, min_workers=1,
                    timeout_s=10.0,
                    action_trt_loader=_make_fake_action_trt_loader,
                )
                try:
                    self.assertEqual(cli.role, "client")
                    spec = {
                        "action_onnx": os.path.join(td, "action126.onnx"),
                        "action_sha": "a" * 64,
                        "rgb_onnx": os.path.join(td, "rgb126.onnx"),
                        "rgb_sha": "b" * 64,
                        "taxonomy_hash": "c" * 64,
                        "normalization": "fix",
                        "action_shape": [1, 2, 100, 17, 3],
                        "rgb_meta": {"crop_hw": 32, "n_person": 3, "n_hand": 3, "n_ctx": 2},
                        "use_tensorrt": True,
                    }
                    cli.register_action_spec(spec)
                    blob = np.full((1, 2, 100, 17, 3), 0.3, dtype=np.float32)
                    rgb = np.full((1, 8, 3, 32, 32), 0.5, dtype=np.float32)
                    # Wait briefly for leader's fake TRT loader to finish
                    t_end = time.monotonic() + 5.0
                    while time.monotonic() < t_end:
                        try:
                            la1, rt1 = cli.infer_action(blob)
                            lr1, rtr1 = cli.infer_rgb(rgb)
                            if rt1 == "tensorrt_gpu" and rtr1 == "tensorrt_gpu":
                                break
                        except Exception:
                            pass
                        time.sleep(0.05)
                    self.assertEqual((rt1, rtr1), ("tensorrt_gpu", "tensorrt_gpu"))

                    os.kill(lp.pid, signal.SIGKILL)
                    lp.join(timeout=5.0)
                    self.assertIsNone(cli.infer_rgb_if_ready(rgb))
                    self.assertEqual(cli.role, "client")
                    # Client promotes itself on next action call, serves via CPU fallback if TRT
                    # thread is still starting, and promotes to GPU TRT on its own CUDA thread!
                    from unittest.mock import patch

                    class _FailoverCpuAct:
                        def __init__(self, path, tax, norm): pass
                        def infer(self, b):
                            o = np.linspace(-1.0, 1.0, 126, dtype=np.float32)
                            o[5] = float(np.mean(b)) + 3.5
                            return [o.reshape(1, 126)]

                    with patch("plugins.official_action._OnnxEngine", _FailoverCpuAct):
                        la2, _ = cli.infer_action(blob)
                    self.assertEqual(cli.role, "leader")
                    self.assertTrue(np.allclose(la1, la2, atol=1e-6))
                    t_end = time.monotonic() + 5.0
                    while not cli.is_action_gpu_ready() and time.monotonic() < t_end:
                        time.sleep(0.02)
                    self.assertTrue(cli.is_action_gpu_ready())
                    with patch.object(cli._promoted, "infer_rgb", side_effect=AssertionError("legacy RPC")):
                        self.assertEqual(cli.infer_rgb_if_ready(rgb)[1], "tensorrt_gpu")
                    la3, rt3 = cli.infer_action(blob)
                    lr3, rtr3 = cli.infer_rgb(rgb)
                    self.assertEqual((rt3, rtr3), ("tensorrt_gpu", "tensorrt_gpu"))
                    self.assertTrue(np.allclose(la1, la3, atol=1e-6))
                    self.assertTrue(np.allclose(lr1, lr3, atol=1e-6))
                    replacement = open_shared_pose_session(
                        eng, session_factory=lambda: self.fail("unexpected pose rebuild"),
                        shm_dir=os.path.join(td, "replacement-shm"),
                        group="test-reconnect", worker_id=3, min_workers=1,
                        timeout_s=5.0,
                    )
                    try:
                        self.assertEqual(replacement.role, "client")
                        replacement.register_action_spec(spec)
                        la4, rt4 = replacement.infer_action(blob)
                        lr4, rtr4 = replacement.infer_rgb(rgb)
                        self.assertEqual((rt4, rtr4), ("tensorrt_gpu", "tensorrt_gpu"))
                        np.testing.assert_allclose(la4, la1, atol=1e-6)
                        np.testing.assert_allclose(lr4, lr1, atol=1e-6)
                    finally:
                        replacement.close()
                finally:
                    cli.close()
            finally:
                if lp.is_alive():
                    os.kill(lp.pid, signal.SIGKILL)
                    lp.join(timeout=5.0)

    def test_official_segment_backend_shared_rpc_zero_local_ort(self):
        import hashlib
        import json
        from pathlib import Path
        from unittest.mock import patch
        from plugins.official_action import OfficialActionBackend, FORMAT, canonical_labels, schema_hash
        from plugins.official_segment import OfficialSegmentMultimodalBackend

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            act_p = tdp / "action126.onnx"
            rgb_p = tdp / "rgb126.onnx"
            act_p.write_bytes(b"fake-action-onnx")
            rgb_p.write_bytes(b"fake-rgb-onnx")
            act_sha = hashlib.sha256(act_p.read_bytes()).hexdigest()
            rgb_sha = hashlib.sha256(rgb_p.read_bytes()).hexdigest()
            labels = canonical_labels()
            tax_sha = schema_hash(labels)
            man_p = tdp / "artifact.json"
            man_p.write_text(json.dumps({
                "format": FORMAT, "taxonomy_sha256": tax_sha, "classes": labels,
                "input_shape": [1, 2, 100, 17, 3], "output_shape": [1, 126], "output_kind": "logits",
                "preprocessing": {"normalization": "fix", "order": "normalize_then_resample", "resample": "linear_time",
                                  "joint_channels": "COCO17 x/y/confidence", "person_slots": "primary_then_zero"},
                "engine": {"kind": "onnx_cpu", "file": "action126.onnx", "sha256": act_sha},
                "rgb_engine": {"kind": "onnx_cpu", "file": "rgb126.onnx", "sha256": rgb_sha, "crop_hw": 32, "views": [3, 3, 2]},
            }), encoding="utf-8")
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 256)
            shm = os.path.join(td, "shm")
            leader = open_shared_pose_session(
                eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0.01),
                shm_dir=shm, timeout_s=10.0, action_trt_loader=_make_fake_action_trt_loader,
            )
            client = open_shared_pose_session(
                eng, session_factory=lambda: _FakeVisionSession(eng, delay_s=0.01),
                shm_dir=shm, timeout_s=10.0, action_trt_loader=_make_fake_action_trt_loader,
            )
            try:
                def _forbid(*a, **kw):
                    raise AssertionError("shared_rpc client must NEVER construct local ORT engine!")
                with patch("plugins.official_action._OnnxEngine", side_effect=_forbid), \
                     patch("plugins.official_segment._RgbOnnxEngine", side_effect=_forbid):
                    clf = OfficialActionBackend(manifest_path=str(man_p))
                    seg = OfficialSegmentMultimodalBackend(
                        clf, use_tensorrt=True, shared_rpc=client, shared_rgb_gpu_only=True)
                    self.assertTrue(seg.uses_shared_rpc)
                    t_end = time.monotonic() + 5.0
                    while not leader.is_action_gpu_ready() and time.monotonic() < t_end:
                        time.sleep(0.02)
                    kp = np.zeros((1, 17, 3), dtype=np.float32)
                    kp[0, :, 0] = 320.0; kp[0, :, 1] = 240.0; kp[0, :, 2] = 0.9
                    box = np.array([[200.0, 100.0, 440.0, 400.0]], dtype=np.float32)
                    sc = np.array([0.95], dtype=np.float32)
                    patch_arr = np.full((32, 32, 3), 128, dtype=np.uint8)
                    recs = [[i * 0.1, i * 0.1, box, sc, kp, (480, 640), (patch_arr, patch_arr, patch_arr, 0), {0: 1}] for i in range(6)]
                    res = seg.recognize_segment(recs, trigger="quiet_confirm")
                    self.assertIsNotNone(res)
                    self.assertEqual(res["evidence"]["action_runtime"], "tensorrt_gpu")
                    self.assertEqual(res["evidence"]["rgb_runtime"], "tensorrt_gpu")
                    self.assertTrue(res["evidence"]["rgb_used"])
                    self.assertTrue(seg.is_gpu_accelerated)
            finally:
                client.close()
                leader.close()

    def test_ten_process_shared_pose_action_rgb_concurrency(self):
        self._check_ten_action_workers(isolated=False)

    def test_ten_private_shm_dirs_share_one_pose_action_and_rgb_loader(self):
        self._check_ten_action_workers(isolated=True)

    def _check_ten_action_workers(self, isolated):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 512)
            shm = os.path.join(td, "shm")
            spec = {
                "action_onnx": os.path.join(td, "action126.onnx"),
                "action_sha": "a" * 64,
                "rgb_onnx": os.path.join(td, "rgb126.onnx"),
                "rgb_sha": "b" * 64,
                "taxonomy_hash": "c" * 64,
                "normalization": "fix",
                "action_shape": [1, 2, 100, 17, 3],
                "rgb_meta": {"crop_hw": 32, "n_person": 3, "n_hand": 3, "n_ctx": 2},
                "use_tensorrt": True,
            }
            q = mp.Queue()
            barrier = mp.Barrier(10)
            procs = []
            for i in range(10):
                directory = shm
                election = {}
                if isolated:
                    directory = os.path.join(td, "private-shm-%d" % i)
                    os.mkdir(directory)
                    election = dict(group="test-" + os.path.basename(td), worker_id=i + 1, min_workers=6)
                procs.append(mp.Process(
                    target=_mp_action_worker, args=(i, eng, directory, spec, barrier, q),
                    kwargs=election,
                ))
            for p in procs:
                p.start()
            try:
                deadline = time.monotonic() + 25.0
                for p in procs:
                    p.join(timeout=max(0.0, deadline - time.monotonic()))
                self.assertTrue(all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs])
                rows = [q.get(timeout=1.0) for _ in procs]
            finally:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=1.0)
                q.close()
            self.assertEqual(sum(r[1] == "leader" for r in rows), 1)
            self.assertEqual(sum(r[1] == "client" for r in rows), 9)
            self.assertTrue(all(r[2] is True for r in rows))
            for wid, role, _, loads in rows:
                expected = ["pose", "action126", "rgb126"] if role == "leader" else []
                self.assertCountEqual(loads, expected, "worker %d (%s)" % (wid, role))


if __name__ == "__main__":
    unittest.main()
