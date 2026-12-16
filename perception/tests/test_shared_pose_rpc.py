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
        shm_dir=os.path.join(shm_dir, "private-%d" % wid),
        group="test-private-shm", worker_id=wid+1, min_workers=6,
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
    # Keep the leader alive until all clients finish their parity checks.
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


class SharedPoseRpcTests(unittest.TestCase):
    def test_slow_gpu_shutdown_holds_election_and_rejects_new_work(self):
        import errno
        import socket
        from unittest.mock import patch

        entered, release = threading.Event(), threading.Event()

        class SlowClose(_FakeVisionSession):
            def close(self):
                entered.set()
                release.wait(5)
                super().close()

        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "slow.engine")
            with open(eng, "wb") as fh:
                fh.write(b"test")
            server = open_shared_pose_session(eng, session_factory=lambda: SlowClose(eng))
            address = server._srv_sock.getsockname()
            try:
                # Model an expired join timeout without sleeping for five seconds.
                with patch.object(server._gpu_thread, "join"):
                    server.close()
                self.assertTrue(entered.wait(2))
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    server._infer_blob(None)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as new:
                    with self.assertRaises(OSError) as error:
                        new.bind(address)
                    self.assertEqual(error.exception.errno, errno.EADDRINUSE)
            finally:
                release.set()
                server._gpu_thread.join(timeout=3)
            self.assertFalse(server._gpu_thread.is_alive())
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as new:
                new.bind(address)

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

    def test_load_failure_releases_address_for_retry(self):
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

    def test_pose_plugin_benchmark_topic_supplies_group_worker_and_quorum(self):
        from unittest.mock import patch
        from plugins.pose import PosePerceptionPlugin

        cfg = {"shared_pose_rpc": True, "shared_pose_min_workers": 7}
        plugin = PosePerceptionPlugin(cfg, "r1", None)
        with patch.object(plugin, "_resolve_engine", return_value="pose.engine"), \
             patch.object(plugin, "_cv2_module"), \
             patch("utils.shared_pose_rpc.open_shared_pose_session") as open_session:
            try:
                with self.assertRaisesRegex(ValueError, "worker group"):
                    plugin._ensure_model("/benchmark/camera/image/unknown")
                open_session.assert_not_called()
                plugin._ensure_model("/benchmark/camera/image/pose_run_42_11")
                kwargs = open_session.call_args.kwargs
                self.assertEqual(kwargs["group"], "run_42")
                self.assertEqual(kwargs["worker_id"], 11)
                self.assertEqual(kwargs["min_workers"], 7)
            finally:
                plugin.shutdown()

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


if __name__ == "__main__":
    unittest.main()
