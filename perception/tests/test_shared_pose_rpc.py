"""Tests for cross-container shared GPU pose RPC server, client, and failover."""
import multiprocessing as mp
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


def _mp_worker(wid, engine_path, shm_dir, n_frames, q):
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
    time.sleep(0.20)
    sess.close()


def _mp_leader(engine_path, shm_dir, ready_ev):
    sess = open_shared_pose_session(
        engine_path,
        session_factory=lambda: _FakeVisionSession(engine_path, delay_s=0.02),
        shm_dir=shm_dir,
        timeout_s=10.0,
    )
    assert sess.role == "leader"
    ready_ev.set()
    time.sleep(60.0)


class SharedPoseRpcTests(unittest.TestCase):
    def test_ten_process_leader_election_exact_parity_and_single_cuda_thread(self):
        with tempfile.TemporaryDirectory() as td:
            eng = os.path.join(td, "yolo26s-pose.engine")
            with open(eng, "wb") as fh:
                fh.write(b"fake-trt-plan" * 512)
            shm = os.path.join(td, "shm")
            q = mp.Queue()
            procs = [mp.Process(target=_mp_worker, args=(i, eng, shm, 8, q)) for i in range(10)]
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
                    shm_dir=shm,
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


if __name__ == "__main__":
    unittest.main()
