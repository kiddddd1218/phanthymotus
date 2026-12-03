"""Tests for v4 whole-segment multimodal recognition, instant Frame-0 /poses, and stop-flush."""
from __future__ import annotations

import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from vision_stubs import _FakeCompressedImage, _wait_until, frame_bytes
from test_pose_plugin import _plugin
from plugins.official_action import (
    ActionBackendError,
    FORMAT,
    INPUT_SHAPE,
    OfficialActionBackend,
    canonical_labels,
    file_hash,
    schema_hash,
)
from plugins.official_segment import (
    OfficialSegmentMultimodalBackend,
    fuse_calibrated_router,
    make_dual_roi_patch,
)


class _FakeBodyEngine:
    input_shape = INPUT_SHAPE

    def __init__(self, target_idx: int = 0):
        self.calls = 0
        self.logits = np.zeros((1, 126), dtype=np.float32)
        self.logits[0, target_idx] = 6.0

    def infer(self, blob):
        self.calls += 1
        return [self.logits.copy()]


class _FakeRgbEngine:
    crop_hw = 160
    n_person = 4
    n_hand = 4
    n_ctx = 2

    def __init__(self, target_idx: int = 10):
        self.calls = 0
        self.logits = np.zeros((126,), dtype=np.float32)
        self.logits[target_idx] = 8.0

    def infer_logits(self, views_norm: np.ndarray) -> np.ndarray:
        self.calls += 1
        assert views_norm.shape == (1, 10, 3, 160, 160), views_norm.shape
        return self.logits.copy()


class OfficialSegmentTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "model.onnx").write_bytes(b"fake-body-onnx")
        labels = canonical_labels()
        manifest = {
            "format": FORMAT,
            "classes": labels,
            "taxonomy_sha256": schema_hash(labels),
            "input_shape": list(INPUT_SHAPE),
            "output_shape": [1, 126],
            "output_kind": "logits",
            "preprocessing": {
                "normalization": "fix",
                "order": "normalize_then_resample",
                "resample": "linear_time",
                "joint_channels": "COCO17 x/y/confidence",
                "person_slots": "primary_then_zero",
            },
            "engine": {
                "kind": "onnx_cpu",
                "file": "model.onnx",
                "sha256": file_hash(self.root / "model.onnx"),
            },
        }
        (self.root / "artifact.json").write_text(json.dumps(manifest))

    def test_segment_mode_publishes_frame0_pose_without_early_action_then_flushes_on_quiet(self):
        body_engine = _FakeBodyEngine(target_idx=0)  # official_id=1 "drink water"
        rgb_engine = _FakeRgbEngine(target_idx=0)
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 0.12,
                "activity_max_unflushed_s": 5.0,
                "fps": 24,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
            node = plugin._nodes["/cam/rgb"]
            node._segment_backend._rgb_engine = rgb_engine

            # Send 3 frames rapidly
            for _ in range(3):
                msg = _FakeCompressedImage(frame_bytes())
                node._image_cb(msg)
                time.sleep(0.05)

            assert _wait_until(lambda: len(node._pub.messages) >= 1, timeout=2.0)
            first_payload = json.loads(node._pub.messages[0])
            self.assertGreaterEqual(first_payload["count"], 1)
            self.assertNotIn("activity", first_payload["persons"][0])

            # Wait for quiet_s (0.12s) final whole-clip verdict (short <1.2s GPU clip avoids wasted 2-frame flush)
            assert _wait_until(
                lambda: body_engine.calls >= 1
                and any(
                    "activity" in json.loads(m)["persons"][0]
                    for m in node._pub.messages
                    if json.loads(m)["persons"]
                ),
                timeout=2.0,
            )
            action_msgs = [
                json.loads(m)
                for m in node._pub.messages
                if json.loads(m)["persons"] and "activity" in json.loads(m)["persons"][0]
            ]
            self.assertEqual(len(action_msgs), 1)
            self.assertEqual(action_msgs[-1]["persons"][0]["activity"], "drink water")
            self.assertEqual(body_engine.calls, 1)
            self.assertGreaterEqual(rgb_engine.calls, 1)
            plugin.dispatch("pose", {"action": "stop"})

    def test_pre_stop_emergency_flush_emits_verdict_before_worker_exits(self):
        body_engine = _FakeBodyEngine(target_idx=1)  # "eat meal"
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 5.0,  # Long pause so only stop-flush can fire
                "activity_max_unflushed_s": 30.0,
                "fps": 24,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
            node = plugin._nodes["/cam/rgb"]
            pub_ref = node._pub
            node._image_cb(_FakeCompressedImage(frame_bytes()))
            assert _wait_until(lambda: len(pub_ref.messages) >= 1, timeout=2.0)
            self.assertEqual(body_engine.calls, 0)

            # Immediately stop before quiet_s=5.0s elapses -> emergency stop flush must fire!
            plugin.dispatch("pose", {"action": "stop"})
            action_msgs = [
                json.loads(m)
                for m in pub_ref.messages
                if json.loads(m)["persons"] and "activity" in json.loads(m)["persons"][0]
            ]
            self.assertEqual(len(action_msgs), 1)
            self.assertEqual(action_msgs[0]["persons"][0]["activity"], "eat meal")
            self.assertEqual(body_engine.calls, 1)

    def test_continuous_fallback_downweights_provisional_then_quiet_emits_full_verdict(self):
        body_engine = _FakeBodyEngine(target_idx=3)
        rgb_engine = _FakeRgbEngine(target_idx=3)
        rgb_engine.n_person = 3
        rgb_engine.n_hand = 3
        rgb_engine.n_ctx = 2
        rgb_engine.infer_logits = lambda v: (
            setattr(rgb_engine, "calls", rgb_engine.calls + 1)
            or (
                (_ for _ in ()).throw(AssertionError(v.shape))
                if v.shape != (1, 8, 3, 160, 160)
                else rgb_engine.logits.copy()
            )
        )
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 0.25,
                "activity_max_unflushed_s": 0.08,
                "fps": 24,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
            node = plugin._nodes["/cam/rgb"]
            node._segment_backend._rgb_engine = rgb_engine
            node._image_cb(_FakeCompressedImage(frame_bytes()))
            time.sleep(0.10)
            node._image_cb(_FakeCompressedImage(frame_bytes()))
            assert _wait_until(
                lambda: sum(
                    1
                    for m in node._pub.messages
                    if json.loads(m)["persons"] and "activity" in json.loads(m)["persons"][0]
                )
                >= 1,
                timeout=2.0,
            )
            # Now send one more frame and let quiet_s (0.25s) expire
            time.sleep(0.06)
            node._image_cb(_FakeCompressedImage(frame_bytes()))
            assert _wait_until(
                lambda: node._last_prediction.get("trigger") == "quiet_confirm",
                timeout=2.0,
            )
            action_msgs = [
                json.loads(m)["persons"][0]
                for m in node._pub.messages
                if json.loads(m)["persons"] and "activity" in json.loads(m)["persons"][0]
            ]
            self.assertGreaterEqual(len(action_msgs), 2)
            self.assertLess(action_msgs[0]["activity_score"], action_msgs[-1]["activity_score"])
            plugin.dispatch("pose", {"action": "stop"})

    def test_dual_roi_patch_and_calibrated_poe_router(self):
        bgr = np.full((480, 640, 3), 120, dtype=np.uint8)
        boxes = np.array([[200.0, 80.0, 420.0, 440.0]], dtype=np.float32)
        scores = np.array([0.92], dtype=np.float32)
        kps = np.zeros((1, 17, 3), dtype=np.float32)
        kps[0, :, 0] = 310.0
        kps[0, :, 1] = np.linspace(100.0, 420.0, 17)
        kps[0, :, 2] = 0.9
        p_rgb, h_rgb, c_rgb = make_dual_roi_patch(bgr, boxes, scores, kps, crop_hw=160, with_ctx=True)
        self.assertEqual(p_rgb.shape, (160, 160, 3))
        self.assertEqual(h_rgb.shape, (160, 160, 3))
        self.assertEqual(c_rgb.shape, (160, 160, 3))

        pb = np.full(126, 1.0 / 126.0, dtype=np.float32)
        pr = np.full(126, 1e-4, dtype=np.float32)
        pr[17] = 0.98  # kitchen/household class 18
        pr /= pr.sum()
        router_cfg = {
            "mode": "poe_gate",
            "theta": [1.0, 1.2, 0.2, 0.4, 1.5, 0.2, -1.2, 1.0, 1.0, 0.5],
        }
        fused = fuse_calibrated_router(pb, pr, router_cfg, observation_fps=6.0)
        self.assertEqual(int(fused.argmax()), 17)
        self.assertAlmostEqual(float(fused.sum()), 1.0, places=5)

    def test_shared_tensorrt_device_scratch_pool_reuses_and_grows(self):
        from utils.tensorrt_runtime import _SharedDeviceScratchPool

        class _FakeCuda:
            def __init__(self):
                self.allocs = []
                self.frees = []
                self._next = 0x1000

            def malloc(self, size):
                ptr = self._next
                self._next += 0x1000
                self.allocs.append((ptr, size))
                return ptr

            def free(self, ptr):
                self.frees.append(ptr)

        pool = _SharedDeviceScratchPool()
        cuda = _FakeCuda()
        ptr1, cap1 = pool.ensure(0, cuda, 1024)
        ptr2, cap2 = pool.ensure(0, cuda, 512)
        self.assertEqual(ptr1, ptr2)
        self.assertEqual(cap1, 1024)
        self.assertEqual(cap2, 1024)
        self.assertEqual(len(cuda.allocs), 1)
        ptr3, cap3 = pool.ensure(0, cuda, 4096)
        self.assertNotEqual(ptr3, ptr1)
        self.assertEqual(cap3, 4096)
        self.assertEqual(cuda.frees, [ptr1])

    def test_prebaked_pose_model_dir_resolves_without_models_root_check(self):
        import os

        prebaked = self.root / "work_pose"
        prebaked.mkdir()
        eng = prebaked / "yolo26s-pose.engine"
        eng.write_bytes(b"fake-trt-plan")
        plugin, _ = _plugin({"action_backend": "rules"})
        with patch.dict(os.environ, {"POSE_MODEL_DIR": str(prebaked)}, clear=False):
            resolved = plugin._resolve_engine()
        self.assertEqual(resolved, str(eng))

    def test_dockerfile_pose_precache_uses_verified_bundle(self):
        root = Path(__file__).resolve().parents[2]
        recipe = (root / "perception/Dockerfile.jetson").read_text(encoding="utf-8")
        self.assertIn("ENV POSE_MODEL_DIR=/work/models/pose", recipe)
        self.assertIn("POSE_MODEL_BUNDLES", recipe)
        self.assertIn("ensure_verified_bundle", recipe)
        self.assertNotIn("POSE_CPU_ONNX_PATH", recipe)

    def test_quiet_confirm_preserves_full_clip_trajectory_without_clearing_buffer(self):
        body_engine = _FakeBodyEngine(target_idx=0)
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 0.12,
                "activity_max_unflushed_s": 12.0,
                "fps": 24,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/pause"})
            node = plugin._nodes["/cam/pause"]
            for _ in range(3):
                node._image_cb(_FakeCompressedImage(frame_bytes()))
                time.sleep(0.05)
            assert _wait_until(
                lambda: node._last_prediction.get("trigger") == "quiet_confirm"
                and node._last_prediction.get("observations") == 3,
                timeout=2.0,
            )
            # Simulate a mid-clip network pause (> quiet_s) followed by 2 more frames:
            # buffer must NOT have cleared, so the next flush must see ALL 5 observations!
            for _ in range(2):
                node._image_cb(_FakeCompressedImage(frame_bytes()))
                time.sleep(0.05)
            assert _wait_until(
                lambda: node._last_prediction.get("observations") == 5,
                timeout=2.0,
            )
            plugin.dispatch("pose", {"action": "stop"})

    def test_linear_router_mode_avoids_skeleton_zero_veto(self):
        from plugins.official_segment import fuse_calibrated_router

        body = np.full(126, 1e-4, dtype=np.float32)
        body[0] = 0.40
        body[1] = 0.35
        body[2] = 0.24
        body[24] = 1e-4  # ID 25: mopping floor near-zero skeleton prob
        body /= body.sum()
        rgb = np.full(126, 1e-4, dtype=np.float32)
        rgb[24] = 0.92
        rgb /= rgb.sum()
        theta = [1.35, 1.15, -3.178, -3.178, 0.9, -1.735, -3.178, 0.0, 0.0, 0.0]
        cfg_lin = {"mode": "linear", "low_fps_hi": 16.0, "low_fps_lo": 4.0, "theta": theta}
        cfg_poe = {"mode": "poe_gate", "low_fps_hi": 16.0, "low_fps_lo": 4.0, "theta": theta}
        fused_lin = fuse_calibrated_router(body, rgb, cfg_lin, observation_fps=12.0)
        fused_poe = fuse_calibrated_router(body, rgb, cfg_poe, observation_fps=12.0)
        self.assertEqual(int(fused_lin.argmax()), 24)
        self.assertNotEqual(int(fused_poe.argmax()), 24)
        self.assertAlmostEqual(float(fused_lin.sum()), 1.0, places=5)

    def test_main_startup_retries_transient_eaddrinuse_and_rclpy_init(self):
        import errno
        import main

        calls = {"n": 0}
        sentinel = object()

        def fake_server(_addr, _handler):
            calls["n"] += 1
            if calls["n"] < 3:
                raise OSError(errno.EADDRINUSE, "Address already in use")
            return sentinel

        with patch.object(main, "ThreadingHTTPServer", side_effect=fake_server):
            res = main._bind_mcp_server(15720, object(), retries=5, delay_s=0.0)
        self.assertIs(res, sentinel)
        self.assertEqual(calls["n"], 3)

        init_calls = {"n": 0}

        def fake_init():
            init_calls["n"] += 1
            if init_calls["n"] < 2:
                raise RuntimeError("transient fastrtps shm race")

        with patch.object(main.rclpy, "init", side_effect=fake_init):
            main._init_rclpy_with_retry(retries=3, delay_s=0.0)
        self.assertEqual(init_calls["n"], 2)

    def test_v8_1_live_gpu_stream_emits_before_eof_with_zero_drain_and_skips_redundant_stop_flush(self):
        body_engine = _FakeBodyEngine(target_idx=1)  # "eat meal"
        rgb_engine = _FakeRgbEngine(target_idx=1)
        rgb_engine.n_person = 3
        rgb_engine.n_hand = 3
        rgb_engine.n_ctx = 2
        rgb_engine.infer_logits = lambda v: (
            setattr(rgb_engine, "calls", rgb_engine.calls + 1) or rgb_engine.logits.copy()
        )
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 0.40,
                "activity_first_live_s": 0.25,
                "activity_max_unflushed_s": 0.35,
                "activity_skip_stop_flush_if_emitted": True,
                "fps": 30,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/live_gpu"})
            node = plugin._nodes["/cam/live_gpu"]
            node._segment_backend._rgb_engine = rgb_engine

            # Stream frames continuously (no quiet gap >= 0.40s!) simulating 0.0s Darvin drain.
            for _ in range(18):
                node._image_cb(_FakeCompressedImage(frame_bytes()))
                time.sleep(0.05)

            # Must already have emitted live multimodal activity BEFORE stop()!
            assert _wait_until(
                lambda: any(
                    "activity" in json.loads(m)["persons"][0]
                    for m in node._pub.messages
                    if json.loads(m)["persons"]
                ),
                timeout=1.5,
            )
            calls_before_stop = body_engine.calls
            self.assertGreaterEqual(calls_before_stop, 1)
            self.assertGreaterEqual(rgb_engine.calls, 1)
            live_acts = [
                json.loads(m)["persons"][0]["activity"]
                for m in node._pub.messages
                if json.loads(m)["persons"] and "activity" in json.loads(m)["persons"][0]
            ]
            self.assertIn("eat meal", live_acts)
            self.assertGreaterEqual(node._last_prediction.get("observations", 0), 4)

            # Stopping after live emission must NOT pay for a redundant stop_flush.
            plugin.dispatch("pose", {"action": "stop"})
            self.assertEqual(body_engine.calls, calls_before_stop)

    def test_v8_1_async_segment_flush_does_not_stall_pose_ingestion(self):
        class _SlowBodyEngine(_FakeBodyEngine):
            def infer(self, blob):
                time.sleep(0.25)
                return super().infer(blob)

        body_engine = _SlowBodyEngine(target_idx=0)
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 0.40,
                "activity_first_live_s": 0.15,
                "activity_max_unflushed_s": 1.0,
                "activity_skip_stop_flush_if_emitted": True,
                "fps": 30,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/async_pose"})
            node = plugin._nodes["/cam/async_pose"]
            for _ in range(10):
                node._image_cb(_FakeCompressedImage(frame_bytes()))
                time.sleep(0.04)
            # Even while SlowBodyEngine takes 0.25s, pose frames keep flowing unblocked
            assert _wait_until(lambda: node._detect_count >= 8, timeout=1.0)
            assert _wait_until(lambda: body_engine.calls >= 1, timeout=1.5)
            plugin.dispatch("pose", {"action": "stop"})

    def test_v9_motion_aware_live_flush_and_min_flush_gap(self):
        from plugins.official_segment import SegmentObservationBuffer

        buf = SegmentObservationBuffer(
            quiet_s=0.50,
            first_live_s=1.50,
            first_live_fallback_s=2.50,
            min_flush_gap_s=2.20,
            live_motion_thresh=0.10,
            skip_stop_flush_if_emitted=True,
        )
        boxes = np.array([[100.0, 100.0, 300.0, 500.0]], dtype=np.float32)  # bh=400
        scores = np.array([0.95], dtype=np.float32)
        base_kp = np.zeros((1, 17, 3), dtype=np.float32)
        base_kp[0, :, 0] = 200.0
        base_kp[0, :, 1] = 250.0
        base_kp[0, :, 2] = 0.90

        # Static lead-in frames from t=0.0..1.8s: must NOT fire at first_live_s=1.50s!
        t0 = 100.0
        buf.note_ingress(t0)
        for i in range(6):
            ti = t0 + i * 0.35  # up to +1.75s
            buf.record_observation(ti, ti, boxes, scores, base_kp, (640, 640))
            popped = buf.pop_for_flush(ti, max_unflushed_s=3.50, allow_quiet=False)
            self.assertIsNone(popped, "Static lead-in should not trigger before fallback")

        # Real arm motion (wrist moves 60 px = 0.15 * bh >= 0.10) across 2 frames -> fires immediately!
        moved_kp = base_kp.copy()
        moved_kp[0, 10, 1] -= 60.0
        buf.record_observation(t0 + 1.90, t0 + 1.90, boxes, scores, moved_kp, (640, 640))
        self.assertIsNone(buf.pop_for_flush(t0 + 1.90, max_unflushed_s=3.50, allow_quiet=False))
        buf.record_observation(t0 + 2.00, t0 + 2.00, boxes, scores, moved_kp, (640, 640))
        popped1 = buf.pop_for_flush(t0 + 2.00, max_unflushed_s=3.50, allow_quiet=False)
        self.assertIsNotNone(popped1)
        self.assertEqual(popped1[1], "live_segment")

        # Simulate slow flush finishing 4.0s later (t0 + 6.00s): min_flush_gap_s=2.20 MUST prevent immediate re-fire!
        buf.note_flush_done(t0 + 6.00)
        for dt in (6.10, 7.00, 8.00):
            buf.record_observation(t0 + dt, t0 + dt, boxes, scores, moved_kp, (640, 640))
            self.assertIsNone(
                buf.pop_for_flush(t0 + dt, max_unflushed_s=3.50, allow_quiet=False),
                "min_flush_gap_s must enforce post-completion cooldown to prevent 100% CPU saturation",
            )
        # At t0 + 8.30 (2.30s after done >= 2.20s AND 6.30s after start >= 3.50s), Flush #2 fires cleanly!
        buf.record_observation(t0 + 8.30, t0 + 8.30, boxes, scores, moved_kp, (640, 640))
        popped2 = buf.pop_for_flush(t0 + 8.30, max_unflushed_s=3.50, allow_quiet=False)
        self.assertIsNotNone(popped2)
        self.assertEqual(popped2[1], "continuous_fallback")

    def test_v9_static_none_clip_emits_at_fallback_and_early_none_is_suppressed(self):
        from plugins.official_segment import SegmentObservationBuffer

        # Part A: genuinely motionless clip fires cleanly at first_live_fallback_s=2.50s
        buf = SegmentObservationBuffer(
            quiet_s=0.50,
            first_live_s=1.50,
            first_live_fallback_s=2.50,
            min_flush_gap_s=2.20,
            live_motion_thresh=0.10,
            skip_stop_flush_if_emitted=True,
        )
        boxes = np.array([[100.0, 100.0, 300.0, 500.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp = np.zeros((1, 17, 3), dtype=np.float32)
        kp[0, :, :2] = 200.0
        kp[0, :, 2] = 0.90
        t0 = 200.0
        buf.note_ingress(t0)
        for dt in (0.0, 0.8, 1.6, 2.2):
            buf.record_observation(t0 + dt, t0 + dt, boxes, scores, kp, (640, 640))
            self.assertIsNone(buf.pop_for_flush(t0 + dt, max_unflushed_s=3.50, allow_quiet=False))
        buf.record_observation(t0 + 2.55, t0 + 2.55, boxes, scores, kp, (640, 640))
        popped = buf.pop_for_flush(t0 + 2.55, max_unflushed_s=3.50, allow_quiet=False)
        self.assertIsNotNone(popped)
        self.assertEqual(popped[1], "live_segment")

        # Part B: early low-confidence 'none' (id 38, idx 37) on < suppress_early_none_s is withheld!
        class _EarlyNoneThenActionEngine(_FakeBodyEngine):
            def __init__(self):
                super().__init__(target_idx=37)

            def infer(self, blob):
                self.calls += 1
                logits = np.full((1, 126), -1.0, dtype=np.float32)
                if self.calls == 1:
                    # Moderate-confidence 'none' (~0.55 softmax < 0.90) on early prefix
                    logits[0, 37] = 4.5
                else:
                    # Real action ("wear jacket", idx 4) on mature clip
                    logits[0, 4] = 8.0
                return logits

        body_engine = _EarlyNoneThenActionEngine()
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 0.40,
                "activity_first_live_s": 0.15,
                "activity_first_live_fallback_s": 0.15,
                "activity_max_unflushed_s": 0.30,
                "activity_min_flush_gap_s": 0.15,
                "activity_suppress_early_none_s": 0.45,
                "activity_skip_stop_flush_if_emitted": True,
                "fps": 30,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/early_none"})
            node = plugin._nodes["/cam/early_none"]
            for _ in range(18):
                node._image_cb(_FakeCompressedImage(frame_bytes()))
                time.sleep(0.05)
            assert _wait_until(
                lambda: any(
                    (json.loads(m)["persons"][0].get("activity") == "wear jacket")
                    for m in node._pub.messages
                    if json.loads(m)["persons"]
                ),
                timeout=2.0,
            )
            published_acts = [
                json.loads(m)["persons"][0]["activity"]
                for m in node._pub.messages
                if json.loads(m)["persons"] and "activity" in json.loads(m)["persons"][0]
            ]
            self.assertNotIn("none", published_acts)
            self.assertIn("wear jacket", published_acts)
            plugin.dispatch("pose", {"action": "stop"})

    def test_v9_1_late_flush_taper_and_fast_suppressed_retry(self):
        from plugins.official_segment import SegmentObservationBuffer

        buf = SegmentObservationBuffer(
            quiet_s=0.50,
            first_live_s=1.50,
            first_live_fallback_s=2.20,
            min_flush_gap_s=1.60,
            live_motion_thresh=0.08,
            skip_stop_flush_if_emitted=True,
        )
        boxes = np.array([[100.0, 100.0, 300.0, 500.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp0 = np.zeros((1, 17, 3), dtype=np.float32)
        kp0[0, :, :2] = 200.0
        kp0[0, :, 2] = 0.90
        kp1 = kp0.copy()
        kp1[0, 9, 1] -= 60.0  # > 0.08 normalized motion

        t0 = 300.0
        buf.note_ingress(t0)
        for dt in (0.0, 0.5, 1.0, 1.55):
            buf.record_observation(t0 + dt, t0 + dt, boxes, scores, kp0 if dt == 0.0 else kp1, (640, 640))
        p1 = buf.pop_for_flush(t0 + 1.55, max_unflushed_s=2.50, allow_quiet=False)
        self.assertIsNotNone(p1)
        self.assertEqual(p1[1], "live_segment")

        # Suppressed early 'none' retries after fast <=0.25s cooldown (not 0.80s!)
        buf.note_flush_done(t0 + 3.20, suppressed_early_none=True)
        buf.record_observation(t0 + 3.30, t0 + 3.30, boxes, scores, kp1, (640, 640))
        self.assertIsNone(buf.pop_for_flush(t0 + 3.30, max_unflushed_s=2.50, allow_quiet=False))
        buf.record_observation(t0 + 3.50, t0 + 3.50, boxes, scores, kp1, (640, 640))
        p1b = buf.pop_for_flush(t0 + 3.50, max_unflushed_s=2.50, allow_quiet=False)
        self.assertIsNotNone(p1b)
        self.assertEqual(p1b[1], "live_segment")
        buf.note_flush_done(t0 + 4.50)

        # Flush #2 uses normal 1.60s post-done gap and 2.50s max_unflushed_s
        for dt in (5.0, 6.20):
            buf.record_observation(t0 + dt, t0 + dt, boxes, scores, kp1, (640, 640))
        p2 = buf.pop_for_flush(t0 + 6.20, max_unflushed_s=2.50, allow_quiet=False)
        self.assertIsNotNone(p2)
        self.assertEqual(p2[1], "continuous_fallback")
        buf.note_flush_done(t0 + 7.20)

        # Flush #3 applies 1.75x soft taper (gap=2.80s, max_unflushed=4.375s -> blocked at +2.6s, fires at +3.5s)
        for dt in (8.0, 9.5, 9.8):
            buf.record_observation(t0 + dt, t0 + dt, boxes, scores, kp1, (640, 640))
        self.assertIsNone(buf.pop_for_flush(t0 + 9.8, max_unflushed_s=2.50, allow_quiet=False))
        buf.record_observation(t0 + 10.7, t0 + 10.7, boxes, scores, kp1, (640, 640))
        p3 = buf.pop_for_flush(t0 + 10.7, max_unflushed_s=2.50, allow_quiet=False)
        self.assertIsNotNone(p3)
        self.assertEqual(p3[1], "continuous_fallback")

    def test_v9_1_none_is_never_carried_forward_so_real_action_wins_majority(self):
        # Mature continuous_fallback returning 'none' (idx 37) must NOT set _last_segment_activity,
        # so when a later mature flush detects 'wear jacket' (idx 4), 'wear jacket' dominates votes
        # (and a trailing 'none' cannot overwrite _last_segment_activity either!).
        class _NoneThenActionThenNoneEngine(_FakeBodyEngine):
            def __init__(self):
                super().__init__(target_idx=37)

            def infer(self, blob):
                self.calls += 1
                logits = np.full((1, 126), -1.0, dtype=np.float32)
                if self.calls in (1, 2):
                    logits[0, 37] = 9.0  # high-conf 'none' (even on mature Flush #2)
                elif self.calls == 3:
                    logits[0, 4] = 9.0   # 'wear jacket'
                else:
                    logits[0, 37] = 9.0  # trailing standing-still 'none'
                return logits

        body_engine = _NoneThenActionThenNoneEngine()
        plugin, _ = _plugin(
            {
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_segment_pause_s": 0.40,
                "activity_first_live_s": 0.10,
                "activity_first_live_fallback_s": 0.10,
                "activity_max_unflushed_s": 0.15,
                "activity_min_flush_gap_s": 0.05,
                "activity_suppress_early_none_s": 0.0,
                "activity_skip_stop_flush_if_emitted": True,
                "fps": 30,
                "max_persons": 1,
                "label_hold": 1,
            }
        )
        with patch("plugins.official_action._OnnxEngine", return_value=body_engine):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/no_carry_none"})
            node = plugin._nodes["/cam/no_carry_none"]
            for _ in range(36):
                node._image_cb(_FakeCompressedImage(frame_bytes()))
                time.sleep(0.03)
            assert _wait_until(
                lambda: sum(
                    1 for m in node._pub.messages
                    if json.loads(m)["persons"] and json.loads(m)["persons"][0].get("activity") == "wear jacket"
                ) >= 5,
                timeout=3.0,
            )
            acts = [
                json.loads(m)["persons"][0]["activity"]
                for m in node._pub.messages
                if json.loads(m)["persons"] and "activity" in json.loads(m)["persons"][0]
            ]
            self.assertGreater(acts.count("wear jacket"), acts.count("none"))
            # Even if trailing flush returned 'none', carried-forward activity remains 'wear jacket'
            self.assertEqual((node._last_segment_activity or {}).get("name"), "wear jacket")
            plugin.dispatch("pose", {"action": "stop"})

    def test_v11_one_handed_active_wrist_zoom_vs_two_handed_workspace(self):
        # Paint a bright green marker ONLY at the raised right wrist (x=240, y=155)
        # and a bright red marker at the idle left wrist near the hip (x=370, y=325).
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[125:185, 210:270, 1] = 255  # green around raised right hand
        bgr[295:355, 340:400, 2] = 255  # red around lowered left hand
        boxes = np.array([[200.0, 80.0, 400.0, 440.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kps = np.zeros((1, 17, 3), dtype=np.float32)
        kps[0, 5] = [345.0, 150.0, 0.95]   # left shoulder
        kps[0, 6] = [255.0, 150.0, 0.95]   # right shoulder
        kps[0, 7] = [365.0, 240.0, 0.95]   # left elbow
        kps[0, 8] = [245.0, 200.0, 0.95]   # right elbow
        kps[0, 9] = [370.0, 315.0, 0.95]   # left wrist down at hip
        kps[0, 10] = [240.0, 165.0, 0.95]  # right wrist raised to shoulder
        kps[0, 11] = [335.0, 290.0, 0.95]  # left hip
        kps[0, 12] = [265.0, 290.0, 0.95]  # right hip

        _p_rgb, h_rgb, _c_rgb = make_dual_roi_patch(bgr, boxes, scores, kps, crop_hw=160, with_ctx=False)
        # Tight active-hand zoom must capture the green raised hand and exclude the red hip hand!
        self.assertGreater(float(h_rgb[..., 1].mean()), 20.0)
        self.assertLess(float(h_rgb[..., 0].mean()), 1.0)

        # Now raise BOTH hands to chest height (two-handed action): must keep BOTH markers in workspace!
        kps2 = kps.copy()
        kps2[0, 9] = [370.0, 175.0, 0.95]
        bgr2 = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr2[125:185, 210:270, 1] = 255
        bgr2[145:205, 340:400, 2] = 255
        _p2, h2_rgb, _c2 = make_dual_roi_patch(bgr2, boxes, scores, kps2, crop_hw=160, with_ctx=False)
        self.assertGreater(float(h2_rgb[..., 1].mean()), 5.0)
        self.assertGreater(float(h2_rgb[..., 0].mean()), 5.0)

    def test_v11_gpu_fast_mode_switches_cadence_and_parity_checker(self):
        from plugins.official_segment import SegmentObservationBuffer
        from plugins.trt_action_cache import check_logits_parity

        buf = SegmentObservationBuffer(
            quiet_s=0.50,
            first_live_s=1.50,
            first_live_fallback_s=2.20,
            min_flush_gap_s=1.60,
            live_motion_thresh=0.08,
            gpu_cadence={
                "first_live_s": 0.55,
                "first_live_fallback_s": 0.85,
                "max_unflushed_s": 0.95,
                "min_flush_gap_s": 0.65,
                "min_motion_frames": 1,
                "min_first_poses": 3,
                "min_fallback_poses": 2,
                "taper_after_flushes": 5,
                "taper_mult": 1.50,
            },
        )
        boxes = np.array([[100.0, 100.0, 300.0, 500.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp0 = np.zeros((1, 17, 3), dtype=np.float32)
        kp0[0, :, :2] = 200.0
        kp0[0, :, 2] = 0.90
        kp1 = kp0.copy()
        kp1[0, 9, 1] -= 60.0

        t0 = 100.0
        buf.note_ingress(t0)
        for dt in (0.0, 0.30, 0.60):
            buf.record_observation(t0 + dt, t0 + dt, boxes, scores, kp0 if dt == 0.0 else kp1, (640, 640))
        # CPU mode (default): 0.60s < 1.50s -> must NOT fire yet
        self.assertIsNone(buf.pop_for_flush(t0 + 0.60, max_unflushed_s=2.50, allow_quiet=False))
        # Promote to GPU fast mode: 0.60s >= 0.55s with 3 poses & motion -> fires immediately!
        buf.set_gpu_fast_mode(True)
        pop1 = buf.pop_for_flush(t0 + 0.60, max_unflushed_s=2.50, allow_quiet=False)
        self.assertIsNotNone(pop1)
        self.assertEqual(pop1[1], "live_segment")
        buf.note_flush_done(t0 + 0.61)

        # Next GPU flush fires at 0.60 + 0.95 = 1.55s (well inside a 1.8s clip!)
        for dt in (1.0, 1.3, 1.58):
            buf.record_observation(t0 + dt, t0 + dt, boxes, scores, kp1, (640, 640))
        pop2 = buf.pop_for_flush(t0 + 1.58, max_unflushed_s=2.50, allow_quiet=False)
        self.assertIsNotNone(pop2)
        self.assertEqual(pop2[1], "continuous_fallback")

        # Verify parity checker passes tight FP16 match and rejects overflow/NaN/wrong argmax
        ref = [np.linspace(-2.0, 5.0, 126, dtype=np.float32)]
        ok_good, _ = check_logits_parity(ref, [ref[0] + 0.02], fp16=True)
        self.assertTrue(ok_good)
        bad_nan = [ref[0].copy()]
        bad_nan[0][0] = np.nan
        ok_nan, _ = check_logits_parity(ref, bad_nan, fp16=True)
        self.assertFalse(ok_nan)
        bad_flip = [ref[0].copy()]
        bad_flip[0][0] = 9.0
        ok_flip, _ = check_logits_parity(ref, bad_flip, fp16=True)
        self.assertFalse(ok_flip)
        # Empty or length-mismatched probe sets must be rejected (never vacuously pass!)
        self.assertFalse(check_logits_parity([], [], fp16=True)[0])
        self.assertFalse(check_logits_parity(ref, [], fp16=True)[0])

    def test_v11_trt_promotion_and_runtime_fallback_to_cpu_ort(self):
        import os
        from plugins.trt_action_cache import (
            TrtActionEngineManager,
            VERIFY_REV,
            _sha256_file,
            engine_cache_paths,
            verified_receipt_path,
        )

        class _FakeTrtEngine:
            def __init__(self, path, share_device_scratch=True):
                self.path = path
                self.share_device_scratch = share_device_scratch
                self.calls = 0
                self.mode = "ok"

            def infer(self, arr):
                self.calls += 1
                if self.mode == "error":
                    raise RuntimeError("simulated CUDA error")
                out = np.zeros((1, 126), dtype=np.float32)
                if self.mode == "nan":
                    out[0, 0] = np.nan
                else:
                    out[0, 5] = 8.0
                return [out]

            def close(self):
                pass

        cache_root = self.root / "shm_trt"
        cache_root.mkdir()
        body_cpu = _FakeBodyEngine(target_idx=0)
        act_be = OfficialActionBackend(manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=body_cpu)
        with patch.dict(os.environ, {"ACTION_TRT_CACHE_DIR": str(cache_root)}, clear=False):
            act_sha = act_be.manifest["engine"]["sha256"]
            eng_p, _fail_p, _lock_p = engine_cache_paths("action126", act_sha, "10.3.0")
            eng_p.write_bytes(b"fake-cached-trt-plan" * 100)
            verified_receipt_path(eng_p).write_text(json.dumps({
                "ok": True,
                "verify_rev": VERIFY_REV,
                "onnx_sha256": act_sha,
                "trt_version": "10.3.0",
                "engine_sha256": _sha256_file(eng_p),
            }), encoding="utf-8")

            mgr = TrtActionEngineManager()
            created = []

            def _make_trt(path, share_device_scratch=True, serialized_bytes=None):
                e = _FakeTrtEngine(path, share_device_scratch=share_device_scratch)
                e.serialized_bytes = serialized_bytes
                created.append(e)
                return e

            with patch("plugins.trt_action_cache.trt_runtime_available", return_value="10.3.0"), \
                 patch("utils.tensorrt_runtime.TensorRTEngine", side_effect=_make_trt), \
                 patch("plugins.trt_action_cache._GLOBAL_TRT_ACTION_MGR", mgr):
                seg = OfficialSegmentMultimodalBackend(act_be, use_tensorrt=True, serialize_trt_loads=False)
                assert _wait_until(lambda: seg.is_gpu_accelerated, timeout=3.0)
                self.assertEqual(len(created), 1)
                self.assertTrue(created[0].share_device_scratch)
                self.assertEqual(created[0].serialized_bytes, b"fake-cached-trt-plan" * 100)

                kp = np.zeros((1, 17, 3), dtype=np.float32)
                kp[0, :, :2] = 200.0
                kp[0, :, 2] = 0.9
                rec = [[0.0, 0.0, np.array([[100, 100, 300, 400]], np.float32), np.array([0.95], np.float32), kp, (480, 640), None]]
                res_gpu = seg.recognize_segment(rec, trigger="quiet_confirm")
                self.assertEqual(res_gpu["evidence"]["action_runtime"], "tensorrt_gpu")
                self.assertEqual(res_gpu["activity"]["official_id"], 6)

                # Non-finite GPU output must ALSO trigger safe demotion & fallback to CPU ORT!
                created[0].mode = "nan"
                act_be._engine = body_cpu
                res_fb = seg.recognize_segment(rec, trigger="quiet_confirm")
                self.assertEqual(res_fb["evidence"]["action_runtime"], "onnx_cpu")
                self.assertEqual(res_fb["activity"]["official_id"], 1)
                self.assertFalse(seg.is_gpu_accelerated)

    def test_v11_failed_early_flush_does_not_suppress_stop_flush_and_scratch_oom_safe(self):
        from plugins.official_segment import SegmentObservationBuffer
        from utils.tensorrt_runtime import _SharedDeviceScratchPool

        buf = SegmentObservationBuffer(quiet_s=0.5, first_live_s=0.1, skip_stop_flush_if_emitted=True)
        boxes = np.array([[100.0, 100.0, 300.0, 400.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp = np.zeros((1, 17, 3), dtype=np.float32); kp[0, :, :2] = 200.0; kp[0, :, 2] = 0.9
        buf.note_ingress(10.0)
        buf.record_observation(0.0, 10.0, boxes, scores, kp, (480, 640))
        buf.record_observation(0.2, 10.2, boxes, scores, kp, (480, 640))
        p1 = buf.pop_for_flush(10.2, max_unflushed_s=2.0, allow_quiet=False)
        self.assertIsNotNone(p1)
        # First flush failed without publishing -> stop_flush MUST still run!
        buf.note_flush_done(10.3, published=False)
        p_stop = buf.pop_for_flush(10.4, force_on_stop=True)
        self.assertIsNotNone(p_stop)
        self.assertEqual(p_stop[1], "stop_flush")

        # Shared scratch OOM must preserve existing working pointer
        class _OomCuda:
            def __init__(self):
                self.freed = []
                self.fail = False
            def malloc(self, size):
                if self.fail:
                    raise RuntimeError("cuda OOM")
                return 0x1000
            def free(self, ptr):
                self.freed.append(ptr)

        pool, cuda = _SharedDeviceScratchPool(), _OomCuda()
        ptr1, cap1 = pool.ensure(0, cuda, 1024)
        cuda.fail = True
        with self.assertRaises(RuntimeError):
            pool.ensure(0, cuda, 8192)
        self.assertEqual(cuda.freed, [])
        self.assertEqual(pool.capacity(0), cap1)
        self.assertEqual(pool.ensure(0, cuda, 512), (ptr1, cap1))

    def test_v11_raw_wrist_visible_hip_and_forearm_extension_guard(self):
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[125:155, 250:280] = (0, 255, 0)   # green marker at raised left wrist
        bgr[255:285, 360:390] = (255, 0, 0)   # blue marker at lower working right wrist
        boxes = np.array([[220.0, 90.0, 420.0, 310.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)

        # Case 1: Hips invisible (cropped half-body) -> must NOT drop lower working hand!
        kps_no_hip = np.zeros((1, 17, 3), dtype=np.float32)
        kps_no_hip[0, 5] = [280.0, 140.0, 0.9]; kps_no_hip[0, 6] = [360.0, 140.0, 0.9]
        kps_no_hip[0, 7] = [270.0, 185.0, 0.9]; kps_no_hip[0, 9] = [265.0, 140.0, 0.9]
        kps_no_hip[0, 8] = [365.0, 210.0, 0.9]; kps_no_hip[0, 10] = [375.0, 270.0, 0.9]
        _, h1, _ = make_dual_roi_patch(bgr, boxes, scores, kps_no_hip, crop_hw=160, with_ctx=False)
        self.assertGreater(int((h1[..., 2] > 200).sum()), 30)  # blue lower hand preserved!

        # Case 2: Hips visible at y=300, raw right wrist at y=270 (< hip_y - 0.12*torso_h = 280.8),
        # but forearm extension (elbow y=170 -> wrist y=270 -> ext y=305) crosses hip_y!
        kps_ext = kps_no_hip.copy()
        kps_ext[0, 11] = [290.0, 300.0, 0.9]; kps_ext[0, 12] = [350.0, 300.0, 0.9]
        kps_ext[0, 8] = [365.0, 170.0, 0.9]
        _, h2, _ = make_dual_roi_patch(bgr, boxes, scores, kps_ext, crop_hw=160, with_ctx=False)
        self.assertGreater(int((h2[..., 2] > 200).sum()), 30)  # blue lower hand still preserved!

    def test_v11_refcount_quarantine_pg_kill_and_segment_gen_safety(self):
        import sys
        from plugins.official_segment import SegmentObservationBuffer
        from plugins.trt_action_cache import _PublishedBundle, _run_pg_subprocess
        from utils.tensorrt_runtime import _SharedDeviceScratchPool

        # 1. Refcounted bundle defers close until active reader releases
        closed = []
        class _Closable:
            def close(self):
                closed.append(1)
        b = _PublishedBundle(("k",), 1, _Closable(), None)
        self.assertTrue(b.try_acquire())
        b.retire()
        self.assertEqual(closed, [])
        self.assertFalse(b.try_acquire())
        b.release()
        self.assertEqual(closed, [1])

        # 2. Scratch quarantine detaches without freeing and allocates fresh buffer next
        class _TrackCuda:
            def __init__(self):
                self.next_ptr, self.freed = 0x1000, []
            def malloc(self, size):
                p = self.next_ptr; self.next_ptr += 0x1000; return p
            def free(self, ptr):
                self.freed.append(ptr)
        pool, cuda = _SharedDeviceScratchPool(), _TrackCuda()
        p1, _ = pool.ensure(0, cuda, 1024)
        pool.quarantine(0)
        self.assertEqual(cuda.freed, [])
        self.assertEqual(pool.capacity(0), 0)
        p2, _ = pool.ensure(0, cuda, 1024)
        self.assertNotEqual(p1, p2)

        # 3. Process-group cleanup kills grandchild even if leader exits or ignores SIGTERM
        rc, _out, err = _run_pg_subprocess(
            [sys.executable, "-c",
             "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); time.sleep(30)"],
            timeout_s=1.0, new_session=True,
        )
        self.assertEqual(rc, -1)
        self.assertIn("reaped=True", err)

        # 4. Failed quiet publish must NOT suppress stop_flush, and stale generation must be ignored
        buf = SegmentObservationBuffer(quiet_s=0.1, skip_stop_flush_if_emitted=False)
        boxes = np.array([[100.0, 100.0, 300.0, 400.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp = np.zeros((1, 17, 3), dtype=np.float32); kp[0, :, :2] = 200.0; kp[0, :, 2] = 0.9
        buf.record_observation(0.0, 1.0, boxes, scores, kp, (480, 640))
        pop_q = buf.pop_for_flush_with_gen(1.5, allow_quiet=True)
        self.assertEqual(pop_q[1], "quiet_confirm")
        buf.note_flush_done(1.6, published=False, generation=pop_q[2], trigger="quiet_confirm", obs_count=1)
        pop_s = buf.pop_for_flush_with_gen(1.7, force_on_stop=True)
        self.assertIsNotNone(pop_s)
        self.assertEqual(pop_s[1], "stop_flush")
        old_gen = buf.generation
        buf.reset()
        buf.note_flush_done(2.0, published=True, generation=old_gen, trigger="live_segment", obs_count=1)
        self.assertEqual(buf._published_for_segment, 0)

    def test_v11_metadata_preadmit_onnx_props_and_seq_stop_gate(self):
        import os
        from plugins.official_segment import SegmentObservationBuffer, _read_onnx_metadata_props
        from plugins.trt_action_cache import (
            VERIFY_REV,
            _sha256_file,
            has_verified_cache_metadata,
            read_verified_plan_bytes,
            verified_receipt_path,
        )

        # 1. Pre-admission metadata check allocates 0 plan bytes
        plan = self.root / "cached.engine"
        plan.write_bytes(b"PLAN_PAYLOAD" * 64)
        verified_receipt_path(plan).write_text(json.dumps({
            "ok": True, "verify_rev": VERIFY_REV, "onnx_sha256": "abc", "trt_version": "10.3.0",
            "engine_sha256": _sha256_file(plan), "engine_bytes": plan.stat().st_size, "uid": os.getuid(),
        }), encoding="utf-8")
        with patch.object(Path, "read_bytes", side_effect=AssertionError("must not read plan bytes")):
            self.assertTrue(has_verified_cache_metadata(plan, "abc", "10.3.0"))
        self.assertEqual(read_verified_plan_bytes(plan, "abc", "10.3.0"), b"PLAN_PAYLOAD" * 64)

        # 2. Pure-Python ONNX metadata_props parser reads custom 4/2/2 view split accurately
        def _entry(k, v):
            kb, vb = k.encode(), v.encode()
            body = bytes([0x0A, len(kb)]) + kb + bytes([0x12, len(vb)]) + vb
            return bytes([0x72, len(body)]) + body
        fake_onnx = self.root / "fake_422.onnx"
        fake_onnx.write_bytes(_entry("n_person", "4") + _entry("n_hand", "2") + _entry("n_ctx", "2"))
        props = _read_onnx_metadata_props(fake_onnx)
        self.assertEqual((props["n_person"], props["n_hand"], props["n_ctx"]), ("4", "2", "2"))

        # 3. Deque eviction must NOT hide a new frame from force_on_stop, and failed quiet retries cap at 2
        buf = SegmentObservationBuffer(quiet_s=0.1, max_s=2.0, skip_stop_flush_if_emitted=False)
        boxes = np.array([[100.0, 100.0, 300.0, 400.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp = np.zeros((1, 17, 3), dtype=np.float32); kp[0, :, :2] = 200.0; kp[0, :, 2] = 0.9
        for t in (0.0, 1.0, 2.0):
            buf.record_observation(t, t, boxes, scores, kp, (480, 640))
        q1 = buf.pop_for_flush_with_gen(2.3, allow_quiet=True)
        buf.note_flush_done(2.31, published=True, generation=q1[2], trigger="quiet_confirm", obs_seq=q1[3])
        # New frame at t=3.0 evicts t=0.0 so len(_records) stays 3, but _obs_seq increases -> stop_flush MUST run!
        buf.record_observation(3.0, 3.0, boxes, scores, kp, (480, 640))
        self.assertEqual(len(buf._records), 3)
        ps = buf.pop_for_flush_with_gen(3.05, force_on_stop=True)
        self.assertIsNotNone(ps)
        self.assertEqual(ps[1], "stop_flush")

        # Failed quiet retries cap at 2 on unchanged observations so idle expiry can clear
        buf2 = SegmentObservationBuffer(quiet_s=0.1, skip_stop_flush_if_emitted=False)
        buf2.record_observation(0.0, 1.0, boxes, scores, kp, (480, 640))
        for k in range(2):
            qk = buf2.pop_for_flush_with_gen(1.2 + 0.1 * k, allow_quiet=True)
            self.assertIsNotNone(qk)
            buf2.note_flush_done(1.25 + 0.1 * k, published=False, generation=qk[2], trigger="quiet_confirm", obs_seq=qk[3])
        self.assertIsNone(buf2.pop_for_flush_with_gen(1.6, allow_quiet=True))
        self.assertIsNone(buf2.pop_for_flush_with_gen(6.0, allow_quiet=True))
        self.assertEqual(len(buf2._records), 0)

    def test_v12_weak_none_guard_split_router_cpu_first_ske_carry_and_trt_floors(self):
        from plugins.official_segment import SegmentObservationBuffer, fuse_v12_split_router
        from plugins import trt_action_cache as tac

        # 1. TRT admission floors, workspace-scoped cache key, & OOM signal cooldown
        self.assertEqual(
            (tac.BUILD_MIN_AVAIL_MIB, tac.LOAD_MIN_AVAIL_MIB, tac.ADMISSION_RETRY_S, tac.VERIFY_REV),
            (960, 512, 20.0, "v3_ws64"),
        )
        # Parent must write shared .failed.json under build lock when isolated builder is SIGKILLed (-9)
        shm_oom = self.root / "shm_oom"
        shm_oom.mkdir()
        fake_onnx = self.root / "model.onnx"
        mgr_oom = tac.TrtActionEngineManager()
        with patch.dict("os.environ", {"ACTION_TRT_CACHE_DIR": str(shm_oom)}, clear=False):
            ep, fp, lp = tac.engine_cache_paths("action126", "deadbeef", "10.3.0")
            spec = {"role": "action126", "onnx_path": fake_onnx, "onnx_sha": "deadbeef",
                    "taxonomy_hash": "t", "normalization": "fix", "shape": INPUT_SHAPE,
                    "engine_p": ep, "failed_p": fp, "lock_p": lp}
            with patch.object(mgr_oom, "_run_isolated_build", return_value="signal_killed"):
                st = mgr_oom._ensure_plan_on_shm(spec, trt_ver="10.3.0", serialize_loads=True, deadline=time.monotonic() + 60.0)
            self.assertEqual(st, "failed")
            self.assertTrue(fp.is_file())
            self.assertTrue(tac._is_active_failure(fp))

        # 2. Weak-'none' guard requires credible alternative (>=0.05); static 0.994 'none' stays 'none' & is suppressed early
        class _ConfigurableEngine(_FakeBodyEngine):
            def __init__(self, logits_vec):
                super().__init__(target_idx=0)
                self._vec = logits_vec

            def infer(self, blob):
                self.calls += 1
                return [self._vec.copy()]

        boxes = np.array([[100.0, 100.0, 300.0, 400.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp = np.zeros((1, 17, 3), dtype=np.float32); kp[0, :, :2] = 200.0; kp[0, :, 2] = 0.9
        short_recs = [[0.0, 0.0, boxes, scores, kp, (480, 640), None], [0.6, 0.6, boxes, scores, kp, (480, 640), None]]
        long_recs = [[0.0, 0.0, boxes, scores, kp, (480, 640), None], [2.0, 2.0, boxes, scores, kp, (480, 640), None]]

        weak_none = np.full((1, 126), -1.0, dtype=np.float32)
        weak_none[0, 37] = 4.0; weak_none[0, 4] = 3.2  # p_none < 0.92, credible alt="wear jacket" (>=0.05)
        act_w = OfficialActionBackend(manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=_ConfigurableEngine(weak_none))
        seg_w = OfficialSegmentMultimodalBackend(act_w, none_min_prob=0.92, none_max_alt_prob=0.08, none_min_alt_prob=0.05, none_min_span_s=1.80)
        res_w = seg_w.recognize_segment(long_recs, trigger="continuous_fallback")
        self.assertEqual(res_w["activity"]["name"], "wear jacket")
        self.assertTrue(res_w["evidence"]["none_suppressed"])
        self.assertTrue(res_w["evidence"]["raw_is_none"])

        # Pure static 0.994 'none' with ~0.00004 alt (<0.05) must NOT fabricate bogus 'drink water'
        strong_none = np.full((1, 126), -1.0, dtype=np.float32)
        strong_none[0, 37] = 9.0
        act_s = OfficialActionBackend(manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=_ConfigurableEngine(strong_none))
        seg_s = OfficialSegmentMultimodalBackend(act_s, none_min_prob=0.92, none_max_alt_prob=0.08, none_min_alt_prob=0.05, none_min_span_s=1.80)
        res_short = seg_s.recognize_segment(short_recs, trigger="live_segment")
        self.assertEqual(res_short["activity"]["name"], "none")
        self.assertFalse(res_short["evidence"]["none_suppressed"])

        # 3. CPU fallback Flush #1 emits "live_segment_ske" ONCE; retry upgrades to full multimodal "live_segment"
        buf = SegmentObservationBuffer(
            quiet_s=0.40, first_live_s=0.55, first_live_fallback_s=0.80,
            min_flush_gap_s=1.15, live_motion_thresh=0.08, cpu_first_live_ske=True,
            gpu_cadence={"first_live_s": 0.55, "first_live_fallback_s": 0.85, "max_unflushed_s": 0.95,
                         "min_flush_gap_s": 0.65, "min_motion_frames": 1, "min_first_poses": 3, "min_fallback_poses": 2},
        )
        kp_mv = kp.copy(); kp_mv[0, 9, 1] -= 60.0
        buf.note_ingress(10.0)
        buf.record_observation(0.0, 10.0, boxes, scores, kp, (480, 640))
        buf.record_observation(0.3, 10.3, boxes, scores, kp_mv, (480, 640))
        buf.record_observation(0.6, 10.6, boxes, scores, kp_mv, (480, 640))
        pop_cpu1 = buf.pop_for_flush_with_gen(10.6, max_unflushed_s=1.80, allow_quiet=False)
        self.assertEqual(pop_cpu1[1], "live_segment_ske")
        # If first skeleton flush fails to publish, next retry MUST upgrade to full multimodal "live_segment"!
        buf.note_flush_done(10.7, published=False, generation=pop_cpu1[2], trigger=pop_cpu1[1], obs_seq=pop_cpu1[3])
        buf.record_observation(0.95, 10.95, boxes, scores, kp_mv, (480, 640))
        pop_cpu2 = buf.pop_for_flush_with_gen(10.95, max_unflushed_s=1.80, allow_quiet=False)
        self.assertEqual(pop_cpu2[1], "live_segment")

        # 4. Split router rejects NaN / overlapping class IDs at validation time
        pb = np.full(126, 1e-4, dtype=np.float32); pb[0] = 0.90; pb /= pb.sum()
        pr = np.full(126, 1e-4, dtype=np.float32); pr[16] = 0.95; pr /= pr.sum()
        bad_nan = {"mode": "v12_split_poe", "inv_tb": 1.15, "inv_tr": 1.15, "g_sharp_r": float("nan"),
                   "group_classes_0": {"house13": [16]}, "group_logits": {"house13": 1.2}}
        with self.assertRaises(ActionBackendError):
            fuse_v12_split_router(pb, pr, bad_nan)
        bad_ov = {"mode": "v12_split_poe", "inv_tb": 1.15, "inv_tr": 1.15,
                  "group_classes_0": {"a": [16], "b": [16]}, "group_logits": {"a": 0.0, "b": 1.0}}
        with self.assertRaises(ActionBackendError):
            fuse_v12_split_router(pb, pr, bad_ov)

        # 5. E1b mature carry: early live not carried, mature carried, mature 'none' clears carry, global config applies!
        plugin, _ = _plugin({
            "action_backend": "official126", "official_action_manifest": str(self.root / "artifact.json"),
            "activity_mode": "segment", "activity_carry_min_span_s": 1.40, "activity_suppress_early_none_s": 1.40,
            "activity_none_min_prob": 0.92, "activity_none_max_alt_prob": 0.08,
            "activity_none_min_alt_prob": 0.05, "activity_none_min_span_s": 1.80,
            "fps": 30, "max_persons": 1, "label_hold": 1,
        })
        plugin.dispatch("pose", {"action": "config", "activity_carry_min_span_s": 1.40})
        self.assertEqual(plugin._activity_carry_min_span_s, 1.40)
        with patch("plugins.official_action._OnnxEngine", return_value=_ConfigurableEngine(strong_none)):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/e1b_carry"})
            node = plugin._nodes["/cam/e1b_carry"]
            # Early 0.6s strong 'none' must be withheld (not published, stop_flush still eligible!)
            node._run_segment_verdict(short_recs, "live_segment")
            self.assertEqual(node._segment_count, 0)
            self.assertIsNone(node._last_segment_activity)
            # Mature real verdict sets carry, then mature 'none' clears carry
            node._segment_backend.action_backend._engine = _FakeBodyEngine(target_idx=4)
            node._run_segment_verdict(long_recs, "live_segment")
            self.assertEqual((node._last_segment_activity or {}).get("name"), "wear jacket")
            node._segment_backend.action_backend._engine = _ConfigurableEngine(strong_none)
            node._run_segment_verdict(long_recs, "continuous_fallback")
            self.assertIsNone(node._last_segment_activity)
            plugin.dispatch("pose", {"action": "stop"})

        # 6. Regression guards: (a) 1.50s confident 'none' (0.935 vs 0.060) stays 'none',
        # (b) slow-pose branch honors single-shot skeleton guard & cooldown,
        # (c) child trtexec SIGKILL (-9) aborts immediately after 1 call.
        conf_none = np.full((1, 126), -8.0, dtype=np.float32)
        conf_none[0, 37] = 5.0; conf_none[0, 4] = 2.25  # p_none ~ 0.94, alt ~ 0.06
        act_c = OfficialActionBackend(manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=_ConfigurableEngine(conf_none))
        seg_c = OfficialSegmentMultimodalBackend(act_c, none_min_prob=0.92, none_max_alt_prob=0.08, none_min_alt_prob=0.05, none_min_span_s=1.40)
        mid_recs = [[0.0, 0.0, boxes, scores, kp, (480, 640), None], [1.5, 1.5, boxes, scores, kp, (480, 640), None]]
        res_c = seg_c.recognize_segment(mid_recs, trigger="live_segment")
        self.assertEqual(res_c["activity"]["name"], "none")
        self.assertFalse(res_c["evidence"]["none_suppressed"])

        slow_buf = SegmentObservationBuffer(quiet_s=0.40, first_live_s=0.55, first_live_fallback_s=0.80, min_flush_gap_s=1.15, live_motion_thresh=0.08, cpu_first_live_ske=True)
        slow_buf.note_ingress(10.0)
        slow_buf.record_observation(0.0, 10.0, boxes, scores, kp, (480, 640), pose_ms=450.0)
        p_s1 = slow_buf.pop_for_flush_with_gen(10.01, max_unflushed_s=1.80, allow_quiet=False)
        self.assertEqual(p_s1[1], "live_segment_ske")
        slow_buf.note_flush_done(10.05, published=False, generation=p_s1[2], trigger=p_s1[1], obs_seq=p_s1[3])
        self.assertIsNone(slow_buf.pop_for_flush_with_gen(10.10, max_unflushed_s=1.80, allow_quiet=False))
        p_s2 = slow_buf.pop_for_flush_with_gen(10.30, max_unflushed_s=1.80, allow_quiet=False)
        self.assertEqual(p_s2[1], "live_segment")

        calls = {"n": 0}
        def _fake_pg(*args, **kwargs):
            calls["n"] += 1
            return -9, "", "killed"
        with patch("plugins.trt_action_cache._find_trtexec", return_value="/usr/bin/trtexec"), \
             patch("plugins.trt_action_cache._run_pg_subprocess", side_effect=_fake_pg):
            ok_t, msg_t = tac._build_plan_with_trtexec(self.root / "model.onnx", self.root / "out.eng", fp16=True, trt_ver="10.3.0", workspace_mib=64)
        self.assertFalse(ok_t)
        self.assertTrue(msg_t.startswith("signal_killed:"))
        self.assertEqual(calls["n"], 1)

        # (d) 31s-apart records leave only 1 in-window pose -> obs_count=1, obs_span_s=0.0, MUST NOT relabel!
        gap_recs = [[0.0, 0.0, boxes, scores, kp, (480, 640), None], [31.0, 31.0, boxes, scores, kp, (480, 640), None]]
        res_gap = seg_w.recognize_segment(gap_recs, trigger="continuous_fallback")
        self.assertEqual(res_gap["evidence"]["observations"], 1)
        self.assertEqual(res_gap["evidence"]["obs_span_s"], 0.0)
        self.assertEqual(res_gap["activity"]["name"], "none")
        self.assertFalse(res_gap["evidence"]["none_suppressed"])


if __name__ == "__main__":
    unittest.main()
