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


if __name__ == "__main__":
    unittest.main()
