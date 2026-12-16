"""Tests for v4 whole-segment multimodal recognition, instant Frame-0 /poses, and stop-flush."""
from __future__ import annotations

import json
from pathlib import Path
import threading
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
    SegmentObservationBuffer,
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

    def test_fresh_rgb_every_sparse_pose_and_bounded_fast_crops(self):
        for enabled in (True, False):
            plugin, _ = _plugin({
                "action_backend": "official126",
                "official_action_manifest": str(self.root / "artifact.json"),
                "activity_mode": "segment",
                "activity_fresh_rgb": enabled,
                "activity_fresh_refresh": enabled,
                "max_persons": 1,
            })
            with patch("plugins.official_action._OnnxEngine", return_value=_FakeBodyEngine()):
                plugin.dispatch("pose", {"action": "start"})
                try:
                    node = next(iter(plugin._nodes.values()))
                    node._segment_backend._rgb_engine = _FakeRgbEngine()
                    self.assertEqual(node._segment_buffer._fresh_refresh, enabled)
                    for offset in (0., 0.225, 0.45, 0.46, 0.47, 0.55):
                        t = 100.0 + offset
                        node._process_frame(frame_bytes(), t, "header", ingress_mono=t)
                    self.assertEqual(node._rgb_patch_count, 4 if enabled else 2)
                finally:
                    plugin.dispatch("pose", {"action": "stop"})

    def test_fresh_refresh_uses_real_ingress_and_resets_cadence(self):
        for enabled, pose_ms in ((True, 28.0), (False, 28.0), (True, 225.0)):
            buf = SegmentObservationBuffer(quiet_s=0.25, fresh_refresh=enabled)
            for tick in range(10):
                packet = 100.0 + tick * 0.05
                buf.note_ingress(packet)
            end = packet + pose_ms / 1000.0
            buf.record_observation(packet, end, [], [], [], (480, 640), pose_ms=pose_ms)
            if enabled and pose_ms < 125.0:
                self.assertIsNone(buf.pop_for_flush(packet + 0.07))
                self.assertLess(buf.next_timeout_s(end), 0.08)
                self.assertIsNone(buf.pop_for_flush(packet + 0.1, allow_quiet=False))
                self.assertEqual(buf.pop_for_flush(packet + 0.1)[1], "quiet_confirm")
            else:
                self.assertIsNone(buf.pop_for_flush(end + 0.1))
                self.assertEqual(buf.pop_for_flush(end + 0.26)[1], "quiet_confirm")
            buf.reset()
            buf.note_ingress(110.0)
            buf.record_observation(110., 110.02, [], [], [], (480, 640), pose_ms=28.)
            self.assertIsNone(buf.pop_for_flush(110.1))

    def test_fresh_refresh_cooldown_taper_and_generation(self):
        for enabled in (False, True):
            buf = SegmentObservationBuffer(
                first_live_s=0.8, min_flush_gap_s=0.35, fresh_refresh=enabled)

            def observe(t):
                buf.record_observation(t, t, [], [], [], (480, 640), pose_ms=225.)
                flushed = buf.pop_for_flush(t, max_unflushed_s=1.3, allow_quiet=False)
                return flushed[1] if flushed else None

            self.assertIsNone(observe(100.0))
            self.assertEqual(observe(100.9), "live_segment")
            buf.note_flush_done(101.3, prediction_id=4, prediction_prob=0.25)
            self.assertIsNone(observe(101.4))
            self.assertIsNone(observe(101.6))  # before post-completion cooldown
            if not enabled:
                self.assertIsNone(observe(101.8))
                self.assertEqual(observe(102.3), "continuous_fallback")
                continue
            self.assertEqual(observe(101.8), "continuous_fallback")
            buf.note_flush_done(102.2, prediction_id=4, prediction_prob=0.85)
            self.assertIsNone(observe(102.8))
            self.assertIsNone(observe(103.3))  # confident repeat retains 1.75x taper
            self.assertEqual(observe(104.1), "continuous_fallback")
            gen = buf.generation
            buf.reset()
            self.assertIsNone(observe(110.0))
            self.assertEqual(observe(110.9), "live_segment")
            buf.note_flush_done(111.3, prediction_id=4, prediction_prob=0.25)
            buf.note_flush_done(111.5, prediction_id=4, prediction_prob=0.99, generation=gen)
            self.assertIsNone(observe(111.4))
            self.assertEqual(observe(111.8), "continuous_fallback")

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
        mm = SegmentObservationBuffer(quiet_s=0.25, first_live_s=0.80,
                                      first_live_fallback_s=1.05, min_flush_gap_s=0.35,
                                      live_motion_thresh=0.08, cpu_first_live_ske=False)
        mm.note_ingress(10.0)
        mm.record_observation(0.0, 10.45, boxes, scores, kp, (480, 640), pose_ms=450.0)
        self.assertIsNone(mm.pop_for_flush_with_gen(10.45, max_unflushed_s=1.30, allow_quiet=False))
        mm.record_observation(0.45, 10.90, boxes, scores, kp, (480, 640), pose_ms=450.0)
        first_mm = mm.pop_for_flush_with_gen(10.90, max_unflushed_s=1.30, allow_quiet=False)
        self.assertEqual(first_mm[1], "live_segment")
        self.assertEqual(len(first_mm[0]), 2)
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

    def test_v15_runtime_guards_fps_cap_cv2_and_no_cross_person_sub(self):
        from plugins.pose import PosePerceptionPlugin, _PoseNode
        from utils.cv2_compat import configure_cv2_single_thread as _configure_cv2_single_thread

        class _StubExec:
            def add_node(self, node): pass
            def remove_node(self, node): pass

        # 1. max_stream_fps caps evaluator config(fps=30), honors 0.0005 cap (no 0.001 floor), rejects NaN!
        p_cap = PosePerceptionPlugin({"fps": 12, "max_stream_fps": 12}, "robot", _StubExec())
        p_frac = PosePerceptionPlugin({"fps": 12, "max_stream_fps": 0.0005}, "robot", _StubExec())
        p_uncap = PosePerceptionPlugin({"fps": 12}, "robot", _StubExec())
        p_cap.dispatch("pose", {"action": "config", "instance_id": "/cam/a", "fps": 30})
        self.assertEqual(p_cap._merged_config("/cam/a")["fps"], 12)
        p_cap.dispatch("pose", {"action": "config", "instance_id": "/cam/b", "fps": 6})
        self.assertEqual(p_cap._merged_config("/cam/b")["fps"], 6)
        p_cap.dispatch("pose", {"action": "config", "instance_id": "/cam/nan", "fps": float("nan")})
        self.assertEqual(p_cap._merged_config("/cam/nan")["fps"], 12)
        p_frac.dispatch("pose", {"action": "config", "instance_id": "/cam/f", "fps": 30})
        self.assertAlmostEqual(p_frac._merged_config("/cam/f")["fps"], 0.0005)
        from plugins.pose import _finite_fps
        self.assertAlmostEqual(1.0 / _finite_fps(0.0005, 12.0), 2000.0)
        p_uncap.dispatch("pose", {"action": "config", "instance_id": "/cam/c", "fps": 30})
        self.assertEqual(p_uncap._merged_config("/cam/c")["fps"], 30)

        # 2. One-time per-module OpenCV single-thread setup (WeakSet prevents id() reuse skip)
        def _mk_cv2():
            calls = {"t": [], "ocl": []}
            obj = type("FakeCV2", (), {
                "setNumThreads": staticmethod(lambda n: calls["t"].append(n)),
                "ocl": type("Ocl", (), {"setUseOpenCL": staticmethod(lambda b: calls["ocl"].append(b))})(),
            })()
            return obj, calls
        cv_a, ca = _mk_cv2(); cv_b, cb = _mk_cv2()
        _configure_cv2_single_thread(cv_a); _configure_cv2_single_thread(cv_a)
        _configure_cv2_single_thread(cv_b)
        self.assertEqual(ca, {"t": [1], "ocl": [False]})
        self.assertEqual(cb, {"t": [1], "ocl": [False]})

        # 3. Fractional 12 FPS deadline: 30fps, 15fps, alt_zero, 30fps jitter, 15fps k%10==2 jitter,
        #    AND throttled-middle rollback (100.000 -> 100.060 -> 100.020 overwritten by 100.120)!
        for mode, src_fps in (
            ("30fps", 30), ("15fps", 15), ("alt_zero_30fps", 30),
            ("alt_zero_jitter_30fps", 30), ("alt_zero_jitter_15fps", 15),
        ):
            node = _PoseNode.__new__(_PoseNode)
            node._stop_event = None
            node._segment_buffer = None
            node._frame_interval = 1.0 / 12.0
            node._last_inference_time = 0.0
            node._last_capture_time = None
            node._last_genuine_header_t = None
            node._last_genuine_header_mono = 0.0
            node._header_clock_offset = None
            node._ingress_stream_gen = 0
            node._processed_stream_gen = 0
            node._next_capture_deadline = None
            node._next_mono_deadline = 0.0
            node._capture_clock = None
            node._processed_capture_time = None
            node._processed_capture_clock = None
            resets = [0]
            node._tracker = type("T", (), {"reset": staticmethod(lambda: resets.__setitem__(0, resets[0] + 1))})()
            node._gesture_tracker = None
            node._hand_channel = None
            accepted = []
            node._frame_queue = type("Q", (), {"put_nowait": staticmethod(lambda item: accepted.append(item))})()
            now_box = [10.0]
            with patch("plugins.pose.time.monotonic", side_effect=lambda: now_box[0]):
                for k in range(src_fps * 10):
                    delay = (
                        0.050 if (mode == "alt_zero_jitter_30fps" and (k % 10 == 5))
                        else (0.050 if (mode == "alt_zero_jitter_15fps" and (k % 10 == 2)) else 0.0)
                    )
                    now_box[0] = max(now_box[0], 10.0 + k / float(src_fps) + delay)
                    if mode.startswith("alt_zero") and (k % 2 == 1):
                        sec, nsec = 0, 0
                    else:
                        t = 100.0 + k / float(src_fps)
                        sec = int(t); nsec = int(round((t - sec) * 1e9))
                        if nsec >= 1000000000:
                            sec += 1; nsec -= 1000000000
                    msg = type("M", (), {"data": b"x", "header": type("H", (), {"stamp": type("S", (), {"sec": sec, "nanosec": nsec})()})()})()
                    node._image_cb(msg)
            for item in accepted:
                node._accept_capture_time(item[1], item[2], stream_gen=(item[4] if len(item) >= 5 else None))
            self.assertEqual(len(accepted), 120, f"{mode} admitted {len(accepted)}")
            self.assertTrue(all(item[2] == "header" for item in accepted), f"{mode} had clock switch")
            self.assertEqual(resets[0], 0, f"{mode} reset segment history {resets[0]} times")
            self.assertTrue(all(accepted[i][1] > accepted[i - 1][1] for i in range(1, len(accepted))))

        # Throttled-middle rollback (100.000 -> 100.060 dropped -> 100.020 rollback -> 100.120 overwrites queue)
        rb = _PoseNode.__new__(_PoseNode)
        rb._stop_event = None; rb._segment_buffer = None; rb._frame_interval = 1.0 / 12.0
        rb._last_inference_time = 0.0; rb._last_capture_time = None; rb._last_genuine_header_t = None
        rb._last_genuine_header_mono = 0.0; rb._header_clock_offset = None
        rb._ingress_stream_gen = 0; rb._processed_stream_gen = 0
        rb._next_capture_deadline = None; rb._next_mono_deadline = 0.0; rb._capture_clock = None
        rb._processed_capture_time = None; rb._processed_capture_clock = None
        rb_resets = [0]
        rb._tracker = type("T", (), {"reset": staticmethod(lambda: rb_resets.__setitem__(0, rb_resets[0] + 1))})()
        rb._gesture_tracker = None; rb._hand_channel = None
        rb_q = []
        rb._frame_queue = type("Q", (), {"put_nowait": staticmethod(lambda item: rb_q.append(item))})()
        def _mk_msg(t):
            s = int(t); ns = int(round((t - s) * 1e9))
            return type("M", (), {"data": b"x", "header": type("H", (), {"stamp": type("S", (), {"sec": s, "nanosec": ns})()})()})()
        with patch("plugins.pose.time.monotonic", side_effect=[10.0, 10.06, 10.12, 10.22]):
            rb._image_cb(_mk_msg(100.000))
            rb._image_cb(_mk_msg(100.060))  # throttled!
            rb._image_cb(_mk_msg(100.020))  # rollback behind throttled 100.060!
            rb._image_cb(_mk_msg(100.120))  # simulates 1-slot queue overwrite of 100.020!
        # Worker only sees first frame (100.000) and overwritten frame (100.120) — MUST STILL RESET!
        rb._accept_capture_time(rb_q[0][1], rb_q[0][2], stream_gen=(rb_q[0][4] if len(rb_q[0]) >= 5 else None))
        rb._accept_capture_time(rb_q[-1][1], rb_q[-1][2], stream_gen=(rb_q[-1][4] if len(rb_q[-1]) >= 5 else None))
        self.assertEqual(rb_resets[0], 1)

        # 4. Bystander guards: (a) det_idx rejects bystander RGB even when primary is visible,
        #    (b) disjoint bystander after actor exits does NOT inherit primary ID or change frame normalization!
        act_b = OfficialActionBackend(manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=_FakeBodyEngine(target_idx=4))
        seg_b = OfficialSegmentMultimodalBackend(act_b)
        seg_b._rgb_engine = _FakeRgbEngine(target_idx=12)
        seg_b._has_rgb = True
        b_main = np.array([[20, 100, 140, 340]], dtype=np.float32)
        b_other = np.array([[500, 120, 580, 320]], dtype=np.float32)
        kp_main = np.full((1, 17, 3), 0.9, dtype=np.float32)
        kp_main[0, :, 0] = 80.0; kp_main[0, :, 1] = np.linspace(110, 330, 17)
        kp_other = np.full((1, 17, 3), 0.9, dtype=np.float32)
        kp_other[0, :, 0] = 540.0; kp_other[0, :, 1] = np.linspace(130, 310, 17)
        b_both = np.concatenate([b_main, b_other], axis=0)
        s_both = np.array([0.95, 0.55], np.float32)
        kp_both = np.concatenate([kp_main, kp_other], axis=0)
        z_img = np.zeros((160, 160, 3), np.uint8)
        # det_idx=1 AND untagged multi-person 3-tuple crops MUST be rejected; ctx-pruning MUST preserve det_idx!
        recs_wrong_crop = [
            [0.0, 0.0, b_both, s_both, kp_both, (480, 640), (z_img, z_img, z_img, 1)],
            [0.4, 0.4, b_both, s_both, kp_both, (480, 640), (z_img, z_img, z_img)],
            [0.8, 0.8, b_other, np.array([0.55], np.float32), kp_other, (960, 1280), (z_img, z_img, z_img, 0)],
            [1.2, 1.2, b_both, s_both, kp_both, (480, 640), None],
        ]
        out_wc = seg_b.recognize_segment(recs_wrong_crop, trigger="live_segment")
        self.assertIsNotNone(out_wc)
        self.assertEqual(out_wc["evidence"]["observations"], 3)
        self.assertFalse(out_wc["evidence"]["rgb_used"])
        self.assertEqual(out_wc["image_wh"], (640, 480))

        # Pruning 5th ctx crop in SegmentObservationBuffer MUST preserve det_idx=1 so bystander crop stays rejected!
        pbuf = SegmentObservationBuffer(quiet_s=0.4, max_ctx_patches=4)
        for k in range(6):
            pbuf.record_observation(
                k * 0.5, k * 0.5, b_both, s_both, kp_both, (480, 640),
                rgb_patch=(z_img, z_img, z_img, 1),
            )
        recs_pruned = list(pbuf._records)
        self.assertTrue(all(len(r[6]) == 4 and r[6][3] == 1 for r in recs_pruned if r[6] is not None))
        out_pruned = seg_b.recognize_segment(recs_pruned, trigger="live_segment")
        self.assertIsNotNone(out_pruned)
        self.assertFalse(out_pruned["evidence"]["rgb_used"])

        # Disjoint bystander 250px away from 240px-tall actor AFTER primary exits must NOT inherit primary track ID!
        b_near_other = np.array([[270, 100, 390, 340]], dtype=np.float32)
        kp_near_other = np.full((1, 17, 3), 0.9, dtype=np.float32)
        kp_near_other[0, :, 0] = 330.0; kp_near_other[0, :, 1] = np.linspace(110, 330, 17)
        recs_exit = [
            [0.0, 0.0, b_main, np.array([0.95], np.float32), kp_main, (480, 640), (z_img, z_img, z_img, 0)],
            [0.3, 0.3, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None],
            [0.6, 0.6, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None],
            [0.9, 0.9, b_near_other, np.array([0.95], np.float32), kp_near_other, (480, 640), (z_img, z_img, z_img, 0)],
        ]
        out_ex = seg_b.recognize_segment(recs_exit, trigger="live_segment")
        self.assertIsNotNone(out_ex)
        self.assertEqual(out_ex["evidence"]["observations"], 3)
        self.assertTrue(out_ex["evidence"]["rgb_used"])
        self.assertEqual(out_ex["image_wh"], (640, 480))

        # Retained resolution change (640x480 -> 1280x960) produces identical normalized skeleton blob!
        seen_blobs = []
        class _CapEng(_FakeBodyEngine):
            def infer(self, blob):
                seen_blobs.append(blob.copy())
                return super().infer(blob)
        seg_res = OfficialSegmentMultimodalBackend(
            OfficialActionBackend(manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=_CapEng(target_idx=4))
        )
        recs_const = [
            [0.0, 0.0, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None],
            [0.5, 0.5, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None],
        ]
        kp_2x = kp_main.copy(); kp_2x[..., :2] *= 2.0
        recs_2x = [
            [0.0, 0.0, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None],
            [0.5, 0.5, b_main * 2.0, np.array([0.95], np.float32), kp_2x, (960, 1280), None],
        ]
        seg_res.recognize_segment(recs_const, trigger="live_segment")
        seg_res.recognize_segment(recs_2x, trigger="live_segment")
        self.assertLess(float(np.max(np.abs(seen_blobs[0] - seen_blobs[1]))), 1e-5)

        # 12 FPS 150px bystander handoff (150/240=0.625h in 83ms) must NOT merge or consume bystander RGB!
        b_150 = np.array([[170, 100, 290, 340]], dtype=np.float32)
        kp_150 = np.full((1, 17, 3), 0.9, dtype=np.float32)
        kp_150[0, :, 0] = 230.0; kp_150[0, :, 1] = np.linspace(110, 330, 17)
        recs_150 = [
            [0.0 / 12.0, 0.0, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None, {0: 1}],
            [1.0 / 12.0, 0.1, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None, {0: 1}],
            [2.0 / 12.0, 0.2, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None, {0: 1}],
            [3.0 / 12.0, 0.3, b_150, np.array([0.95], np.float32), kp_150, (480, 640), (z_img, z_img, z_img, 0), {0: 2}],
        ]
        out_150 = seg_b.recognize_segment(recs_150, trigger="live_segment")
        self.assertIsNotNone(out_150)
        self.assertEqual(out_150["evidence"]["observations"], 3)
        self.assertFalse(out_150["evidence"]["rgb_used"])
        self.assertEqual(out_150["primary_track_id"], 1)
        self.assertTrue(out_150["has_live_track_ids"])
        # Winning actor with NO live track match returns primary_track_id=None (withholds carry!)
        recs_nolive = [
            [0.0, 0.0, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None, {}],
            [0.5, 0.5, b_main, np.array([0.95], np.float32), kp_main, (480, 640), None, {}],
        ]
        out_nl = seg_b.recognize_segment(recs_nolive, trigger="live_segment")
        self.assertIsNone(out_nl["primary_track_id"])
        self.assertTrue(out_nl["has_live_track_ids"])
        # The live tracker's ids ARE the tracks of a flush: two people it told apart stay apart even
        # where they stood in the same place, and the minority's RGB crop is not the winner's.
        one = np.array([0.95], np.float32)
        recs_ids = [
            [k * 0.1, k * 0.1, b_main, one, kp_main, (480, 640),
             (z_img, z_img, z_img, 0) if k == 0 else None, {0: 1 if k < 2 else 2}]
            for k in range(7)
        ]
        out_ids = seg_b.recognize_segment(recs_ids, trigger="live_segment")
        self.assertEqual(out_ids["primary_track_id"], 2)
        self.assertEqual(out_ids["evidence"]["observations"], 5)
        self.assertFalse(out_ids["evidence"]["rgb_used"])
        # Rows recorded without ids are still associated by position, as before.
        out_geo = seg_b.recognize_segment([r[:7] for r in recs_ids], trigger="live_segment")
        self.assertEqual(out_geo["evidence"]["observations"], 7)
        self.assertTrue(out_geo["evidence"]["rgb_used"])
        self.assertFalse(out_geo["has_live_track_ids"])

        # Doubling resolution for a stationary actor must NOT trigger false motion!
        mbuf = SegmentObservationBuffer(quiet_s=0.25, first_live_s=0.55, first_live_fallback_s=0.80, live_motion_thresh=0.08)
        mbuf.record_observation(0.0, 10.0, b_main, np.array([0.95], np.float32), kp_main, (480, 640))
        mbuf.record_observation(0.3, 10.3, b_main * 2.0, np.array([0.95], np.float32), kp_2x, (960, 1280))
        self.assertEqual(mbuf._motion_frames, 0)

        # 5. Two-second CPU clip at BOTH 12 FPS and 4 FPS (200ms inference) finishes Flush #2 < 2.0s,
        #    while 30s success stays <= 11 flushes AND repeated Flush #2 failures stay <= 16 attempts!
        for fps_sim in (12, 4):
            buf2 = SegmentObservationBuffer(
                quiet_s=0.25, first_live_s=0.55, first_live_fallback_s=0.80,
                min_flush_gap_s=1.15, live_motion_thresh=0.08,
                skip_stop_flush_if_emitted=True, cpu_first_live_ske=True,
            )
            flushes = []
            for k in range(fps_sim * 2):
                t = 10.0 + k / float(fps_sim)
                buf2.note_ingress(t)
                buf2.record_observation(t, t, b_main, np.array([0.95], np.float32), kp_main, (480, 640), pose_ms=25.0)
                pop = buf2.pop_for_flush_with_gen(t, max_unflushed_s=1.80, allow_quiet=False)
                if pop is not None:
                    infer_s = 0.05 if pop[1] == "live_segment_ske" else 0.20
                    flushes.append((t - 10.0, t - 10.0 + infer_s, pop[1]))
                    buf2.note_flush_done(t + infer_s, published=True, generation=pop[2], trigger=pop[1], obs_seq=pop[3])
            self.assertGreaterEqual(len(flushes), 2, f"fps={fps_sim} flushes={flushes}")
            self.assertEqual(flushes[0][2], "live_segment_ske")
            self.assertEqual(flushes[1][2], "continuous_fallback")
            self.assertLess(flushes[1][1], 2.0, f"fps={fps_sim} Flush #2 finished after 2.0s: {flushes}")

        for fail_mm2, max_flushes in ((False, 11), (True, 16)):
            buf30 = SegmentObservationBuffer(
                quiet_s=0.25, first_live_s=0.55, first_live_fallback_s=0.80,
                min_flush_gap_s=1.15, live_motion_thresh=0.08,
                skip_stop_flush_if_emitted=True, cpu_first_live_ske=True,
            )
            n_30 = 0
            for k in range(360):
                t = 10.0 + k / 12.0
                buf30.note_ingress(t)
                buf30.record_observation(t, t, b_main, np.array([0.95], np.float32), kp_main, (480, 640), pose_ms=25.0)
                pop = buf30.pop_for_flush_with_gen(t, max_unflushed_s=1.80, allow_quiet=False)
                if pop is not None:
                    n_30 += 1
                    pub = (not fail_mm2) or (pop[1] == "live_segment_ske")
                    buf30.note_flush_done(t + 0.20, published=pub, generation=pop[2], trigger=pop[1], obs_seq=pop[3])
            self.assertLessEqual(n_30, max_flushes, f"fail_mm2={fail_mm2} emitted {n_30} flushes")

        # 6. An unusable cap is refused at construction instead of silently meaning "uncapped"
        #    (1e-310 is positive, but its reciprocal is not a representable frame interval).
        import sys as _sys
        from plugins import pose as pose_mod
        from utils import cv2_compat
        for bad_cap in (1e-310, 5e-324, float("nan"), float("inf"), -12, "abc"):
            with self.assertRaises(ValueError, msg=f"max_stream_fps={bad_cap!r} was accepted"):
                PosePerceptionPlugin({"fps": 12, "max_stream_fps": bad_cap}, "robot", _StubExec())
        for no_cap in (0, 0.0, None, ""):
            p_none = PosePerceptionPlugin({"fps": 12, "max_stream_fps": no_cap}, "robot", _StubExec())
            p_none.dispatch("pose", {"action": "config", "instance_id": "/cam/u", "fps": 30})
            self.assertEqual(p_none._merged_config("/cam/u")["fps"], 30)
        p_cap.dispatch("pose", {"action": "config", "instance_id": "/cam/tiny", "fps": 1e-310})
        self.assertEqual(p_cap._merged_config("/cam/tiny")["fps"], 12)
        # ...nor is one that is subnormal, only ROUNDS to zero, or is too large to be a rate.
        for bad_cap in (1e-308, 1e-7, "1e-400", "-1e-400", True, 2000, 1e306, 10 ** 400):
            with self.assertRaises(ValueError, msg=f"max_stream_fps={bad_cap!r} was accepted"):
                PosePerceptionPlugin({"fps": 12, "max_stream_fps": bad_cap}, "robot", _StubExec())
        for no_cap in (False, "0", "0.0", "-0", " "):
            self.assertEqual(pose_mod._parse_max_stream_fps(no_cap), 0.0, repr(no_cap))
        self.assertEqual(pose_mod._parse_max_stream_fps("12"), 12.0)
        # An absurd instance fps is clamped or ignored, never turned into an interval that
        # overflows the deadline arithmetic inside the ROS callback.
        self.assertEqual([pose_mod._finite_fps(v, 12.0) for v in (1e308, 10 ** 400, 1e-310, "x")],
                         [1000.0, 12.0, 12.0, 12.0])
        p_none.dispatch("pose", {"action": "config", "instance_id": "/cam/huge", "fps": 1e308})
        self.assertEqual(p_none._merged_config("/cam/huge")["fps"], 1000)
        self.assertIs(type(p_none._merged_config("/cam/huge")["fps"]), int)

        # 7. OpenCV is resolved and pinned once, at construction; a loader failure propagates;
        #    no frame path re-resolves `cv2`, so a module another plugin swaps in later is never
        #    reconfigured underneath it; and the shared loader's default leaves threading alone.
        with patch("plugins.pose._load_cv2", side_effect=ImportError("simulated BSP loader failure")):
            with self.assertRaises(ImportError):
                PosePerceptionPlugin({"fps": 12}, "robot", _StubExec())
        # A package that imports but cannot decode fails at construction too — not at the first
        # frame — whether the shared loader notices (no IMREAD_COLOR, no BSP extension to load
        # instead) or not (the constant is there, the decoder is not).
        cv_bare, _ = _mk_cv2()
        cv_half, _ = _mk_cv2(); cv_half.IMREAD_COLOR = 1
        for broken in (cv_bare, cv_half):
            with patch.dict(_sys.modules, {"cv2": broken}), \
                    patch("utils.cv2_compat.glob.glob", return_value=[]):
                with self.assertRaises(ImportError):
                    PosePerceptionPlugin({"fps": 12}, "robot", _StubExec())
        cv_ok, c_ok = _mk_cv2(); cv_ok.IMREAD_COLOR = 1
        cv_swap, c_swap = _mk_cv2(); cv_swap.IMREAD_COLOR = 1
        decoded = []
        cv_ok.imdecode = lambda buf, flag: decoded.append("verified")        # None -> frame dropped
        cv_swap.imdecode = lambda buf, flag: decoded.append("replacement")
        with patch.dict(_sys.modules, {"cv2": cv_ok}):
            self.assertIs(cv2_compat.load_cv2(), cv_ok)
            self.assertEqual(c_ok, {"t": [], "ocl": []})
            p_cv = PosePerceptionPlugin({"fps": 12}, "robot", _StubExec())
            self.assertIs(p_cv._cv2, cv_ok)
            self.assertIs(pose_mod._load_configured_cv2(), cv_ok)
            self.assertEqual(c_ok, {"t": [1], "ocl": [False]})
        with patch.dict(_sys.modules, {"cv2": cv_swap}):
            self.assertIs(p_cv._cv2_module(), cv_ok)
            node_cv = _PoseNode.__new__(_PoseNode)
            node_cv._cv2 = p_cv._cv2_module()
            node_cv._process_frame(b"x", 1.0, "header")
            # The ROI crops are resized with the module the caller verified, not the swapped one.
            resized = []

            def _resizer(tag):
                def _resize(src, dsize, interpolation=0):
                    resized.append(tag)
                    return np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)
                return _resize
            cv_ok.resize, cv_swap.resize = _resizer("verified"), _resizer("replacement")
            make_dual_roi_patch(np.zeros((480, 640, 3), np.uint8), b_main, np.array([0.95], np.float32),
                                kp_main, crop_hw=160, with_ctx=False, cv2_module=cv_ok)
        self.assertEqual(decoded, ["verified"])
        self.assertEqual(resized, ["verified", "verified"])
        self.assertEqual(c_swap, {"t": [], "ocl": []})

        # 8. Missing stamps are placed by the learned source cadence, not by arrival time, and genuine
        #    stamps are ordered as integer nanoseconds. Bare nodes on purpose: every newer ingress
        #    field must default safely.
        def _bare_ingress():
            n = _PoseNode.__new__(_PoseNode)
            n._stop_event = None; n._segment_buffer = None; n._frame_interval = 1.0 / 12.0
            n._last_inference_time = 0.0; n._last_capture_time = None; n._capture_clock = None
            n._processed_capture_time = None; n._processed_capture_clock = None
            n._gesture_tracker = None; n._hand_channel = None
            n.resets = [0]
            n._tracker = type("T", (), {"reset": staticmethod(
                lambda: n.resets.__setitem__(0, n.resets[0] + 1))})()
            n.accepted = []
            n._frame_queue = type("Q", (), {"put_nowait": staticmethod(lambda item: n.accepted.append(item))})()
            return n

        def _stamped(ns):
            sec, nsec = (0, 0) if ns is None else divmod(int(ns), 1000000000)
            return type("M", (), {"data": b"x", "header": type("H", (), {
                "stamp": type("S", (), {"sec": sec, "nanosec": nsec})()})()})()

        def _drain(n):
            for item in n.accepted:
                n._accept_capture_time(item[1], item[2], stream_gen=(item[4] if len(item) >= 5 else None))

        # Alternating zero stamps with a 50 ms delivery delay on frames k%10==phase, EVERY phase,
        # at small and at epoch-scale stamps (where float seconds only resolve ~240 ns).
        for base_s in (100, 1700000000):
            for src_fps in (15, 30):
                for phase in range(10):
                    n = _bare_ingress()
                    now_box = [10.0]
                    with patch("plugins.pose.time.monotonic", side_effect=lambda: now_box[0]):
                        for k in range(src_fps * 10):
                            late = 0.050 if k % 10 == phase else 0.0
                            now_box[0] = max(now_box[0], 10.0 + k / float(src_fps) + late)
                            n._image_cb(_stamped(
                                None if k % 2 == 1
                                else base_s * 1000000000 + int(round(k * 1e9 / src_fps))))
                    _drain(n)
                    tag = f"base={base_s} src={src_fps} phase={phase}"
                    self.assertEqual(len(n.accepted), 120, f"{tag} admitted {len(n.accepted)}")
                    self.assertEqual(n.resets[0], 0, f"{tag} reset history")
                    self.assertTrue(all(a[2] == "header" for a in n.accepted), tag)
                    self.assertTrue(all(n.accepted[i][1] > n.accepted[i - 1][1]
                                        for i in range(1, len(n.accepted))), tag)

        # A 500 ns genuine rollback behind a THROTTLED frame opens a new generation and resets once;
        # a repeated stamp is a duplicate, not a rollback.
        for back_ns, want_resets in ((500, 1), (1, 1), (0, 0)):
            n = _bare_ingress()
            t0 = 1700000000 * 1000000000
            with patch("plugins.pose.time.monotonic", side_effect=[10.0, 10.05, 10.06, 10.20]):
                n._image_cb(_stamped(t0))
                n._image_cb(_stamped(t0 + 50000000))             # throttled, never queued
                n._image_cb(_stamped(t0 + 50000000 - back_ns))
                n._image_cb(_stamped(t0 + 50000000 - back_ns + 150000000))
            _drain(n)
            self.assertEqual(n.resets[0], want_resets, f"rollback of {back_ns} ns")
            self.assertEqual(getattr(n, "_ingress_stream_gen", 0), want_resets)
            self.assertEqual(n.accepted[-1][4] if len(n.accepted[-1]) >= 5 else 0, want_resets)

        def _replay(frames):
            """Feed `(mono_s, stamp_ns or None)` frames; return the node and each admission's time."""
            n, now_box, at = _bare_ingress(), [0.0], []
            with patch("plugins.pose.time.monotonic", side_effect=lambda: now_box[0]):
                for mono, ns in frames:
                    now_box[0] = mono
                    before = len(n.accepted)
                    n._image_cb(_stamped(ns))
                    if len(n.accepted) > before:
                        at.append(mono)
            _drain(n)
            return n, at

        t0 = 100 * 10 ** 9
        # A restart is seen when its stamp is RECEIVED. At 24 FPS with stamps on odd frames only,
        # every stamped frame lands between admission deadlines: the node sits on the ingress
        # clock and never admits one, yet the clip that restarts after 5 s opens one generation,
        # and its first stamped frame is admitted at once, 42 ms after the previous admission.
        n, at = _replay([(10.0 + k / 24.0,
                          None if (k % 120) % 2 == 0 else t0 + int(round((k % 120) * 1e9 / 24)))
                         for k in range(240)])
        self.assertEqual((n._ingress_stream_gen, n.resets[0], len(at)), (1, 1, 121))
        self.assertEqual({a[2] for a in n.accepted[:61]}, {"ingress_monotonic"})
        self.assertEqual((n.accepted[61][2], n.accepted[61][4], at[61]), ("header", 1, 10.0 + 121 / 24.0))
        # Fully stamped: the restarted clip keeps every one of its 12 FPS frames, from the first.
        n, at = _replay([(10.0 + k / 30.0, t0 + int(round((k % 90) * 1e9 / 30))) for k in range(180)])
        self.assertEqual((n._ingress_stream_gen, n.resets[0], len(at)), (1, 1, 72))
        self.assertIn(10.0 + 90 / 30.0, at)
        # Stamps that step back all the time are not restarts worth a frame each: only the first
        # is admitted ahead of the deadline, so the cap holds to within that one frame.
        n, at = _replay([(10.0 + i / 60.0, t0 + (i // 2) * 33333333 - (i % 2)) for i in range(600)])
        self.assertTrue(119 <= len(at) <= 121, len(at))
        n, at = _replay([(10.0 + i / 30.0, t0 + int(round(((i + 1 if i % 10 == 3 else i - 1 if i % 10 == 4
                                                            else i)) * 1e9 / 30))) for i in range(300)])
        self.assertTrue(119 <= len(at) <= 121, len(at))

        # Frames lost in transport are not counted, so the stamp advance across the hole is one
        # inflated cadence sample. Bridging on it stamped the next frame half a second ahead and
        # admitted nothing until the stream caught up; a sample is now believed once it repeats.
        n, at = _replay([(10.0 + k / 30.0, (t0 + int(round(k * 1e9 / 30))) if k % 2 == 0 else None)
                         for k in range(300) if not 151 <= k < 166])
        resume = 10.0 + 166 / 30.0
        after = [resume] + [t for t in at if t >= resume - 1e-9]
        self.assertLessEqual(max(b - a for a, b in zip(after, after[1:])), 0.1001)
        self.assertEqual(n.resets[0], 0)
        self.assertAlmostEqual(n._header_step_s, 1.0 / 30.0, places=6)
        # A source that really slows down repeats its new cadence, and is followed.
        n, at = _replay(
            [(10.0 + k / 30.0, (t0 + int(round(k * 1e9 / 30))) if k % 2 == 0 else None) for k in range(150)]
            + [(15.0 + j / 15.0, (t0 + int(round((5.0 + j / 15.0) * 1e9))) if j % 2 == 0 else None)
               for j in range(75)])
        self.assertAlmostEqual(n._header_step_s, 1.0 / 15.0, places=6)
        self.assertEqual((len(at), n.resets[0]), (120, 0))

        # 9. A rollback received at ingress retires the previous clip's flush at once — while that
        #    flush is still computing and before the worker has reset anything — and the new clip's
        #    flush clock starts at that ingress, not when the worker finally reaches it.
        s_main = np.array([0.95], np.float32)
        seg_cfg = {
            "action_backend": "official126",
            "official_action_manifest": str(self.root / "artifact.json"),
            "activity_mode": "segment", "activity_segment_pause_s": 5.0,
            "activity_max_unflushed_s": 30.0, "fps": 12, "max_persons": 1, "label_hold": 1,
        }

        def _acts(node):
            rows = [json.loads(m)["persons"] for m in node._pub.messages]
            return [(r[0]["id"], r[0]["activity"]) for r in rows if r and "activity" in r[0]]

        def _park(node):
            """Stop the node's own threads: from here on the test alone drives it."""
            node._stop_event.set(); node._seg_event.set()
            for th in (node._worker, node._seg_thread):
                if th is not None:
                    th.join(timeout=5.0)
                    self.assertFalse(th.is_alive())
            node._stop_event.clear()

        body9 = _FakeBodyEngine(target_idx=0)  # "drink water"
        plugin9, _ = _plugin(dict(seg_cfg))
        with patch("plugins.official_action._OnnxEngine", return_value=body9):
            plugin9.dispatch("pose", {"action": "start", "input_topic": "/cam/gen"})
            node9 = plugin9._nodes["/cam/gen"]
            self.assertIs(node9._cv2, plugin9._cv2)
            _park(node9)
            buf9 = node9._segment_buffer
            for k in range(6):
                buf9.record_observation(k / 12.0, 50.0 + k / 12.0, b_main, s_main, kp_main, (480, 640))
            gen9, recs9 = buf9.generation, [list(r) for r in buf9._records]
            node9._run_segment_verdict(recs9, "continuous_fallback", gen9, 6, ingress_gen=0)
            self.assertEqual(_acts(node9), [(1, "drink water")])     # control: same generation publishes

            # Rollback lands after the post-inference check, just before the publication lock:
            # only the check made under that lock can refuse it.
            real_stale, stale_calls = node9._segment_job_stale, [0]

            def _rollback_before_lock(seg_gen, ingress_gen):
                stale_calls[0] += 1
                stale = real_stale(seg_gen, ingress_gen)
                if stale_calls[0] == 2:
                    node9._begin_ingress_generation(776.0)
                return stale

            with patch.object(node9, "_segment_job_stale", side_effect=_rollback_before_lock):
                node9._run_segment_verdict(recs9, "continuous_fallback", gen9, 6, ingress_gen=0)
            self.assertEqual((stale_calls[0], node9._ingress_stream_gen), (3, 1))
            self.assertEqual(_acts(node9), [(1, "drink water")])      # nothing more was published

            # Rollback lands while the flush is still inside inference.
            real_recognize = node9._segment_backend.recognize_segment

            def _rollback_during_inference(records, *, trigger="quiet_confirm"):
                out = real_recognize(records, trigger=trigger)
                node9._begin_ingress_generation(777.0)                # first frame of the next clip
                return out

            with patch.object(node9._segment_backend, "recognize_segment",
                              side_effect=_rollback_during_inference):
                node9._run_segment_verdict(recs9, "continuous_fallback", gen9, 6, ingress_gen=1)
            self.assertEqual((buf9.generation, node9._ingress_stream_gen), (gen9, 2))   # worker not run yet
            self.assertEqual(_acts(node9), [(1, "drink water")])

            # Publication and a rollback exclude each other: while a verdict is going out the
            # callback thread's rollback waits, so the verdict is out before the new clip exists.
            def _rollback_waits_for(target):
                seen, real_publish = {}, node9._publish

                def _publish(*args, **kwargs):
                    th = threading.Thread(target=node9._begin_ingress_generation, args=(778.0,), daemon=True)
                    th.start(); th.join(0.15)
                    seen.update(blocked=th.is_alive(), gen=node9._ingress_stream_gen, th=th)
                    return real_publish(*args, **kwargs)

                gen_before, sent_before = node9._ingress_stream_gen, len(node9._pub.messages)
                with patch.object(node9, "_publish", side_effect=_publish):
                    target()
                seen["th"].join(5.0)
                self.assertEqual((seen["blocked"], seen["gen"], node9._ingress_stream_gen),
                                 (True, gen_before, gen_before + 1))
                self.assertEqual(len(node9._pub.messages), sent_before + 1)

            _rollback_waits_for(lambda: node9._run_segment_verdict(
                recs9, "continuous_fallback", gen9, 6, ingress_gen=2))
            self.assertEqual(len(_acts(node9)), 2)

            # The worker drops the retired clip the next time it runs — idle wakeup, flush attempt
            # or stop — instead of flushing it, and restarts the buffer from the new clip's ingress.
            calls9 = body9.calls
            node9._maybe_flush_segment(force_on_stop=True)
            self.assertEqual((body9.calls, len(buf9._records), buf9.generation), (calls9, 0, gen9 + 1))
            self.assertEqual((buf9._first_ingress_mono, node9._processed_stream_gen), (778.0, 3))
            self.assertEqual(buf9.next_timeout_s(time.monotonic(), default_s=0.25), 0.25)
            node9._run_segment_verdict(recs9, "stop_flush", gen9, 6, ingress_gen=2)
            self.assertEqual((body9.calls, len(_acts(node9))), (calls9, 2))

            # The same holds for a FRAME: one admitted before a rollback must not be tracked,
            # buffered or published after it — it would go out carrying the old clip's action.
            from test_pose_plugin import _FakeModel, _standing_row
            node9._model = _FakeModel([_standing_row(cx=160.0, top=100.0, h=240.0, score=0.95)])
            real_infer = node9._model.infer

            def _frame(t, gen=None, data=None):
                node9._process_frame(data if data is not None else frame_bytes(), t, "header",
                                     time.monotonic(), node9._ingress_stream_gen if gen is None else gen)
                return len(node9._pub.messages), len(buf9._records)

            class _CountingCV2:
                """The node's verified module, counting the ROI resizes made through it."""
                def __init__(self, real):
                    self._real, self.resized = real, 0

                def __getattr__(self, name):
                    return getattr(self._real, name)

                def resize(self, *args, **kwargs):
                    self.resized += 1
                    return self._real.resize(*args, **kwargs)

            node9._cv2 = _CountingCV2(node9._cv2)
            with patch.object(type(node9._segment_backend), "crop_hw", 160):
                sent, held = _frame(10.0)                             # control: published and buffered
            self.assertEqual(held, 1)
            self.assertGreater(node9._cv2.resized, 0)                 # crops used the node's module
            live_id = json.loads(node9._pub.messages[-1])["persons"][0]["id"]
            node9._segment_carry = (buf9.generation, live_id, {
                "name": "sit down", "name_zh": "坐下", "official_id": 8, "score": 0.9,
                "source": "official126-segment"})
            self.assertEqual(_frame(10.1), (sent + 1, 2))
            self.assertEqual(json.loads(node9._pub.messages[-1])["persons"][0]["activity"], "sit down")
            carried = len(_acts(node9))

            def _rollback_during_pose(frame):
                out = real_infer(frame)
                node9._begin_ingress_generation(time.monotonic())
                return out

            with patch.object(node9._model, "infer", side_effect=_rollback_during_pose):
                self.assertEqual(_frame(10.2), (sent + 1, 2))        # neither published nor buffered
            real_describe = node9._describe

            def _rollback_after_describe(*args, **kwargs):
                out = real_describe(*args, **kwargs)
                node9._begin_ingress_generation(time.monotonic())
                return out

            self.assertEqual(_frame(0.1), (sent + 2, 1))             # the new clip's own first frame
            with patch.object(node9, "_describe", side_effect=_rollback_after_describe):
                self.assertEqual(_frame(0.2)[0], sent + 2)           # refused under the publication lock
            self.assertEqual(len(_acts(node9)), carried)             # "sit down" never went out again
            _rollback_waits_for(lambda: _frame(0.3))                 # a frame's publish excludes a rollback too

            # Dequeueing a packet retires the old clip first, so a stale packet or a corrupt JPEG
            # cannot leave its observations behind for the idle worker to spin on.
            stale_gen = node9._ingress_stream_gen - 1
            self.assertEqual(_frame(0.4, gen=stale_gen)[1], 0)
            for k in range(3):
                buf9.record_observation(k / 12.0, 60.0 + k / 12.0, b_main, s_main, kp_main, (480, 640))
            node9._begin_ingress_generation(950.0)
            self.assertEqual(_frame(2.0, data=b"not a jpeg"), (sent + 3, 0))
            self.assertEqual((buf9._first_ingress_mono, node9._processed_stream_gen),
                             (950.0, node9._ingress_stream_gen))
            self.assertEqual(buf9.next_timeout_s(time.monotonic(), default_s=0.25), 0.25)

            # A direct worker-side reset still starts the clock at the generation's first ingress,
            # and at the frame's own when ingress recorded none.
            node9._ingress_stream_gen, node9._ingress_gen_first_mono = 70, {70: 1000.0}
            node9._accept_capture_time(5.0, "header", stream_gen=70, ingress_mono=1000.5)
            self.assertEqual((buf9._first_ingress_mono, node9._processed_stream_gen), (1000.0, 70))
            node9._ingress_stream_gen, node9._ingress_gen_first_mono = 71, {}
            node9._accept_capture_time(1.0, "header", stream_gen=71, ingress_mono=900.25)
            self.assertEqual(buf9._first_ingress_mono, 900.25)

            # The async path. A flush queued for the segment thread takes its ingress generation
            # with it: held inside inference while the next clip's first frame arrives, it is
            # refused, although the worker has not reset the buffer. Without the rollback the
            # same job publishes.
            node9._seg_thread = threading.Thread(target=node9._segment_worker, daemon=True)
            node9._seg_thread.start()
            entered, release = threading.Event(), threading.Event()

            def _held(records, *, trigger="quiet_confirm"):
                entered.set()
                release.wait(5.0)
                return real_recognize(records, trigger=trigger)

            def _async_flush(rollback):
                buf9.reset(first_ingress_mono=time.monotonic() - 31.0)   # overdue on every flush rule
                for k in range(6):
                    buf9.record_observation(k / 12.0, time.monotonic(), b_main, s_main, kp_main, (480, 640))
                entered.clear(); release.clear()
                before, gen_b = len(_acts(node9)), buf9.generation
                with patch.object(node9._segment_backend, "recognize_segment", side_effect=_held):
                    node9._maybe_flush_segment(allow_quiet=False)          # queues the job and returns
                    self.assertTrue(entered.wait(5.0))
                    if rollback:
                        node9._begin_ingress_generation(time.monotonic())
                    release.set()
                    for _ in range(1000):
                        with node9._seg_lock:
                            if not node9._seg_busy and node9._seg_pending is None:
                                break
                        time.sleep(0.005)
                self.assertEqual(buf9.generation, gen_b)                   # the buffer never moved
                return len(_acts(node9)) - before

            self.assertEqual(_async_flush(rollback=False), 1)
            self.assertEqual(_async_flush(rollback=True), 0)
            plugin9.dispatch("pose", {"action": "stop"})

        # With the first 0.5 s lost to the queue, CPU Flush #2 still completes before a 2.0 s EOF.
        for fps_sim in (12, 4):
            buf_q = SegmentObservationBuffer(
                quiet_s=0.25, first_live_s=0.55, first_live_fallback_s=0.80,
                min_flush_gap_s=1.15, live_motion_thresh=0.08,
                skip_stop_flush_if_emitted=True, cpu_first_live_ske=True,
            )
            buf_q.reset(first_ingress_mono=10.0)
            done_q = []
            for k in range(fps_sim * 2):
                t = 10.0 + k / float(fps_sim)
                if t < 10.5:
                    continue
                buf_q.note_ingress(t)
                buf_q.record_observation(t, t, b_main, s_main, kp_main, (480, 640), pose_ms=25.0)
                pop = buf_q.pop_for_flush_with_gen(t, max_unflushed_s=1.80, allow_quiet=False)
                if pop is not None:
                    infer_s = 0.05 if pop[1] == "live_segment_ske" else 0.20
                    done_q.append((pop[1], t - 10.0 + infer_s))
                    buf_q.note_flush_done(t + infer_s, published=True, generation=pop[2],
                                          trigger=pop[1], obs_seq=pop[3])
            self.assertEqual([d[0] for d in done_q[:2]], ["live_segment_ske", "continuous_fallback"],
                             f"fps={fps_sim} {done_q}")
            self.assertLess(done_q[1][1], 2.0, f"fps={fps_sim} Flush #2 finished after EOF: {done_q}")

        # 10. Shipped max_persons=1, actor at x=160, bystander at x=240 (IoU 0.2, 0.33 body heights:
        #     inside every gate). When the bystander outscores the actor it must keep its OWN live id,
        #     the segment winner must resolve to the actor's id, and the carried action must stay off
        #     the bystander. A missing live match clears the carry instead of keeping a stale id.
        def _person(cx):
            box = np.array([[cx - 60.0, 100.0, cx + 60.0, 340.0]], dtype=np.float32)
            kp = np.full((1, 17, 3), 0.9, dtype=np.float32)
            kp[0, :, 0] = cx; kp[0, :, 1] = np.linspace(110, 330, 17)
            return box, kp
        (b_act, kp_act), (b_by, kp_by) = _person(160.0), _person(240.0)
        b_two = np.concatenate([b_act, b_by], axis=0)          # det 0 = actor, det 1 = bystander
        kp_two = np.concatenate([kp_act, kp_by], axis=0)
        s_actor_top = np.array([0.95, 0.60], np.float32)
        s_by_top = np.array([0.60, 0.95], np.float32)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        body10 = _FakeBodyEngine(target_idx=0)
        plugin10, _ = _plugin(dict(seg_cfg))
        with patch("plugins.official_action._OnnxEngine", return_value=body10):
            plugin10.dispatch("pose", {"action": "start", "input_topic": "/cam/by"})
            node10 = plugin10._nodes["/cam/by"]
            _park(node10)
            buf10 = node10._segment_buffer
            m10 = time.monotonic()

            def _live(k, scores):
                persons = node10._describe(b_two, scores, kp_two, img, k / 12.0)
                buf10.record_observation(k / 12.0, m10 + k / 12.0, b_two, scores, kp_two, (480, 640),
                                         live_track_ids=dict(node10._last_live_track_ids))
                return persons

            for k in range(6):
                self.assertEqual([p["id"] for p in _live(k, s_actor_top)], [1])
            flipped = _live(6, s_by_top)
            self.assertEqual([p["id"] for p in flipped], [2])                      # not the actor's id
            self.assertEqual(node10._last_live_track_ids, {0: 1, 1: 2})
            out10 = node10._segment_backend.recognize_segment(list(buf10._records), trigger="continuous_fallback")
            self.assertEqual((out10["primary_track_id"], out10["has_live_track_ids"]), (1, True))
            node10._run_segment_verdict(list(buf10._records), "continuous_fallback", buf10.generation, 7,
                                        ingress_gen=0)
            self.assertEqual(_acts(node10), [(1, "drink water")])
            self.assertEqual(node10._segment_carry[1], 1)
            self.assertIsNone(_live(7, s_by_top)[0]["verdict"].get("activity"))    # bystander: no action
            actor_again = _live(8, s_actor_top)[0]
            self.assertEqual((actor_again["id"], actor_again["verdict"]["activity"]["name"]), (1, "drink water"))

            # Same actor, frame doubled to 1280x960: same live id, published box in source pixels.
            big = node10._describe(b_two * 2.0, s_actor_top, kp_two * np.array([2.0, 2.0, 1.0], np.float32),
                                   np.zeros((960, 1280, 3), dtype=np.uint8), 9 / 12.0)[0]
            self.assertEqual((big["id"], big["box"]), (1, [200.0, 200.0, 440.0, 680.0]))
            self.assertEqual(_live(10, s_actor_top)[0]["id"], 1)

            # Winner mapped on every frame but its last: the earlier id must not be kept. Publish
            # without an id and drop the carry.
            unmatched = [list(r) for r in buf10._records]
            self.assertTrue(all(r[7] for r in unmatched))
            unmatched[-1][7] = {}
            node10._run_segment_verdict(unmatched, "continuous_fallback", buf10.generation, 9, ingress_gen=0)
            self.assertEqual(_acts(node10)[-1], (0, "drink water"))
            self.assertIsNone(node10._segment_carry)

            # The real frame path hands the buffer BOTH associated candidates while publishing one.
            from test_pose_plugin import _FakeModel, _standing_row
            plugin10.dispatch("pose", {"action": "start", "input_topic": "/cam/e2e"})
            node_e = plugin10._nodes["/cam/e2e"]
            _park(node_e)
            node_e._model = _FakeModel([_standing_row(cx=160.0, top=100.0, h=240.0, score=0.95),
                                        _standing_row(cx=240.0, top=100.0, h=240.0, score=0.60)])
            node_e._process_frame(frame_bytes(), 20.0, "header", time.monotonic(), 0)
            live_e = node_e._segment_buffer._records[-1][7]
            self.assertEqual(sorted(live_e.values()), [1, 2])
            self.assertEqual(json.loads(node_e._pub.messages[-1])["count"], 1)

            # Three people. The third-ranked one is associated as well — live and per flush — so
            # when it outranks the actor it arrives with its own id instead of taking over the
            # actor's, and the segment still names the actor.
            plugin10.dispatch("pose", {"action": "start", "input_topic": "/cam/three"})
            node_t = plugin10._nodes["/cam/three"]
            _park(node_t)
            b_far, kp_far = _person(480.0)
            b_3 = np.concatenate([b_act, b_far, b_by], axis=0)      # det 0 = actor, 1 = far, 2 = bystander
            kp_3 = np.concatenate([kp_act, kp_far, kp_by], axis=0)
            s_3 = np.array([0.90, 0.60, 0.50], np.float32)
            s_3_flip = np.array([0.40, 0.60, 0.95], np.float32)
            act_t = {"name": "drink water", "name_zh": "喝水", "official_id": 1, "score": 0.9,
                     "source": "official126-segment"}

            def _live3(k, scores):
                person = node_t._describe(b_3, scores, kp_3, img, k / 12.0)[0]
                node_t._segment_buffer.record_observation(
                    k / 12.0, m10 + k / 12.0, b_3, scores, kp_3, (480, 640),
                    live_track_ids=dict(node_t._last_live_track_ids))
                return person["id"], (person["verdict"].get("activity") or {}).get("name")

            for k in range(6):
                self.assertEqual(_live3(k, s_3), (1, None))
            self.assertEqual(node_t._last_live_track_ids, {0: 1, 1: 2, 2: 3})
            node_t._segment_carry = (node_t._segment_buffer.generation, 1, act_t)
            self.assertEqual(_live3(6, s_3_flip), (3, None))
            out_t = node_t._segment_backend.recognize_segment(
                list(node_t._segment_buffer._records), trigger="continuous_fallback")
            self.assertEqual((out_t["primary_track_id"], out_t["has_live_track_ids"]), (1, True))
            self.assertEqual(_live3(7, s_3), (1, "drink water"))

            # A carried action outlives a short detection gap, not a long one. The tracker
            # remembers a position for 10 s; past 1.5 s that is not evidence that whoever stands
            # there is the person the verdict was about.
            plugin10.dispatch("pose", {"action": "start", "input_topic": "/cam/gap"})
            node_g = plugin10._nodes["/cam/gap"]
            _park(node_g)

            def _alone(t):
                person = node_g._describe(b_act, s_main, kp_act, img, t)[0]
                return person["id"], (person["verdict"].get("activity") or {}).get("name")

            for k in range(3):
                _alone(k / 12.0)
            node_g._segment_carry = (node_g._segment_buffer.generation, 1, act_t)
            self.assertEqual(_alone(0.25), (1, "drink water"))
            self.assertEqual(_alone(0.25 + 1.4), (1, "drink water"))      # 1.4 s unseen: kept
            self.assertEqual(_alone(0.25 + 1.4 + 1.6), (1, None))        # 1.6 s unseen: withheld
            self.assertIsNone(node_g._segment_carry)
            self.assertEqual(_alone(0.25 + 1.4 + 1.6 + 1 / 12.0), (1, None))
            plugin10.dispatch("pose", {"action": "stop"})

        # Overlap must not outvote the velocity gate: 150 px in one 12 FPS step is 0.6 of these
        # 250 px wide bodies against a 0.408 limit, yet the boxes still overlap at IoU 0.25.
        from plugins.pose_action import PoseTracker
        wide_a = [[0.0, 100.0, 250.0, 340.0]]
        wide_b = [[150.0, 100.0, 400.0, 340.0]]
        kp_wa = kp_main.copy(); kp_wa[0, :, 0] = 125.0
        kp_wb = kp_main.copy(); kp_wb[0, :, 0] = 275.0
        for speed, want_ids in ((2.5, [1, 2]), (None, [1, 1])):   # None = rolling/rules tracker, as before
            trk = PoseTracker(timeout_s=10.0, centroid_max_travel=0.8, min_conf=0.30, max_centroid_speed=speed)
            ids = [trk.update(wide_a, kp_wa, 0.0)[0].id, trk.update(wide_b, kp_wb, 1.0 / 12.0)[0].id]
            self.assertEqual(ids, want_ids, f"max_centroid_speed={speed}")

        # 11. The velocity gate measures the body, not whichever joints happened to be visible.
        def _spread(cx, visible):
            """Arms out: left-arm joints 110 px left of centre, right-arm 110 px right, hips +-20."""
            kp = np.zeros((1, 17, 3), dtype=np.float32)
            kp[0, :, 0] = cx; kp[0, :, 1] = np.linspace(110, 330, 17); kp[0, :, 2] = 0.1
            kp[0, [5, 7, 9], 0] = cx - 110.0; kp[0, [6, 8, 10], 0] = cx + 110.0
            kp[0, 11, 0], kp[0, 12, 0] = cx - 20.0, cx + 20.0
            kp[0, list(visible), 2] = 0.9
            return [[cx - 130.0, 100.0, cx + 130.0, 340.0]], kp
        right_arm, left_arm = (6, 8, 10, 11, 12), (5, 7, 9, 11, 12)

        def _ids(frames, speed=2.5):
            trk = PoseTracker(timeout_s=10.0, centroid_max_travel=0.8, min_conf=0.30, max_centroid_speed=speed)
            return [trk.update(box, kp, k / 12.0)[0].id for k, (box, kp) in enumerate(frames)]

        # Both hips move 120 px (0.46 of the body) while the visible arm switches sides, which
        # moves the visible-joint centroid 12 px. A different person, despite IoU 0.37.
        self.assertEqual(_ids([_spread(200.0, right_arm), _spread(320.0, left_arm)]), [1, 2])
        # The same switch on a person who did not move is the same person.
        self.assertEqual(_ids([_spread(200.0, right_arm), _spread(200.0, left_arm)] * 3), [1] * 6)

        # Lying down: 400 px long, 56 px tall, shifting 30 px a frame. Against the body's length
        # that is 0.075; against its "height" it read as a sprint and split the actor every frame.
        def _lying(x0):
            kp = np.full((1, 17, 3), 0.9, dtype=np.float32)
            kp[0, :, 0] = np.linspace(x0 + 10.0, x0 + 390.0, 17); kp[0, :, 1] = 428.0
            return [[x0, 400.0, x0 + 400.0, 456.0]], kp
        self.assertEqual(_ids([_lying(100.0 + 30.0 * k) for k in range(6)]), [1] * 6)
        # No usable joints at all: the box centres are gated instead of nothing being gated.
        dim_a, dim_b = kp_wa.copy(), kp_wb.copy()
        dim_a[..., 2] = 0.25; dim_b[..., 2] = 0.25
        self.assertEqual(_ids([(wide_a, dim_a), (wide_b, dim_b)]), [1, 2])
        self.assertEqual(_ids([(wide_a, dim_a), (wide_a, dim_a)]), [1, 1])
        # ...and they only gate: without joints or overlap (IoU 0.09 here) a centre that stayed
        # within the limit is not a match, as it never was.
        thin_a, thin_b = [[100.0, 100.0, 160.0, 340.0]], [[150.0, 100.0, 210.0, 340.0]]
        self.assertEqual(_ids([(thin_a, dim_a), (thin_b, dim_a)]), [1, 2])
        self.assertEqual(_ids([(thin_a, dim_a), (thin_b, dim_a)], speed=None), [1, 2])
        # The rolling/rules tracker is the base one: overlap first, visible-joint centroid second.
        self.assertEqual(_ids([_spread(200.0, right_arm), _spread(320.0, left_arm)], speed=None), [1, 1])

        # 12. A popped flush owns its rows: thinning RGB patches for later frames must not take a
        #     crop away from a flush that is already computing.
        buf_s = SegmentObservationBuffer(quiet_s=0.25, max_patches=4)
        crop = np.zeros((8, 8, 3), dtype=np.uint8)
        for k in range(4):
            buf_s.record_observation(k / 12.0, 10.0 + k / 12.0, b_main, s_main, kp_main, (480, 640),
                                     rgb_patch=(crop, crop, None, 0))
        snap_s = buf_s.pop_for_flush_with_gen(10.0 + 3 / 12.0 + 0.3)[0]   # quiet_confirm: rows stay buffered
        for k in range(4, 9):
            buf_s.record_observation(k / 12.0, 11.0 + k / 12.0, b_main, s_main, kp_main, (480, 640),
                                     rgb_patch=(crop, crop, None, 0))
        self.assertLess(sum(r[6] is not None for r in buf_s._records), 9)   # the buffer was thinned...
        self.assertEqual([r[6] is not None for r in snap_s], [True] * 4)    # ...the flush was not

        def _cpu_buf():
            return SegmentObservationBuffer(
                quiet_s=0.25, first_live_s=0.55, first_live_fallback_s=0.80, min_flush_gap_s=1.15,
                live_motion_thresh=0.08, skip_stop_flush_if_emitted=True, cpu_first_live_ske=True)

        def _feed(buf, n_frames, obs, done=None):
            pops = []
            for k in range(n_frames):
                t = 10.0 + k / 12.0
                buf.note_ingress(t)
                buf.record_observation(t, t, *obs(k), (480, 640), pose_ms=25.0,
                                       live_track_ids=({0: 1, 1: 2} if len(obs(k)[1]) == 2 else {0: 1}))
                pop = buf.pop_for_flush_with_gen(t, max_unflushed_s=1.80, allow_quiet=False)
                if pop is not None:
                    pops.append((pop[1], round(t - 10.0, 3)))
                    (done or (lambda p, when, first: buf.note_flush_done(
                        when, published=True, generation=p[2], trigger=p[1], obs_seq=p[3])))(
                            pop, t + 0.05, len(pops) == 1)
            return pops

        # Motion is one person's displacement. Two people standing still whose scores alternate
        # are not motion (it used to fire the skeleton flush at 0.583 s); one who moves still is.
        buf_m = _cpu_buf()
        pops_m = _feed(buf_m, 11, lambda k: (b_two, s_actor_top if k % 2 == 0 else s_by_top, kp_two))
        self.assertEqual((buf_m._motion_frames, pops_m), (0, [("live_segment_ske", 0.833)]))

        def _moving(k):
            kp = kp_main.copy()
            if k >= 3:
                kp[0, 5:13, 0] += 40.0
            return b_main, s_main, kp
        self.assertEqual(_feed(_cpu_buf(), 8, _moving), [("live_segment_ske", 0.583)])

        # 13. The 1.45 s Flush #2 deadline follows a PUBLISHED skeleton flush only. After a
        #     suppressed one, the multimodal retry at ~1.08 s already covers the clip; arming the
        #     deadline as well bought a second multimodal inference 0.4 s later, every clip.
        still = lambda k: (b_main, s_main, kp_main)
        self.assertEqual(_feed(_cpu_buf(), 36, still),
                         [("live_segment_ske", 0.833), ("continuous_fallback", 1.5)])
        buf_r = _cpu_buf()

        def _suppress_first(pop, when, first):
            buf_r.note_flush_done(when, suppressed_early_none=first, published=not first,
                                  generation=pop[2], trigger=pop[1], obs_seq=pop[3])
        self.assertEqual(_feed(buf_r, 36, still, done=_suppress_first),
                         [("live_segment_ske", 0.833), ("live_segment", 1.083), ("continuous_fallback", 2.917)])

        # Outside segment mode nothing changed: exactly max_persons associated, no speed gate.
        plugin_r, _ = _plugin({"max_persons": 1, "label_hold": 1})
        plugin_r.dispatch("pose", {"action": "start", "input_topic": "/cam/rules"})
        node_r = plugin_r._nodes["/cam/rules"]
        self.assertIsNone(node_r._tracker.max_centroid_speed)
        self.assertEqual(len(node_r._describe(b_two, s_actor_top, kp_two, img, 0.0)), 1)
        self.assertEqual((len(node_r._tracker.tracks), node_r._last_live_track_ids), (1, {}))
        plugin_r.dispatch("pose", {"action": "stop"})

    def test_evidence_count_strictly_orders_rgb_prefixes_after_rounding(self):
        from plugins.official_segment import _evidence_count_score

        def score(trigger, n, p, rgb=True):
            return round(_evidence_count_score(trigger, rgb, n, p), 4)

        first, more = "live_segment", "continuous_fallback"
        self.assertLess(score(first, 99, 1., rgb=False), score(first, 1, 0.))
        self.assertLess(score(first, 99, 1.), score(more, 1, 0.))
        for n in range(1, 601):
            self.assertLess(score(more, n, 1.), score(more, n + 1, 0.))
        self.assertLess(score(more, 10, 0.), score(more, 10, 1.))
        self.assertLess(score(more, 900, 1.), score("quiet_confirm", 1, 0.))
        plugin, _ = _plugin({"activity_score_calibration": "evidence_count"})
        self.assertEqual(plugin._merged_config("sim")["activity_score_calibration"], "evidence_count")

    def test_v12c_monotonic_score_calibration_and_live_none_suppression(self):
        import yaml
        from plugins.official_action import OfficialActionBackend
        from plugins.official_segment import OfficialSegmentMultimodalBackend
        from plugins.pose import PosePerceptionPlugin

        class _StubExec:
            def add_node(self, node): pass
            def remove_node(self, node): pass

        boxes = np.array([[200.0, 80.0, 420.0, 440.0]], dtype=np.float32)
        scores = np.array([0.95], dtype=np.float32)
        kp = np.zeros((1, 17, 3), dtype=np.float32)
        kp[0, :, :2] = 200.0
        kp[0, :, 2] = 0.9
        crop = np.full((160, 160, 3), 120, dtype=np.uint8)

        def _recs(n, with_rgb=True):
            patch = (crop, crop, crop, 0) if with_rgb else None
            return [[k * 0.1, k * 0.1, boxes, scores, kp, (480, 640), patch] for k in range(n)]

        # 1. Monotonic maturity ordering: ske-only < early live MM < continuous_fallback (grows with n) < quiet_confirm
        act_be = OfficialActionBackend(
            manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=_FakeBodyEngine(target_idx=4)
        )
        rgb_be = _FakeRgbEngine(target_idx=4)
        seg = OfficialSegmentMultimodalBackend(
            act_be, rgb_engine=rgb_be, score_calibration="monotonic", none_score_cap=0.12
        )
        s_ske = seg.recognize_segment(_recs(10, with_rgb=False), trigger="live_segment_ske")["activity"]["score"]
        s_live = seg.recognize_segment(_recs(10, with_rgb=True), trigger="live_segment")["activity"]["score"]
        s_cf10 = seg.recognize_segment(_recs(10, with_rgb=True), trigger="continuous_fallback")["activity"]["score"]
        s_cf35 = seg.recognize_segment(_recs(35, with_rgb=True), trigger="continuous_fallback")["activity"]["score"]
        s_quiet = seg.recognize_segment(_recs(35, with_rgb=True), trigger="quiet_confirm")["activity"]["score"]
        self.assertLess(s_ske, s_live)
        self.assertLess(s_live, s_cf10)
        self.assertLess(s_cf10, s_cf35)
        self.assertLess(s_cf35, s_quiet)
        self.assertGreater(s_cf35, 0.85 * s_quiet)  # Fixes v12's 0.85x cap on mature continuous_fallback

        # 2. none_score_cap caps 'none' score <= 0.12 on quiet_confirm while keeping label='none'
        act_none = OfficialActionBackend(
            manifest_path=self.root / "artifact.json", window_s=5.0, min_score=0.0, engine=_FakeBodyEngine(target_idx=37)
        )
        seg_none = OfficialSegmentMultimodalBackend(
            act_none, none_min_prob=0.92, none_max_alt_prob=0.08, none_min_alt_prob=0.05,
            none_min_span_s=1.40, score_calibration="monotonic", none_score_cap=0.12,
        )
        res_q_none = seg_none.recognize_segment(_recs(20, with_rgb=False), trigger="quiet_confirm")
        self.assertEqual(res_q_none["activity"]["name"], "none")
        self.assertLessEqual(res_q_none["activity"]["score"], 0.12)

        # 3. activity_suppress_live_none withholds mid-clip 'none' (live + continuous_fallback) without
        #    poisoning /poses or clearing carried real actions, while letting quiet_confirm emit capped 'none'.
        plugin, _ = _plugin({
            "action_backend": "official126", "official_action_manifest": str(self.root / "artifact.json"),
            "activity_mode": "segment", "activity_carry_min_span_s": 1.40, "activity_suppress_early_none_s": 1.40,
            "activity_none_min_prob": 0.92, "activity_none_max_alt_prob": 0.08, "activity_none_min_alt_prob": 0.05,
            "activity_none_min_span_s": 1.40, "activity_score_calibration": "monotonic",
            "activity_suppress_live_none": True, "activity_none_score_cap": 0.12,
            "fps": 12, "max_stream_fps": 12, "max_persons": 1, "label_hold": 1,
        })
        long_recs = _recs(20, with_rgb=False)
        with patch("plugins.official_action._OnnxEngine", return_value=_FakeBodyEngine(target_idx=37)):
            plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/v12c_none"})
            node = plugin._nodes["/cam/v12c_none"]
            node._run_segment_verdict(long_recs, "live_segment")
            node._run_segment_verdict(long_recs, "continuous_fallback")
            self.assertEqual(node._segment_count, 0)
            # Real action publishes and sets carry; subsequent live 'none' does NOT publish or clear carry
            node._segment_backend.action_backend._engine = _FakeBodyEngine(target_idx=4)
            node._run_segment_verdict(long_recs, "continuous_fallback")
            self.assertEqual(node._segment_count, 1)
            self.assertEqual((node._last_segment_activity or {}).get("name"), "wear jacket")
            node._segment_backend.action_backend._engine = _FakeBodyEngine(target_idx=37)
            node._run_segment_verdict(long_recs, "continuous_fallback")
            self.assertEqual(node._segment_count, 1)
            self.assertEqual((node._last_segment_activity or {}).get("name"), "wear jacket")
            # quiet_confirm DOES emit capped 'none' (<=0.12), well below real action score
            node._run_segment_verdict(long_recs, "quiet_confirm")
            self.assertEqual(node._segment_count, 2)
            pub_acts = [json.loads(m)["persons"][0] for m in node._pub.messages if json.loads(m)["persons"]]
            self.assertEqual(pub_acts[-1]["activity"], "none")
            self.assertLessEqual(pub_acts[-1]["activity_score"], 0.12)
            self.assertGreater(pub_acts[0]["activity_score"], pub_acts[-1]["activity_score"])
            plugin.dispatch("pose", {"action": "stop"})

        # 4. Strict validation + shipped config.yaml sanity
        for bad_cal in ("bogus", 123, True):
            with self.assertRaises(ValueError):
                OfficialSegmentMultimodalBackend(act_be, score_calibration=bad_cal)
            with self.assertRaises(ValueError):
                PosePerceptionPlugin({"activity_score_calibration": bad_cal}, "robot", _StubExec())
        for bad_cap in (True, False, -0.1, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                OfficialSegmentMultimodalBackend(act_be, none_score_cap=bad_cap)
            with self.assertRaises(ValueError):
                PosePerceptionPlugin({"activity_none_score_cap": bad_cap}, "robot", _StubExec())

        # 4b. evidence_rank increases with pose count at the same confidence.
        seg_er = OfficialSegmentMultimodalBackend(
            act_be, rgb_engine=rgb_be, score_calibration="evidence_rank", none_score_cap=0.12
        )
        e_ske = seg_er.recognize_segment(_recs(10, with_rgb=False), trigger="live_segment_ske")["activity"]["score"]
        e_live = seg_er.recognize_segment(_recs(10, with_rgb=True), trigger="live_segment")["activity"]["score"]
        e_cf15 = seg_er.recognize_segment(_recs(15, with_rgb=True), trigger="continuous_fallback")["activity"]["score"]
        e_cf55 = seg_er.recognize_segment(_recs(55, with_rgb=True), trigger="continuous_fallback")["activity"]["score"]
        e_quiet = seg_er.recognize_segment(_recs(55, with_rgb=True), trigger="quiet_confirm")["activity"]["score"]
        self.assertLess(e_ske, e_live)
        self.assertLess(e_live, e_cf15)
        self.assertLess(e_cf15, e_cf55)
        self.assertLess(e_cf55, e_quiet)
        self.assertGreaterEqual(e_quiet, 0.84)

        # A forced drop in probability can outweigh one new observation
        # under evidence_rank. The opt-in mode gives that observation priority.
        seg_ec = OfficialSegmentMultimodalBackend(
            act_be, rgb_engine=rgb_be, score_calibration="evidence_count", none_score_cap=0.12
        )
        high_prob = seg_ec.recognize_segment(_recs(15), trigger="continuous_fallback")
        rgb_be.logits.fill(0.0)
        low_prob = seg_ec.recognize_segment(_recs(16), trigger="continuous_fallback")
        e_cf16 = seg_er.recognize_segment(_recs(16), trigger="continuous_fallback")
        self.assertLess(low_prob["prediction_prob"], high_prob["prediction_prob"])
        self.assertLess(e_cf16["activity"]["score"], e_cf15)
        self.assertGreater(low_prob["activity"]["score"], high_prob["activity"]["score"])

        cfg_yaml = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())["plugins"]["pose"]
        self.assertTrue(cfg_yaml["shared_pose_rpc"])
        self.assertEqual(cfg_yaml["activity_score_calibration"], "evidence_rank")
        self.assertTrue(cfg_yaml["activity_suppress_live_none"])
        self.assertEqual(cfg_yaml["activity_none_score_cap"], 0.12)
        self.assertFalse(cfg_yaml["activity_cpu_first_live_ske"])
        self.assertFalse(cfg_yaml["activity_use_tensorrt"])
        self.assertEqual(cfg_yaml["max_stream_fps"], 20)


if __name__ == "__main__":
    unittest.main()
