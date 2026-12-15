"""Whole-segment multimodal (Skeleton + Dual-ROI RGB + Calibrated PoE Router) backend.

Designed for 10-worker CPU execution on Jetson Orin (JP5.1.1 cp38 + JP6.1 cp310):
- Zero mid-stream action inference overhead during active clip playback so every CPU cycle
  captures denser pose trajectories and publishes `/poses` (`posture` + `bbox`) immediately
  on Frame 0 (`0` missed short clips).
- Pre-crops compact uint8 Person + Extended-Wrist Hand/Object + Context patches while the
  decoded BGR frame is already hot in L2 cache (`max_patches=16`, zero raw JPEG retention).
- Fires one authoritative whole-segment multimodal verdict on input quiet (`quiet_s=0.20s`),
  continuous-stream maturity fallback (`max_unflushed_s`), or pre-stop emergency flush.
"""
from __future__ import annotations

from collections import deque
import gc
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Optional

import numpy as np

from plugins.official_action import (
    ActionBackendError,
    FORMAT,
     canonical_labels,
    causal_blob,
    file_hash,
    schema_hash,
)
from plugins.pose_action import SEGMENT_TRACK_CANDIDATES, PoseTracker, body_height
from utils.runtime_profile import memory_stage, release_idle_heap

log = logging.getLogger(__name__)

_FINGER_IDS = frozenset({84, 85, 86, 87, 88, 89, 90, 95})
_DESKTOP_IDS = frozenset({29, 32, 35, 40, 48, 49, 54, 55, 56, 57, 58, 60})
_KITCHEN_IDS = frozenset(range(13, 29))
_CONTROL_IDS = frozenset(range(103, 117))

_IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)[None, :, None, None]
_IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)[None, :, None, None]


def _build_router_group_masks() -> np.ndarray:
    masks = np.zeros((5, 126), dtype=np.float64)
    for cid in range(1, 127):
        if cid in _FINGER_IDS:
            masks[0, cid - 1] = 1.0
        elif cid in _DESKTOP_IDS:
            masks[1, cid - 1] = 1.0
        elif cid in _KITCHEN_IDS:
            masks[2, cid - 1] = 1.0
        elif cid in _CONTROL_IDS:
            masks[3, cid - 1] = 1.0
        else:
            masks[4, cid - 1] = 1.0
    return masks


_ROUTER_GROUP_MASKS = _build_router_group_masks()


class _LiteSkeletonFrame:
    __slots__ = ("t", "box", "keypoints", "image_size", "height")

    def __init__(self, t, box, keypoints, min_conf, image_size=None):
        arr = np.asarray(keypoints, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 17 or arr.shape[1] < 3:
            raise ValueError("keypoints must be (17, 3+); got %r" % (arr.shape,))
        self.t = float(t)
        self.box = [float(v) for v in box]
        self.keypoints = arr
        self.image_size = (
            (int(image_size[0]), int(image_size[1]))
            if image_size and image_size[0] and image_size[1]
            else None
        )
        self.height = body_height(box)


class SegmentObservationBuffer:
    """Bounded in-memory buffer of processed pose + compact Dual-ROI patches for one stream."""

    def __init__(
        self,
        quiet_s: float = 0.20,
        max_s: float = 30.0,
        max_patches: int = 16,
        max_ctx_patches: int = 4,
        first_live_s: float = 0.0,
        first_live_fallback_s: float = 0.0,
        min_flush_gap_s: float = 0.0,
        live_motion_thresh: float = 0.0,
        skip_stop_flush_if_emitted: bool = False,
        gpu_cadence: Optional[dict] = None,
        cpu_first_live_ske: bool = False,
    ):
        self.quiet_s = max(0.05, float(quiet_s))
        self.max_s = max(2.0, float(max_s))
        self.max_patches = max(4, int(max_patches))
        self.max_ctx_patches = max(0, int(max_ctx_patches))
        self.first_live_s = max(0.0, float(first_live_s))
        self.first_live_fallback_s = max(self.first_live_s, float(first_live_fallback_s or 0.0))
        self.min_flush_gap_s = max(0.0, float(min_flush_gap_s or 0.0))
        self.live_motion_thresh = max(0.0, float(live_motion_thresh or 0.0))
        self.skip_stop_flush_if_emitted = bool(skip_stop_flush_if_emitted)
        self._gpu_cadence = dict(gpu_cadence) if gpu_cadence else None
        self._cpu_first_live_ske = bool(cpu_first_live_ske)
        self._cpu_ske_attempted = False
        self._cpu_ske_published = False
        self._cpu_mm2_attempted = False
        self._gpu_fast_mode = False
        self._lock = threading.Lock()
        self._records = deque()
        self._last_ingress_mono = 0.0
        self._first_ingress_mono = 0.0
        self._last_flush_mono = 0.0
        self._last_flush_done_mono = 0.0
        self._emitted_for_segment = 0
        self._published_for_segment = 0
        self._obs_seq = 0
        self._last_emitted_obs_seq = 0
        self._last_emitted_was_quiet = False
        self._last_quiet_attempted_seq = 0
        self._last_quiet_published_seq = 0
        self._quiet_fail_count = 0
        self._generation = 0
        self._ewma_pose_ms = 0.0
        self._anchor_kp = None
        self._anchor_bh = 0.0
        self._anchor_wh = None
        self._anchor_tid = None
        self._anchor_missing = 0
        self._max_motion_disp = 0.0
        self._motion_frames = 0

    def set_gpu_fast_mode(self, enabled: bool) -> None:
        with self._lock:
            self._gpu_fast_mode = bool(enabled) and (self._gpu_cadence is not None)

    @property
    def gpu_fast_mode(self) -> bool:
        with self._lock:
            return self._gpu_fast_mode

    def note_ingress(self, now_mono: float) -> None:
        with self._lock:
            if self._last_ingress_mono <= 0.0:
                self._first_ingress_mono = float(now_mono)
            self._last_ingress_mono = float(now_mono)

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def note_flush_done(
        self,
        done_mono: float,
        *,
        suppressed_early_none: bool = False,
        published: Optional[bool] = None,
        generation: Optional[int] = None,
        trigger: Optional[str] = None,
        obs_count: Optional[int] = None,
        obs_seq: Optional[int] = None,
    ) -> None:
        """Record async flush completion so min_flush_gap_s caps CPU ORT duty cycle."""
        with self._lock:
            if generation is not None and int(generation) != self._generation:
                return
            t_done = float(done_mono)
            if t_done > self._last_flush_done_mono:
                self._last_flush_done_mono = t_done
            did_publish = (not suppressed_early_none) if published is None else bool(published)
            if did_publish:
                self._published_for_segment += 1
                if trigger == "live_segment_ske":
                    self._cpu_ske_published = True
                if trigger == "quiet_confirm":
                    seq = int(obs_seq) if obs_seq is not None else self._last_quiet_attempted_seq
                    if seq > self._last_quiet_published_seq:
                        self._last_quiet_published_seq = seq
                    self._quiet_fail_count = 0
            else:
                if self._emitted_for_segment > 0:
                    self._emitted_for_segment -= 1
                if trigger == "quiet_confirm":
                    self._quiet_fail_count += 1
                    self._last_emitted_was_quiet = False

    def record_observation(
        self,
        capture_t: float,
        now_mono: float,
        boxes,
        scores,
        keypoints,
        frame_hw: tuple,
        rgb_patch=None,
        pose_ms: float = 0.0,
        live_track_ids: Optional[dict] = None,
    ) -> None:
        with self._lock:
            if pose_ms > 0.0:
                self._ewma_pose_ms = (
                    float(pose_ms)
                    if self._ewma_pose_ms <= 0.0
                    else 0.5 * self._ewma_pose_ms + 0.5 * float(pose_ms)
                )
            t_ref = float(now_mono)
            if self._first_ingress_mono <= 0.0:
                self._first_ingress_mono = t_ref
            if t_ref > self._last_ingress_mono:
                self._last_ingress_mono = t_ref
            fh_i, fw_i = int(frame_hw[0]), int(frame_hw[1])
            rec = [
                float(capture_t),
                float(now_mono),
                np.array(boxes, dtype=np.float32, copy=True),
                np.array(scores, dtype=np.float32, copy=True),
                np.array(keypoints, dtype=np.float32, copy=True),
                (fh_i, fw_i),
                rgb_patch,
                dict(live_track_ids) if live_track_ids is not None else None,
            ]
            # O(1) resolution-invariant motion-onset tracking relative to initial primary pose
            if len(rec[2]) > 0 and len(rec[4]) > 0:
                best_i = int(np.argmax(rec[3])) if len(rec[3]) > 0 else 0
                live = rec[7]
                # Motion is one person's displacement from where THEY started.
                # The best-scoring detection is not one person: with two people
                # standing still it alternates, and their distance apart read
                # as motion and fired the first flush early. When the live
                # tracker names its tracks, follow the anchored one; when that
                # person has been gone for three frames, start over.
                if live is not None and self._anchor_kp is not None and self._anchor_tid is not None:
                    best_i = next(
                        (int(det) for det, tid in live.items()
                         if int(tid) == self._anchor_tid and 0 <= int(det) < len(rec[4])),
                        -1,
                    )
                    if best_i >= 0:
                        self._anchor_missing = 0
                    else:
                        self._anchor_missing += 1
                        if self._anchor_missing >= 3:
                            self._anchor_kp = None
                            best_i = int(np.argmax(rec[3])) if len(rec[3]) > 0 else 0
            elif self._anchor_kp is not None and self._anchor_tid is not None:
                # Nobody in frame is the anchored person being absent as well.
                self._anchor_missing += 1
                if self._anchor_missing >= 3:
                    self._anchor_kp = None
            if len(rec[2]) > 0 and len(rec[4]) > 0 and best_i >= 0:
                kp0 = rec[4][best_i]
                b0 = rec[2][best_i]
                bh = max(40.0, float(b0[3] - b0[1]))
                cur_wh = (max(1, fw_i), max(1, fh_i))
                if self._anchor_kp is None:
                    self._anchor_kp = kp0.copy()
                    self._anchor_bh = bh
                    self._anchor_wh = cur_wh
                    self._anchor_tid = (
                        int(live[best_i]) if live is not None and best_i in live else None)
                    self._anchor_missing = 0
                elif kp0.shape == self._anchor_kp.shape and kp0.shape[0] >= 13:
                    # Upper-body & torso joints (shoulders/elbows/wrists/hips = 5..12)
                    vis = (kp0[5:13, 2] > 0.30) & (self._anchor_kp[5:13, 2] > 0.30)
                    if vis.any():
                        aw, ah = self._anchor_wh or cur_wh
                        sx = float(aw) / float(cur_wh[0])
                        sy = float(ah) / float(cur_wh[1])
                        bh_norm = max(40.0, float(b0[3] - b0[1]) * sy)
                        d = np.hypot(
                            kp0[5:13, 0][vis] * sx - self._anchor_kp[5:13, 0][vis],
                            kp0[5:13, 1][vis] * sy - self._anchor_kp[5:13, 1][vis],
                        ) / max(self._anchor_bh, bh_norm, 40.0)
                        mx = float(d.max())
                        if mx > self._max_motion_disp:
                            self._max_motion_disp = mx
                        if self.live_motion_thresh > 0.0 and mx >= self.live_motion_thresh:
                            self._motion_frames += 1
            self._records.append(rec)
            self._obs_seq += 1
            self._quiet_fail_count = 0
            cutoff = float(capture_t) - self.max_s
            while len(self._records) > 2 and self._records[0][0] < cutoff:
                self._records.popleft()
            if rgb_patch is not None:
                patched = [r for r in self._records if r[6] is not None]
                if len(patched) > self.max_patches:
                    for r in patched[1:-1:2]:
                        r[6] = None
                if self.max_ctx_patches > 0:
                    ctx_holders = [
                        r for r in self._records
                        if isinstance(r[6], tuple) and len(r[6]) >= 3 and r[6][2] is not None
                    ]
                    if len(ctx_holders) > self.max_ctx_patches:
                        for r in ctx_holders[1:-1:2]:
                            r[6] = (r[6][0], r[6][1], None) + r[6][3:]

    def _snapshot_locked(self) -> list:
        """The buffered records as rows the flush owns.

        Later observations thin the buffer's RGB patches by rewriting a row in
        place. A flush that shared those rows could lose the only crop of its
        actor while it was already computing. The arrays stay shared.
        """
        return [list(rec) for rec in self._records]

    def next_timeout_s(self, now_mono: float, default_s: float = 0.25) -> float:
        with self._lock:
            if not self._records or self._last_ingress_mono <= 0.0:
                return default_s
            if self._obs_seq <= self._last_quiet_attempted_seq and (self._last_emitted_was_quiet or self._quiet_fail_count >= 2):
                return default_s
            rem = (self._last_ingress_mono + self.quiet_s) - float(now_mono)
            return max(0.005, min(default_s, rem))

    def pop_for_flush(
        self,
        now_mono: float,
        *,
        max_unflushed_s: float = 0.0,
        force_on_stop: bool = False,
        allow_quiet: bool = True,
    ):
        """Return `(records_list, trigger_kind)` when ready to emit, else `None`."""
        popped = self.pop_for_flush_with_gen(
            now_mono,
            max_unflushed_s=max_unflushed_s,
            force_on_stop=force_on_stop,
            allow_quiet=allow_quiet,
        )
        return (popped[0], popped[1]) if popped is not None else None

    def pop_for_flush_with_gen(
        self,
        now_mono: float,
        *,
        max_unflushed_s: float = 0.0,
        force_on_stop: bool = False,
        allow_quiet: bool = True,
    ):
        """Return `(records_list, trigger_kind, generation, obs_seq)` when ready to emit, else `None`."""
        with self._lock:
            gen = self._generation
            seq = self._obs_seq
            n = len(self._records)
            if n == 0:
                return None
            if force_on_stop:
                if (
                    (self._published_for_segment > 0 and self.skip_stop_flush_if_emitted)
                    or (self._published_for_segment > 0 and seq <= self._last_quiet_published_seq)
                ):
                    return None
                snap = self._snapshot_locked()
                self._records.clear()
                self._emitted_for_segment += 1
                self._last_emitted_obs_seq = seq
                self._last_emitted_was_quiet = True
                self._last_flush_mono = float(now_mono)
                return snap, "stop_flush", gen, seq

            quiet_elapsed = float(now_mono) - self._last_ingress_mono
            if allow_quiet and self._last_ingress_mono > 0.0 and quiet_elapsed >= self.quiet_s:
                new_obs = seq > self._last_quiet_attempted_seq
                retry_quiet = (
                    seq > self._last_quiet_published_seq
                    and not self._last_emitted_was_quiet
                    and self._quiet_fail_count < 2
                )
                if new_obs or retry_quiet:
                    snap = self._snapshot_locked()
                    self._emitted_for_segment += 1
                    self._last_emitted_obs_seq = seq
                    self._last_quiet_attempted_seq = seq
                    self._last_emitted_was_quiet = True
                    self._last_flush_mono = float(now_mono)
                    return snap, "quiet_confirm", gen, seq
                if quiet_elapsed >= max(4.0, self.quiet_s * 6.0):
                    self._records.clear()
                    self._last_ingress_mono = 0.0
                    self._first_ingress_mono = 0.0
                    self._last_flush_mono = 0.0
                    self._last_flush_done_mono = 0.0
                    self._emitted_for_segment = 0
                    self._published_for_segment = 0
                    self._obs_seq = 0
                    self._last_emitted_obs_seq = 0
                    self._last_emitted_was_quiet = False
                    self._last_quiet_attempted_seq = 0
                    self._last_quiet_published_seq = 0
                    self._quiet_fail_count = 0
                    self._generation += 1
                    self._anchor_kp = None
                    self._anchor_bh = 0.0
                    self._anchor_wh = None
                    self._anchor_tid = None
                    self._anchor_missing = 0
                    self._max_motion_disp = 0.0
                    self._motion_frames = 0
                    self._cpu_ske_attempted = False
                    self._cpu_ske_published = False
                    self._cpu_mm2_attempted = False
                return None

            # Progressive live whole-clip emission (full [0..now] trajectory, never clears
            # `_records`). When `live_motion_thresh > 0`, waits past static standing lead-ins
            # until real skeleton motion is detected (or `first_live_fallback_s` is reached for
            # genuinely motionless `none` clips / micro-finger gestures).
            gcfg = self._gpu_cadence if self._gpu_fast_mode else None
            eff_first_s = float(gcfg.get("first_live_s", self.first_live_s)) if gcfg else self.first_live_s
            eff_first_fb = float(gcfg.get("first_live_fallback_s", self.first_live_fallback_s)) if gcfg else self.first_live_fallback_s
            eff_min_gap_base = float(gcfg.get("min_flush_gap_s", self.min_flush_gap_s)) if gcfg else self.min_flush_gap_s
            eff_max_unf_base = float(gcfg.get("max_unflushed_s", max_unflushed_s)) if (gcfg and float(max_unflushed_s) > 0.0) else float(max_unflushed_s)
            min_motion_frames = int(gcfg.get("min_motion_frames", 2)) if gcfg else (1 if self._cpu_first_live_ske else 2)
            min_first_n = int(gcfg.get("min_first_poses", 4)) if gcfg else (3 if self._cpu_first_live_ske else 4)
            min_fb_n = int(gcfg.get("min_fallback_poses", 3)) if gcfg else (2 if self._cpu_first_live_ske else 3)
            if (
                eff_first_s > 0.0
                and self._emitted_for_segment == 0
                and self._first_ingress_mono > 0.0
            ):
                elapsed_first = float(now_mono) - self._first_ingress_mono
                # Short cooldown (<=0.20s) after a suppressed early-'none' flush so short/mid clips
                # still complete a fresh retry before EOF without stalling.
                retry_cool = 0.12 if gcfg else min(0.25, max(0.15, eff_min_gap_base * 0.15))
                gap_ok = (
                    self._last_flush_done_mono <= 0.0
                    or (float(now_mono) - self._last_flush_done_mono) >= retry_cool
                )
                if gap_ok:
                    if self.live_motion_thresh > 0.0:
                        motion_ready = (
                            elapsed_first >= eff_first_s
                            and n >= min_first_n
                            and self._motion_frames >= min_motion_frames
                        )
                        fallback_ready = (
                            elapsed_first >= eff_first_fb
                            and n >= min_fb_n
                        )
                        fire_first = motion_ready or fallback_ready
                    else:
                        fire_first = (elapsed_first >= eff_first_s and n >= 2)
                    if fire_first:
                        snap = self._snapshot_locked()
                        self._emitted_for_segment += 1
                        self._last_emitted_obs_seq = seq
                        self._last_emitted_was_quiet = False
                        self._last_flush_mono = float(now_mono)
                        if not gcfg and self._cpu_first_live_ske and not self._cpu_ske_attempted:
                            self._cpu_ske_attempted = True
                            first_trig = "live_segment_ske"
                        else:
                            first_trig = "live_segment"
                        return snap, first_trig, gen, seq

            # Slow CPU pose safety-net emission for 1-2 frame clips under heavy CPU starvation;
            # obeys the same retry cooldown and single-shot skeleton attempt guard so eligible
            # retries upgrade to full multimodal inference instead of looping skeleton-only.
            slow_retry_cool = 0.12 if gcfg else min(0.25, max(0.15, eff_min_gap_base * 0.15))
            slow_gap_ok = (
                self._last_flush_done_mono <= 0.0
                or (float(now_mono) - self._last_flush_done_mono) >= slow_retry_cool
            )
            if (
                self._emitted_for_segment == 0
                and slow_gap_ok
                and (
                    (n >= 1 and self._ewma_pose_ms >= 420.0)
                    or (n >= 2 and self._ewma_pose_ms >= 380.0)
                )
            ):
                snap = self._snapshot_locked()
                self._emitted_for_segment += 1
                self._last_emitted_obs_seq = seq
                self._last_emitted_was_quiet = False
                self._last_flush_mono = float(now_mono)
                if not gcfg and not self._cpu_ske_attempted:
                    self._cpu_ske_attempted = True
                    slow_trig = "live_segment_ske"
                else:
                    slow_trig = "live_segment"
                return snap, slow_trig, gen, seq

            ref_mono = self._last_flush_mono if self._last_flush_mono > 0.0 else self._first_ingress_mono
            # Targeted CPU Flush #2 deadline: after fast skeleton-only Flush #1, fire the first
            # full multimodal CPU flush by 1.45s from clip start (leaving ~0.55s before a 2.0s EOF
            # even at 4-12 FPS), while preserving Flush #3+ low-CPU 1.75x spacing on long clips.
            early_cpu_mm2 = (
                not gcfg
                and self._cpu_first_live_ske
                and self._cpu_ske_published
                and not self._cpu_mm2_attempted
                and self._emitted_for_segment == 1
                and self._first_ingress_mono > 0.0
                and eff_max_unf_base > 0.0
            )
            min_new = 1 if early_cpu_mm2 else (2 if (eff_first_s > 0.0 and self._emitted_for_segment > 0) else 1)
            # Soft late-flush taper: CPU ORT tapers 1.75x at Flush #3+ to cut thermal load;
            # TensorRT GPU (~5 ms/flush) stays crisp through Flush #5, then tapers 1.50x.
            taper_after = int(gcfg.get("taper_after_flushes", 5)) if gcfg else 2
            taper_mult = float(gcfg.get("taper_mult", 1.50)) if gcfg else 1.75
            taper = (
                taper_mult
                if (self._emitted_for_segment >= taper_after or (not gcfg and self._cpu_mm2_attempted))
                else 1.0
            )
            eff_gap = min(eff_min_gap_base, 0.35) if early_cpu_mm2 else (eff_min_gap_base * taper)
            eff_max_unf = eff_max_unf_base * taper
            post_done_ok = (
                eff_gap <= 0.0
                or self._last_flush_done_mono <= 0.0
                or (float(now_mono) - self._last_flush_done_mono) >= eff_gap
            )
            due_elapsed = (
                (ref_mono > 0.0 and (float(now_mono) - ref_mono) >= eff_max_unf)
                or (early_cpu_mm2 and (float(now_mono) - self._first_ingress_mono) >= min(eff_max_unf, 1.45))
            )
            if (
                eff_max_unf > 0.0
                and post_done_ok
                and (seq - self._last_emitted_obs_seq) >= min_new
                and n >= 2
                and due_elapsed
            ):
                snap = self._snapshot_locked()
                self._emitted_for_segment += 1
                self._last_emitted_obs_seq = seq
                self._last_emitted_was_quiet = False
                self._last_flush_mono = float(now_mono)
                if early_cpu_mm2:
                    self._cpu_mm2_attempted = True
                return snap, "continuous_fallback", gen, seq
            return None

    def reset(self, first_ingress_mono: float = 0.0) -> None:
        with self._lock:
            self._records.clear()
            t0 = float(first_ingress_mono or 0.0)
            self._last_ingress_mono = t0 if t0 > 0.0 else 0.0
            self._first_ingress_mono = t0 if t0 > 0.0 else 0.0
            self._last_flush_mono = 0.0
            self._last_flush_done_mono = 0.0
            self._emitted_for_segment = 0
            self._published_for_segment = 0
            self._obs_seq = 0
            self._last_emitted_obs_seq = 0
            self._last_emitted_was_quiet = False
            self._last_quiet_attempted_seq = 0
            self._last_quiet_published_seq = 0
            self._quiet_fail_count = 0
            self._generation += 1
            self._ewma_pose_ms = 0.0
            self._anchor_kp = None
            self._anchor_bh = 0.0
            self._anchor_wh = None
            self._anchor_tid = None
            self._anchor_missing = 0
            self._max_motion_disp = 0.0
            self._motion_frames = 0
            self._cpu_ske_attempted = False
            self._cpu_ske_published = False
            self._cpu_mm2_attempted = False


def _extended_wrists(kp: np.ndarray, width: int, height: int, extension: float = 0.35) -> list:
    pts = []
    for wi, ei in ((9, 7), (10, 8)):
        if kp[wi, 2] > 0.20:
            x, y = float(kp[wi, 0]), float(kp[wi, 1])
            if kp[ei, 2] > 0.20:
                x += extension * (x - float(kp[ei, 0]))
                y += extension * (y - float(kp[ei, 1]))
            pts.append((wi, float(np.clip(x, 0, width - 1)), float(np.clip(y, 0, height - 1))))
    return pts


def _crop_square_bgr_to_rgb(bgr: np.ndarray, cx: float, cy: float, side: float, out_hw: int,
                            cv2_module=None):
    cv2 = cv2_module
    if cv2 is None:
        import cv2

    h, w = bgr.shape[:2]
    half = max(0.5 * side, 24.0)
    if 2.0 * half >= max(h, w):
        rx0, ry0, rx1, ry1 = 0, 0, w, h
    else:
        rx0 = int(round(cx - half))
        ry0 = int(round(cy - half))
        s_int = max(1, int(round(2.0 * half)))
        rx1, ry1 = rx0 + s_int, ry0 + s_int
        if rx0 < 0:
            rx1, rx0 = min(w, rx1 - rx0), 0
        if ry0 < 0:
            ry1, ry0 = min(h, ry1 - ry0), 0
        if rx1 > w:
            rx0, rx1 = max(0, rx0 - (rx1 - w)), w
        if ry1 > h:
            ry0, ry1 = max(0, ry0 - (ry1 - h)), h
    sub = bgr[ry0:ry1, rx0:rx1]
    if sub.size == 0:
        rx0, ry0, sub = 0, 0, bgr
    sh, sw = sub.shape[:2]
    if (sw, sh) != (out_hw, out_hw):
        if hasattr(cv2, "resize"):
            interp = getattr(cv2, "INTER_AREA", 3) if max(sh, sw) > out_hw else getattr(cv2, "INTER_LINEAR", 1)
            resized = cv2.resize(sub, (out_hw, out_hw), interpolation=interp)
        else:
            yi = np.linspace(0, sh - 1, out_hw).astype(np.intp)
            xi = np.linspace(0, sw - 1, out_hw).astype(np.intp)
            resized = sub[yi][:, xi]
    else:
        resized = sub
    rgb = np.ascontiguousarray(resized[..., ::-1])
    return rgb, (rx0, ry0, out_hw / float(max(sw, 1)), out_hw / float(max(sh, 1)))


def _letterbox_rgb(rgb: np.ndarray, side: int, cv2_module=None) -> np.ndarray:
    """`vision_runtime.letterbox` to a square, resized with the caller's OpenCV.

    Same geometry, interpolation and padding, so the context view the RGB model
    sees is unchanged; only the module doing the resize is the verified one.
    """
    if cv2_module is None:
        from plugins.vision_runtime import letterbox
        return letterbox(rgb, side, side)[0]
    from plugins.vision_runtime import PAD_VALUE

    orig_h, orig_w = rgb.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"empty frame: {rgb.shape}")
    scale = min(side / orig_w, side / orig_h)
    new_w, new_h = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
    resized = cv2_module.resize(rgb, (new_w, new_h), interpolation=cv2_module.INTER_LINEAR)
    canvas = np.full((side, side, rgb.shape[2]), PAD_VALUE, dtype=np.uint8)
    pad_x, pad_y = (side - new_w) // 2, (side - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas


def make_dual_roi_patch(
    bgr: np.ndarray,
    boxes,
    scores,
    keypoints,
    *,
    crop_hw: int = 160,
    with_ctx: bool = True,
    with_det_idx: bool = False,
    cv2_module=None,
):
    """Extract compact uint8 `(person_rgb, hand_obj_rgb, ctx_rgb)` while `bgr` is in L2 cache.

    `cv2_module` is the OpenCV module the caller already verified; every crop,
    the context view included, is resized with it instead of whatever
    `import cv2` resolves to by now. The context view is optional input: if it
    cannot be made the person and hand crops are still returned.
    """
    h, w = bgr.shape[:2]
    boxes_arr = np.asarray(boxes, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    kps_arr = np.asarray(keypoints, dtype=np.float32)

    ctx_rgb = None
    if with_ctx:
        try:
            ctx_rgb = _letterbox_rgb(np.ascontiguousarray(bgr[..., ::-1]), int(crop_hw), cv2_module)
        except Exception:  # noqa: BLE001 — optional view; never lose the frame over it
            ctx_rgb = None

    if len(boxes_arr) == 0:
        p_rgb, _ = _crop_square_bgr_to_rgb(bgr, 0.5 * w, 0.5 * h, float(min(h, w)), crop_hw, cv2_module)
        return (p_rgb, p_rgb, ctx_rgb, -1) if with_det_idx else (p_rgb, p_rgb, ctx_rgb)

    areas = (
        np.maximum(1.0, (boxes_arr[:, 2] - boxes_arr[:, 0]) * (boxes_arr[:, 3] - boxes_arr[:, 1]))
        / max(1.0, float(w * h))
    )
    best = int((scores_arr * (0.5 + areas)).argmax())
    b0 = boxes_arr[best]
    x0, y0, x1, y1 = float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3])
    kp = kps_arr[best] if len(kps_arr) > best else None
    if kp is not None:
        valid = kp[:, 2] > 0.20
        if valid.any():
            x0 = min(x0, float(kp[valid, 0].min()))
            x1 = max(x1, float(kp[valid, 0].max()))
            y0 = min(y0, float(kp[valid, 1].min()))
            y1 = max(y1, float(kp[valid, 1].max()))
    body_side = max(x1 - x0, y1 - y0, 120.0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    p_side = body_side * 1.32
    p_rgb, _ = _crop_square_bgr_to_rgb(bgr, cx, cy, p_side, crop_hw, cv2_module)

    if kp is None:
        return (p_rgb, p_rgb, ctx_rgb, best) if with_det_idx else (p_rgb, p_rgb, ctx_rgb)

    pts = _extended_wrists(kp, w, h, extension=0.35)
    if len(pts) == 2:
        (_, wx1, wy1), (_, wx2, wy2) = pts
        # Fix #2 (one-handed active-hand zoom): classify raised-vs-idle posture strictly
        # from RAW COCO wrists (kp[9], kp[10]) + visible shoulders/hips (never extrapolated/
        # clipped points, which could falsely push a lower working wrist past hip_y), then
        # center the tight crop on the extrapolated raised wrist!
        sh_y_vals = [float(kp[i, 1]) for i in (5, 6) if kp[i, 2] > 0.25]
        hip_y_vals = [float(kp[i, 1]) for i in (11, 12) if kp[i, 2] > 0.25]
        one_hand_raised = False
        # Require at least one visible hip so cropped/half-body shots never fabricate a high hip_y
        # and accidentally exclude a second working hand.
        if sh_y_vals and hip_y_vals and kp[9, 2] > 0.25 and kp[10, 2] > 0.25:
            sh_y = sum(sh_y_vals) / len(sh_y_vals)
            hip_y = sum(hip_y_vals) / len(hip_y_vals)
            torso_h = max(hip_y - sh_y, 0.20 * body_side)
            raw_l_y, raw_r_y = float(kp[9, 1]), float(kp[10, 1])
            if raw_l_y <= raw_r_y:
                hi_raw_y, lo_raw_y, hi_ext = raw_l_y, raw_r_y, pts[0]
            else:
                hi_raw_y, lo_raw_y, hi_ext = raw_r_y, raw_l_y, pts[1]
            if (
                (lo_raw_y - hi_raw_y) >= 0.48 * torso_h
                and lo_raw_y >= hip_y - 0.12 * torso_h
                and hi_raw_y <= sh_y + 0.50 * torso_h
            ):
                one_hand_raised = True
                hx, hy = hi_ext[1], hi_ext[2]
                hs = min(max(0.32 * p_side, 80.0), 0.46 * p_side)
        if not one_hand_raised:
            dist = float(math.hypot(wx1 - wx2, wy1 - wy2))
            if dist <= 0.45 * p_side:
                hx, hy = 0.5 * (wx1 + wx2), 0.5 * (wy1 + wy2)
                hs = min(max(dist + 0.32 * p_side, 0.36 * p_side, 96.0), 1.10 * p_side)
            else:
                # Workspace crop enclosing both hands + upper chest/table
                sh = [(float(kp[i, 0]), float(kp[i, 1])) for i in (5, 6) if kp[i, 2] > 0.20]
                anchors = [(wx1, wy1), (wx2, wy2)]
                if len(sh) == 2:
                    anchors.append((0.5 * (sh[0][0] + sh[1][0]), 0.5 * (sh[0][1] + sh[1][1]) + 0.15 * p_side))
                ax, ay = [a[0] for a in anchors], [a[1] for a in anchors]
                hx, hy = 0.5 * (min(ax) + max(ax)), 0.5 * (min(ay) + max(ay))
                span = max(max(ax) - min(ax), max(ay) - min(ay))
                hs = min(max(span + 0.26 * p_side, 0.50 * p_side, 112.0), 1.12 * p_side)
    elif len(pts) == 1:
        _, hx, hy = pts[0]
        hs = min(max(0.34 * p_side, 80.0), 0.48 * p_side)
    else:
        hx, hy, hs = cx, cy - 0.10 * p_side, max(0.48 * p_side, 112.0)

    h_rgb, _ = _crop_square_bgr_to_rgb(bgr, hx, hy, hs, crop_hw, cv2_module)
    return (p_rgb, h_rgb, ctx_rgb, best) if with_det_idx else (p_rgb, h_rgb, ctx_rgb)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    x = x - x.max()
    e = np.exp(x)
    s = e.sum()
    return (e / s if s > 0 else np.full_like(e, 1.0 / e.size)).astype(np.float32)


def _temp_scale_probs(probs: np.ndarray, inv_t: float) -> np.ndarray:
    lp = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)) * float(inv_t)
    lp -= lp.max()
    ep = np.exp(lp)
    return ep / ep.sum()


def _norm_entropy(probs: np.ndarray) -> float:
    pc = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    return float(-(pc * np.log(pc)).sum() / math.log(126.0))


def fuse_calibrated_router(
    body_probs: np.ndarray,
    rgb_probs: np.ndarray,
    router_cfg: dict,
    observation_fps: Optional[float] = None,
) -> np.ndarray:
    """10-DOF OOF-calibrated conditional Product-of-Experts router."""
    theta = np.asarray(router_cfg["theta"], dtype=np.float64)
    if theta.shape != (10,) or not np.isfinite(theta).all():
        raise ActionBackendError("router theta must have 10 finite scalars; got %r" % (theta.shape,))
    mode = str(router_cfg.get("mode", "poe_gate"))
    low_hi = float(router_cfg.get("low_fps_hi", 16.0))
    low_lo = float(router_cfg.get("low_fps_lo", 4.0))
    if observation_fps is None or observation_fps <= 0.0:
        is_low_fps = 0.0
    else:
        is_low_fps = float(
            np.clip((low_hi - float(observation_fps)) / max(low_hi - low_lo, 1e-6), 0.0, 1.0)
        )

    inv_tb = float(np.clip(theta[0], 0.35, 3.5))
    inv_tr = float(np.clip(theta[1], 0.35, 3.5))
    g_logits = theta[2:7]
    g_sharp_r, g_sharp_b, g_fps = float(theta[7]), float(theta[8]), float(theta[9])

    pb = _temp_scale_probs(body_probs, inv_tb)
    pr = _temp_scale_probs(rgb_probs, inv_tr)
    sharp_b = 1.0 - _norm_entropy(pb)
    sharp_r = 1.0 - _norm_entropy(pr)
    base_logit = (g_logits[:, None] * _ROUTER_GROUP_MASKS).sum(axis=0)
    dyn_logit = base_logit + g_sharp_r * sharp_r - g_sharp_b * sharp_b + g_fps * is_low_fps
    w_rgb = 1.0 / (1.0 + np.exp(-np.clip(dyn_logit, -8.0, 8.0)))

    if mode == "poe_gate":
        log_f = (1.0 - w_rgb) * np.log(np.clip(pb, 1e-7, 1.0)) + w_rgb * np.log(np.clip(pr, 1e-7, 1.0))
        log_f -= log_f.max()
        out = np.exp(log_f)
        s = float(out.sum())
        if not np.isfinite(out).all() or s <= 0.0:
            raise ActionBackendError("calibrated router produced non-finite probabilities")
        return (out / s).astype(np.float32)

    out = (1.0 - w_rgb) * pb + w_rgb * pr
    s = float(out.sum())
    if not np.isfinite(out).all() or s <= 0.0:
        raise ActionBackendError("calibrated router produced non-finite probabilities")
    return (out / s).astype(np.float32)


def _validate_split_router_cfg(split_cfg: dict) -> dict:
    if not isinstance(split_cfg, dict) or split_cfg.get("mode") != "v12_split_poe":
        raise ActionBackendError("invalid split router config mode")
    for k in ("inv_tb", "inv_tr", "g_sharp_r", "g_sharp_b", "g_other"):
        if k in split_cfg:
            v = float(split_cfg[k])
            if not math.isfinite(v):
                raise ActionBackendError("split router parameter %r is non-finite" % (k,))
    group_classes = split_cfg.get("group_classes_0")
    group_logits = split_cfg.get("group_logits")
    if not isinstance(group_classes, dict) or not isinstance(group_logits, dict):
        raise ActionBackendError("split router missing group_classes_0 or group_logits")
    seen = set()
    for key, cls_list in group_classes.items():
        if not cls_list:
            continue
        if key not in group_logits or not math.isfinite(float(group_logits[key])):
            raise ActionBackendError("split router missing or non-finite group_logits[%r]" % (key,))
        for cid0 in cls_list:
            idx = int(cid0)
            if idx < 0 or idx >= 126:
                raise ActionBackendError("split router class index out of range: %r" % (idx,))
            if idx in seen:
                raise ActionBackendError("split router overlapping class index: %d" % (idx,))
            seen.add(idx)
    return split_cfg


def fuse_v12_split_router(
    body_probs: np.ndarray,
    rgb_probs: np.ndarray,
    split_cfg: dict,
) -> np.ndarray:
    """v12 split-group PoE router separating Kitchen-3, House-13, Finger-8, CTP-8, RoCoG-5."""
    _validate_split_router_cfg(split_cfg)
    inv_tb = float(np.clip(float(split_cfg.get("inv_tb", 1.15)), 0.35, 3.5))
    inv_tr = float(np.clip(float(split_cfg.get("inv_tr", 1.15)), 0.35, 3.5))
    g_sr = float(split_cfg.get("g_sharp_r", 0.0))
    g_sb = float(split_cfg.get("g_sharp_b", 0.0))

    pb = _temp_scale_probs(body_probs, inv_tb)
    pr = _temp_scale_probs(rgb_probs, inv_tr)
    sharp_b = 1.0 - _norm_entropy(pb)
    sharp_r = 1.0 - _norm_entropy(pr)

    base = np.full(126, float(split_cfg.get("g_other", -3.178)), dtype=np.float64)
    group_classes = split_cfg["group_classes_0"]
    group_logits = split_cfg["group_logits"]
    for key, cls_list in group_classes.items():
        if not cls_list:
            continue
        logit_v = float(group_logits[key])
        for cid0 in cls_list:
            base[int(cid0)] = logit_v

    dyn = base + g_sr * sharp_r - g_sb * sharp_b
    w_rgb = 1.0 / (1.0 + np.exp(-np.clip(dyn, -8.0, 8.0)))
    log_f = (1.0 - w_rgb) * np.log(np.clip(pb, 1e-7, 1.0)) + w_rgb * np.log(np.clip(pr, 1e-7, 1.0))
    log_f -= log_f.max()
    out = np.exp(log_f)
    s = float(out.sum())
    if not np.isfinite(out).all() or s <= 0.0:
        raise ActionBackendError("split router produced non-finite probabilities")
    return (out / s).astype(np.float32)


def _read_onnx_metadata_props(path: Path) -> dict:
    """Zero-dependency reader for ONNX ModelProto.metadata_props (field 14)."""
    try:
        data = path.read_bytes()
    except OSError:
        return {}
    n = len(data)

    def _varint(buf: bytes, i: int):
        val, shift = 0, 0
        while i < len(buf):
            b = buf[i]; i += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, i
            shift += 7
        return 0, len(buf)

    props = {}
    pos = 0
    while pos < n:
        tag, pos = _varint(data, pos)
        field, wt = tag >> 3, tag & 7
        if wt == 0:
            _, pos = _varint(data, pos)
        elif wt == 1:
            pos += 8
        elif wt == 2:
            ln, pos = _varint(data, pos)
            end = min(n, pos + ln)
            if field == 14:
                ep, k, v = pos, "", ""
                while ep < end:
                    et, ep = _varint(data, ep)
                    ef, ewt = et >> 3, et & 7
                    if ewt == 2:
                        el, ep = _varint(data, ep)
                        s = data[ep:min(end, ep + el)].decode("utf-8", errors="ignore")
                        ep += el
                        if ef == 1:
                            k = s
                        elif ef == 2:
                            v = s
                    elif ewt == 0:
                        _, ep = _varint(data, ep)
                    elif ewt == 1:
                        ep += 8
                    elif ewt == 5:
                        ep += 4
                    else:
                        break
                if k:
                    props[k] = v
            pos = end
        elif wt == 5:
            pos += 4
        else:
            break
    return props


class _RgbOnnxEngine:
    """1-thread CPU ONNX Runtime session for compact Dual-ROI + Context RGB student."""

    def __init__(self, path: Path, taxonomy_hash: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        if hasattr(ort, "ExecutionMode"):
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (
            len(inputs) != 1
            or len(outputs) != 1
            or len(inputs[0].shape) != 5
            or inputs[0].shape[0] != 1
            or inputs[0].shape[2] != 3
            or inputs[0].shape[3] != inputs[0].shape[4]
            or outputs[0].shape != [1, 126]
        ):
            raise ActionBackendError("RGB ONNX shape mismatch: got %r -> %r" % (
                [i.shape for i in inputs], [o.shape for o in outputs]
            ))
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("format") != FORMAT or meta.get("taxonomy_sha256") != taxonomy_hash:
            raise ActionBackendError("RGB ONNX embedded taxonomy metadata mismatch")
        self.input_name = inputs[0].name
        self.total_views = int(inputs[0].shape[1])
        self.crop_hw = int(inputs[0].shape[3])
        self.n_person = int(meta.get("n_person", "4"))
        self.n_hand = int(meta.get("n_hand", "4"))
        self.n_ctx = int(meta.get("n_ctx", "2"))
        if self.n_person + self.n_hand + self.n_ctx != self.total_views:
            raise ActionBackendError("RGB ONNX view split metadata disagrees with input shape")

    def infer_logits(self, views_norm: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: views_norm})[0]
        arr = np.asarray(out, dtype=np.float32)
        if arr.shape != (1, 126) or not np.isfinite(arr).all():
            raise ActionBackendError("RGB ONNX returned invalid logits")
        return arr[0]


class OfficialRgbSessionCache:
    """Process-wide single-instance cache for the verified RGB student ONNX session."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._engine = None

    def acquire(self, path: Path, digest: str, taxonomy_hash: str) -> _RgbOnnxEngine:
        key = (str(path), digest, taxonomy_hash)
        with self._lock:
            if self._key != key:
                with memory_stage(log, "official126.rgb_session_create"):
                    engine = _RgbOnnxEngine(path, taxonomy_hash)
                    gc.collect()
                    release_idle_heap()
                self._engine, self._key = engine, key
            return self._engine

    def drop(self) -> None:
        with self._lock:
            self._engine = None
            self._key = None
        gc.collect()
        release_idle_heap()


_GLOBAL_RGB_CACHE = OfficialRgbSessionCache()


def build_rgb_tensor_from_patches(
    patched_records: list,
    n_person: int,
    n_hand: int,
    n_ctx: int,
    crop_hw: int,
) -> Optional[np.ndarray]:
    """Assemble `(1, n_person + n_hand + n_ctx, 3, crop_hw, crop_hw)` normalized float32 tensor."""
    if not patched_records:
        return None
    m = len(patched_records)
    idx_p = np.linspace(0, m - 1, n_person).round().astype(int)
    idx_h = np.linspace(0, m - 1, n_hand).round().astype(int)

    crops = []
    for i in idx_p:
        crops.append(patched_records[int(i)][0].transpose(2, 0, 1))
    for i in idx_h:
        crops.append(patched_records[int(i)][1].transpose(2, 0, 1))

    if n_ctx > 0:
        ctx_avail = [p[2] for p in patched_records if len(p) >= 3 and p[2] is not None]
        if not ctx_avail:
            ctx_avail = [p[0] for p in patched_records]
        idx_c = np.linspace(0, len(ctx_avail) - 1, n_ctx).round().astype(int)
        for i in idx_c:
            crops.append(ctx_avail[int(i)].transpose(2, 0, 1))

    arr = np.stack(crops, axis=0).astype(np.float32)
    if arr.shape[1:] != (3, crop_hw, crop_hw):
        raise ActionBackendError("RGB patch shape %r != expected (3, %d, %d)" % (arr.shape[1:], crop_hw, crop_hw))
    norm = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(norm[None], dtype=np.float32)


class OfficialSegmentMultimodalBackend:
    """Whole-segment recognizer combining OfficialActionBackend + optional Dual-ROI RGB + PoE Router."""

    def __init__(
        self,
        action_backend,
        *,
        rgb_engine: Optional[_RgbOnnxEngine] = None,
        router_cfg: Optional[dict] = None,
        split_router_cfg: Optional[dict] = None,
        use_tensorrt: bool = False,
        serialize_trt_loads: bool = True,
        onnx_session_cache=None,
        shared_rpc=None,
        shared_rgb_gpu_only: bool = False,
        none_min_prob: float = 0.0,
        none_max_alt_prob: float = 1.0,
        none_min_alt_prob: float = 0.0,
        none_min_span_s: float = 0.0,
        score_calibration: str = "legacy",
        none_score_cap: float = 1.0,
    ):
        self.action_backend = action_backend
        self.labels = canonical_labels()
        self._rgb_engine = rgb_engine
        self._rgb_engine_injected = rgb_engine is not None
        self._cpu_lock = threading.Lock()
        self.router_cfg = router_cfg
        self._split_router_cfg = (
            _validate_split_router_cfg(dict(split_router_cfg))
            if isinstance(split_router_cfg, dict)
            else None
        )
        self._none_min_prob = max(0.0, float(none_min_prob or 0.0))
        self._none_max_alt_prob = max(0.0, float(none_max_alt_prob if none_max_alt_prob is not None else 1.0))
        self._none_min_alt_prob = max(0.0, float(none_min_alt_prob or 0.0))
        self._none_min_span_s = max(0.0, float(none_min_span_s or 0.0))
        if score_calibration is None:
            cal = "legacy"
        elif isinstance(score_calibration, str):
            cal = score_calibration.strip().lower() or "legacy"
        else:
            raise ValueError("score_calibration must be a string ('legacy' or 'monotonic'), got %r" % (score_calibration,))
        if cal not in ("legacy", "monotonic", "evidence_rank"):
            raise ValueError("score_calibration must be 'legacy', 'monotonic', or 'evidence_rank', got %r" % (score_calibration,))
        self._score_calibration = cal
        if none_score_cap is None:
            cap_val = 1.0
        elif isinstance(none_score_cap, bool):
            raise ValueError("none_score_cap must be a finite number in [0.0, 1.0], got %r" % (none_score_cap,))
        else:
            cap_val = float(none_score_cap)
            if not math.isfinite(cap_val) or cap_val < 0.0 or cap_val > 1.0:
                raise ValueError("none_score_cap must be finite in [0.0, 1.0], got %r" % (none_score_cap,))
        self._none_score_cap = cap_val
        self.last_error: Optional[str] = None
        self._onnx_session_cache = onnx_session_cache
        self._use_tensorrt = bool(use_tensorrt)
        # Keep the shared live stream independent of slow CPU RGB inference,
        # even if registration fails and this worker falls back to local action.
        self._shared_rgb_gpu_only = bool(shared_rgb_gpu_only)
        self._serialize_trt_loads = bool(serialize_trt_loads)
        self._trt_mgr = None
        self._trt_key = None
        self._shared_rpc = (
            shared_rpc
            if (
                shared_rpc is not None
                and hasattr(shared_rpc, "register_action_spec")
                and hasattr(shared_rpc, "infer_action")
                and not self._rgb_engine_injected
                and not getattr(action_backend, "_engine_injected", False)
            )
            else None
        )
        self._shared_rgb_meta: Optional[dict] = None

        manifest = getattr(action_backend, "manifest", {}) or {}
        self._rgb_spec = manifest.get("rgb_engine")
        if self.router_cfg is None:
            self.router_cfg = manifest.get("multimodal_router")

        if self._rgb_spec is not None and self._rgb_engine is None:
            base_dir = Path(action_backend.path).parent
            rgb_path = (base_dir / self._rgb_spec["file"]).resolve()
            if rgb_path.parent != base_dir or file_hash(rgb_path) != self._rgb_spec["sha256"]:
                raise ActionBackendError("RGB ONNX path or SHA-256 differs from artifact.json")
            if self.router_cfg is not None and "fit_receipt" in self.router_cfg:
                fit = self.router_cfg["fit_receipt"]
                rpath = (base_dir / fit["file"]).resolve()
                if rpath.parent != base_dir or file_hash(rpath) != fit["sha256"]:
                    raise ActionBackendError("multimodal router receipt hash mismatch")
                receipt = json.loads(rpath.read_text(encoding="utf-8"))
                if receipt.get("fit_split") != "train":
                    raise ActionBackendError("multimodal router must be fitted strictly on train OOF")
                if receipt.get("format") != "darvin-poe-router-v1":
                    raise ActionBackendError("multimodal router receipt format mismatch")
                eng_sha = (manifest.get("engine") or {}).get("sha256")
                if not receipt.get("body_engine_sha256") or not receipt.get("rgb_engine_sha256"):
                    raise ActionBackendError("multimodal router receipt missing required engine digests")
                if eng_sha and receipt["body_engine_sha256"] != eng_sha:
                    raise ActionBackendError("multimodal router receipt body_engine_sha256 mismatch")
                if receipt["rgb_engine_sha256"] != self._rgb_spec["sha256"]:
                    raise ActionBackendError("multimodal router receipt rgb_engine_sha256 mismatch")
                if not receipt.get("mode") or str(receipt["mode"]) != str(self.router_cfg.get("mode", "poe_gate")):
                    raise ActionBackendError("multimodal router receipt mode missing or differs from artifact.json")
                if receipt.get("theta") is None or "theta" not in self.router_cfg:
                    raise ActionBackendError("multimodal router receipt missing required theta")
                r_th = np.asarray(receipt["theta"], dtype=np.float64)
                m_th = np.asarray(self.router_cfg["theta"], dtype=np.float64)
                if r_th.shape != m_th.shape or not np.isfinite(r_th).all() or not np.allclose(r_th, m_th, rtol=0.0, atol=1e-6):
                    raise ActionBackendError("multimodal router receipt theta differs from artifact.json")
                cal_splits = receipt.get("calibration_splits") or []
                excl_splits = receipt.get("excluded_splits") or []
                if set(str(s) for s in cal_splits) & set(str(s) for s in excl_splits):
                    raise ActionBackendError("multimodal router receipt has overlapping calibration and excluded splits")
                if self._split_router_cfg is None:
                    sr = receipt.get("v12_split_router")
                    if isinstance(sr, dict) and sr.get("mode") == "v12_split_poe":
                        self._split_router_cfg = _validate_split_router_cfg(sr)
            self._rgb_path = rgb_path
        else:
            self._rgb_path = None

        # Only the shared leader may build engines when an RPC was supplied.
        # A missing capability or failed registration leaves this client on ORT.
        if self._shared_rpc is not None:
            self._register_shared_action_rpc()
        elif shared_rpc is None and self._use_tensorrt:
            self._maybe_start_trt_promotion()

    def _resolve_rgb_meta(self) -> dict:
        if self._rgb_spec is None:
            return {}
        onnx_meta = _read_onnx_metadata_props(self._rgb_path) if self._rgb_path is not None else {}
        views = self._rgb_spec.get("views")
        if all(k in onnx_meta for k in ("n_person", "n_hand", "n_ctx")):
            n_p, n_h, n_c = int(onnx_meta["n_person"]), int(onnx_meta["n_hand"]), int(onnx_meta["n_ctx"])
        elif isinstance(views, (list, tuple)) and len(views) >= 3:
            n_p, n_h, n_c = int(views[0]), int(views[1]), int(views[2])
        else:
            n_p, n_h, n_c = 4, 4, 2
        return {
            "crop_hw": int(self._rgb_spec.get("crop_hw", 160)),
            "n_person": n_p,
            "n_hand": n_h,
            "n_ctx": n_c,
        }

    def _register_shared_action_rpc(self) -> None:
        manifest = getattr(self.action_backend, "manifest", {}) or {}
        eng_spec = manifest.get("engine") or {}
        act_path = getattr(self.action_backend, "engine_path", None)
        act_sha = eng_spec.get("sha256", "")
        if eng_spec.get("kind") != "onnx_cpu" or not act_path or not act_sha or not Path(act_path).is_file():
            self._shared_rpc = None
            return
        rgb_meta = self._resolve_rgb_meta() if self._rgb_spec is not None else {}
        self._shared_rgb_meta = rgb_meta if self._rgb_path is not None else None
        spec = {
            "action_onnx": str(act_path),
            "action_sha": str(act_sha),
            "rgb_onnx": str(self._rgb_path) if self._rgb_path is not None else "",
            "rgb_sha": str((self._rgb_spec or {}).get("sha256", "")) if self._rgb_path is not None else "",
            "taxonomy_hash": str(manifest.get("taxonomy_sha256", schema_hash(self.labels))),
            "normalization": str(getattr(self.action_backend, "normalization", "fix")),
            "action_shape": [int(x) for x in manifest.get("input_shape", [1, 2, 100, 17, 3])],
            "rgb_meta": rgb_meta,
            "use_tensorrt": bool(self._use_tensorrt),
            "preload_cpu_action": self._shared_rgb_gpu_only,
        }
        try:
            self._shared_rpc.register_action_spec(spec)
        except Exception as error:
            log.warning("[official126] shared action RPC register failed; falling back to local ORT: %s", error)
            self._shared_rpc = None
            self._shared_rgb_meta = None

    @property
    def uses_shared_rpc(self) -> bool:
        return self._shared_rpc is not None

    def _maybe_start_trt_promotion(self) -> None:
        manifest = getattr(self.action_backend, "manifest", {}) or {}
        eng_spec = manifest.get("engine") or {}
        if eng_spec.get("kind") != "onnx_cpu":
            return
        act_path = getattr(self.action_backend, "engine_path", None)
        act_sha = eng_spec.get("sha256", "")
        if not act_path or not act_sha or not Path(act_path).is_file():
            return
        rgb_path = self._rgb_path
        rgb_sha = (self._rgb_spec or {}).get("sha256", "") if rgb_path is not None else ""
        if self._rgb_spec is not None and rgb_path is None:
            return
        rgb_meta = {}
        if self._rgb_spec is not None:
            onnx_meta = _read_onnx_metadata_props(rgb_path) if rgb_path is not None else {}
            views = self._rgb_spec.get("views")
            if all(k in onnx_meta for k in ("n_person", "n_hand", "n_ctx")):
                n_p, n_h, n_c = int(onnx_meta["n_person"]), int(onnx_meta["n_hand"]), int(onnx_meta["n_ctx"])
            elif isinstance(views, (list, tuple)) and len(views) >= 3:
                n_p, n_h, n_c = int(views[0]), int(views[1]), int(views[2])
            else:
                # Match _RgbOnnxEngine defaults when both ONNX metadata and manifest views omit them.
                n_p, n_h, n_c = 4, 4, 2
            rgb_meta = {
                "crop_hw": int(self._rgb_spec.get("crop_hw", 160)),
                "n_person": n_p,
                "n_hand": n_h,
                "n_ctx": n_c,
            }
        try:
            from plugins.trt_action_cache import _GLOBAL_TRT_ACTION_MGR
            self._trt_mgr = _GLOBAL_TRT_ACTION_MGR
            self._trt_key = (str(act_path), str(act_sha), str(rgb_path or ""), str(rgb_sha or ""))
            self._trt_mgr.ensure_started(
                action_onnx=Path(act_path),
                action_sha=act_sha,
                taxonomy_hash=manifest.get("taxonomy_sha256", schema_hash(self.labels)),
                normalization=getattr(self.action_backend, "normalization", "fix"),
                action_shape=tuple(manifest.get("input_shape", [1, 2, 100, 17, 3])),
                rgb_onnx=rgb_path,
                rgb_sha=rgb_sha or None,
                rgb_meta=rgb_meta,
                serialize_loads=self._serialize_trt_loads,
                on_promoted=self._drop_idle_cpu_sessions,
            )
        except Exception as error:
            log.debug("[official126] TensorRT promotion init skipped: %s", error)
            self._trt_mgr = None
            self._trt_key = None

    def _drop_idle_cpu_sessions(self) -> None:
        """Drop synchronized CPU ORT instance & cache references once TensorRT GPU is live."""
        try:
            with self._cpu_lock:
                if not self._rgb_engine_injected:
                    self._rgb_engine = None
            if hasattr(self.action_backend, "release_cpu_engine"):
                self.action_backend.release_cpu_engine()
            if self._onnx_session_cache is not None and hasattr(self._onnx_session_cache, "drop"):
                self._onnx_session_cache.drop()
            _GLOBAL_RGB_CACHE.drop()
        except Exception:
            log.debug("[official126] drop_idle_cpu_sessions failed", exc_info=True)

    @property
    def is_gpu_accelerated(self) -> bool:
        if self._shared_rpc is not None:
            return bool(self._shared_rpc.is_action_gpu_ready())
        if self._trt_mgr is None or self._trt_key is None:
            return False
        return self._trt_mgr.get_engines_if_ready(self._trt_key) is not None

    @property
    def crop_hw(self) -> int:
        if self._shared_rgb_gpu_only and not self._shared_rgb_ready():
            return 0
        with self._cpu_lock:
            rgb_eng = self._rgb_engine
        if rgb_eng is not None:
            return rgb_eng.crop_hw
        if self._rgb_spec is not None:
            return int(self._rgb_spec.get("crop_hw", 160))
        return 0

    @property
    def has_rgb(self) -> bool:
        # Patch capacity is chosen once per node. Keep it across promotion
        # while crop_hw controls whether to spend time on each incoming frame.
        if self._shared_rgb_gpu_only:
            return self._shared_rpc is not None and self._shared_rgb_meta is not None
        with self._cpu_lock:
            return self._rgb_engine is not None or self._rgb_path is not None

    def _shared_rgb_ready(self) -> bool:
        ready = getattr(self._shared_rpc, "is_rgb_gpu_ready", None)
        return bool(self._shared_rgb_meta and ready is not None and ready())

    def _ensure_rgb_engine(self) -> Optional[_RgbOnnxEngine]:
        with self._cpu_lock:
            if self._rgb_engine is not None:
                return self._rgb_engine
            if self._rgb_path is None:
                return None
            tax_hash = schema_hash(self.labels)
            self._rgb_engine = _GLOBAL_RGB_CACHE.acquire(
                self._rgb_path, self._rgb_spec["sha256"], tax_hash
            )
            return self._rgb_engine

    def recognize_segment(self, records: list, *, trigger: str = "quiet_confirm") -> Optional[dict]:
        """Classify a buffered sequence of `[capture_t, mono_t, boxes, scores, kps, hw, rgb_patch]`."""
        if not records:
            return None
        tracker = PoseTracker(
            timeout_s=10.0,
            history_s=30.0,
            centroid_max_travel=0.8,
            min_conf=0.30,
            label_hold=1,
            max_centroid_speed=2.5,
        )
        track_weights = {}
        per_frame = []
        has_live_ids = False
        t0 = float(records[0][0])
        last_t = -1e9
        ref_wh = None
        # Who is who. The live tracker already decided that frame by frame, with
        # state this window does not hold (frames before it, tracks it still
        # remembers). Associating the window again from scratch can only
        # disagree with it, and where it does one person's frames and RGB crop
        # end up in another person's verdict. So when every frame names its
        # best detection, the recorded live ids ARE the tracks. Geometry is
        # kept for rows recorded without ids.
        use_live = all(
            len(rec[3]) == 0
            or (len(rec) >= 8 and rec[7] is not None and int(np.argmax(rec[3])) in rec[7])
            for rec in records)
        for rec in records:
            cap_t, _mono_t, boxes, scores, kps, (fh, fw), rgb_patch = rec[:7]
            live_map = rec[7] if len(rec) >= 8 else None
            if live_map is not None:
                has_live_ids = True
            rel_t = float(cap_t) - t0
            if rel_t <= last_t:
                rel_t = last_t + 1e-3
            last_t = rel_t
            if use_live:
                obs_rows = []
                named = sorted(
                    ((int(det), int(tid)) for det, tid in (live_map or {}).items()
                     if 0 <= int(det) < len(scores)),
                    key=lambda row: -float(scores[row[0]]))
                for det, tid in named:
                    bx, sc = boxes[det], float(scores[det])
                    area = max(1.0, float(bx[2] - bx[0]) * float(bx[3] - bx[1])) / max(1.0, float(fw * fh))
                    track_weights[tid] = track_weights.get(tid, 0.0) + sc * (0.5 + area)
                    obs_rows.append((tid, bx, sc, kps[det], det))
                per_frame.append((rel_t, (fw, fh), obs_rows, rgb_patch, live_map, float(cap_t)))
                continue
            if ref_wh is None and fw > 0 and fh > 0:
                ref_wh = (fw, fh)
            order = np.argsort(np.asarray(scores, dtype=np.float32))[::-1][:SEGMENT_TRACK_CANDIDATES]
            b_sel = boxes[order] if len(order) else np.zeros((0, 4), dtype=np.float32)
            s_sel = scores[order] if len(order) else np.zeros((0,), dtype=np.float32)
            k_sel = kps[order] if len(order) else np.zeros((0, 17, 3), dtype=np.float32)
            if ref_wh is not None and (fw, fh) != ref_wh and fw > 0 and fh > 0 and len(order):
                sx, sy = float(ref_wh[0]) / float(fw), float(ref_wh[1]) / float(fh)
                b_trk = np.asarray(b_sel, dtype=np.float32).copy()
                b_trk[:, [0, 2]] *= sx
                b_trk[:, [1, 3]] *= sy
                k_trk = np.asarray(k_sel, dtype=np.float32).copy()
                k_trk[..., 0] *= sx
                k_trk[..., 1] *= sy
                tracks = tracker.update(b_trk, k_trk, rel_t, image_size=ref_wh)
            else:
                tracks = tracker.update(b_sel, k_sel, rel_t, image_size=(fw, fh))
            obs_rows = []
            for det_orig, tr, bx, sc, kp in zip(order, tracks, b_sel, s_sel, k_sel):
                area = max(1.0, float(bx[2] - bx[0]) * float(bx[3] - bx[1])) / max(1.0, float(fw * fh))
                track_weights[tr.id] = track_weights.get(tr.id, 0.0) + float(sc) * (0.5 + area)
                obs_rows.append((tr.id, bx, float(sc), kp, int(det_orig)))
            per_frame.append((rel_t, (fw, fh), obs_rows, rgb_patch, live_map, float(cap_t)))

        if not track_weights:
            return None

        primary_id = max(track_weights, key=track_weights.get)
        times = []
        kpts_seq = []
        obs_sizes = []
        snap_obs = None
        patched_list = []
        primary_live_id = None
        primary_last_t = None
        last_size = (640, 480)
        for rel_t, wh, obs_rows, rgb_patch, live_map, cap_t in per_frame:
            chosen = next((r for r in obs_rows if r[0] == primary_id), None)
            if chosen is not None:
                last_size = wh
                primary_last_t = cap_t
                snap_obs = (wh, chosen[:4])
                times.append(rel_t)
                kpts_seq.append(chosen[3])
                obs_sizes.append(wh)
                if live_map is not None:
                    primary_live_id = (
                        int(live_map[chosen[4]]) if chosen[4] in live_map else None
                    )
                else:
                    primary_live_id = None
                if rgb_patch is not None:
                    patch_det = rgb_patch[3] if len(rgb_patch) >= 4 else None
                    if (patch_det is None and len(obs_rows) == 1) or (
                        patch_det is not None and int(patch_det) == chosen[4]
                    ):
                        patched_list.append(rgb_patch[:3])

        if not kpts_seq or snap_obs is None:
            return None

        lw, lh = float(max(last_size[0], 1)), float(max(last_size[1], 1))
        kpts_norm = []
        for (rw, rh), kp_arr in zip(obs_sizes, kpts_seq):
            if (rw, rh) != last_size and rw > 0 and rh > 0:
                kp_s = np.asarray(kp_arr, dtype=np.float32).copy()
                kp_s[..., 0] *= lw / float(rw)
                kp_s[..., 1] *= lh / float(rh)
                kpts_norm.append(kp_s)
            else:
                kpts_norm.append(kp_arr)

        resample_mode = getattr(self.action_backend, "resample", "linear_time")
        normalization = getattr(self.action_backend, "normalization", "fix")
        blob = causal_blob(
            times,
            kpts_norm,
            last_size,
            times[-1],
            30.0,
            normalization,
            resample=resample_mode,
        )
        if blob is None:
            return None

        body_logits = None
        used_rgb = False
        rgb_runtime = "none"
        if self._shared_rpc is not None:
            cand, action_runtime = self._shared_rpc.infer_action(blob)
            body_logits = np.asarray(cand, dtype=np.float32).reshape(-1)
            if body_logits.size != 126 or not np.isfinite(body_logits).all():
                raise ActionBackendError("shared action RPC returned invalid 126-class logits")
            body_probs = _softmax_1d(body_logits)
            final_probs = body_probs
            if (
                trigger not in ("contended_safety_ske", "live_segment_ske")
                and self._shared_rgb_meta is not None
                and patched_list
                and (not self._shared_rgb_gpu_only or self._shared_rgb_ready())
            ):
                rm = self._shared_rgb_meta
                rgb_tensor = build_rgb_tensor_from_patches(
                    patched_list, rm["n_person"], rm["n_hand"], rm["n_ctx"], rm["crop_hw"]
                )
                rgb_result = None
                if rgb_tensor is not None:
                    # The leader also checks readiness at execution time. Losing
                    # promotion while sending the tensor leaves the body verdict intact.
                    if self._shared_rgb_gpu_only:
                        rgb_result = self._shared_rpc.infer_rgb_if_ready(rgb_tensor)
                    else:
                        rgb_result = self._shared_rpc.infer_rgb(rgb_tensor)
                if rgb_result is not None:
                    cand_r, rgb_runtime = rgb_result
                    rgb_logits = np.asarray(cand_r, dtype=np.float32).reshape(-1)
                    if rgb_logits.size != 126 or not np.isfinite(rgb_logits).all():
                        raise ActionBackendError("shared RGB RPC returned invalid 126-class logits")
                    rgb_probs = _softmax_1d(rgb_logits)
                    span_s = float(times[-1] - times[0]) if len(times) > 1 else 0.0
                    obs_fps = (len(times) - 1) / span_s if span_s > 1e-3 else 12.0
                    if self._split_router_cfg is not None:
                        final_probs = fuse_v12_split_router(
                            body_probs, rgb_probs, self._split_router_cfg
                        )
                    elif self.router_cfg is not None and "theta" in self.router_cfg:
                        final_probs = fuse_calibrated_router(
                            body_probs, rgb_probs, self.router_cfg, observation_fps=obs_fps
                        )
                    else:
                        final_probs = (0.75 * body_probs + 0.25 * rgb_probs).astype(np.float32)
                        final_probs /= final_probs.sum()
                    used_rgb = True
        else:
            trt_bundle = (
                self._trt_mgr.acquire_engines(self._trt_key)
                if (self._trt_mgr is not None and self._trt_key is not None)
                else None
            )
            if trt_bundle is None and self._trt_mgr is not None and self._trt_key is not None:
                self._trt_mgr.maybe_retry_if_due(self._trt_key)
            eng_kind = ((getattr(self.action_backend, "manifest", {}) or {}).get("engine") or {}).get("kind", "onnx_cpu")
            action_runtime = "tensorrt_gpu" if eng_kind != "onnx_cpu" else "onnx_cpu"
            try:
                trt_pair = (
                    (trt_bundle.action_adapter, trt_bundle.rgb_adapter)
                    if trt_bundle is not None
                    else None
                )
                if trt_pair is not None:
                    try:
                        raw_body = trt_pair[0].infer(blob)
                        if isinstance(raw_body, (list, tuple)):
                            raw_body = raw_body[0]
                        cand = np.asarray(raw_body, dtype=np.float32).reshape(-1)
                        if cand.size != 126 or not np.isfinite(cand).all():
                            raise ActionBackendError("TensorRT action returned non-finite or malformed logits")
                        body_logits = cand
                        action_runtime = "tensorrt_gpu"
                    except Exception as error:
                        log.warning("[official126] TensorRT action infer failed; falling back to CPU ORT: %s", error)
                        self._trt_mgr.mark_failed(self._trt_key, gen=trt_bundle.gen)
                        trt_pair = None
                        body_logits = None
                if body_logits is None:
                    engine = self.action_backend._ensure_engine(self._onnx_session_cache)
                    action_runtime = (
                        "tensorrt_gpu"
                        if (eng_kind != "onnx_cpu" or type(engine).__name__ == "TensorRTEngine")
                        else "onnx_cpu"
                    )
                    raw_body = engine.infer(blob)
                    if isinstance(raw_body, (list, tuple)):
                        raw_body = raw_body[0]
                    body_logits = np.asarray(raw_body, dtype=np.float32).reshape(-1)
                    if body_logits.size != 126 or not np.isfinite(body_logits).all():
                        raise ActionBackendError("expected finite 126-class skeleton logits")
                body_probs = _softmax_1d(body_logits)

                final_probs = body_probs
                rgb_engine = None
                if not self._shared_rgb_gpu_only and trigger not in ("contended_safety_ske", "live_segment_ske"):
                    if trt_pair is not None and trt_pair[1] is not None:
                        rgb_engine = trt_pair[1]
                    else:
                        rgb_engine = self._ensure_rgb_engine()
                if rgb_engine is not None and patched_list:
                    rgb_logits = None
                    is_trt_rgb = (trt_pair is not None and rgb_engine is trt_pair[1])
                    run_cpu_rgb = not is_trt_rgb
                    if is_trt_rgb:
                        try:
                            rgb_tensor = build_rgb_tensor_from_patches(
                                patched_list, rgb_engine.n_person, rgb_engine.n_hand, rgb_engine.n_ctx, rgb_engine.crop_hw
                            )
                            if rgb_tensor is not None:
                                cand_r = np.asarray(rgb_engine.infer_logits(rgb_tensor), dtype=np.float32).reshape(-1)
                                if cand_r.size != 126 or not np.isfinite(cand_r).all():
                                    raise ActionBackendError("TensorRT RGB returned non-finite or malformed logits")
                                rgb_logits = cand_r
                                rgb_runtime = "tensorrt_gpu"
                        except Exception as error:
                            log.warning("[official126] TensorRT RGB infer failed; falling back to CPU ORT: %s", error)
                            self._trt_mgr.mark_failed(self._trt_key, gen=trt_bundle.gen)
                            rgb_engine = self._ensure_rgb_engine()
                            rgb_logits = None
                            run_cpu_rgb = True
                    if run_cpu_rgb and rgb_logits is None and rgb_engine is not None:
                        rgb_tensor = build_rgb_tensor_from_patches(
                            patched_list, rgb_engine.n_person, rgb_engine.n_hand, rgb_engine.n_ctx, rgb_engine.crop_hw
                        )
                        if rgb_tensor is not None:
                            rgb_logits = rgb_engine.infer_logits(rgb_tensor)
                            rgb_runtime = "onnx_cpu"
                    if rgb_logits is not None:
                        rgb_probs = _softmax_1d(rgb_logits)
                        span_s = float(times[-1] - times[0]) if len(times) > 1 else 0.0
                        obs_fps = (len(times) - 1) / span_s if span_s > 1e-3 else 12.0
                        if self._split_router_cfg is not None:
                            final_probs = fuse_v12_split_router(
                                body_probs, rgb_probs, self._split_router_cfg
                            )
                        elif self.router_cfg is not None and "theta" in self.router_cfg:
                            final_probs = fuse_calibrated_router(
                                body_probs, rgb_probs, self.router_cfg, observation_fps=obs_fps
                            )
                        else:
                            final_probs = (0.75 * body_probs + 0.25 * rgb_probs).astype(np.float32)
                            final_probs /= final_probs.sum()
                        used_rgb = True
            finally:
                if trt_bundle is not None:
                    trt_bundle.release()

        if not np.isfinite(final_probs).all() or float(final_probs.sum()) <= 0.0:
            raise ActionBackendError("segment classifier produced non-finite probabilities")
        # Compute exact in-window usable pose count & unrounded span matching causal_blob(..., 30.0).
        win_cutoff = float(times[-1]) - 30.0
        in_win_times = [float(t) for t in times if float(t) >= win_cutoff]
        obs_count = len(in_win_times)
        obs_span_s = float(in_win_times[-1] - in_win_times[0]) if obs_count >= 2 else 0.0
        raw_best_idx = int(final_probs.argmax())
        raw_is_none = (raw_best_idx == 37)
        raw_none_prob = float(final_probs[37])
        best_idx = raw_best_idx
        none_suppressed = False
        if best_idx == 37 and self._none_min_prob > 0.0:
            real_probs = final_probs.copy()
            real_probs[37] = -1.0
            best_real_idx = int(real_probs.argmax())
            best_real_prob = float(final_probs[best_real_idx])
            confident_none = (
                raw_none_prob >= self._none_min_prob
                and best_real_prob < self._none_max_alt_prob
            )
            # Require >=2 in-window observations and maturity (>= none_min_span_s) BEFORE
            # evaluating confidence relabeling, preserve confident 'none', and require a
            # credible active alternative (>= none_min_alt_prob).
            if (
                not confident_none
                and obs_count >= 2
                and best_real_prob >= self._none_min_alt_prob
                and obs_span_s >= self._none_min_span_s
            ):
                best_idx = best_real_idx
                none_suppressed = True
        best_score = float(final_probs[best_idx])
        if self._score_calibration == "evidence_rank":
            if trigger in ("contended_safety_ske", "contended_safety_mm"):
                best_score = 0.15 + 0.08 * best_score
            elif not used_rgb:
                best_score = 0.18 + 0.08 * min(1.0, obs_count / 20.0) + 0.08 * best_score
            else:
                # Strictly monotonic in real observation evidence (`obs_count`) across ALL
                # multimodal triggers so a premature mid-clip `quiet_confirm` (e.g. 2-5 poses
                # during a 10-container scheduling gap) can NEVER outrank a fuller clip flush.
                ev = min(1.0, float(obs_count) / 60.0) ** 0.55
                trig_bonus = (
                    0.04 if trigger in ("quiet_confirm", "stop_flush")
                    else (0.02 if trigger == "continuous_fallback" else 0.0)
                )
                best_score = 0.28 + 0.58 * ev + trig_bonus + 0.06 * best_score
            best_score = min(0.9999, best_score)
        elif self._score_calibration == "monotonic":
            if trigger in ("contended_safety_ske", "contended_safety_mm"):
                best_score *= 0.25
            elif not used_rgb:
                best_score *= 0.30
            elif trigger in ("live_segment", "live_segment_ske"):
                best_score *= 0.40 + 0.15 * min(1.0, obs_count / 20.0)
            elif trigger == "continuous_fallback":
                best_score *= 0.78 + 0.18 * min(1.0, obs_count / 40.0)
        else:
            if trigger in ("contended_safety_ske", "contended_safety_mm"):
                best_score *= 0.45
            elif trigger in ("live_segment", "live_segment_ske"):
                if len(times) <= 1:
                    best_score *= 0.25
                elif len(times) == 2:
                    best_score *= 0.55
                elif len(times) <= 4:
                    best_score *= 0.80
            elif trigger == "continuous_fallback":
                best_score *= 0.85
        if best_idx == 37 and 0.0 < self._none_score_cap < 1.0:
            best_score = min(best_score, self._none_score_cap)
        min_score = float(getattr(self.action_backend, "min_score", 0.0))
        row = self.labels[best_idx]
        activity = None
        if best_score >= min_score:
            activity = {
                "name": row["activity"],
                "name_zh": row["activity_zh"],
                "official_id": row["official_id"],
                "score": round(best_score, 4),
                "source": "official126-segment-mm" if used_rgb else "official126-segment-ske",
            }

        snap_wh, (_tid, snap_box, snap_score, snap_kp) = snap_obs
        self.last_error = None
        return {
            "activity": activity,
            "boxes": np.asarray([snap_box], dtype=np.float32),
            "scores": np.asarray([snap_score], dtype=np.float32),
            "keypoints": np.asarray([snap_kp], dtype=np.float32),
            "image_wh": snap_wh,
            "primary_track_id": primary_live_id,
            "primary_last_t": primary_last_t,
            "has_live_track_ids": has_live_ids,
            "evidence": {
                "backend": "official126_segment",
                "action_runtime": action_runtime,
                "rgb_runtime": rgb_runtime,
                "trigger": trigger,
                "observations": obs_count,
                "obs_span_s": obs_span_s,
                "rgb_used": used_rgb,
                "best_official_id": row["official_id"],
                "best_score": round(best_score, 4),
                "raw_is_none": raw_is_none,
                "raw_none_score": round(raw_none_prob, 4),
                "none_suppressed": none_suppressed,
            },
        }
