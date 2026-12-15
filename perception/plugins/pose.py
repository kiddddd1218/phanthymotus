#!/usr/bin/env python3
"""
plugins/pose.py — PosePerceptionPlugin: COCO-17 human keypoints + action labels.

Subscribes to an `image/jpeg` topic, runs a prebuilt TensorRT pose engine
through `utils.tensorrt_runtime` (letterbox and decode in
`plugins/vision_runtime.py`, exactly as vop and visual_depth do), and publishes
what each person in frame is doing. Multi-instance, one instance per input
topic.

**Three output topics, not one, and that is the design.** agent-core copies the
*whole* message of a subscribed topic into the event bus as event text
(`agent-core/src/topic_subscriber.py`), so every byte published on the topic
wired to `decision_core` is a byte of LLM context on every frame. 17 keypoints x
3 floats x N people at 5 fps does not fit in that budget, and the skeleton is
useless to a text model anyway — but it is exactly what the dashboard wants to
draw. So the fat payload goes somewhere the LLM does not subscribe:

    {input}/poses                data/json      lean: action + bbox + centre
    {input}/poses/skeleton       sensor/pose2d   full keypoints, for the renderer
    {input}/poses/overlay_img    image/jpeg      skeleton drawn on the frame (opt-in)

A dashboard renderer only ever sees one topic — `detail-panel.js` opens a single
`/ws/bus/{topic}` for the selected port — so an overlay cannot be assembled in
the browser from two of them. Hence the third topic, which costs a draw and a
JPEG encode per frame and is therefore off by default.

The engine loads lazily on the first `start`, like visual_depth: on an 8 GB Orin
already running vop, depth, OCR, ASR and TTS, memory rather than GPU time is the
binding constraint, so an enabled-but-unwired card must cost nothing.

Action labels come from `plugins/pose_action.py` — pure numpy, no second model
and no second inference runtime. That is not a shortcut: a second ONNX Runtime
in this process shares one provider bridge with the first and SIGSEGVs the whole
of perception on jp5.11 (see plugins/kokoro_worker.py).
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import re
import threading
import time
from concurrent.futures import Future, TimeoutError as FutureTimeout
from decimal import Decimal, InvalidOperation
from typing import Optional

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from utils.ros_lifecycle import PoseClipSpin
from utils.runtime_profile import (PoseEngineAdmissionError, log_process_memory, pose_engine_load_slot,
                                   release_idle_heap, trace_enabled)

from plugins.image_input import BadInput, load_image_bytes
from plugins.official_action import OfficialOnnxSessionCache
from plugins.pose_action import (
    ACTION_LABELS_ZH,
    DEFAULT_THRESHOLDS,
    POSTURE_LABELS_ZH,
    SEGMENT_TRACK_CANDIDATES,
    TEMPORAL_ACTIVITIES,
    PoseFrame,
    PoseTracker,
    action_catalogue,
)
from plugins.pose_stgcn import (
    BACKENDS,
    DEFAULT_MIN_SCORE,
    DEFAULT_WINDOW_S,
    action_vocabulary,
    build_backend,
)
from plugins.hand_gesture import (
    DEFAULT_HAND_GESTURES,
    GESTURE_LABELS_ZH,
    classify as classify_hand,
    gesture_catalogue,
)
from plugins.gesture_events import (
    DEFAULT_COOLDOWN_S,
    DEFAULT_GESTURES,
    DEFAULT_HOLD_S,
    DEFAULT_RELEASE_S,
    OPTIONAL_GESTURES,
    GestureEventTracker,
)
from plugins.hand_runtime import (
    DEFAULT_MIN_FOREARM_PX,
    HAND_KEYPOINTS,
    N_HAND_KEYPOINTS,
    DEFAULT_HAND_CONFIDENCE,
    DEFAULT_HAND_HOLD_S,
    HandChannel,
    hands_in_frame,
    merge_keypoints,
    merged_keypoint_names,
    merged_skeleton,
)
from plugins.vision_runtime import COCO_KEYPOINTS, COCO_SKELETON, N_KEYPOINTS

log = logging.getLogger(__name__)

_LOW_LAT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=2,
    durability=DurabilityPolicy.VOLATILE,
)

_PUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)

# Where a topic-less card publishes. Fixed, because with no input topic there is
# nothing to derive it from — same rule as vop's /perception/vop.
DEFAULT_OUTPUT_TOPIC = "/perception/pose"

# Instance key for the topic-less card, mirroring vop's and tts's.
_DEFAULT_INSTANCE = "_default"

# `s` rather than `n`, chosen deliberately: keypoint precision is not a cosmetic
# property here, it is the input to the action rules. A noisy wrist breaks the
# reversal count that distinguishes waving from reaching, and a noisy hip breaks
# the drop ratio that distinguishes a fall from lying down — so the 57.2 → 63.0
# mAP(pose) step buys fewer misjudged actions, not prettier skeletons. Costs
# ~12 MB more resident and ~8 ms more per frame than `n` (see README).
DEFAULT_MODEL = "yolo26s-pose"

KEYPOINT_LEVELS = ("off", "compact", "full")

#: Values that used to mean "on". The channel was briefly a three-way choice
#: — off / keypoints / keypoints-and-names — and that was a distinction only
#: its author could care about: naming a shape is arithmetic on keypoints that
#: have already been computed, so there was never a reason to offer the joints
#: without the names. A card saved while it was offered keeps working, the
#: same way the withdrawn `stgcn` backend is carried onto its replacement.
_HANDS_ON_ALIASES = ("keypoints", "gesture", "on", "true", "yes", "1")

#: Input size of the published hand engine, for `info`. Not configurable: the
#: crop is sized to land the hand on a *fraction* of this, so a mismatched
#: engine moves the hand out of the band it was measured in.
HAND_MODEL = "rtmpose-m-hand5"

# What the card offers. `stgcn` is deliberately NOT here, although
# `build_backend` can still construct it for tests and deliberate experiments.
#
# Offering it would be offering a foot-gun: alone it has no `standing` and no
# `sitting` class, because NTU-60 is built from actions and a motionless person
# is not one — so every stationary person comes back `unknown`. Worse, a static
# clip does not make it abstain: fed 100 identical frames of a real person lying
# on pavement it returns NTU's "play with phone/tablet" at **0.997** with an
# entropy of 0.03. It is not unsure, it is confidently wrong, because "no action"
# is not an answer the label space contains.
#
# Same call as vop's `classes` config, which was removed rather than left
# available-but-broken.
ACTION_BACKENDS = ("hybrid", "rules", "official126")

# Cards saved before `stgcn` was withdrawn. Migrated rather than refused, the
# way plugins/asr.py migrates the removed `kws` trigger mode: a deployed card
# must keep working after an upgrade, and `hybrid` is what its owner wanted
# anyway — the learned labels, plus the postures that backend cannot produce.
WITHDRAWN_BACKENDS = {"stgcn": "hybrid"}

# Below this, a temporal backend is being starved. ST-GCN++ classifies a clip,
# and at 5 fps a 2.5 s window is 13 real frames resampled up to the engine's 48
# — mostly interpolation. The card does not refuse (a thin window still beats
# no actions at all) but it says so in `info`, because a quietly starved model
# looks like a wrong model.
MIN_FPS_FOR_TEMPORAL_BACKEND = 12


def output_topic_for(input_topic: Optional[str]) -> str:
    """The one place the lean output topic is derived from the input.

    vop learnt this the hard way: built in three places, and the third forgot
    the topic-less case and reported publishing to "None/objects".
    """
    return f"{input_topic}/poses" if input_topic else DEFAULT_OUTPUT_TOPIC


def skeleton_topic_for(input_topic: Optional[str]) -> str:
    return f"{output_topic_for(input_topic)}/skeleton"


def overlay_topic_for(input_topic: Optional[str]) -> str:
    return f"{output_topic_for(input_topic)}/overlay_img"


def gesture_topic_for(input_topic: Optional[str]) -> str:
    """Where the sparse gesture transitions go.

    A fourth topic rather than a field on the lean one, because the lean topic
    publishes every frame and this must publish only on a change — see
    plugins/gesture_events.py for why that distinction is the whole point.
    """
    return f"{output_topic_for(input_topic)}/gesture"


def _gesture_whitelist(value) -> tuple:
    """Normalise the configured gesture whitelist.

    A string is accepted as well as a list because the canvas's config forms
    hand back a comma-separated string for an array field, and an unsplit
    string would become a whitelist of one long nonsense label that matches
    nothing — a silently empty gesture stream.
    """
    if value is None or value == "":
        return tuple(DEFAULT_GESTURES) + tuple(DEFAULT_HAND_GESTURES)
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    else:
        items = [str(part).strip() for part in value]
    kept = tuple(item for item in items if item)
    return kept or (tuple(DEFAULT_GESTURES) + tuple(DEFAULT_HAND_GESTURES))


def _hands_enabled(value) -> bool:
    """Is the hand channel on? Accepts the old three-way strings."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in _HANDS_ON_ALIASES


def _keypoint_level(value) -> str:
    text = str(value or "").strip().lower()
    return text if text in KEYPOINT_LEVELS else "off"


def _parse_score_calibration(value) -> str:
    if value is None:
        return "legacy"
    if not isinstance(value, str):
        raise ValueError(f"activity_score_calibration must be 'legacy', 'monotonic', or 'evidence_rank', got {value!r}")
    cal = value.strip().lower() or "legacy"
    if cal not in ("legacy", "monotonic", "evidence_rank"):
        raise ValueError(f"activity_score_calibration must be 'legacy', 'monotonic', or 'evidence_rank', got {value!r}")
    return cal


def _parse_none_score_cap(value) -> float:
    if value is None:
        return 1.0
    if isinstance(value, bool):
        raise ValueError(f"activity_none_score_cap must be finite in [0.0, 1.0], got {value!r}")
    cap = float(value)
    if not math.isfinite(cap) or cap < 0.0 or cap > 1.0:
        raise ValueError(f"activity_none_score_cap must be finite in [0.0, 1.0], got {value!r}")
    return cap


def _compact_keypoints(keypoints: np.ndarray) -> list:
    """[x, y] rounded to whole pixels, for a consumer that wants the pose but
    not three decimal places of it."""
    return [[int(round(float(x))), int(round(float(y)))]
            for x, y, _v in keypoints]


def _full_keypoints(keypoints: np.ndarray) -> list:
    return [[round(float(x), 1), round(float(y), 1), round(float(v), 2)]
            for x, y, v in keypoints]


TOOLS = [
    {
        "name": "pose",
        "type": "processor",
        "multiInstance": True,
        "description": (
            "Human pose and action — COCO-17 keypoints per person plus what they "
            "are doing (standing / sitting / waving / walking / fallen / ...). "
            "Call list_actions for the full label set and what each one means."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start", "stop", "info", "config",
                        "recognize_by_photo", "recognize_by_url",
                        "list_actions",
                    ],
                    "description": "Action to perform",
                },
                "input_topic": {
                    "type": "string",
                    "description": "ROS2 image topic to subscribe (e.g. /hostname/camera/rgb). 可选：不填则卡片以按需模式启动，不订阅摄像头，只服务 recognize_by_photo / recognize_by_url",
                },
                # Same upload mechanism as vop/face: `uploadTo: mcp` posts the
                # file to this service and hands back a path *this* container can
                # open, so no shared mount is needed.
                "image_path": {"type": "string", "format": "file", "accept": "image/*", "uploadTo": "mcp", "description": "图片文件。从卡片上传，或填一个容器可读的路径（如 /uploads/scene.jpg）。常见格式都支持，过大的图会本地缩放"},
                "url": {"type": "string", "description": "图片的 http(s) 地址。下载后本地解码，格式限制同 image_path"},
                "confidence": {"type": "number", "description": "本次识别的人体检测置信度阈值（0-1）。不填则用卡片配置的值"},
            },
            "required": ["action"],
            "x-action-params": {
                "start": {"params": ["input_topic"], "description": "启动。给 input_topic 则持续检测该摄像头话题；不给则以按需模式启动，只服务单张图片"},
                "stop": {"params": [], "description": "Stop detection"},
                "info": {"params": ["input_topic"], "description": "Report state, topics and the action label set"},
                "config": {"params": [], "description": "Update confidence / fps / payload detail / action thresholds"},
                "recognize_by_photo": {
                    "params": ["image_path", "confidence"],
                    "description": "看一张图片里的人在做什么 —— 一次性识别，不需要摄像头也不需要先 start。返回每个人的关键点、画面中的相对位置与姿态标签。注意：挥手、走动、跌倒这类需要时间的动作单张图片判不出来，回复里会列出来",
                },
                "recognize_by_url": {
                    "params": ["url", "confidence"],
                    "description": "同 recognize_by_photo，只是图片来自 http(s)",
                },
                "list_actions": {
                    "params": [],
                    "description": "列出全部动作标签、中文名，以及哪些是「事件」（跌倒）而不是「姿态」。先查这个就知道某个动作问不问得出来",
                },
            },
        },
        "configSchema": {
            # Two rules here, both learned from this card growing to 26 fields
            # of Chinese prose: `title` is the *name* of a setting and
            # `description` is what it does — they were one field, so an
            # explanation of a trade-off became the form's label — and anything
            # only its author would touch is `advanced`, which the config
            # dialog folds away. The reasoning behind each number lives in the
            # code and in perception/README.md, not in a form field.
            "type": "object",
            "properties": {
                # ── everyday ────────────────────────────────────────────────
                "hands": {"type": "boolean", "title": "Hand keypoints and gestures", "description": "21 points per hand, and the shape they make — open palm, fist, pointing, V, OK. Off by default because it loads a second model; naming the shape on top of the points costs nothing. Near range only: calling the robot from across a room is handled by the body gestures below and does not need this.", "default": False, "scope": "instance"},
                "publish_gesture_events": {"type": "boolean", "title": "Send gesture events", "description": "Tell the robot when someone gestures at it. One message when a gesture starts and one when it ends — not every frame.", "default": True, "scope": "instance"},
                "gesture_whitelist": {"type": "array", "items": {"type": "string"}, "title": "Gestures to report", "description": f"Which actions count as gesturing at the robot. Default: {', '.join(DEFAULT_GESTURES + DEFAULT_HAND_GESTURES)}. The last five need `hands: gesture`. Also available: {', '.join(OPTIONAL_GESTURES)}, thumbs_up.", "default": list(DEFAULT_GESTURES + DEFAULT_HAND_GESTURES), "scope": "instance"},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Person detection threshold", "description": "Lower finds more people and more false ones.", "default": 0.4, "scope": "instance"},
                "fps": {"type": "integer", "minimum": 1, "title": "Frames per second", "description": "How often to look. Below 12 the action model gets too few frames to judge movement, and `info` will say so.", "default": 12, "scope": "instance"},
                "max_persons": {"type": "integer", "minimum": 1, "title": "Max people per frame", "description": "Most confident first when there are more.", "default": 5, "scope": "instance"},
                "publish_overlay": {"type": "boolean", "title": "Draw skeleton on the video", "description": "Publishes a second video stream with the skeleton drawn on it. Costs a draw and a JPEG encode per frame, so it is off unless you want to watch or record it.", "default": False, "scope": "instance"},

                # ── advanced: what gets published ───────────────────────────
                "publish_keypoints": {"type": "string", "enum": list(KEYPOINT_LEVELS), "title": "Body keypoints in the agent stream", "description": "The agent's stream is text the model reads every frame, and a skeleton means nothing to it. The dashboard gets the full skeleton on its own topic either way.", "default": "off", "scope": "instance", "advanced": True},
                "publish_hand_keypoints": {"type": "string", "enum": list(KEYPOINT_LEVELS), "title": "Hand keypoints in the agent stream", "description": "Same trade-off as above, for the 42 hand points.", "default": "off", "scope": "instance", "advanced": True},
                "publish_bbox": {"type": "boolean", "title": "Include pixel boxes", "description": "Adds each person's box in pixels to the agent stream.", "default": True, "scope": "instance", "advanced": True},
                "kpt_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Joint visibility threshold", "description": "A joint below this is treated as not seen — neither drawn nor used to judge posture. Better than placing it at a guess.", "default": 0.3, "scope": "instance", "advanced": True},

                # ── advanced: gesture timing ────────────────────────────────
                "gesture_hold_s": {"type": "number", "minimum": 0.0, "title": "Hold before reporting (s)", "description": "An arm on its way past the raised position reads as a raised hand for a moment. This is how long it has to stay.", "default": DEFAULT_HOLD_S, "scope": "instance", "advanced": True},
                "gesture_release_s": {"type": "number", "minimum": 0.0, "title": "Gone before ending (s)", "description": "So one dropped frame does not close and immediately reopen the event.", "default": DEFAULT_RELEASE_S, "scope": "instance", "advanced": True},
                "gesture_cooldown_s": {"type": "number", "minimum": 0.0, "title": "Cooldown per person (s)", "description": "Waving in bursts is one request, not one per burst.", "default": DEFAULT_COOLDOWN_S, "scope": "instance", "advanced": True},
                "gesture_min_score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Gesture score threshold", "description": "Only applies to gestures that come with a score; the geometric ones do not and are never dropped by this.", "default": 0.0, "scope": "instance", "advanced": True},

                # ── advanced: hand channel ──────────────────────────────────
                "hand_interval_s": {"type": "number", "minimum": 0.0, "title": "Hand inference interval (s)", "description": "One hand costs about as much as the whole body pass, so hands run a few times a second rather than every frame. 0 disables the throttle.", "default": 0.25, "scope": "instance", "advanced": True},
                "hand_max_rois": {"type": "integer", "minimum": 1, "title": "Max hands per frame", "description": "Largest hands first — largest means nearest, and a nearer hand is both likelier to be aimed at the robot and the only one fingers can be resolved on.", "default": 2, "scope": "instance", "advanced": True},
                "hand_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Hand detection threshold", "description": "Separate from the person threshold above — they are different detectors. A raised hand is found at any setting; this mostly decides whether a relaxed hand hanging at the side is picked up.", "default": DEFAULT_HAND_CONFIDENCE, "scope": "instance", "advanced": True},
                "hand_hold_s": {"type": "number", "minimum": 0.0, "title": "Keep a hand after losing it (s)", "description": "One frame where the hand is not found is not the hand going away. Without a grace period a single miss erases it until the next inference, which looks like flickering fingers.", "default": DEFAULT_HAND_HOLD_S, "scope": "instance", "advanced": True},
                "hand_min_forearm_px": {"type": "number", "minimum": 1.0, "title": "Minimum forearm (pixels)", "description": "Below this the person is too far for their hands to be readable. Measured in pixels rather than metres because that depends on the camera's lens; tune it on the robot.", "default": DEFAULT_MIN_FOREARM_PX, "scope": "instance", "advanced": True},

                # ── advanced: action recognition ────────────────────────────
                "action_backend": {"type": "string", "enum": list(ACTION_BACKENDS), "title": "Action recognition", "description": "hybrid uses geometry for posture and a trained model for movement. rules uses geometry only and loads no second model — useful for telling a model mistake apart from a geometry mistake.", "default": "hybrid", "scope": "instance", "advanced": True},
                "action_window_s": {"type": "number", "minimum": 0.2, "title": "Movement look-back (s)", "description": "How much recent movement is used to judge waving and walking.", "default": 1.5, "scope": "instance", "advanced": True},
                "activity_interval_s": {"type": "number", "minimum": 0.0, "title": "Action model interval (s)", "description": "The action model judges a clip, so running it every frame re-reads almost the same input. Posture stays frame-rate regardless.", "default": 0.35, "scope": "instance", "advanced": True},
                "label_hold": {"type": "integer", "minimum": 1, "title": "Label stability (frames)", "description": "How many frames a new label must win before it replaces the current one. A label flickering several times a second is worse than a steady wrong one.", "default": 3, "scope": "instance", "advanced": True},
                "action_min_score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Action score threshold", "description": "Falls use a higher bar of their own: a false fall makes the robot drop what it is doing to ask if someone is hurt.", "default": DEFAULT_MIN_SCORE, "scope": "instance", "advanced": True},
                "darvin_candidate": {"type": "string", "enum": ["", "native60_streaming", "official126_streaming"], "title": "Fine-tuned action model", "description": "Select a pinned model package. Native60 requires hybrid; official126 requires the official126 backend.", "default": "", "scope": "instance", "advanced": True},
                "official_action_manifest": {"type": "string", "title": "126-label model manifest", "description": "Local artifact manifest for the official126 backend. Includes exact labels, preprocessing and model hash.", "default": "", "scope": "instance", "advanced": True},
                "official_action_min_score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "126-label score threshold", "description": "Model confidence; zero retains every prediction. Calibration, when provided, comes from the model artifact. Independent of the legacy action and fall thresholds.", "default": 0.0, "scope": "instance", "advanced": True},

                # ── advanced: fall detection, camera-dependent ──────────────
                "fall_drop_ratio": {"type": "number", "minimum": 0.05, "maximum": 1.0, "title": "Fall: hip drop", "description": "How far the hips must drop, as a fraction of standing height. Depends on where the camera is mounted — a lens at 0.4 m and one at 1.2 m measure the same fall differently, so tune this on the robot.", "default": DEFAULT_THRESHOLDS["fall_drop_ratio"], "scope": "instance", "advanced": True},
                "fall_drop_window_s": {"type": "number", "minimum": 0.1, "title": "Fall: drop window (s)", "description": "The drop has to happen within this. Lying down slowly is not a fall.", "default": DEFAULT_THRESHOLDS["fall_drop_window_s"], "scope": "instance", "advanced": True},
                "fall_settle_s": {"type": "number", "minimum": 0.2, "title": "Fall: time on the ground (s)", "description": "How long they must stay down. Bending to pick something up is briefly horizontal too.", "default": DEFAULT_THRESHOLDS["fall_settle_s"], "scope": "instance", "advanced": True},
            },
        },
        "topic_in": [{"format": "image/jpeg", "desc": "camera image input"}],
        "topic_out": [
            {"format": "data/json", "desc": "per-person action labels and positions"},
            {"format": "sensor/pose2d", "desc": "COCO-17 keypoints for the skeleton renderer"},
            {"format": "data/json", "desc": "sparse gesture transitions, one message per change (publish_gesture_events)"},
            {"format": "image/jpeg", "desc": "skeleton drawn on the frame (publish_overlay)"},
        ],
    }
]


# ── ROS2 Node (one per instance/topic) ────────────────────────────────────────

from utils.cv2_compat import load_cv2 as _load_cv2

# How long a run of missing ROS stamps is bridged on the header clock before
# the stream is treated as having genuinely changed time base.
_STAMP_BRIDGE_S = 1.0

# A clip that restarts is admitted on its first frame, whatever the frame-rate
# deadline says — but only when the stamps had not stepped back for this long.
# Stamps that step back all the time (reordered delivery, two publishers on one
# topic) are not restarts worth a frame each, and wait for the deadline.
_ROLLBACK_QUIET_S = 1.0


# A carried action stays on its live track across short detection gaps only.
# Past this, whoever the tracker re-acquires under that id is not known to be
# the person the verdict was about; the label returns with the next verdict.
_CARRY_MAX_GAP_S = 1.5

# Usable frame rates. Any rate in this range is honoured as given, including a
# very slow one. Outside it the interval, or a deadline divided by it, stops
# being an ordinary float: 1e-310 FPS has no representable interval and 1e308
# FPS overflows the deadline arithmetic. No camera sends 1000 FPS.
_MIN_FPS = 1e-6
_MAX_FPS = 1000.0


def _load_configured_cv2():
    """The verified OpenCV module, pinned to one thread (utils/cv2_compat.py).

    Called once, at plugin construction, and the module object is then handed
    to every node, which decodes and crops with it. The pin itself is a setting
    of the OpenCV library, so it also covers helpers that import `cv2` on their
    own; what must never happen is applying it late, from a frame path, to
    whatever `sys.modules` holds by then — that would race another plugin
    already inside `imdecode`.

    A module that imports but cannot decode is refused here rather than at the
    first frame: `load_cv2` falls back to it when the package is half-built and
    the BSP ships no extension to load instead.
    """
    module = _load_cv2(single_thread=True)
    if not (hasattr(module, "imdecode") and hasattr(module, "IMREAD_COLOR")):
        raise ImportError("cv2 imported but is unusable (no imdecode/IMREAD_COLOR)")
    return module


def _finite_fps(val, default: float) -> float:
    """A usable frame rate: `val` when it is one, capped at `_MAX_FPS`;
    `default` when it is unreadable, not finite, or below `_MIN_FPS`."""
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    if not (math.isfinite(f) and f >= _MIN_FPS):
        return float(default)
    return min(f, _MAX_FPS)


def _fps_number(f: float):
    """An integral rate as `int`, which is what `info` and the schema report."""
    f = float(f)
    return int(f) if f.is_integer() else f


def _is_exact_zero(raw) -> bool:
    """Whether `raw` IS zero, as opposed to merely converting to 0.0."""
    if isinstance(raw, str):
        try:
            return Decimal(raw.strip()) == 0
        except (InvalidOperation, ValueError):
            return False
    try:
        return bool(raw == 0)
    except Exception:  # noqa: BLE001 — an exotic numeric type: not provably zero
        return False


def _parse_max_stream_fps(raw) -> float:
    """The per-stream fps ceiling: 0.0 for "no cap", else a rate in
    [_MIN_FPS, _MAX_FPS].

    Absent, None, "", False and an exact zero mean uncapped. Anything else has
    to be a usable rate or this raises — including a value that only rounds to
    zero ("1e-400") or is too small or too large to be a rate at all — because
    a cap that silently turns itself off is worse than none.

    The cap is a sampling rate in capture time: frames are admitted on a grid
    of header stamps, so a clip yields the same frames however its delivery
    jitters or bursts (tests/test_official_integration.py pins this with a
    frozen processing clock). It is not a wall-clock load ceiling — a replay
    faster than real time is admitted at this rate per stamped second.
    """
    if raw is None or raw is False or (isinstance(raw, str) and raw.strip() == ""):
        return 0.0
    if isinstance(raw, bool):
        raise ValueError(f"invalid max_stream_fps: {raw!r}")
    try:
        f = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"invalid max_stream_fps: {raw!r}")
    if f == 0.0:
        if not _is_exact_zero(raw):
            raise ValueError(f"max_stream_fps underflows to zero: {raw!r}")
        return 0.0
    if not (math.isfinite(f) and _MIN_FPS <= f <= _MAX_FPS):
        raise ValueError(
            f"max_stream_fps must be 0 or within [{_MIN_FPS}, {_MAX_FPS}]: {raw!r}")
    return f


class _PoseNode(Node):
    """Per-topic pose inference node."""

    def __init__(self, input_topic: Optional[str], model, confidence: float,
                 fps: float, node_suffix: str, *, classifier: PoseActionClassifier,
                 kpt_confidence: float = 0.3, max_persons: int = 5,
                 publish_keypoints: str = "off", publish_bbox: bool = True,
                 publish_overlay: bool = False, label_hold: int = 3,
                 activity_interval_s: float = 0.35,
                 activity_mode: str = "rolling",
                 activity_segment_pause_s: float = 0.20,
                 activity_first_live_s: float = 0.0,
                 activity_first_live_fallback_s: float = 0.0,
                 activity_min_flush_gap_s: float = 0.0,
                 activity_live_motion_thresh: float = 0.0,
                 activity_suppress_early_none_s: float = 0.0,
                 activity_max_unflushed_s: float = 5.5,
                 activity_skip_stop_flush_if_emitted: bool = False,
                 activity_gpu_cadence: Optional[dict] = None,
                 activity_cpu_first_live_ske: bool = False,
                 activity_suppress_live_none: bool = False,
                 activity_carry_min_span_s: float = 0.0,
                 activity_none_min_span_s: float = 0.0,
                 segment_backend=None,
                 gesture_tracker: Optional[GestureEventTracker] = None,
                 publish_gesture_events: bool = True,
                 hand_channel=None, publish_hand_keypoints: str = "off",
                 hand_gestures=(), cv2_module=None):
        super().__init__(f"pose_{node_suffix}" if node_suffix else "pose")
        # The plugin's verified OpenCV module. The worker decodes with this
        # object and never re-resolves `cv2` (see _load_configured_cv2).
        self._cv2 = cv2_module
        # Topic-less is a supported mode, as in vop and tts: a card driven only
        # by recognize_by_photo has no camera, but still wants somewhere to
        # publish so the canvas shows the flow.
        self._input_topic = input_topic or ''
        self._output_topic = output_topic_for(input_topic)
        self._skeleton_topic = skeleton_topic_for(input_topic)
        self._overlay_topic = overlay_topic_for(input_topic)
        self._gesture_topic = gesture_topic_for(input_topic)
        self._model = model
        self._classifier = classifier
        self._confidence = confidence
        self._kpt_confidence = kpt_confidence
        self._max_persons = max(1, int(max_persons))
        self._fps = _fps_number(_finite_fps(fps, 12.0))
        self._publish_keypoints = _keypoint_level(publish_keypoints)
        self._publish_bbox = bool(publish_bbox)
        self._publish_overlay = bool(publish_overlay)
        # None when `hands` is off, which is also what keeps the second engine
        # unloaded: the channel owns the session.
        self._hand_channel = hand_channel
        self._publish_hand_keypoints = _keypoint_level(publish_hand_keypoints)
        #: Which hand shapes to name, or empty for keypoints only.
        self._hand_gestures = tuple(hand_gestures or ())
        self._frame_interval = 1.0 / self._fps

        self._activity_interval_s = float(activity_interval_s)
        self._activity_mode = str(activity_mode or "rolling")
        self._activity_segment_pause_s = max(0.05, float(activity_segment_pause_s or 0.20))
        self._activity_first_live_s = max(0.0, float(activity_first_live_s or 0.0))
        self._activity_first_live_fallback_s = max(
            self._activity_first_live_s, float(activity_first_live_fallback_s or 0.0)
        )
        self._activity_min_flush_gap_s = max(0.0, float(activity_min_flush_gap_s or 0.0))
        self._activity_live_motion_thresh = max(0.0, float(activity_live_motion_thresh or 0.0))
        self._activity_suppress_early_none_s = max(0.0, float(activity_suppress_early_none_s or 0.0))
        self._activity_max_unflushed_s = max(0.0, float(activity_max_unflushed_s or 0.0))
        self._activity_skip_stop_flush_if_emitted = bool(activity_skip_stop_flush_if_emitted)
        self._activity_gpu_cadence = dict(activity_gpu_cadence) if activity_gpu_cadence else None
        self._activity_cpu_first_live_ske = bool(activity_cpu_first_live_ske)
        self._activity_suppress_live_none = bool(activity_suppress_live_none)
        self._activity_carry_min_span_s = max(0.0, float(activity_carry_min_span_s or 0.0))
        self._activity_none_min_span_s = max(0.0, float(activity_none_min_span_s or 0.0))
        self._segment_backend = segment_backend
        self._segment_count = 0
        self._segment_carry = None
        self._published_in_gen = 0
        self._published_gen = None
        self._pub_lock = threading.Lock()
        self._seg_lock = threading.Lock()
        self._seg_event = threading.Event()
        self._seg_pending = None
        self._seg_busy = False
        self._seg_thread: Optional[threading.Thread] = None
        self._last_primary_track_id: int = 1
        self._last_posture: Optional[str] = None
        self._last_posture_conf: float = 0.0
        self._last_rgb_patch_mono: float = 0.0
        self._rgb_patch_count: int = 0
        if self._segment_backend is not None:
            from plugins.official_segment import SegmentObservationBuffer
            self._segment_buffer = SegmentObservationBuffer(
                quiet_s=self._activity_segment_pause_s,
                max_s=max(30.0, float(classifier.history_s)),
                max_patches=16 if getattr(self._segment_backend, "has_rgb", False) else 0,
                max_ctx_patches=4 if getattr(self._segment_backend, "has_rgb", False) else 0,
                first_live_s=self._activity_first_live_s,
                first_live_fallback_s=self._activity_first_live_fallback_s,
                min_flush_gap_s=self._activity_min_flush_gap_s,
                live_motion_thresh=self._activity_live_motion_thresh,
                skip_stop_flush_if_emitted=self._activity_skip_stop_flush_if_emitted,
                gpu_cadence=self._activity_gpu_cadence,
                cpu_first_live_ske=self._activity_cpu_first_live_ske,
            )
            if getattr(self._segment_backend, "is_gpu_accelerated", False):
                self._segment_buffer.set_gpu_fast_mode(True)
        else:
            self._segment_buffer = None
        self._trace_first_action = trace_enabled()
        # Most recent raw model output, so `info` can show what it actually
        # scored. "The activity field is empty" is otherwise impossible to tell
        # from "the model was never asked" or "nothing cleared the threshold".
        self._last_prediction: dict = {}
        single_official = (self._max_persons == 1
                           and getattr(classifier, "uses_official_taxonomy", False))
        seg_mode = (self._segment_backend is not None)
        self._tracker = PoseTracker(
            history_s=classifier.history_s,
            timeout_s=10.0 if single_official else 1.0,
            centroid_max_travel=0.8 if seg_mode else (4.0 if single_official else 0.8),
            min_conf=kpt_confidence,
            label_hold=label_hold,
            max_centroid_speed=2.5 if seg_mode else None)
        self._live_ref_wh = None
        self._last_live_track_ids: dict = {}

        self._pub = self.create_publisher(String, self._output_topic, _PUB_QOS)
        self._pub_skeleton = self.create_publisher(String, self._skeleton_topic,
                                                   _PUB_QOS)
        # Created only when asked for: an idle publisher is a port the canvas
        # shows as wired and silent, and `publish_overlay` already says why.
        self._pub_overlay = (
            self.create_publisher(CompressedImage, self._overlay_topic, _PUB_QOS)
            if self._publish_overlay else None)

        # Sparse by construction, so its QoS is not the others'. A transition
        # published while a subscriber is momentarily not ready is simply lost
        # under BEST_EFFORT, and unlike a dropped frame there is no next one to
        # make up for it — the stream would then hold an unmatched open for as
        # long as the gesture lasts. RELIABLE costs nothing on a topic that
        # emits a handful of messages a minute.
        self._publish_gesture_events = bool(publish_gesture_events)
        self._gesture_tracker = gesture_tracker
        self._pub_gesture = (
            self.create_publisher(
                String, self._gesture_topic,
                QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                           history=HistoryPolicy.KEEP_LAST, depth=20,
                           durability=DurabilityPolicy.VOLATILE))
            if (self._publish_gesture_events and gesture_tracker is not None)
            else None)
        #: Last few transitions, so `info` can show what fired. An empty
        #: gesture stream is otherwise indistinguishable between "nobody
        #: gestured", "the whitelist excludes it" and "the dwell never elapsed".
        self._recent_gestures: list = []
        self._gesture_count = 0

        self._sub: Optional[object] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._clip_spin: Optional[PoseClipSpin] = None
        self._last_inference_time = 0.0
        self._last_capture_time = None
        self._last_genuine_header_t = None
        self._last_genuine_header_ns = None
        self._last_genuine_header_mono = 0.0
        self._header_step_s = None
        self._header_step_cand = None
        self._last_rollback_mono = 0.0
        self._frames_since_genuine = 0
        self._ingress_stream_gen = 0
        self._ingress_gen_first_mono: dict = {}
        self._next_capture_deadline = None
        self._next_mono_deadline = 0.0
        self._capture_clock = None
        self._processed_capture_time = None
        self._processed_capture_clock = None
        self._processed_stream_gen = 0
        self._detect_count = 0
        self._person_count = 0
        self._last_actions: dict = {}
        self._running = False
        # Serializes start/stop on this node. dispatch() runs on a
        # ThreadingHTTPServer thread and the canvas routinely does
        # config→start→stop→start within seconds; without this two starts can
        # both pass the running check and the second orphans the first's worker.
        # perception/README.md § "Plugin Concurrency".
        self._lifecycle_lock = threading.RLock()
        self._segment_state_lock = threading.Lock()

    @property
    def _last_segment_activity(self):
        carry = getattr(self, "_segment_carry", None)
        return carry[2] if carry is not None else None

    @_last_segment_activity.setter
    def _last_segment_activity(self, value) -> None:
        if value is None:
            self._segment_carry = None
        else:
            prev = getattr(self, "_segment_carry", None)
            c_gen = prev[0] if prev is not None else None
            c_tid = prev[1] if prev is not None else None
            self._segment_carry = (c_gen, c_tid, value)

    def request_stop(self, *, stop_spin: bool = True) -> None:
        """Signal the worker to wind down without taking the lifecycle lock.

        stop() must be able to cancel a start() that is still in progress, so
        the cancellation flag has to be settable while that start holds the lock.
        """
        self._stop_event.set()
        self._seg_event.set()
        if stop_spin and self._clip_spin is not None:
            self._clip_spin.request_stop()

    def wait_stopped(self, timeout, *, wait_spin: bool = True) -> bool:
        """Drain inference and ROS callbacks under one deadline."""
        deadline = None if timeout is None else time.monotonic() + timeout
        if self._worker is not None:
            self._worker.join(timeout)
            if self._worker.is_alive():
                return False
        if self._seg_thread is not None and self._seg_thread.is_alive():
            remaining = None if deadline is None else max(0, deadline - time.monotonic())
            self._seg_thread.join(remaining)
            if self._seg_thread.is_alive():
                return False
        if wait_spin and self._clip_spin is not None:
            remaining = None if deadline is None else max(0, deadline - time.monotonic())
            return self._clip_spin.wait(remaining)
        return True

    def reconfigure_idle(self, merged: dict) -> None:
        """Apply mutable per-clip config knobs before reusing a parked node."""
        with self._lifecycle_lock:
            self._confidence = float(merged["confidence"])
            self._kpt_confidence = float(merged["kpt_confidence"])
            self._max_persons = max(1, int(merged["max_persons"]))
            self._fps = _fps_number(_finite_fps(merged["fps"], 12.0))
            self._frame_interval = 1.0 / self._fps
            self._activity_interval_s = float(merged["activity_interval_s"])
            if hasattr(self._tracker, "_min_conf"):
                self._tracker._min_conf = self._kpt_confidence
            if hasattr(self._tracker, "_label_hold"):
                self._tracker._label_hold = int(merged["label_hold"])

    def _status(self) -> dict:
        return {
            "state": "running" if self._running else "idle",
            "input": self._input_topic,
            "output": self._output_topic,
            "skeleton_output": self._skeleton_topic,
            "overlay_output": self._overlay_topic if self._publish_overlay else None,
            "gesture_output": (self._gesture_topic
                               if self._pub_gesture is not None else None),
            "mode": "stream" if self._input_topic else "on_demand",
            "hands": self._hand_channel is not None,
        }

    def start(self) -> dict:
        with self._lifecycle_lock:
            if self._running:
                return self._status()
            self._stop_event.clear()
            if self._input_topic:
                if self._sub is None:
                    self._sub = self.create_subscription(
                        CompressedImage, self._input_topic, self._image_cb, _LOW_LAT_QOS
                    )
                if self._segment_backend is not None:
                    self._seg_event.clear()
                    with self._seg_lock:
                        self._seg_pending = None
                        self._seg_busy = False
                    self._seg_thread = threading.Thread(
                        target=self._segment_worker, daemon=True,
                        name=f"pose_seg_{self._input_topic}")
                    self._seg_thread.start()
                self._worker = threading.Thread(
                    target=self._inference_worker, daemon=True,
                    name=f"pose_worker_{self._input_topic}")
                self._worker.start()
            # Without a topic there is nothing to subscribe to and no frames to
            # consume, so no worker; the node exists to own the publishers that
            # one-shot results go out on.
            self._running = True
            log.info(f"[pose] started: {self._input_topic or '(no topic, on-demand)'} "
                     f"→ {self._output_topic}")
            return self._status()

    def stop(self, *, stop_spin: bool = True) -> dict:
        """Stop this node's worker. Does NOT touch the subscription.

        Destroying a subscription while the node is still registered with the
        executor races the executor's wait list and kills the spin thread with
        `InvalidHandle`, which takes every subscription in the process with it,
        silently. The plugin retires the ROS entities after this method drains
        the inference worker and any clip-owned executor.
        """
        # Flag first, lock second, so a start() holding the lock sees the flag
        # as soon as it releases rather than this call queueing behind it.
        self.request_stop(stop_spin=stop_spin)
        with self._lifecycle_lock:
            self.wait_stopped(None, wait_spin=stop_spin)
            self._worker = None
            self._seg_thread = None
            with self._seg_lock:
                self._seg_pending = None
                self._seg_busy = False
            self._running = False
            while True:
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    break
            self._tracker.reset()
            seg_buf = getattr(self, "_segment_buffer", None)
            if seg_buf is not None:
                seg_buf.reset()
            self._segment_count = 0
            self._segment_carry = None
            self._live_ref_wh = None
            self._last_live_track_ids = {}
            self._published_in_gen = 0
            self._published_gen = None
            self._last_primary_track_id = 1
            self._last_posture = None
            self._last_posture_conf = 0.0
            self._last_rgb_patch_mono = 0.0
            self._rgb_patch_count = 0
            self._last_inference_time = 0.0
            self._last_capture_time = None
            self._capture_clock = None
            self._processed_capture_time = None
            self._processed_capture_clock = None
            self._detect_count = 0
            self._person_count = 0
            self._last_actions = {}
            self._last_prediction = {}
            self._recent_gestures = []
            self._gesture_count = 0
            self._trace_first_action = trace_enabled()
            self._last_genuine_header_t = None
            self._last_genuine_header_ns = None
            self._last_genuine_header_mono = 0.0
            self._header_step_s = None
            self._header_step_cand = None
            self._last_rollback_mono = 0.0
            self._frames_since_genuine = 0
            self._ingress_stream_gen = 0
            self._ingress_gen_first_mono = {}
            self._processed_stream_gen = 0
            self._next_capture_deadline = None
            self._next_mono_deadline = 0.0
            # Drop gesture state with the tracks it belongs to. Keeping it
            # would mean a restart inherits a held gesture and an armed
            # cooldown from before the stop, so the first real gesture after
            # a restart could be silently suppressed.
            if self._gesture_tracker is not None:
                self._gesture_tracker.reset()
            # Cached hand boxes belong to track ids that will not survive the
            # stop; keeping them would crop the next run at the previous run's
            # hand positions.
            if self._hand_channel is not None:
                self._hand_channel.reset()
            log.info(f"[pose] stopped: {self._input_topic or '(no topic)'}")
            return self._status()

    def _begin_ingress_generation(self, now_mono: float) -> int:
        """Open a new ingress time base, on the callback thread.

        Taken under the segment state lock, which is also the publication lock:
        a verdict of the previous time base either finished publishing before
        this returns or is refused afterwards, never in between. The first
        ingress time is kept for the worker, which reaches this generation only
        after whatever it is still processing and must not start the new clip's
        flush clock from then.
        """
        with self._state_lock_or_new():
            gen = int(getattr(self, "_ingress_stream_gen", 0)) + 1
            self._ingress_stream_gen = gen
            # One entry: only the newest generation can still be reset into.
            self._ingress_gen_first_mono = {gen: float(now_mono)}
        return gen

    def _state_lock_or_new(self):
        """The segment state lock, which is also the publication lock."""
        lock = getattr(self, "_segment_state_lock", None)
        return lock if lock is not None else threading.Lock()

    def _reset_stream_state(self, first_ingress_mono: float = 0.0) -> None:
        """Worker only: forget everything learned on the previous time base."""
        with self._state_lock_or_new():
            self._tracker.reset()
            if self._gesture_tracker is not None:
                self._gesture_tracker.reset()
            if self._hand_channel is not None:
                self._hand_channel.reset()
            seg_buf = getattr(self, "_segment_buffer", None)
            if seg_buf is not None:
                seg_buf.reset(first_ingress_mono=first_ingress_mono)
            self._last_prediction = {}
            self._last_actions = {}
            self._segment_carry = None
            self._live_ref_wh = None
            self._last_live_track_ids = {}
            self._published_in_gen = 0
            self._published_gen = None
            self._last_rgb_patch_mono = 0.0
            self._rgb_patch_count = 0

    def _sync_stream_generation(self) -> int:
        """Worker only: move onto the current ingress generation, return it.

        Run when a packet is dequeued — before decoding, which can fail — and
        whenever a flush is considered, so the retired clip's tracks, carry and
        buffered observations are gone as soon as the worker next runs rather
        than after the new clip's first successful pose inference. The buffer
        restarts from the time the new generation was first seen at ingress.
        """
        with self._state_lock_or_new():
            cur = int(getattr(self, "_ingress_stream_gen", 0))
            first_mono = float(
                (getattr(self, "_ingress_gen_first_mono", None) or {}).get(cur) or 0.0)
        if cur != int(getattr(self, "_processed_stream_gen", 0)):
            self._reset_stream_state(first_mono)
            self._processed_capture_time = None
            self._processed_capture_clock = None
            self._processed_stream_gen = cur
        return cur

    def _drop_carry(self, expected) -> None:
        """Clear the carried action, unless a newer verdict replaced it meanwhile."""
        with self._state_lock_or_new():
            if getattr(self, "_segment_carry", None) is expected:
                self._segment_carry = None

    def _segment_job_stale(self, seg_gen, ingress_gen) -> bool:
        """True once a segment flush no longer describes the live clip.

        Two independent clocks can retire it: the buffer generation (the worker
        reset the segment) and the ingress generation (a rollback was received,
        or a frame on the other capture clock admitted, which the worker has
        not necessarily reached yet).
        """
        seg_buf = getattr(self, "_segment_buffer", None)
        if seg_buf is not None and seg_gen is not None and seg_buf.generation != seg_gen:
            return True
        return (ingress_gen is not None
                and int(ingress_gen) != int(getattr(self, "_ingress_stream_gen", 0)))

    def _image_cb(self, msg: CompressedImage):
        stop_ev = getattr(self, "_stop_event", None)
        if stop_ev is not None and stop_ev.is_set():
            return
        now = time.monotonic()
        seg_buf = getattr(self, "_segment_buffer", None)
        if seg_buf is not None:
            seg_buf.note_ingress(now)
        stamp = getattr(getattr(msg, "header", None), "stamp", None)
        sec, nsec = getattr(stamp, "sec", None), getattr(stamp, "nanosec", None)
        stamped = (type(sec) is int and type(nsec) is int and sec >= 0
                   and 0 <= nsec < 1000000000 and sec + nsec > 0)
        prev_clock = self._capture_clock
        gen_opened = restart_now = False
        if stamped:
            # Genuine stamps are ordered as exact integer nanoseconds. Float
            # seconds cannot: at epoch scale a double resolves ~240 ns, and a
            # replay restart can roll the clock back by less than any epsilon
            # wide enough to absorb that. The comparison is against the last
            # genuine stamp *received*, admitted or not, so a restart that
            # lands behind a throttled frame is still seen.
            hdr_ns = sec * 1000000000 + nsec
            hdr_t = float(sec) + nsec / 1e9
            prev_ns = getattr(self, "_last_genuine_header_ns", None)
            if prev_ns is not None and hdr_ns < prev_ns:
                # A restarted clip. The previous one is retired here, at
                # receipt, not when a frame of the new one is admitted: this
                # frame may be throttled, and on a partly stamped stream every
                # stamped frame can be, so waiting for an admitted one could
                # mean waiting for ever while the old clip keeps publishing.
                # The capture schedule is dropped with it. The new clip's first
                # frame is admitted at once when this is the first step back in
                # `_ROLLBACK_QUIET_S`; otherwise it takes the monotonic deadline
                # below, so stamps that keep stepping back cannot outrun the
                # fps cap by more than that one frame.
                last_rb = getattr(self, "_last_rollback_mono", 0.0)
                restart_now = last_rb <= 0.0 or now - last_rb >= _ROLLBACK_QUIET_S
                self._last_rollback_mono = now
                self._begin_ingress_generation(now)
                gen_opened = True
                self._header_step_s = None
                self._header_step_cand = None
                self._last_capture_time = None
                self._next_capture_deadline = None
            elif prev_ns is not None and hdr_ns > prev_ns:
                # Source cadence: the stamp advance per delivered frame, from
                # genuine stamps only. Unstamped frames in between are counted,
                # never timed, which is what makes it immune to delivery jitter.
                # A sample well above the current cadence is believed only once
                # it repeats: frames lost in transport are not counted, so one
                # gap inflates one sample, and bridging on it would stamp the
                # next frames up to a second into the future.
                span_s = (hdr_ns - prev_ns) / 1e9
                if span_s <= _STAMP_BRIDGE_S:
                    cand = span_s / float(getattr(self, "_frames_since_genuine", 0) + 1)
                    step_s = getattr(self, "_header_step_s", None)
                    last_cand = getattr(self, "_header_step_cand", None)
                    if (step_s is None or cand <= 1.25 * step_s
                            or (last_cand is not None
                                and abs(cand - last_cand) <= 0.25 * last_cand)):
                        self._header_step_s = cand
                    self._header_step_cand = cand
            self._last_genuine_header_ns = hdr_ns
            self._last_genuine_header_t = hdr_t
            self._last_genuine_header_mono = now
            self._frames_since_genuine = 0
            capture_time = hdr_t
            clock = "header"
        else:
            missed = getattr(self, "_frames_since_genuine", 0) + 1
            self._frames_since_genuine = missed
            last_gen_t = getattr(self, "_last_genuine_header_t", None)
            last_gen_m = getattr(self, "_last_genuine_header_mono", 0.0)
            if (
                prev_clock == "header"
                and last_gen_t is not None
                and last_gen_m > 0.0
                and 0.0 <= now - last_gen_m <= _STAMP_BRIDGE_S
            ):
                # An isolated missing stamp stays on the header clock, at the
                # time its place in the source cadence implies. Arrival time is
                # the estimate only until two genuine stamps have fixed the
                # cadence: a delayed delivery would otherwise move the frame
                # across an admission deadline and cost the stream a slot.
                step_s = getattr(self, "_header_step_s", None)
                ahead = (missed * step_s) if step_s is not None else (now - last_gen_m)
                capture_time = last_gen_t + min(max(ahead, 0.0), _STAMP_BRIDGE_S)
                clock = "header"
            else:
                capture_time = now
                clock = "ingress_monotonic"

        prev_m = getattr(self, "_next_mono_deadline", 0.0)
        if self._last_inference_time <= 0.0:
            due_m = 0.0
        elif prev_m > 0.0:
            due_m = min(prev_m, self._last_inference_time + self._frame_interval)
        else:
            due_m = self._last_inference_time + self._frame_interval

        if clock == "header" and prev_clock == "header" and self._last_capture_time is not None:
            due = getattr(self, "_next_capture_deadline", None)
            eff_due = due if due is not None else (self._last_capture_time + self._frame_interval)
            if capture_time < eff_due - 1e-9:
                return
            emit_t = capture_time if capture_time > self._last_capture_time else (self._last_capture_time + 1e-4)
            if due is not None:
                steps = int(math.floor((emit_t - due) / self._frame_interval + 1e-9)) + 1
                next_due = due + max(1, steps) * self._frame_interval
                if next_due <= emit_t + 1e-9:
                    next_due += self._frame_interval
            else:
                next_due = emit_t + self._frame_interval
            self._next_capture_deadline = next_due
        elif clock == "header":
            # First header-clock frame of a time base: the stream's first, a
            # switch from the ingress clock, or the first after a rollback.
            if (prev_clock is not None and not restart_now
                    and due_m > 0.0 and now < due_m - 1e-9):
                return
            emit_t = capture_time
            self._next_capture_deadline = emit_t + self._frame_interval
        else:
            if due_m > 0.0 and now < due_m - 1e-9:
                return
            emit_t = capture_time
            self._next_capture_deadline = None

        # This frame is admitted. A capture-clock switch makes it the first
        # frame of a new time base, opened here at ingress like a rollback is
        # above, so a flush of the previous clip that is still computing cannot
        # publish once the new clip has begun.
        if prev_clock is not None and clock != prev_clock and not gen_opened:
            self._begin_ingress_generation(now)

        next_m = (due_m + self._frame_interval) if due_m > 0.0 else (now + self._frame_interval)
        if next_m <= now + 1e-9:
            next_m = now + self._frame_interval
        self._next_mono_deadline = next_m
        self._last_inference_time = now
        self._last_capture_time, self._capture_clock = emit_t, clock
        cur_sgen = getattr(self, "_ingress_stream_gen", 0)
        if seg_buf is not None:
            queued = (msg.data, emit_t, clock, now, cur_sgen)
        elif cur_sgen > 0:
            queued = (msg.data, emit_t, clock, None, cur_sgen)
        else:
            queued = (msg.data, emit_t, clock)
        # Drop the old frame if the queue is full (no backpressure).
        try:
            self._frame_queue.put_nowait(queued)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(queued)
            except queue.Full:
                pass

    def _next_worker_timeout(self) -> float:
        if self._segment_buffer is not None:
            return self._segment_buffer.next_timeout_s(time.monotonic(), default_s=0.25)
        return 1.0

    def _inference_worker(self):
        while not self._stop_event.is_set():
            try:
                packet = self._frame_queue.get(timeout=self._next_worker_timeout())
            except queue.Empty:
                if self._segment_backend is not None and not self._stop_event.is_set():
                    try:
                        self._maybe_flush_segment(force_on_stop=False, allow_quiet=True)
                    except Exception as error:
                        log.warning(f"[pose] segment idle flush failed: {error}")
                continue
            if self._stop_event.is_set():
                del packet
                break
            try:
                self._process_frame(*packet)
                if self._segment_backend is not None and not self._stop_event.is_set():
                    self._maybe_flush_segment(force_on_stop=False, allow_quiet=False)
            except Exception as e:
                log.error(f"[pose] inference error: {e}", exc_info=True)
            finally:
                del packet
        if self._segment_backend is not None:
            self._seg_event.set()
            if self._seg_thread is not None and self._seg_thread.is_alive():
                self._seg_thread.join()
            try:
                self._maybe_flush_segment(force_on_stop=True)
            except Exception as error:
                log.warning(f"[pose] segment stop flush failed: {error}")

    def _process_frame(self, jpeg_bytes, capture_time, capture_clock, ingress_mono=None, stream_gen=None):
        """Release the decoded frame and outputs before waiting for the next JPEG."""
        cv2 = getattr(self, "_cv2", None)
        if cv2 is None:
            # Only a node built without a plugin (no `cv2_module`) gets here.
            cv2 = self._cv2 = _load_configured_cv2()
        from plugins.vision_runtime import decode_poses

        # A packet belongs to the ingress generation it was admitted in. Once a
        # rollback or clock switch has opened a newer one, this frame is the
        # previous clip's: it must not be tracked, buffered or published, and
        # in particular must not go out carrying that clip's action. Checked
        # on dequeue (which also retires the old clip's state before a decode
        # can fail), after pose inference, and under the publication lock.
        pkt_gen = 0 if stream_gen is None else int(stream_gen)
        if self._sync_stream_generation() != pkt_gen:
            return
        started = time.time()
        frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        t_pose0 = time.perf_counter()
        outputs, meta = self._model.infer(frame)
        boxes, scores, keypoints = decode_poses(outputs, meta, self._confidence)
        pose_ms = (time.perf_counter() - t_pose0) * 1000.0
        if pkt_gen != int(getattr(self, "_ingress_stream_gen", 0)):
            return
        self._accept_capture_time(capture_time, capture_clock, stream_gen=stream_gen,
                                  ingress_mono=ingress_mono)
        persons = self._describe(boxes, scores, keypoints, frame, capture_time)
        if self._segment_buffer is not None:
            is_gpu = bool(getattr(self._segment_backend, "is_gpu_accelerated", False))
            self._segment_buffer.set_gpu_fast_mode(is_gpu)
            rgb_gap_s = (
                float((self._activity_gpu_cadence or {}).get("rgb_interval_s", 0.20))
                if is_gpu else 0.28
            )
            rgb_patch = None
            crop_hw = int(getattr(self._segment_backend, "crop_hw", 0) or 0)
            mono_now = float(ingress_mono if ingress_mono is not None else time.monotonic())
            if crop_hw > 0 and (
                self._rgb_patch_count == 0 or (mono_now - self._last_rgb_patch_mono) >= rgb_gap_s
            ):
                from plugins.official_segment import make_dual_roi_patch
                with_ctx = (self._rgb_patch_count % 3 == 0)
                rgb_patch = make_dual_roi_patch(
                    frame, boxes, scores, keypoints, crop_hw=crop_hw, with_ctx=with_ctx,
                    with_det_idx=True, cv2_module=cv2,
                )
                self._last_rgb_patch_mono = mono_now
                self._rgb_patch_count += 1
            # Every candidate the live tracker associated on this frame, not just
            # the published ones: the segment backend picks its primary among the
            # same best detections and must be able to name its live track.
            live_track_ids = dict(self._last_live_track_ids)
            self._segment_buffer.record_observation(
                capture_time,
                max(mono_now, time.monotonic()),
                boxes,
                scores,
                keypoints,
                frame.shape[:2],
                rgb_patch=rgb_patch,
                pose_ms=pose_ms,
                live_track_ids=live_track_ids,
            )
        with self._state_lock_or_new():
            # Atomic with a rollback arriving on the callback thread: either
            # this frame is out before the new clip opens, or it is not sent.
            if pkt_gen != int(getattr(self, "_ingress_stream_gen", 0)):
                return
            self._publish(persons, frame, started)

    def _maybe_flush_segment(self, *, force_on_stop: bool = False, allow_quiet: bool = True) -> None:
        if self._segment_backend is None or self._segment_buffer is None:
            return
        # The buffer holds the time base this worker last accepted. Once ingress
        # has opened a newer one those observations are the previous clip's:
        # they are dropped here rather than flushed — on stop as well — and
        # every job carries its ingress generation so one already in flight is
        # refused at publish.
        job_gen = self._sync_stream_generation()
        if force_on_stop:
            popped = self._segment_buffer.pop_for_flush_with_gen(
                time.monotonic(),
                max_unflushed_s=self._activity_max_unflushed_s,
                force_on_stop=True,
                allow_quiet=allow_quiet,
            )
            if popped is not None:
                self._run_segment_verdict(popped[0], popped[1], popped[2], popped[3],
                                          ingress_gen=job_gen)
            return
        use_async = self._seg_thread is not None and self._seg_thread.is_alive()
        if use_async:
            with self._seg_lock:
                if self._seg_busy or self._seg_pending is not None:
                    return
        popped = self._segment_buffer.pop_for_flush_with_gen(
            time.monotonic(),
            max_unflushed_s=self._activity_max_unflushed_s,
            force_on_stop=False,
            allow_quiet=allow_quiet,
        )
        if popped is None:
            return
        if use_async:
            with self._seg_lock:
                self._seg_pending = tuple(popped) + (job_gen,)
            self._seg_event.set()
            return
        self._run_segment_verdict(popped[0], popped[1], popped[2], popped[3],
                                  ingress_gen=job_gen)

    def _segment_worker(self) -> None:
        """Background action+RGB worker so CPU ORT never stalls GPU pose ingestion."""
        while True:
            self._seg_event.wait(timeout=0.1)
            with self._seg_lock:
                self._seg_event.clear()
                job = self._seg_pending
                self._seg_pending = None
                if job is None:
                    if self._stop_event.is_set():
                        break
                    continue
                self._seg_busy = True
            try:
                self._run_segment_verdict(
                    job[0], job[1],
                    job[2] if len(job) >= 3 else None,
                    job[3] if len(job) >= 4 else None,
                    ingress_gen=job[4] if len(job) >= 5 else None,
                )
            except Exception as error:
                if self._segment_buffer is not None:
                    self._segment_buffer.note_flush_done(
                        time.monotonic(),
                        published=False,
                        generation=job[2] if len(job) >= 3 else None,
                        trigger=job[1],
                        obs_count=len(job[0]),
                        obs_seq=job[3] if len(job) >= 4 else None,
                    )
                log.warning(f"[pose] async segment verdict failed: {error}")
            finally:
                with self._seg_lock:
                    self._seg_busy = False
                del job

    def _run_segment_verdict(self, records: list, trigger: str, seg_gen=None, obs_seq=None,
                             ingress_gen=None) -> None:
        # Checked three times on purpose: before inference (do not spend a
        # flush on a clip that is already over), after it, and again under the
        # publication lock, which is the only one of the three that is atomic
        # with a rollback arriving on the callback thread.
        if self._segment_job_stale(seg_gen, ingress_gen):
            return
        started = time.perf_counter()
        result = self._segment_backend.recognize_segment(records, trigger=trigger)
        done_mono = time.monotonic()
        infer_ms = round((time.perf_counter() - started) * 1000.0, 2)
        seg_buf = self._segment_buffer
        if self._segment_job_stale(seg_gen, ingress_gen):
            return
        if result is None:
            if seg_buf is not None:
                seg_buf.note_flush_done(
                    done_mono, published=False, generation=seg_gen, trigger=trigger,
                    obs_count=len(records), obs_seq=obs_seq,
                )
            return
        act = result.get("activity") or {}
        ev_raw = result.get("evidence") or {}
        obs_count = int(ev_raw.get("observations", len(records)))
        obs_span_s = float(ev_raw.get("obs_span_s", 0.0) or 0.0)
        if len(records) >= 2:
            legacy_span_s = max(
                float(records[-1][0] - records[0][0]),
                float(records[-1][1] - records[0][1]),
            )
        else:
            legacy_span_s = 0.0
        # Suppress early prefix `'none'` (ID 38) verdicts caused by static standing lead-ins
        # before the actor starts moving. When v12 guards are configured, measure usable pose
        # span strictly (`0.0` if <2 usable poses) and check original `raw_is_none`; when
        # disabled, preserve legacy span and discounted-score checks unchanged.
        is_none = (act.get("official_id") == 38 or act.get("name") == "none")
        orig_is_none = is_none or bool(ev_raw.get("raw_is_none", False))
        raw_none_score = float(ev_raw.get("raw_none_score", act.get("score", 0.0) or 0.0) or 0.0)
        ev_rt = ev_raw.get("action_runtime", "onnx_cpu")
        eff_suppress_s = (
            float((self._activity_gpu_cadence or {}).get("suppress_early_none_s", self._activity_suppress_early_none_s))
            if ev_rt == "tensorrt_gpu"
            else self._activity_suppress_early_none_s
        )
        none_min_span_s = float(getattr(self, "_activity_none_min_span_s", 0.0) or 0.0)
        v12_none_guard = (
            none_min_span_s > 0.0
            or float(getattr(self._segment_backend, "_none_min_prob", 0.0) or 0.0) > 0.0
        )
        if v12_none_guard:
            early_span = obs_span_s if obs_count >= 2 else 0.0
            should_suppress_early_none = (
                eff_suppress_s > 0.0
                and trigger in ("live_segment", "live_segment_ske")
                and orig_is_none
                and early_span < eff_suppress_s
                and ((not is_none) or raw_none_score < 0.90 or early_span < none_min_span_s)
            )
        else:
            should_suppress_early_none = (
                eff_suppress_s > 0.0
                and trigger in ("live_segment", "live_segment_ske")
                and is_none
                and legacy_span_s < eff_suppress_s
                and float(act.get("score", 0.0) or 0.0) < 0.90
            )
        should_suppress_live_none = (
            self._activity_suppress_live_none
            and is_none
            and trigger in ("live_segment", "live_segment_ske", "continuous_fallback")
        )
        if should_suppress_early_none or should_suppress_live_none:
            if seg_buf is not None:
                seg_buf.note_flush_done(
                    done_mono,
                    suppressed_early_none=True,
                    published=False,
                    generation=seg_gen,
                    trigger=trigger,
                    obs_count=len(records),
                    obs_seq=obs_seq,
                )
            return
        wh = result["image_wh"]
        width, height = int(wh[0]), int(wh[1])
        half_w, half_h = max(width / 2.0, 1.0), max(height / 2.0, 1.0)
        evidence = {**result["evidence"], "inference_ms": infer_ms}

        boxes = result["boxes"]
        scores = result["scores"]
        kpts = result["keypoints"]
        persons = []
        has_live_ids = bool(result.get("has_live_track_ids", False))
        live_tid = result.get("primary_track_id")
        if has_live_ids:
            pub_track_id = int(live_tid) if live_tid is not None else 0
            can_carry = (live_tid is not None)
        else:
            pub_track_id = int(self._last_primary_track_id or 1)
            can_carry = True
        if len(boxes) > 0:
            box = boxes[0]
            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            persons.append({
                "id": pub_track_id,
                "score": round(float(scores[0]), 2),
                "box": [float(v) for v in box],
                "keypoints": kpts[0],
                "position": [round((cx - half_w) / half_w, 3),
                             round((cy - half_h) / half_h, 3)],
                "verdict": {
                    "posture": self._last_posture,
                    "posture_confidence": float(self._last_posture_conf or 0.0),
                    "activity": result["activity"],
                    "evidence": evidence,
                },
            })
        with self._state_lock_or_new():
            if self._segment_job_stale(seg_gen, ingress_gen):
                return
            if not can_carry:
                # The winning actor has no live track on its own last frame, so
                # nothing ties a carried action to a person any more. Dropping
                # it is the safe side: the id it was keyed to can belong to
                # whoever the live tracker is following now.
                self._segment_carry = None
            trace_first = self._trace_first_action
            self._publish(persons, emit_gestures=False, publish_skeleton=False, count_frame=False)
            if trace_first and not self._trace_first_action:
                log.info(
                    "[pose] first segment action trigger=%s body=%s rgb=%s "
                    "observations=%d infer_ms=%.1f since_first_obs_ms=%.1f stopping=%s",
                    trigger, ev_rt, ev_raw.get("rgb_runtime", "none"), obs_count, infer_ms,
                    1000.0 * (time.monotonic() - records[0][1]), self._stop_event.is_set(),
                )
            # Update segment state & published count ONLY after ROS publish succeeds for the same generation.
            if seg_buf is not None:
                seg_buf.note_flush_done(
                    done_mono,
                    published=bool(act),
                    generation=seg_gen,
                    trigger=trigger,
                    obs_count=len(records),
                    obs_seq=obs_seq,
                )
            carry_min_s = float(getattr(self, "_activity_carry_min_span_s", 0.0) or 0.0)
            cur_gen = seg_buf.generation if seg_buf is not None else seg_gen
            if getattr(self, "_published_gen", None) != cur_gen:
                self._published_gen = cur_gen
                self._published_in_gen = 0
            if act:
                self._published_in_gen += 1
            if carry_min_s > 0.0:
                # v12 mature carry: measure maturity strictly across in-window usable poses;
                # clear stale carried activity only on a published mature 'none' (preserve carry
                # on score-filtered abstention act={}), carry mature non-'none' (or Flush #2+
                # published verdicts once obs_span_s >= 0.75s so Flush #2+ wins ties).
                if act and obs_count >= 2 and obs_span_s >= carry_min_s:
                    if is_none:
                        self._segment_carry = None
                    elif can_carry:
                        self._segment_carry = (cur_gen, pub_track_id, result.get("activity"))
                elif (
                    act
                    and can_carry
                    and trigger not in ("live_segment", "live_segment_ske")
                    and self._published_in_gen >= 2
                    and not is_none
                    and obs_count >= 2
                    and obs_span_s >= 0.75
                ):
                    self._segment_carry = (cur_gen, pub_track_id, result.get("activity"))
            elif act and can_carry and trigger not in ("live_segment", "live_segment_ske") and not is_none:
                self._segment_carry = (cur_gen, pub_track_id, result.get("activity"))
            self._last_prediction = evidence
            self._segment_count += 1
            self._last_actions = {
                p["id"]: (p["verdict"].get("activity") or {}).get("name")
                         or p["verdict"].get("posture") or "unknown"
                for p in persons
            }

    # ── payload construction ─────────────────────────────────────────────

    def _accept_capture_time(self, timestamp, clock, stream_gen=None, ingress_mono=None):
        """Called by the worker only; reset histories on a replay/clock discontinuity.

        A new clip with increasing timestamps still requires a fresh node/stop.
        Missing/zero ROS stamps use ingress time, which is not video PTS.
        """
        if not math.isfinite(timestamp):
            raise ValueError("nonfinite capture timestamp")
        cur_sgen = 0 if stream_gen is None else int(stream_gen)
        prev_sgen = getattr(self, "_processed_stream_gen", 0)
        gen_changed = cur_sgen != prev_sgen
        if gen_changed or (self._processed_capture_time is not None and (
                clock != self._processed_capture_clock
                or timestamp <= self._processed_capture_time)):
            # The segment's flush clock starts where the new time base began at
            # ingress. This frame is not necessarily its first — the one-slot
            # queue overwrites — and the worker gets here a queue wait plus a
            # pose inference later; starting the clock now would push the first
            # multimodal flush past the end of a two-second clip.
            first_mono = 0.0
            if gen_changed:
                first_mono = float(
                    (getattr(self, "_ingress_gen_first_mono", None) or {}).get(cur_sgen) or 0.0)
            if first_mono <= 0.0 and ingress_mono is not None:
                first_mono = float(ingress_mono)
            self._reset_stream_state(first_mono)
        self._processed_capture_time, self._processed_capture_clock = timestamp, clock
        self._processed_stream_gen = cur_sgen

    def _describe(self, boxes, scores, keypoints, frame, now_wall: float) -> list:
        """Associate, classify, and build one record per person.

        The tracker is fed in confidence order and capped at `max_persons`, so
        the people dropped on a crowded frame are the least certain ones rather
        than whichever happened to be decoded first.

        Segment mode associates up to `SEGMENT_TRACK_CANDIDATES` detections
        even when it publishes one. A person the tracker never sees has no
        track of their own, so the first time they outscore the actor they are
        matched to the actor's — and take the carried action with the id.
        Publication is still limited to `max_persons`.
        """
        order = np.argsort(np.asarray(scores, dtype=np.float32))[::-1]
        seg_mode = self._segment_backend is not None
        order = order[:max(self._max_persons, SEGMENT_TRACK_CANDIDATES) if seg_mode
                      else self._max_persons]
        boxes = [boxes[i] for i in order]
        kept_scores = [float(scores[i]) for i in order]
        kept_keypoints = [keypoints[i] for i in order]

        height, width = frame.shape[:2] if hasattr(frame, "shape") else (0, 0)
        track_boxes, track_keypoints, track_size = boxes, kept_keypoints, (width, height)
        if seg_mode and width > 0 and height > 0:
            # Live association in one coordinate frame, as the segment tracker
            # does: a mid-clip resolution change otherwise looks like a jump of
            # several body heights and re-ids a stationary actor. Tracker input
            # only — what is published stays in source-frame pixels.
            ref_wh = self._live_ref_wh
            if ref_wh is None:
                self._live_ref_wh = (int(width), int(height))
            elif ref_wh != (int(width), int(height)):
                sx, sy = ref_wh[0] / float(width), ref_wh[1] / float(height)
                track_boxes = [[float(b[0]) * sx, float(b[1]) * sy,
                                float(b[2]) * sx, float(b[3]) * sy] for b in boxes]
                track_keypoints = []
                for kp in kept_keypoints:
                    scaled = np.array(kp, dtype=np.float32, copy=True)
                    scaled[..., 0] *= sx
                    scaled[..., 1] *= sy
                    track_keypoints.append(scaled)
                track_size = ref_wh
        # The tracker's clock is the frame's, not the wall's: every temporal
        # threshold in pose_action is in seconds of video. The frame size goes
        # with it because a learned backend normalises the skeleton by the
        # frame, and cannot derive that from the keypoints.
        tracks = self._tracker.update(track_boxes, track_keypoints, now_wall,
                                      image_size=track_size)
        if seg_mode:
            self._last_live_track_ids = {
                int(det): int(track.id) for det, track in zip(order, tracks)}
        half_w, half_h = max(width / 2.0, 1.0), max(height / 2.0, 1.0)

        persons = []
        published = list(zip(order, tracks, boxes, kept_scores, kept_keypoints))
        for det_orig, track, box, score, kpts in published[:self._max_persons]:
            # The learned backend is throttled, the geometry is not. Its
            # window is 2.5 s, so two runs one frame apart share 97% of their
            # input and cost 20 ms each; measured on Orin 6 with three people,
            # re-running it every frame put the card at 98.9 ms per frame —
            # a 10 fps ceiling on a 12 fps stream. The geometry beside it costs
            # 0.68 ms and does run every frame, so posture stays frame-rate.
            #
            # Staggered by track id so two people do not both pay on the same
            # frame, which would show up as a periodic stutter rather than as a
            # higher average.
            due = (now_wall - track.activity_t) >= self._activity_interval_s
            if self._activity_interval_s > 0 and not due:
                stagger = (track.id % 3) * self._activity_interval_s / 3.0
                due = (now_wall - track.activity_t) >= (
                    self._activity_interval_s + stagger)
            if self._segment_backend is not None:
                due = False
            verdict = dict(self._classifier.classify(
                list(track.history), want_activity=due))
            if due:
                track.activity = verdict.get("activity")
                track.activity_t = now_wall
                self._last_prediction = verdict.get("evidence") or {}
            elif self._segment_backend is None and track.activity is not None:
                verdict["activity"] = track.activity
            if self._segment_backend is not None:
                carry = getattr(self, "_segment_carry", None)
                if carry is not None:
                    c_gen, c_tid, c_act = carry
                    seg_buf = getattr(self, "_segment_buffer", None)
                    if seg_buf is not None and c_gen is not None and seg_buf.generation != c_gen:
                        self._drop_carry(carry)
                        verdict["activity"] = None
                    elif c_tid is None:
                        verdict["activity"] = c_act
                    elif int(track.id) != int(c_tid):
                        verdict["activity"] = None
                    elif (len(track.history) < 2
                          or now_wall - track.history[-2].t > max(
                              _CARRY_MAX_GAP_S, 3.0 * getattr(self, "_frame_interval", 0.0))):
                        # The id is back after a gap the tracker bridged on
                        # position alone (its timeout here is 10 s). That is
                        # not evidence it is the same person, so the action is
                        # withheld until a verdict says so again. A stream
                        # slower than the limit is not a gap: three of its own
                        # frame intervals count as one.
                        self._drop_carry(carry)
                        verdict["activity"] = None
                    else:
                        verdict["activity"] = c_act
                else:
                    verdict["activity"] = None
            # Hysteresis, per person, per channel. Every threshold here is a
            # cliff and at the boundaries the raw answer flips on every frame —
            # a label alternating twelve times a second is worse than a stable
            # wrong one, because nothing downstream can act on it. The two
            # channels are stabilised independently: a posture settling must not
            # hold back an activity, or vice versa.
            posture, pending = track.posture_stabiliser.update(
                verdict.get("posture") or "unknown")
            if posture != (verdict.get("posture") or "unknown"):
                verdict["evidence"] = {**(verdict.get("evidence") or {}),
                                       "raw_posture": verdict.get("posture")}
                verdict["posture"] = None if posture == "unknown" else posture
                verdict["posture_confidence"] = 0.0
            if pending:
                verdict["evidence"] = {**(verdict.get("evidence") or {}),
                                       "pending_posture": pending}

            activity = verdict.get("activity")
            absence = "<no_activity>" if getattr(self._classifier, "uses_official_taxonomy", False) else "none"
            name, _ = track.activity_stabiliser.update(
                activity["name"] if activity else absence)
            if activity and name != activity["name"]:
                verdict["evidence"] = {**(verdict.get("evidence") or {}),
                                       "raw_activity": activity["name"]}
                verdict["activity"] = None
            elif not activity and name != absence:
                # The stabiliser is still holding the previous activity; do not
                # resurrect it with a stale score, just say nothing this frame.
                pass

            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            persons.append({
                "track": track,
                "id": track.id,
                "det_index": int(det_orig),
                "score": round(score, 2),
                "box": [float(v) for v in box],
                "keypoints": kpts,
                "position": [round((cx - half_w) / half_w, 3),
                             round((cy - half_h) / half_h, 3)],
                "verdict": verdict,
            })
        # Hands last, and over the whole frame rather than inside the loop:
        # the channel spends its budget on the largest hands in frame, which it
        # cannot decide one person at a time.
        if self._hand_channel is not None:
            try:
                self._hand_channel.update(persons, frame, now_wall)
            except Exception as error:  # noqa: BLE001 — never lose the bodies
                log.warning(f"[pose] hand channel failed: {error}")

        if self._hand_channel is not None and self._hand_gestures:
            for person in persons:
                name_hand_shapes(person, self._hand_gestures)

        if persons:
            self._last_primary_track_id = int(persons[0]["id"])
            self._last_posture = persons[0]["verdict"].get("posture")
            self._last_posture_conf = float(persons[0]["verdict"].get("posture_confidence", 0.0) or 0.0)
        self._last_actions = {
            p["id"]: (p["verdict"].get("activity") or {}).get("name")
                     or p["verdict"].get("posture") or "unknown"
            for p in persons
        }
        return persons

    def _lean_record(self, person: dict) -> dict:
        """Two channels, because two different questions are answered.

        `posture` is the shape the body is in — a state, readable from one
        frame, and everybody has one. `activity` is what they are doing — a
        process, needs motion, and may legitimately be absent. Neither is
        derived from the other and there is no third field flattening them: a
        single `action` picked by priority across both put `standing` and
        `reading` in one slot whose vocabulary was the union of everything, and
        a consumer could not rely on it coming from a known set.
        """
        verdict = person["verdict"]
        record = {
            "id": person["id"],
            "position": person["position"],
            "posture": verdict.get("posture"),
            "posture_confidence": verdict.get("posture_confidence", 0.0),
        }
        activity = verdict.get("activity")
        if verdict.get("backend_error"):
            record["activity_error"] = (verdict.get("evidence") or {}).get("reason", "action backend failure")
        if activity:
            record["activity"] = activity["name"]
            record["activity_zh"] = activity["name_zh"]
            record["activity_score"] = activity["score"]
        if verdict.get("point_direction"):
            record["point_direction"] = verdict["point_direction"]
        # Evidence rides along only for the one activity a robot acts on:
        # "they fell" without the numbers behind it is not something an operator
        # can check.
        if activity and activity["name"] == "falling down":
            record["evidence"] = verdict.get("evidence", {})
        if self._publish_bbox:
            record["bbox"] = [round(v, 1) for v in person["box"]]
        if self._publish_keypoints == "compact":
            record["keypoints"] = _compact_keypoints(person["keypoints"])
        elif self._publish_keypoints == "full":
            record["keypoints"] = _full_keypoints(person["keypoints"])
        if self._hand_channel is not None:
            hands = person.get("hands") or {}
            # *Which* hands were resolvable is cheap and is the part a text
            # model can act on; the 42 coordinates are not, and ride on the
            # skeleton topic instead.
            record["hands_seen"] = sorted(side for side, value in hands.items()
                                          if value is not None)
            named = {side: name for side, name
                     in (person.get("hand_gestures") or {}).items() if name}
            if named:
                record["hand_gestures"] = named
            if self._publish_hand_keypoints != "off":
                detail = (_compact_keypoints
                          if self._publish_hand_keypoints == "compact"
                          else _full_keypoints)
                record["hand_keypoints"] = {
                    side: detail(value) for side, value in hands.items()
                    if value is not None}
        return record

    def _skeleton_record(self, person: dict) -> dict:
        verdict = person["verdict"]
        return {
            "id": person["id"],
            "score": person["score"],
            "bbox": [round(v, 1) for v in person["box"]],
            "posture": verdict.get("posture"),
            "activity": (verdict["activity"]["name"]
                         if verdict.get("activity") else None),
            "keypoints": _full_keypoints(self._payload_keypoints(person)),
        }

    def _payload_keypoints(self, person: dict):
        """Body keypoints, with both hands appended when the channel is on.

        Appended and never interleaved: pose2d.js keeps its own copy of the
        COCO bone table and any already-wired consumer indexes the first 17.
        See hand_runtime.merge_keypoints.
        """
        if self._hand_channel is None:
            return person["keypoints"]
        hands = person.get("hands") or {}
        return merge_keypoints(person["keypoints"], hands.get("left"),
                               hands.get("right"))

    def publish_persons(self, persons: list, frame=None,
                        started: Optional[float] = None) -> None:
        """Publish one frame's worth of results from a one-shot photo action.

        Gesture transitions are deliberately NOT emitted here. Every threshold
        in the gesture tracker is a duration over consecutive frames, and a
        photo is one frame with made-up track ids — feeding it in would either
        emit nothing (and pollute the tracker's state with ids that belong to
        no track) or, with a zero dwell configured, announce a gesture from a
        still image that cannot support one.
        """
        self._publish(persons, frame, started, emit_gestures=False)

    def _publish(self, persons: list, frame=None,
                 started: Optional[float] = None, *,
                 emit_gestures: bool = True,
                 publish_skeleton: bool = True,
                 count_frame: bool = True) -> None:
        if count_frame:
            self._detect_count += 1
        self._person_count = len(persons)
        payload = {
            "timestamp": time.time(),
            "count": len(persons),
            "persons": [self._lean_record(p) for p in persons],
        }
        if started is not None:
            # Measured from the start of processing this frame, not its arrival:
            # queue wait is a function of the fps cap, not of how long inference
            # takes, and mixing them makes the number unreadable. Same as vop.
            payload["latency_ms"] = int((time.time() - started) * 1000)
        message = String()
        message.data = json.dumps(payload, ensure_ascii=False)
        with self._pub_lock:
            self._pub.publish(message)
        if self._trace_first_action and any(row.get("activity") for row in payload["persons"]):
            self._trace_first_action = False
            log_process_memory(log, "first_action_published")

        if publish_skeleton:
            height, width = ((frame.shape[0], frame.shape[1])
                             if frame is not None and hasattr(frame, "shape")
                             else (0, 0))
            skeleton = {
                "timestamp": payload["timestamp"],
                "count": len(persons),
                # The renderer has no other way to know what the coordinates are
                # relative to — keypoints are in source-frame pixels.
                "image_size": [int(width), int(height)],
                # The payload describes its own layout, which is what lets the
                # renderer draw 59 keypoints with no frontend change at all —
                # pose2d.js already prefers a payload-carried table over its copy.
                "keypoint_names": (merged_keypoint_names(COCO_KEYPOINTS)
                                   if self._hand_channel is not None
                                   else list(COCO_KEYPOINTS)),
                "skeleton": (merged_skeleton(COCO_SKELETON, N_KEYPOINTS)
                             if self._hand_channel is not None
                             else [list(edge) for edge in COCO_SKELETON]),
                "persons": [self._skeleton_record(p) for p in persons],
            }
            skeleton_message = String()
            skeleton_message.data = json.dumps(skeleton, ensure_ascii=False)
            self._pub_skeleton.publish(skeleton_message)

        if emit_gestures:
            self._publish_gesture_events_for(persons, payload["timestamp"])

        if self._pub_overlay is not None and frame is not None:
            self._publish_overlay_frame(persons, frame)

    def _publish_gesture_events_for(self, persons: list, now: float) -> None:
        """Emit whatever transitions this frame caused, if anything.

        The tracker is advanced even when there is no publisher, so that
        turning the topic on mid-run does not inherit a stale state machine
        that believes a gesture from minutes ago is still being held.
        """
        if self._gesture_tracker is None:
            return
        try:
            events = self._gesture_tracker.update(persons, now)
        except Exception as error:  # noqa: BLE001 — never lose the real result
            log.warning(f"[pose] gesture tracking failed: {error}")
            return
        for event in events:
            self._gesture_count += 1
            self._recent_gestures.append(event)
            if self._pub_gesture is None:
                continue
            message = String()
            message.data = json.dumps(event, ensure_ascii=False)
            self._pub_gesture.publish(message)
            log.info("[pose] gesture %s: %s track=%s",
                     event.get("event"), event.get("gesture"),
                     event.get("track"))
        del self._recent_gestures[:-10]

    def _publish_overlay_frame(self, persons: list, frame) -> None:
        try:
            import cv2

            canvas = frame.copy()
            draw_skeleton(canvas, persons, self._kpt_confidence,
                          with_hands=self._hand_channel is not None)
            ok, buffer = cv2.imencode(".jpg", canvas,
                                      [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return
            message = CompressedImage()
            message.header.stamp = self.get_clock().now().to_msg()
            message.format = "jpeg"
            message.data = buffer.tobytes()
            self._pub_overlay.publish(message)
        except Exception as error:  # noqa: BLE001 — never lose the real result
            log.warning(f"[pose] overlay publish failed: {error}")


# Colour per track id, so two people keep two colours between frames. BGR,
# because this is drawn with cv2.
_TRACK_COLOURS = (
    (255, 176, 77), (119, 215, 125), (120, 120, 240), (220, 190, 110),
    (200, 130, 220), (110, 210, 220),
)
_ALERT_COLOUR = (87, 119, 215)      # var(--orange) in BGR

#: Labels drawn in the alert colour. Same set the web renderer uses, and the
#: same reason: somebody on the floor is worth looking at whether or not
#: anything called it a fall.
_ALERT_LABELS = ("falling down", "lying")


def is_alerting(verdict: dict) -> bool:
    """Is this person on the ground?

    Decided from the channels, never from `overlay_label`'s output: that is a
    compound string once both channels are present ("lying | falling down"), so
    testing it for membership in a label set silently stops matching.
    """
    activity = verdict.get("activity")
    if isinstance(activity, dict):
        activity = activity.get("name")
    return verdict.get("posture") in _ALERT_LABELS or activity in _ALERT_LABELS


def overlay_label(verdict: dict, hand_gestures: Optional[dict] = None) -> str:
    """The one line drawn over a person.

    Both channels when both are there — `upright | hand waving` — because they
    answer different questions and showing only one hides the other. Posture
    first: it is the thing that is always available, so the label does not
    change shape when an activity comes and goes.

    This read `verdict["action"]` until that field was removed, and then
    silently labelled everybody `unknown`: the drawing tests passed because they
    fed a hand-built verdict that still had the old key, which is exactly how a
    renderer keeps drawing after its data has moved.
    """
    activity = verdict.get("activity")
    if isinstance(activity, dict):
        activity = activity.get("name")
    posture = verdict.get("posture")
    parts = [p for p in (posture, activity) if p]
    # The hand shape goes on the end rather than replacing anything: it is a
    # third channel, not a better answer to the same question. Which hand is
    # named because an overlay is looked at to check a judgement, and "ok" on
    # the wrong hand is the kind of thing only the side makes visible.
    for side in ("left", "right"):
        name = (hand_gestures or {}).get(side)
        if name:
            parts.append(f"{side[0]}:{name}")
    # ASCII only. cv2.putText draws with a Hershey font, which has no glyph
    # for anything outside ASCII — the middle dot this used to join on came
    # out as "??" in every overlay that had both a posture and an activity,
    # and had done since the separator was introduced. Nothing logged it,
    # because nothing was wrong anywhere except on the picture.
    return " | ".join(parts) if parts else "unknown"


def draw_skeleton(canvas, persons: list, kpt_confidence: float,
                  skeleton=None, with_hands: bool = False) -> None:
    """Draw bones, joints and the action label onto a BGR frame, in place.

    A joint below `kpt_confidence` is skipped rather than drawn: the engine
    emits a coordinate for every joint whether it saw it or not, so drawing
    them all puts a limb through whatever (0, 0) happens to be. That gate is
    also what lets a hand that was not read be *appended* as zeros rather than
    omitted — it simply does not draw.

    `with_hands` makes this draw the 59-joint skeleton instead of the body's
    17, using the same merged bone table the dashboard renderer is handed. The
    overlay had to be told separately because it builds its picture here
    rather than from the published payload, so it kept drawing 17 joints long
    after the topic carried 59.
    """
    import cv2

    if skeleton is None:
        skeleton = (merged_skeleton(COCO_SKELETON, N_KEYPOINTS) if with_hands
                    else COCO_SKELETON)
    for person in persons:
        points = person["keypoints"]
        if with_hands:
            hands = person.get("hands") or {}
            points = merge_keypoints(points, hands.get("left"),
                                     hands.get("right"))
        keypoints = np.asarray(points, dtype=np.float32)
        verdict = person.get("verdict") or {}
        label = overlay_label(verdict, person.get("hand_gestures"))
        colour = (_ALERT_COLOUR if is_alerting(verdict)
                  else _TRACK_COLOURS[int(person.get("id", 0)) % len(_TRACK_COLOURS)])
        visible = keypoints[:, 2] >= kpt_confidence
        for a, b in skeleton:
            if a < len(visible) and b < len(visible) and visible[a] and visible[b]:
                cv2.line(canvas,
                         (int(keypoints[a, 0]), int(keypoints[a, 1])),
                         (int(keypoints[b, 0]), int(keypoints[b, 1])),
                         colour, 2, cv2.LINE_AA)
        for index in range(len(visible)):
            if not visible[index]:
                continue
            # Hand joints are drawn smaller: there are 21 of them inside a
            # span the body uses two or three for, and at body-joint size they
            # merge into one blob exactly where the detail is.
            radius = 3 if index < N_KEYPOINTS else 2
            cv2.circle(canvas, (int(keypoints[index, 0]),
                                int(keypoints[index, 1])), radius, colour, -1,
                       cv2.LINE_AA)
        box = person.get("box") or person.get("bbox")
        if box:
            cv2.putText(canvas, f"#{person.get('id', '?')} {label}",
                        (int(box[0]), max(int(box[1]) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)


def name_hand_shapes(person: dict, allowed) -> dict:
    """Name the shape of each of a person's hands, in place.

    A free function because both paths need it and only one of them is a
    streaming node: the photo actions were left out of the keypoint wiring
    once already, and a card that reports 21 joints with no name while
    `hands: gesture` is set looks broken rather than unimplemented.
    """
    shapes, evidence = {}, {}
    for side, points in (person.get("hands") or {}).items():
        if points is None:
            continue
        verdict = classify_hand(points, allowed=allowed)
        shapes[side] = verdict.get("gesture")
        if verdict.get("gesture"):
            evidence[side] = verdict.get("evidence")
        if verdict.get("point_direction"):
            # The finger beats the forearm at saying where somebody is
            # pointing, so it replaces the body channel's guess rather than
            # sitting beside it.
            verdict_out = person.setdefault("verdict", {})
            verdict_out["point_direction"] = verdict["point_direction"]
            verdict_out["point_vector"] = verdict.get("point_vector")
    if shapes:
        person["hand_gestures"] = shapes
        person["hand_gesture_evidence"] = evidence
    return shapes


# ── Plugin class ──────────────────────────────────────────────────────────────

# Config keys that belong to the action rules rather than to the detector.
_THRESHOLD_KEYS = ("kpt_confidence", "fall_drop_ratio", "fall_drop_window_s",
                   "fall_settle_s")


class PosePerceptionPlugin:
    PREFIX = "pose"

    def __init__(self, plugin_cfg: dict, namespace: str, executor):
        # First, and allowed to raise: OpenCV is resolved and pinned to one
        # thread before this plugin can start a worker, and a broken install
        # fails construction (main.py logs it, or aborts under `pose_only`)
        # instead of surfacing on the first frame of a clip.
        self._cv2 = _load_configured_cv2()
        self._namespace = namespace
        self._executor = executor
        # Kept whole for the image-source helpers, which read image_roots and
        # max_image_bytes straight from it (plugins/image_input.py).
        self._plugin_cfg = dict(plugin_cfg or {})
        self._confidence = float(plugin_cfg.get("confidence", 0.4))
        self._fps = _fps_number(_finite_fps(plugin_cfg.get("fps", 12), 12.0))
        # Hard ceiling on every instance's fps, including one requested through
        # `config`. Absent or 0 means uncapped; anything else must be a usable
        # rate or construction fails — a cap that silently turns itself off is
        # worse than no cap, because the config still says it is there.
        self._max_stream_fps = _parse_max_stream_fps(plugin_cfg.get("max_stream_fps", 0.0))
        self._kpt_confidence = float(
            plugin_cfg.get("kpt_confidence", DEFAULT_THRESHOLDS["kpt_confidence"]))
        self._max_persons = int(plugin_cfg.get("max_persons", 5))
        self._publish_keypoints = _keypoint_level(plugin_cfg.get("publish_keypoints"))
        self._publish_bbox = bool(plugin_cfg.get("publish_bbox", True))
        self._publish_overlay = bool(plugin_cfg.get("publish_overlay", False))
        self._publish_gesture_events = bool(
            plugin_cfg.get("publish_gesture_events", True))
        self._gesture_whitelist = _gesture_whitelist(
            plugin_cfg.get("gesture_whitelist"))
        self._gesture_hold_s = float(plugin_cfg.get("gesture_hold_s",
                                                    DEFAULT_HOLD_S))
        self._gesture_release_s = float(plugin_cfg.get("gesture_release_s",
                                                       DEFAULT_RELEASE_S))
        self._gesture_cooldown_s = float(plugin_cfg.get("gesture_cooldown_s",
                                                        DEFAULT_COOLDOWN_S))
        self._gesture_min_score = float(plugin_cfg.get("gesture_min_score", 0.0))
        self._hands = _hands_enabled(plugin_cfg.get("hands"))
        self._hand_interval_s = float(plugin_cfg.get("hand_interval_s", 0.25))
        self._hand_max_rois = int(plugin_cfg.get("hand_max_rois", 2))
        self._hand_min_forearm_px = float(
            plugin_cfg.get("hand_min_forearm_px", DEFAULT_MIN_FOREARM_PX))
        self._hand_hold_s = float(plugin_cfg.get("hand_hold_s",
                                                 DEFAULT_HAND_HOLD_S))
        self._hand_confidence = float(plugin_cfg.get("hand_confidence",
                                                     DEFAULT_HAND_CONFIDENCE))
        self._publish_hand_keypoints = _keypoint_level(
            plugin_cfg.get("publish_hand_keypoints"))
        self._action_window_s = float(plugin_cfg.get("action_window_s", 1.5))
        self._backend_migrated: Optional[str] = None
        self._action_backend = self._migrate_backend(
            str(plugin_cfg.get("action_backend", "hybrid")))
        self._action_min_score = float(
            plugin_cfg.get("action_min_score", DEFAULT_MIN_SCORE))
        self._darvin_candidate = str(plugin_cfg.get("darvin_candidate", ""))
        self._official_action_manifest = str(plugin_cfg.get("official_action_manifest", ""))
        self._official_action_min_score = float(plugin_cfg.get("official_action_min_score", 0.0))
        self._label_hold = int(plugin_cfg.get("label_hold", 3))
        self._activity_interval_s = float(
            plugin_cfg.get("activity_interval_s", 0.35))
        self._activity_mode = str(os.environ.get("POSE_ACTIVITY_MODE")
                                  or plugin_cfg.get("activity_mode", "rolling"))
        self._activity_segment_pause_s = max(0.05, float(
            plugin_cfg.get("activity_segment_pause_s", 0.20) or 0.20))
        self._activity_first_live_s = max(0.0, float(
            plugin_cfg.get("activity_first_live_s", 0.0) or 0.0))
        self._activity_first_live_fallback_s = max(
            self._activity_first_live_s,
            float(plugin_cfg.get("activity_first_live_fallback_s", 0.0) or 0.0),
        )
        self._activity_min_flush_gap_s = max(0.0, float(
            plugin_cfg.get("activity_min_flush_gap_s", 0.0) or 0.0))
        self._activity_live_motion_thresh = max(0.0, float(
            plugin_cfg.get("activity_live_motion_thresh", 0.0) or 0.0))
        self._activity_suppress_early_none_s = max(0.0, float(
            plugin_cfg.get("activity_suppress_early_none_s", 0.0) or 0.0))
        self._activity_max_unflushed_s = max(0.0, float(
            plugin_cfg.get("activity_max_unflushed_s", 5.5) or 0.0))
        self._activity_skip_stop_flush_if_emitted = bool(
            plugin_cfg.get("activity_skip_stop_flush_if_emitted", False))
        self._activity_cpu_first_live_ske = bool(
            plugin_cfg.get("activity_cpu_first_live_ske", False))
        self._activity_score_calibration = _parse_score_calibration(
            plugin_cfg.get("activity_score_calibration", "legacy"))
        self._activity_suppress_live_none = bool(
            plugin_cfg.get("activity_suppress_live_none", False))
        self._activity_none_score_cap = _parse_none_score_cap(
            plugin_cfg["activity_none_score_cap"] if "activity_none_score_cap" in plugin_cfg else 1.0)
        self._activity_carry_min_span_s = max(0.0, float(
            plugin_cfg.get("activity_carry_min_span_s", 0.0) or 0.0))
        self._activity_none_min_prob = max(0.0, float(
            plugin_cfg.get("activity_none_min_prob", 0.0) or 0.0))
        self._activity_none_max_alt_prob = max(0.0, float(
            plugin_cfg["activity_none_max_alt_prob"] if "activity_none_max_alt_prob" in plugin_cfg else 1.0))
        self._activity_none_min_alt_prob = max(0.0, float(
            plugin_cfg.get("activity_none_min_alt_prob", 0.0) or 0.0))
        self._activity_none_min_span_s = max(0.0, float(
            plugin_cfg.get("activity_none_min_span_s", 0.0) or 0.0))
        self._activity_use_tensorrt = bool(
            plugin_cfg.get("activity_use_tensorrt", False))
        self._shared_action_rpc = bool(
            plugin_cfg.get("shared_action_rpc", False))
        self._activity_gpu_cadence = {
            "first_live_s": max(0.0, float(plugin_cfg.get("activity_gpu_first_live_s", 0.55) or 0.55)),
            "first_live_fallback_s": max(0.0, float(plugin_cfg.get("activity_gpu_first_live_fallback_s", 0.85) or 0.85)),
            "max_unflushed_s": max(0.0, float(plugin_cfg.get("activity_gpu_max_unflushed_s", 0.95) or 0.95)),
            "min_flush_gap_s": max(0.0, float(plugin_cfg.get("activity_gpu_min_flush_gap_s", 0.65) or 0.65)),
            "suppress_early_none_s": max(0.0, float(plugin_cfg.get("activity_gpu_suppress_early_none_s", 0.90) or 0.90)),
            "rgb_interval_s": max(0.05, float(plugin_cfg.get("activity_gpu_rgb_interval_s", 0.20) or 0.20)),
            "min_motion_frames": 1,
            "min_first_poses": 3,
            "min_fallback_poses": 2,
            "taper_after_flushes": 5,
            "taper_mult": 1.50,
        }
        # Why a temporal backend may be unavailable, kept so `info` can say it
        # instead of the card looking like it chose the geometry on purpose.
        self._backend_fallback: Optional[str] = None
        self._model_name = str(plugin_cfg.get("model", DEFAULT_MODEL) or DEFAULT_MODEL)

        self._model = None  # lazy: see the module docstring on memory
        self._model_loading = False
        self._model_load_error = None
        # True only when the last load was refused by memory admission: nothing
        # was allocated, so the next `start` tries again instead of the error
        # sticking for the life of the process.
        self._model_load_retryable = False
        # The downloader's progress line while the engine bundle is fetched, None
        # once it is in. A cold fetch runs for minutes, and a card with no
        # progress is indistinguishable from a hung one.
        self._model_load_status = None
        self._model_lock = threading.Lock()
        self._official_onnx_sessions = OfficialOnnxSessionCache()

        # The hand engine is a *second* engine, loaded only when a card asks
        # for hands. Its own lock, not the body engine's: a hand fetch must not
        # block a body start, and the two are fetched independently.
        self._hand_model = None
        self._hand_load_error: Optional[str] = None
        self._hand_model_lock = threading.Lock()

        self._reuse_idle_nodes = bool(plugin_cfg.get("reuse_idle_nodes", False))
        self._nodes: dict[str, _PoseNode] = {}
        self._idle_nodes: dict[str, tuple[_PoseNode, tuple]] = {}
        self._retiring: dict[str, Future] = {}
        self._pending_starts: dict[str, tuple[str, dict]] = {}
        self._shutting_down = False
        self._instance_configs: dict[str, dict] = {}
        # What the camera feeding each instance said about its optics. `position`
        # here is a normalised lateral offset, so without a field of view it is
        # dimensionless to everyone downstream; passing the declaration on is
        # what lets a consumer turn it into an angle. Guarded by _nodes_lock.
        self._upstream_camera: dict[str, dict] = {}
        # Guards _nodes, _instance_configs and _upstream_camera. Every dispatch()
        # runs on its own ThreadingHTTPServer thread, so an unguarded
        # read-modify-write of _nodes can leave a started node unreachable —
        # Node registration and activation are atomic. Retirement joins threads
        # outside this lock so other instances remain accessible.
        self._nodes_lock = threading.RLock()

    # ── config → objects ─────────────────────────────────────────────────

    def _merged_config(self, node_key: str) -> dict:
        icfg = self._instance_configs.get(node_key, {})
        req_fps = _finite_fps(icfg.get("fps", self._fps), self._fps)
        if self._max_stream_fps > 0.0:
            req_fps = min(req_fps, self._max_stream_fps)
        req_fps_val = _fps_number(req_fps)
        merged = {
            "confidence": float(icfg.get("confidence", self._confidence)),
            "fps": req_fps_val,
            "kpt_confidence": float(icfg.get("kpt_confidence", self._kpt_confidence)),
            "max_persons": int(icfg.get("max_persons", self._max_persons)),
            "publish_keypoints": (_keypoint_level(icfg["publish_keypoints"])
                                  if "publish_keypoints" in icfg
                                  else self._publish_keypoints),
            "publish_bbox": bool(icfg.get("publish_bbox", self._publish_bbox)),
            "publish_overlay": bool(icfg.get("publish_overlay", self._publish_overlay)),
            "action_window_s": float(icfg.get("action_window_s",
                                              self._action_window_s)),
            "action_backend": self._migrate_backend(
                str(icfg.get("action_backend", self._action_backend))),
            "action_min_score": float(icfg.get("action_min_score",
                                               self._action_min_score)),
            "darvin_candidate": str(icfg.get("darvin_candidate", self._darvin_candidate)),
            "official_action_manifest": str(icfg.get("official_action_manifest",
                                                       self._official_action_manifest)),
            "official_action_min_score": float(icfg.get("official_action_min_score",
                                                        self._official_action_min_score)),
            "label_hold": int(icfg.get("label_hold", self._label_hold)),
            "activity_interval_s": float(icfg.get(
                "activity_interval_s", self._activity_interval_s)),
            "activity_mode": str(icfg.get("activity_mode", self._activity_mode)),
            "activity_segment_pause_s": max(0.05, float(icfg.get(
                "activity_segment_pause_s", self._activity_segment_pause_s) or 0.20)),
            "activity_first_live_s": max(0.0, float(icfg.get(
                "activity_first_live_s", self._activity_first_live_s) or 0.0)),
            "activity_first_live_fallback_s": max(0.0, float(icfg.get(
                "activity_first_live_fallback_s", self._activity_first_live_fallback_s) or 0.0)),
            "activity_min_flush_gap_s": max(0.0, float(icfg.get(
                "activity_min_flush_gap_s", self._activity_min_flush_gap_s) or 0.0)),
            "activity_live_motion_thresh": max(0.0, float(icfg.get(
                "activity_live_motion_thresh", self._activity_live_motion_thresh) or 0.0)),
            "activity_suppress_early_none_s": max(0.0, float(icfg.get(
                "activity_suppress_early_none_s", self._activity_suppress_early_none_s) or 0.0)),
            "activity_max_unflushed_s": max(0.0, float(icfg.get(
                "activity_max_unflushed_s", self._activity_max_unflushed_s) or 0.0)),
            "activity_skip_stop_flush_if_emitted": bool(icfg.get(
                "activity_skip_stop_flush_if_emitted", self._activity_skip_stop_flush_if_emitted)),
            "activity_cpu_first_live_ske": bool(icfg.get(
                "activity_cpu_first_live_ske", self._activity_cpu_first_live_ske)),
            "activity_score_calibration": _parse_score_calibration(
                icfg["activity_score_calibration"] if "activity_score_calibration" in icfg else self._activity_score_calibration),
            "activity_suppress_live_none": bool(icfg.get(
                "activity_suppress_live_none", self._activity_suppress_live_none)),
            "activity_none_score_cap": _parse_none_score_cap(
                icfg["activity_none_score_cap"] if "activity_none_score_cap" in icfg else self._activity_none_score_cap),
            "activity_carry_min_span_s": max(0.0, float(icfg.get(
                "activity_carry_min_span_s", self._activity_carry_min_span_s) or 0.0)),
            "activity_none_min_prob": max(0.0, float(
                icfg["activity_none_min_prob"] if "activity_none_min_prob" in icfg else self._activity_none_min_prob)),
            "activity_none_max_alt_prob": max(0.0, float(
                icfg["activity_none_max_alt_prob"] if "activity_none_max_alt_prob" in icfg else self._activity_none_max_alt_prob)),
            "activity_none_min_alt_prob": max(0.0, float(
                icfg["activity_none_min_alt_prob"] if "activity_none_min_alt_prob" in icfg else self._activity_none_min_alt_prob)),
            "activity_none_min_span_s": max(0.0, float(icfg.get(
                "activity_none_min_span_s", self._activity_none_min_span_s) or 0.0)),
            "activity_use_tensorrt": bool(icfg.get(
                "activity_use_tensorrt", self._activity_use_tensorrt)),
            "shared_action_rpc": bool(icfg.get(
                "shared_action_rpc", self._shared_action_rpc)),
            "activity_gpu_cadence": dict(self._activity_gpu_cadence),
            "publish_gesture_events": bool(icfg.get(
                "publish_gesture_events", self._publish_gesture_events)),
            "gesture_whitelist": (_gesture_whitelist(icfg["gesture_whitelist"])
                                  if "gesture_whitelist" in icfg
                                  else self._gesture_whitelist),
            "gesture_hold_s": float(icfg.get("gesture_hold_s",
                                             self._gesture_hold_s)),
            "gesture_release_s": float(icfg.get("gesture_release_s",
                                                self._gesture_release_s)),
            "gesture_cooldown_s": float(icfg.get("gesture_cooldown_s",
                                                 self._gesture_cooldown_s)),
            "gesture_min_score": float(icfg.get("gesture_min_score",
                                                self._gesture_min_score)),
            "hands": (_hands_enabled(icfg["hands"]) if "hands" in icfg
                      else self._hands),
            "hand_interval_s": float(icfg.get("hand_interval_s",
                                              self._hand_interval_s)),
            "hand_max_rois": int(icfg.get("hand_max_rois", self._hand_max_rois)),
            "hand_min_forearm_px": float(icfg.get("hand_min_forearm_px",
                                                  self._hand_min_forearm_px)),
            "hand_hold_s": float(icfg.get("hand_hold_s", self._hand_hold_s)),
            "hand_confidence": float(icfg.get("hand_confidence",
                                              self._hand_confidence)),
            "publish_hand_keypoints": (
                _keypoint_level(icfg["publish_hand_keypoints"])
                if "publish_hand_keypoints" in icfg
                else self._publish_hand_keypoints),
        }
        for key in _THRESHOLD_KEYS:
            if key in icfg and icfg[key] is not None:
                merged[key] = icfg[key]
            elif key in self._plugin_cfg and self._plugin_cfg[key] is not None:
                merged[key] = self._plugin_cfg[key]
        return merged

    def _ensure_hand_model(self):
        """Load the hand engine, once, on first use.

        Separate from `_ensure_model` rather than folded into it: the body
        engine is what a pose card always needs, the hand engine is what it
        only sometimes needs, and on an 8 GB Orin already running vop, depth,
        OCR, ASR and TTS the binding constraint is memory. Folding them would
        make every pose card pay for a channel most of them have off.
        """
        if self._hand_model is not None:
            return self._hand_model
        with self._hand_model_lock:
            if self._hand_model is not None:
                return self._hand_model
            from plugins.hand_runtime import HandEngine, assert_simcc
            from utils.model_downloader import ensure_hand_model
            from utils.model_progress import fetch_status

            model_dir = os.environ.get("HAND_MODEL_DIR", "/models/hand")
            progress_cb, _ = fetch_status(
                lambda text: setattr(self, "_model_load_status", text),
                HAND_MODEL)
            paths = ensure_hand_model(model_dir, progress_cb=progress_cb)
            engine_path = next(path for name, path in paths.items()
                               if name.endswith(".engine"))
            log.info(f"[pose] loading hand engine: {engine_path}")
            # HandEngine, not VisionEngineSession: RTMPose normalises with
            # ImageNet statistics on an unpadded square crop, and the other
            # wrapper letterboxes and scales to [0, 1].
            session = HandEngine(engine_path)
            # Refuse anything that is not a 21-keypoint SimCC head before a
            # frame reaches it: the two output tensors are identical in shape,
            # so a wrong engine cannot be detected from the numbers later.
            shape = assert_simcc(session)
            log.info(f"[pose] hand engine loaded: input={session.input_size}, "
                     f"output={shape}, {N_HAND_KEYPOINTS} keypoints")
            self._hand_model = session
            return self._hand_model

    def _hand_channel_for(self, merged: dict):
        """Build the hand channel for one instance, or None.

        A load failure is recorded and the card continues **without** hands
        rather than refusing to start. The body channel is what answers "is
        somebody calling me" and it works at any distance; losing it because a
        second engine could not be fetched would be the wrong trade. `info`
        carries the error, so this is not silent.
        """
        if not merged["hands"]:
            return None
        try:
            session = self._ensure_hand_model()
        except Exception as error:  # noqa: BLE001 — the card must still work
            self._hand_load_error = str(error)
            log.warning("[pose] hand engine unavailable, running without "
                        "hands: %s", error)
            return None
        self._hand_load_error = None
        return HandChannel(
            session,
            max_rois=merged["hand_max_rois"],
            interval_s=merged["hand_interval_s"],
            min_forearm_px=merged["hand_min_forearm_px"],
            min_conf=merged["kpt_confidence"],
            # The hand detector's own threshold, not the person detector's.
            confidence=merged["hand_confidence"],
            hold_s=merged["hand_hold_s"],
        )

    def _gesture_tracker_for(self, merged: dict) -> GestureEventTracker:
        """Build the gesture state machine for one instance.

        Always built, even when `publish_gesture_events` is off: the node
        advances it either way so that switching the topic on mid-run does not
        inherit a state machine that still believes a gesture from minutes ago
        is being held. It is pure logic and costs nothing to run.
        """
        return GestureEventTracker(
            merged["gesture_whitelist"],
            hold_s=merged["gesture_hold_s"],
            release_s=merged["gesture_release_s"],
            cooldown_s=merged["gesture_cooldown_s"],
            min_score=merged["gesture_min_score"],
        )

    def _classifier_for(self, merged: dict, *, defer_cpu_load: bool = False):
        """Build the configured action backend.

        Falls back to `rules` when a temporal backend cannot be had — there is
        no published action engine yet, and a robot with no route to COS is the
        other case. The fallback is *recorded* rather than silent: a card
        running geometry while its config says `hybrid` is exactly the kind of
        divergence that gets diagnosed as "the model is bad".
        """
        thresholds = {key: merged[key] for key in _THRESHOLD_KEYS if key in merged}
        thresholds.setdefault("kpt_confidence", merged["kpt_confidence"])
        name = merged["action_backend"]
        self._backend_fallback = None
        if merged.get("darvin_candidate"):
            from plugins.darvin_action import build_darvin_backend
            return build_darvin_backend(merged["darvin_candidate"], merged, thresholds,
                                        session_cache=self._official_onnx_sessions,
                                        defer_cpu_load=defer_cpu_load)
        if name == "rules":
            return build_backend("rules", thresholds=thresholds,
                                 action_window_s=merged["action_window_s"])
        if name == "official126":
            # An explicit official artifact must never fall back to another
            # vocabulary, motion gate, fixed fall index or legacy score bar.
            from plugins.official_action import OfficialActionBackend
            backend = OfficialActionBackend(
                manifest_path=merged["official_action_manifest"],
                window_s=merged["action_window_s"],
                min_score=merged["official_action_min_score"],
            )
            skip_cpu_warmup = bool(defer_cpu_load)
            if not skip_cpu_warmup and merged.get("activity_mode") == "segment" and merged.get("activity_use_tensorrt", False):
                try:
                    from plugins.trt_action_cache import _GLOBAL_TRT_ACTION_MGR
                    manifest = backend.manifest or {}
                    eng = manifest.get("engine") or {}
                    rgb = manifest.get("rgb_engine")
                    rgb_p = str((backend.path.parent / rgb["file"]).resolve()) if isinstance(rgb, dict) and rgb.get("file") else ""
                    rgb_sha = str(rgb.get("sha256", "")) if isinstance(rgb, dict) else ""
                    key = (str(backend.engine_path), str(eng.get("sha256", "")), rgb_p, rgb_sha)
                    if _GLOBAL_TRT_ACTION_MGR.get_engines_if_ready(key) is not None:
                        skip_cpu_warmup = True
                except Exception:
                    skip_cpu_warmup = False
            if not skip_cpu_warmup:
                backend._ensure_engine(self._official_onnx_sessions)
            return backend
        try:
            return build_backend(
                name,
                thresholds=thresholds,
                action_window_s=merged["action_window_s"],
                window_s=max(merged["action_window_s"], DEFAULT_WINDOW_S),
                min_score=merged["action_min_score"],
            )
        except Exception as error:  # noqa: BLE001 — the card must still work
            self._backend_fallback = (
                f"action_backend={name!r} unavailable ({error}); "
                f"running the geometry rules instead")
            log.warning("[pose] %s", self._backend_fallback)
            return build_backend("rules", thresholds=thresholds,
                                 action_window_s=merged["action_window_s"])

    # ── engine ───────────────────────────────────────────────────────────

    def _cv2_module(self):
        """The OpenCV module verified and configured in `__init__`.

        The fallback exists only for an instance assembled without `__init__`;
        in the running service the attribute is always set before any worker.
        """
        module = getattr(self, "_cv2", None)
        if module is None:
            module = self._cv2 = _load_configured_cv2()
        return module

    def _ensure_model(self, input_topic=None):
        if self._model is not None:
            return
        with self._model_lock:
            if self._model is not None:
                return

            # The letterbox and decode use cv2 (ultralytics is not in this path
            # at all — the engine runs through utils.tensorrt_runtime). The
            # broken-BSP workaround and the headless stubs live in
            # utils.cv2_compat and already ran at construction; a second,
            # private copy of that loader here could publish a replacement
            # module that nothing had configured.
            self._cv2_module()

            _cpu_onnx = os.environ.get("POSE_CPU_ONNX_PATH", "").strip()
            if _cpu_onnx:
                import gc
                from plugins.pose_cpu_session import PoseCpuSession
                with pose_engine_load_slot(
                        log, self._plugin_cfg.get("serialize_engine_loads", False)):
                    self._model = PoseCpuSession(_cpu_onnx)
                    gc.collect()
                    if self._plugin_cfg.get("release_idle_heap", False):
                        release_idle_heap()
                log.info(
                    "pose engine activated: cpu-onnx %s (POSE_CPU_ONNX_PATH set; "
                    "CPU EP, 1 thread, serialized=%s)",
                    _cpu_onnx, bool(self._plugin_cfg.get("serialize_engine_loads", False)))
                return

            from plugins.vision_runtime import VisionEngineSession

            engine_path = self._resolve_engine()
            if self._plugin_cfg.get("shared_pose_rpc", False):
                from utils.shared_pose_rpc import open_shared_pose_session

                # The warmup instance name is identical across workers. The camera
                # topic carries the run ID and a stable, distinct worker suffix.
                # Photo / standalone use has no ten-worker startup requirement.
                prefix = "/benchmark/camera/image/pose_"
                group, member, minimum = "", 0, 1
                if input_topic and input_topic.startswith("/benchmark/"):
                    match = re.fullmatch(prefix + r"([a-zA-Z0-9_-]+)_([0-9]+)", input_topic)
                    if not match:
                        raise ValueError("cannot identify shared pose worker group")
                    group, member = match[1], int(match[2])
                    minimum = int(self._plugin_cfg.get("shared_pose_min_workers", 6))
                log.info("[pose] opening shared GPU pose session: %s worker=%d minimum=%d",
                         engine_path, member, minimum)
                self._model = open_shared_pose_session(
                    engine_path,
                    group=group, worker_id=member, min_workers=minimum,
                    session_factory=lambda: VisionEngineSession(engine_path),
                    load_slot=lambda: pose_engine_load_slot(
                        log, self._plugin_cfg.get("serialize_engine_loads", False),
                        min_available_mib=self._engine_admission_floor_mib(),
                        deadline_s=self._plugin_cfg.get("engine_load_admission_timeout_s"),
                    ),
                    release_heap=bool(self._plugin_cfg.get("release_idle_heap", False)),
                    timeout_s=float(self._plugin_cfg.get("engine_load_admission_timeout_s", 180) or 180),
                )
            else:
                with pose_engine_load_slot(
                        log, self._plugin_cfg.get("serialize_engine_loads", False),
                        min_available_mib=self._engine_admission_floor_mib(),
                        deadline_s=self._plugin_cfg.get("engine_load_admission_timeout_s")):
                    log.info(f"[pose] loading engine: {engine_path}")
                    self._model = VisionEngineSession(engine_path)
                    if self._plugin_cfg.get("release_idle_heap", False):
                        release_idle_heap()
            role = getattr(self._model, "role", "local")
            log.info(f"[pose] engine loaded: {self._model_name} "
                     f"role={role} input={self._model.input_size}, "
                     f"{N_KEYPOINTS} keypoints")

    def _engine_admission_floor_mib(self) -> int:
        """Host headroom a cold body-engine load must see first; 0 = no gate.

        JP5 (TensorRT 8) only, decided by the TensorRT actually importable:
        that is the line where one deserialization was measured taking about
        1.5 GB of host memory. Every other family, and any config without the
        key, keeps the plain serialized load.
        """
        floor = int(self._plugin_cfg.get("jp5_engine_load_min_available_mib", 0) or 0)
        if floor <= 0:
            return 0
        from utils.tensorrt_runtime import tensorrt_family

        return floor if tensorrt_family() == "jp511" else 0

    def _resolve_engine(self) -> str:
        """Path to the pose engine for this machine's TensorRT.

        A path in config wins, so a dev box can point at a locally built engine;
        otherwise the pinned bundle is fetched. There is no `.pt` fallback —
        dropping back to PyTorch silently would cost ~8x per frame and look like
        nothing was wrong (measured for vop on an Orin NX).
        """
        configured = (self._model_name or "").strip()
        if configured.endswith(".engine") and os.path.isfile(configured):
            return configured

        prebaked_dir = os.environ.get("POSE_MODEL_DIR", "").strip()
        if prebaked_dir:
            prebaked = os.path.join(prebaked_dir, "yolo26s-pose.engine")
            if os.path.isfile(prebaked):
                return prebaked

        from utils.model_downloader import ensure_pose_model
        from utils.model_progress import fetch_status

        model_dir = prebaked_dir or "/models/pose"
        progress_cb, _ = fetch_status(
            lambda text: setattr(self, "_model_load_status", text), DEFAULT_MODEL)
        paths = ensure_pose_model(model_dir, progress_cb=progress_cb)
        return next(p for name, p in paths.items() if name.endswith(".engine"))

    def _require_engine(self):
        """Return a loaded engine, loading it on demand.

        A photo question is useful with no instance running — "what is this
        person doing" comes before pointing a camera anywhere — so it triggers
        the same single-flight load a `start` would and waits, rather than
        reporting `loading` and making the caller poll. Each tools/call has its
        own thread, so blocking here blocks nothing else. Same rule as vop/face.
        """
        self._ensure_model()
        return self._model

    # ── one-shot recognition ─────────────────────────────────────────────

    def _recognize_image(self, args: dict, url_action: str) -> dict:
        """Decode one image and read the people in it once."""
        cfg = dict(self._plugin_cfg)
        try:
            data, source = load_image_bytes(args, cfg, url_action=url_action)
        except BadInput as error:
            return error.as_result()

        cv2 = self._cv2_module()

        started = time.time()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return BadInput(
                "could not decode that file as an image — check it is a real "
                "picture and not, say, HTML returned by a redirect", source,
            ).as_result()

        try:
            model = self._require_engine()
        except Exception as error:  # noqa: BLE001 — surfaced to the caller
            log.error(f"[pose] engine load failed during recognize: {error}",
                      exc_info=True)
            return {"ok": False, "reason": "engine_unavailable", "detail": str(error)}

        confidence = args.get("confidence")
        confidence = (float(confidence) if confidence not in (None, "")
                      else self._confidence)

        from plugins.vision_runtime import decode_poses

        merged = self._merged_config(args.get("instance_id", "") or _DEFAULT_INSTANCE)
        classifier = self._classifier_for(merged)
        outputs, meta = model.infer(frame)
        boxes, scores, keypoints = decode_poses(outputs, meta, confidence)

        height, width = frame.shape[:2]
        half_w, half_h = max(width / 2.0, 1.0), max(height / 2.0, 1.0)
        order = np.argsort(np.asarray(scores, dtype=np.float32))[::-1]
        order = order[:merged["max_persons"]]

        persons = []
        for rank, index in enumerate(order, start=1):
            box = boxes[index]
            kpts = keypoints[index]
            frame_features = PoseFrame(0.0, box, kpts, merged["kpt_confidence"],
                                       image_size=(width, height))
            verdict = classifier.classify_frame(frame_features)
            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            persons.append({
                "id": rank,
                "score": round(float(scores[index]), 2),
                "box": [float(v) for v in box],
                "keypoints": kpts,
                "position": [round((cx - half_w) / half_w, 3),
                             round((cy - half_h) / half_h, 3)],
                "verdict": verdict,
            })

        # Hands, for a photo too. Unlike the gesture transitions — which are
        # durations over consecutive frames and cannot come from one image —
        # a hand's 21 keypoints are perfectly readable from a still, and a
        # card answering `recognize_by_photo` with a body skeleton and no
        # fingers while `hands` is on looks broken rather than unimplemented.
        #
        # A fresh channel per call, not the node's: the node's carries a
        # per-track cache and a throttle, and a photo has neither consecutive
        # frames nor real track ids to key them on.
        loose_hands = []
        if merged["hands"]:
            hand_note, loose_hands = self._hands_for_photo(persons, frame, merged)
        else:
            hand_note = None

        # Echo onto the card's topics when an instance is running, so a
        # topic-less card wired into the canvas shows data flowing — the only
        # reason it is startable without a camera. Purely additive, and
        # deliberately not reported back: which topic the echo went out on is
        # not what the caller asked, and every field here is re-read by the
        # model on every turn. Same call as vop's and visual_depth's.
        self._publish_one_shot(args.get("instance_id", ""), persons, frame, started)

        # The full keypoints always go back in this reply, unlike the stream:
        # it is asked for once and read once, so trimming it saves nothing, and
        # a caller who cannot see the frame has no other way to get them.
        return {
            "ok": True,
            "source": source,
            "image_size": [width, height],
            "confidence_threshold": confidence,
            "count": len(persons),
            "latency_ms": int((time.time() - started) * 1000),
            "keypoint_names": (merged_keypoint_names(COCO_KEYPOINTS)
                               if merged["hands"]
                               else list(COCO_KEYPOINTS)),
            # Said plainly rather than left for the caller to notice: a single
            # image cannot support waving, walking, turning or a fall, so
            # answering "raising_hand" to "is she waving" would be answering a
            # narrower question than was asked.
            "temporal": False,
            "unavailable_activities": list(TEMPORAL_ACTIVITIES),
            "note": ("单张图片只能判姿势和手臂动作；挥手、走动、转身、跌倒需要"
                     "连续画面，请把卡片连上摄像头后看 {topic}/poses"),
            "persons": [
                {
                    "id": person["id"],
                    "score": person["score"],
                    "bbox": [round(v, 1) for v in person["box"]],
                    "position": person["position"],
                    "posture": person["verdict"].get("posture"),
                    "posture_confidence": person["verdict"].get(
                        "posture_confidence", 0.0),
                    **({"activity": person["verdict"]["activity"]["name"],
                        "activity_zh": person["verdict"]["activity"]["name_zh"],
                        "activity_score": person["verdict"]["activity"]["score"]}
                       if person["verdict"].get("activity") else {}),
                    "evidence": person["verdict"].get("evidence", {}),
                    **({"point_direction": person["verdict"]["point_direction"]}
                       if person["verdict"].get("point_direction") else {}),
                    "keypoints": _full_keypoints(person["keypoints"]),
                    **({"hands": {
                        side: _full_keypoints(value)
                        for side, value in (person.get("hands") or {}).items()
                        if value is not None}}
                       if merged["hands"] else {}),
                    **({"hand_gestures": person["hand_gestures"],
                        "hand_gesture_evidence": person.get(
                            "hand_gesture_evidence", {})}
                       if person.get("hand_gestures") else {}),
                }
                for person in persons
            ],
            **({"hands": hand_note} if hand_note else {}),
            # Hands found without an arm to attach them to. Reported apart from
            # `persons` and without a left/right, because without the body
            # there is nothing that knows whose hand it is or which one — and
            # guessing that from appearance is exactly what deriving the side
            # from the wrist exists to avoid.
            **({"unattached_hands": [
                {"score": round(score, 2),
                 "keypoints": _full_keypoints(points),
                 # Named too, when asked. The shape rules need no body — they
                 # read the hand's own geometry — so the one thing an
                 # unattached hand cannot say is which hand it is.
                 "gesture": classify_hand(
                     points, allowed=merged["gesture_whitelist"]).get("gesture")}
                for points, score in loose_hands]} if loose_hands else {}),
        }

    def _hands_for_photo(self, persons: list, frame, merged: dict) -> tuple:
        """Run the hand channel over one photo. Returns a note for the reply.

        The note matters as much as the keypoints: a photo that produced no
        hands has four innocent explanations (too far, wrist occluded, elbow
        occluded, nothing found in the crop) and one real failure, and from
        the caller's side they all look like "no fingers".
        """
        try:
            session = self._ensure_hand_model()
        except Exception as error:  # noqa: BLE001 — the bodies still answer
            self._hand_load_error = str(error)
            return ({"ok": False, "reason": "engine_unavailable",
                     "detail": str(error)}, [])
        channel = HandChannel(
            session,
            # Every hand in the picture: a photo is asked for once and read
            # once, so the per-frame budget that protects the stream does not
            # apply.
            max_rois=max(1, 2 * len(persons)),
            interval_s=0.0,
            min_forearm_px=merged["hand_min_forearm_px"],
            min_conf=merged["kpt_confidence"],
            confidence=merged["hand_confidence"],
            # No hold: there is no previous frame to hold anything from, and a
            # fresh channel has nothing cached anyway.
            hold_s=0.0,
        )
        if persons:
            channel.update(persons, frame, 0.0)
            for person in persons:
                name_hand_shapes(person, merged["gesture_whitelist"])
        found = sum(1 for p in persons
                    for v in (p.get("hands") or {}).values() if v is not None)
        note = {"ok": True, "found": found, "ran": channel.ran,
                "skipped": dict(channel.skipped)}
        if channel.last_error:
            note["infer_error"] = channel.last_error

        # No arm to crop from — a photograph of a hand alone, or a body whose
        # elbows are out of frame. The engine is a hand detector too, and a
        # photo has no per-frame budget, so look at the whole image. The
        # stream deliberately does not do this: there it would run the engine
        # on exactly the frames where nobody's arms are visible.
        loose = []
        if not found:
            loose = hands_in_frame(session, frame,
                                   confidence=merged["hand_confidence"])
            if loose:
                note["unattached"] = len(loose)
                note["note"] = (
                    "画面里没有可用的手臂（肘或腕不可见），所以这些手是直接在整幅"
                    "图上检到的，没有归属到人、也没有左右之分 —— 左右手是由它接在"
                    "哪只手腕上决定的，没有身体就无从判断。"
                    "整幅图当作框喂给一个 top-down 模型，正是它本来的用法，所以"
                    "这条路径的精度和正常路径相当 —— 真机上拿一张手部特写目视"
                    "验证过。（上一个手部模型在这条路径上会拟合出一只偏小 40% 的"
                    "手，换模型后不再如此。）")
        if not found and not loose:
            note["hint"] = (
                "没有解出手。too_far / wrist_occluded / elbow_occluded 是几何闸门"
                "（手腕或肘看不见、或人太远），ran>0 而 found=0 则是裁剪框里没检到手"
                "—— 手在画面里太小或太大都会这样。整幅图兜底也没检到")
        return note, loose

    def _publish_one_shot(self, instance_id: str, persons: list, frame,
                          started: Optional[float] = None) -> Optional[str]:
        with self._nodes_lock:
            node = self._nodes.get(instance_id) if instance_id else None
            if node is None:
                node = self._nodes.get(_DEFAULT_INSTANCE)
            if node is None and len(self._nodes) == 1:
                node = next(iter(self._nodes.values()))
            if node is None:
                return None
            try:
                node.publish_persons(persons, frame, started)
                return node._output_topic
            except Exception as error:  # noqa: BLE001 — never fail the answer on this
                log.warning(f"[pose] could not echo one-shot result: {error}")
                return None

    # ── node lifecycle ───────────────────────────────────────────────────

    @staticmethod
    def _node_reuse_sig(input_topic: str, merged: dict) -> tuple:
        return (
            input_topic or "",
            merged.get("publish_keypoints"),
            bool(merged.get("publish_bbox", True)),
            bool(merged.get("publish_overlay", False)),
            bool(merged.get("publish_gesture_events", True)),
            tuple(merged.get("gesture_whitelist") or ()),
            merged.get("hands"),
            merged.get("publish_hand_keypoints"),
            merged.get("activity_mode"),
            merged.get("action_backend"),
            merged.get("darvin_candidate"),
            merged.get("official_action_manifest"),
            bool(merged.get("activity_use_tensorrt", False)),
            bool(merged.get("shared_action_rpc", False)),
            merged.get("activity_score_calibration"),
            float(merged.get("activity_none_score_cap", 0.0) or 0.0),
            float(merged.get("activity_none_min_prob", 0.0) or 0.0),
            float(merged.get("activity_none_max_alt_prob", 0.0) or 0.0),
            float(merged.get("activity_none_min_alt_prob", 0.0) or 0.0),
            float(merged.get("activity_none_min_span_s", 0.0) or 0.0),
        )

    def _destroy_node_handle(self, node: _PoseNode) -> None:
        if node._clip_spin is None:
            if self._executor is not None:
                self._executor.remove_node(node)
        else:
            node._clip_spin.close(node)
            node._clip_spin = None
        node.destroy_node()

    def _start_node(self, node_key: str, input_topic: str):
        """Activate one fresh or reused idle node after its previous clip has retired."""
        stale_idle = None
        with self._nodes_lock:
            if self._shutting_down:
                return {"state": "idle"}
            if node_key in self._retiring:
                return self._restart_status(node_key)
            if node_key in self._nodes:
                return self._nodes[node_key]._status()
            merged = self._merged_config(node_key)
            sig = self._node_reuse_sig(input_topic, merged)
            idle = self._idle_nodes.pop(node_key, None)
            if idle is not None:
                idle_node, idle_sig = idle
                if (self._reuse_idle_nodes and input_topic
                        and idle_sig == sig and idle_node._model is self._model):
                    idle_node.reconfigure_idle(merged)
                    status = idle_node.start()
                    self._nodes[node_key] = idle_node
                    log.info(f"[pose] node reused (background): {input_topic}")
                    return status
                stale_idle = idle_node
        if stale_idle is not None:
            try:
                stale_idle.stop(stop_spin=True)
                self._destroy_node_handle(stale_idle)
            except Exception:
                log.exception("failed to discard incompatible idle pose node %s", node_key)
        with self._nodes_lock:
            if self._shutting_down:
                return {"state": "idle"}
            if node_key in self._retiring:
                return self._restart_status(node_key)
            if node_key in self._nodes:
                return self._nodes[node_key]._status()
            merged = self._merged_config(node_key)
            sig = self._node_reuse_sig(input_topic, merged)
            shared_action_rpc = (
                self._model
                if (
                    merged.get("activity_mode") == "segment"
                    and merged.get("shared_action_rpc", False)
                    and hasattr(self._model, "infer_action")
                    and hasattr(self._model, "register_action_spec")
                )
                else None
            )
            classifier = self._classifier_for(merged, defer_cpu_load=(shared_action_rpc is not None))
            segment_backend = None
            if (merged.get("activity_mode") == "segment"
                    and getattr(classifier, "uses_official_taxonomy", False)):
                from plugins.official_segment import OfficialSegmentMultimodalBackend
                segment_backend = OfficialSegmentMultimodalBackend(
                    classifier,
                    use_tensorrt=merged["activity_use_tensorrt"] and (
                        not merged["shared_action_rpc"] or shared_action_rpc is not None
                    ),
                    serialize_trt_loads=bool(self._plugin_cfg.get("serialize_engine_loads", True)),
                    onnx_session_cache=self._official_onnx_sessions,
                    shared_rpc=shared_action_rpc,
                    shared_rgb_gpu_only=merged["shared_action_rpc"],
                    none_min_prob=merged["activity_none_min_prob"],
                    none_max_alt_prob=merged["activity_none_max_alt_prob"],
                    none_min_alt_prob=merged["activity_none_min_alt_prob"],
                    none_min_span_s=merged["activity_none_min_span_s"],
                    score_calibration=merged["activity_score_calibration"],
                    none_score_cap=merged["activity_none_score_cap"],
                )
                if (
                    segment_backend.has_rgb
                    and not segment_backend.uses_shared_rpc
                    and not segment_backend.is_gpu_accelerated
                ):
                    segment_backend._ensure_rgb_engine()
            suffix = node_key.replace("/", "_").replace("-", "_").lstrip("_")
            node = _PoseNode(
                input_topic or None, self._model, merged["confidence"],
                merged["fps"], node_suffix=suffix,
                classifier=classifier,
                kpt_confidence=merged["kpt_confidence"],
                max_persons=merged["max_persons"],
                publish_keypoints=merged["publish_keypoints"],
                publish_bbox=merged["publish_bbox"],
                publish_overlay=merged["publish_overlay"],
                label_hold=merged["label_hold"],
                activity_interval_s=merged["activity_interval_s"],
                activity_mode=merged["activity_mode"],
                activity_segment_pause_s=merged["activity_segment_pause_s"],
                activity_first_live_s=merged["activity_first_live_s"],
                activity_first_live_fallback_s=merged["activity_first_live_fallback_s"],
                activity_min_flush_gap_s=merged["activity_min_flush_gap_s"],
                activity_live_motion_thresh=merged["activity_live_motion_thresh"],
                activity_suppress_early_none_s=merged["activity_suppress_early_none_s"],
                activity_max_unflushed_s=merged["activity_max_unflushed_s"],
                activity_skip_stop_flush_if_emitted=merged["activity_skip_stop_flush_if_emitted"],
                activity_gpu_cadence=merged["activity_gpu_cadence"],
                activity_cpu_first_live_ske=merged["activity_cpu_first_live_ske"],
                activity_suppress_live_none=merged["activity_suppress_live_none"],
                activity_carry_min_span_s=merged["activity_carry_min_span_s"],
                activity_none_min_span_s=merged["activity_none_min_span_s"],
                segment_backend=segment_backend,
                gesture_tracker=self._gesture_tracker_for(merged),
                publish_gesture_events=merged["publish_gesture_events"],
                hand_channel=self._hand_channel_for(merged),
                publish_hand_keypoints=merged["publish_hand_keypoints"],
                hand_gestures=merged["gesture_whitelist"],
                cv2_module=self._cv2_module(),
            )
            try:
                status = node.start()
                if self._executor is None:
                    node._clip_spin = PoseClipSpin(node)
                else:
                    self._executor.add_node(node)
            except Exception:
                node.stop()
                node.destroy_node()
                raise
            node._reuse_sig = sig
            self._nodes[node_key] = node
        log.info(f"[pose] node started (background): {input_topic}")
        return status

    def _restart_status(self, node_key):
        retirement = self._retiring[node_key]
        if retirement.done():
            return {"state": "error", "message": str(retirement.exception())}
        return {"state": "loading", "message": "Previous pose clip is stopping"}

    def _retire_node(self, node_key: str, timeout=3.0, *, destroy: bool = False) -> Optional[dict]:
        """Bound the MCP wait while retaining ownership until teardown finishes."""
        with self._nodes_lock:
            retirement = self._retiring.get(node_key)
            self._pending_starts.pop(node_key, None)
            self._upstream_camera.pop(node_key, None)
            node = None
            park = False
            if retirement is None:
                node = self._nodes.pop(node_key, None)
                if node is None:
                    return None
                park = bool(
                    self._reuse_idle_nodes
                    and not destroy
                    and not self._shutting_down
                    and node_key != "__warmup__"
                    and bool(node._input_topic)
                )
                retirement = Future()
                self._retiring[node_key] = retirement
        if node is not None:
            try:
                node.request_stop(stop_spin=not park)
                drained = node.wait_stopped(timeout, wait_spin=not park)
            except Exception as error:
                retirement.set_exception(error)
                raise
            if drained:
                self._finish_retirement(node_key, node, retirement, park=park)
            else:
                log.warning("pose instance %s still draining after %.1fs", node_key, timeout)
                thread = threading.Thread(target=self._finish_retirement,
                                          args=(node_key, node, retirement),
                                          kwargs={"park": park},
                                          name="pose_clip_retire", daemon=True)
                try:
                    thread.start()
                except RuntimeError:
                    self._finish_retirement(node_key, node, retirement, park=park)
                return retirement.result() if retirement.done() else {"state": "stopping"}
        try:
            return retirement.result(timeout=timeout)
        except FutureTimeout:
            if retirement.done():
                return retirement.result()
            return {"state": "stopping"}

    def _finish_retirement(self, key, node, retirement, *, park: bool = False):
        park_now = bool(park and not self._shutting_down)
        try:
            result = node.stop(stop_spin=not park_now)
            if not park_now:
                self._destroy_node_handle(node)
                del node
                if self._plugin_cfg.get("release_idle_heap", False):
                    import gc
                    gc.collect()
                    release_idle_heap()
                if trace_enabled() and key == "__warmup__":
                    log_process_memory(log, "pose.warmup_retired")
        except Exception as error:
            log.exception("failed to retire pose instance %s", key)
            with self._nodes_lock:
                self._pending_starts.pop(key, None)
            retirement.set_exception(error)
            return
        with self._nodes_lock:
            del self._retiring[key]
            if park_now and not self._shutting_down:
                self._idle_nodes[key] = (node, getattr(node, "_reuse_sig", None))
            elif park_now:
                # Shutdown raced with parking; tear down cleanly now.
                try:
                    node.stop(stop_spin=True)
                    self._destroy_node_handle(node)
                except Exception:
                    log.exception("failed to destroy parked pose instance %s during shutdown", key)
            pending = None if self._shutting_down else self._pending_starts.pop(key, None)
            if pending is not None:
                try:
                    self._start_node(key, pending[0])
                except Exception:
                    log.exception("failed to auto-start queued pose instance %s", key)
            retirement.set_result(result)

    def shutdown(self):
        with self._nodes_lock:
            self._shutting_down = True
            self._pending_starts.clear()
            keys = list(self._nodes) + list(self._retiring)
            idle_items = list(self._idle_nodes.values())
            self._idle_nodes.clear()
        for key in keys:
            self._retire_node(key, timeout=None, destroy=True)
        for idle_node, _ in idle_items:
            try:
                idle_node.stop(stop_spin=True)
                self._destroy_node_handle(idle_node)
            except Exception:
                log.exception("failed to destroy idle pose node on shutdown")
        model = self._model
        if model is not None and getattr(model, "role", None) in ("leader", "client"):
            try:
                model.close()
            except Exception:
                log.debug("[pose] shared pose close error", exc_info=True)
            self._model = None

    def _loading_camera_info(self, args: dict, instance_id: str) -> dict:
        """`{"camera_info": [...]}` for an `info()` answered while loading.

        Recorded at `start`, which happens before the engine begins loading, so
        it is available here. vop's version of this reply dropped it, and a
        consumer that started while the card was still loading got no camera
        declaration at all with nothing saying so — reproducible only on a cold
        container, which is why it took a robot to find.
        """
        from plugins.camera_info import inherit

        topic = args.get("input_topic") or ""
        if not topic:
            topics = args.get("input_topics") or []
            topic = topics[0] if topics else ""
        key = instance_id or topic or _DEFAULT_INSTANCE
        with self._nodes_lock:
            upstream = self._upstream_camera.get(key) or {}
        declared = inherit(upstream, topic=output_topic_for(topic),
                           fmt="data/json", stage="perception/pose")
        return {"camera_info": declared} if declared else {}

    # ── MCP surface ──────────────────────────────────────────────────────

    def get_tools(self) -> list:
        return TOOLS

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)
        instance_id = args.get("instance_id", "")

        if action == "info":
            return self._info(args, instance_id)

        elif action == "start":
            return self._start(args, instance_id)

        elif action == "stop":
            if instance_id:
                result = self._retire_node(instance_id)
                return result if result is not None else {"state": "idle"}
            with self._nodes_lock:
                keys = list(self._nodes) + list(self._retiring)
            results = {key: self._retire_node(key) for key in keys}
            stopped = [key for key, status in results.items() if status and status["state"] == "idle"]
            pending = any(status and status["state"] == "stopping" for status in results.values())
            reply = {"state": "stopping" if pending else "idle"}
            if stopped:
                reply["stopped_instances"] = stopped
            return reply

        elif action in ("recognize_by_photo", "recognize_by_url"):
            return self._recognize_image(args, url_action="recognize_by_url")

        elif action == "list_actions":
            effective = self._effective_backend()
            activities = action_vocabulary() if effective != "rules" else []
            if effective == "official126":
                from plugins.official_action import canonical_labels
                activities = [{"official_id": row["official_id"], "output_index": row["output_index"],
                               "name": row["activity"], "name_zh": row["activity_zh"]}
                              for row in canonical_labels()]
            return {
                "ok": True,
                "backend": effective,
                # Two vocabularies, because two questions are being answered.
                "postures": sorted(POSTURE_LABELS_ZH),
                "activities": activities,
                "backend_note": (
                    "official126: exact official labels, including static actions and none; softmax scores with optional artifact-declared temporal calibration."
                    if effective == "official126" else
                    "hybrid：posture（身体是什么姿势）来自关键点几何，单帧可判；"
                    "activity（人在做什么）来自 ST-GCN++，用它自己的 NTU-60 词表，"
                    "需要画面里有运动。两者答的不是同一个问题 —— NTU-60 的 60 个类"
                    "全是「某人正在做某事」，没有「静止」这个答案，所以站着不动的人"
                    "只有 posture；而几何没有「挥手长什么样」的先验。"
                    "跌倒是唯一的告警类，要模型得分过 0.75 且几何同意身体不直立"
                    if effective == "hybrid" else
                    "rules：只用关键点几何，不加载动作模型。没有 activity 这一路"),
                # Folded in here rather than given its own `list_gestures`
                # action: a vocabulary split across two queries is one an agent
                # looks up in the wrong place.
                "gestures": {
                    "enabled": self._publish_gesture_events,
                    "topic_suffix": "/poses/gesture",
                    "whitelist": list(self._gesture_whitelist),
                    "available": list(DEFAULT_GESTURES),
                    "optional": list(OPTIONAL_GESTURES),
                    "hand_shapes": gesture_catalogue(),
                    "hand_shapes_note": (
                        "需要 hands: gesture。这些是单帧的手型，由 21 个关键点的"
                        "几何判定，不额外跑模型。thumbs_up 在词表里但默认不开 —— "
                        "拇指的判据只在三张照片上标定过，不够"),
                    "note": ("手势是 activity 的一个子集，单独发在稀疏的 "
                             "{topic}/poses/gesture 上：只在开始/结束各一条，"
                             "带 priority 字段。默认那三个都从 COCO-17 骨架读，"
                             "不依赖手部模型，所以人在多远都有效 —— 远处召唤走的"
                             "就是这条。optional 里的只有骨架动作模型给，而它没有"
                             "「没在做手势」这个类，所以默认不开"),
                },
                "actions": action_catalogue(),
                "note": ("姿态标签来自关键点几何，事件标签（跌倒）判的是「转换」"
                         "而不是终态 —— 躺在地上和躺在沙发上是同一个终态。"
                         "跌倒阈值与机位强相关，必须在真机上按相机高度和俯仰角调。"
                         "单目正面视角下「跌倒」和「蹲下再趴下」几乎不可分，"
                         "侧视角可靠得多。"),
                "limitations": {
                    "needs_stream": list(TEMPORAL_ACTIVITIES),
                    "occluded_lower_body": ("看不到髋/膝时姿态一律报 unknown —— "
                                            "坐在桌子后面和站在桌子后面的躯干轴"
                                            "完全一样，猜一个比不猜更糟"),
                    "identity": ("track id 只在人不离开画面期间有效，不是认人。"
                                 "要认人用 face_recognition 卡片"),
                },
            }

        elif action == "config":
            return self._config(args, instance_id)

        return None

    def _info(self, args: dict, instance_id: str) -> dict:
        base = {"name": "PosePerception", "manufacture": "Embodied",
                "model": self._model_name}
        if self._model_loading:
            return {
                **base,
                "state": "loading",
                "desc": self._model_load_status or "Loading pose engine...",
                # The declaration does not wait for the engine — see
                # _loading_camera_info.
                **self._loading_camera_info(args, instance_id),
            }
        if self._model_load_error:
            return {**base, "state": "error",
                    "desc": f"Engine load failed: {self._model_load_error}"}

        with self._nodes_lock:
            nodes = dict(self._nodes)
            pending_starts = dict(self._pending_starts)
        instances = {
            key: {
                "input": node._input_topic,
                "output": node._output_topic,
                "skeleton_output": node._skeleton_topic,
                "overlay_output": (node._overlay_topic
                                   if node._publish_overlay else None),
                "confidence": node._confidence,
                "fps": node._fps,
                "kpt_confidence": node._kpt_confidence,
                "max_persons": node._max_persons,
                "publish_keypoints": node._publish_keypoints,
                "publish_bbox": node._publish_bbox,
                "publish_overlay": node._publish_overlay,
                "detect_count": node._detect_count,
                "persons_last_frame": node._person_count,
                "last_actions": dict(node._last_actions),
                "gesture_output": (node._gesture_topic
                                   if node._pub_gesture is not None else None),
                # Why an empty gesture stream is empty. Without these three a
                # silent topic is indistinguishable between "nobody gestured",
                # "the whitelist excludes what they did" and "the dwell is set
                # longer than anybody holds a hand up".
                "gesture_whitelist": (list(node._gesture_tracker.gestures)
                                      if node._gesture_tracker else []),
                "gesture_event_count": node._gesture_count,
                "recent_gestures": list(node._recent_gestures[-5:]),
                "hands": node._hand_channel is not None,
                # Why there are no hands, when there are none. Four innocent
                # reasons and one broken one, and from outside they look the
                # same: too_far / wrist_occluded / elbow_occluded are the
                # geometry gate, throttled is the budget, and hand_infer_error
                # is the real failure.
                **({"hand_ran": node._hand_channel.ran,
                    "hand_skipped": dict(node._hand_channel.skipped),
                    "hand_input": node._hand_channel.input_size,
                    **({"hand_infer_error": node._hand_channel.last_error}
                       if node._hand_channel.last_error else {})}
                   if node._hand_channel is not None else {}),
            }
            for key, node in nodes.items()
        }

        input_topic = args.get("input_topic", "")
        if not input_topic:
            topics_list = args.get("input_topics") or []
            if topics_list:
                input_topic = topics_list[0]
        if instance_id and instance_id in nodes:
            input_topic = nodes[instance_id]._input_topic
        elif not input_topic and nodes:
            input_topic = next(iter(nodes.values()))._input_topic

        topics_in = ([{"topic": input_topic, "format": "image/jpeg"}]
                     if input_topic else [])
        topics_out = []
        if input_topic or nodes:
            topics_out = [
                {"topic": output_topic_for(input_topic), "format": "data/json"},
                {"topic": skeleton_topic_for(input_topic), "format": "sensor/pose2d"},
            ]
            if any(node._pub_gesture is not None for node in nodes.values()) or (
                    not nodes and self._publish_gesture_events):
                topics_out.append({"topic": gesture_topic_for(input_topic),
                                   "format": "data/json"})
            if any(node._publish_overlay for node in nodes.values()) or (
                    not nodes and self._publish_overlay):
                topics_out.append({"topic": overlay_topic_for(input_topic),
                                   "format": "image/jpeg"})

        info = {
            **base,
            "state": "running" if instances else ("loading" if pending_starts else "idle"),
            "keypoints": N_KEYPOINTS,
            "keypoint_names": list(COCO_KEYPOINTS),
            "action_backend": self._action_backend,
            "action_backend_effective": self._effective_backend(),
            "darvin_candidate": self._darvin_candidate,
            "postures": sorted(POSTURE_LABELS_ZH),
            "instances": instances,
            "topic_in": topics_in,
            "topic_out": topics_out,
            "desc": ("COCO-17 human keypoints + action labels (TensorRT); "
                     "lean JSON for the agent, full skeleton for the dashboard"),
        }

        # Why the configured backend is not the one running, when that is the
        # case. Without this the card looks like it chose the geometry.
        if self._backend_fallback:
            info["action_backend_note"] = self._backend_fallback
        if self._backend_migrated:
            info["action_backend_migrated"] = self._backend_migrated

        # The *effective* state, not the card-level default. A card whose hand
        # channel was switched on per instance reported `hands: off` here while
        # plainly running hands — the same class of mistake as a card looking
        # like it chose to have no hands. Found on Orin 5, not in any test,
        # because the tests all configured the card level.
        running_hands = any(node._hand_channel is not None
                            for node in nodes.values())
        info["hands"] = bool(running_hands or self._hands)
        if info["hands"]:
            info["hand_model"] = HAND_MODEL
            info["hand_keypoint_names"] = list(HAND_KEYPOINTS)
            info["hand_note"] = (
                "手部只在近处有效：从原生分辨率裁 ROI 上采样后约 3.5m 以内，"
                "整帧模式只到 0.7m。远处招手请用身体层的 raising hand / "
                "hand waving（见 {topic}/poses/gesture），它们从 COCO-17 读出来，"
                "不依赖这个 engine。手部的失效方式是「自信地判错」而不是判不出来，"
                "所以距离闸门是 hand_min_forearm_px 这个几何量，不是模型置信度")
        # A card configured for hands and running without them, with the
        # reason. Without this the card looks like it chose to have no hands.
        if self._hand_load_error:
            info["hand_engine_error"] = self._hand_load_error

        # A backend can construct fine and then fail on every inference — the
        # engine is fetched lazily, and there is no published action engine yet.
        # Reported, because otherwise the card says `hybrid` while answering
        # from geometry and the model gets blamed for the geometry's mistakes.
        engine_errors = {
            key: node._classifier.last_error
            for key, node in nodes.items()
            if getattr(node, "_classifier", None) is not None
            and node._classifier.last_error
        }
        if engine_errors:
            info["action_engine_error"] = engine_errors

        # What the model last actually scored. Without this, an empty activity
        # field is indistinguishable between "the model was never asked" (no
        # motion), "nothing cleared the threshold", and "the engine is broken".
        predictions = {key: node._last_prediction
                       for key, node in nodes.items() if node._last_prediction}
        if predictions:
            info["last_prediction"] = predictions

        # A temporal backend classifies a *clip*, so it is starved by a low fps
        # in a way the geometry is not. Said here rather than enforced: a thin
        # window still beats no actions, but a quietly starved model looks like
        # a wrong model, and that is weeks of misdirected tuning.
        if self._action_backend != "rules":
            configured_fps = [node._fps for node in nodes.values()] or [self._fps]
            if min(configured_fps) < MIN_FPS_FOR_TEMPORAL_BACKEND:
                info["action_fps_note"] = (
                    f"fps={min(configured_fps)} 对 action_backend="
                    f"{self._action_backend!r} 偏低：模型判的是一段视频，"
                    f"{self._action_window_s}s 窗口在这个帧率下只有约 "
                    f"{int(min(configured_fps) * self._action_window_s)} 帧真实数据，"
                    f"要被重采样到 engine 的 100 帧 —— 大部分是插值出来的。"
                    f"挥手/跌倒这类动作建议 fps >= "
                    f"{MIN_FPS_FOR_TEMPORAL_BACKEND}")

        # Pass the camera's optics on. Nothing about the picture's geometry
        # changes here — this card reads the frame and publishes text — so the
        # declaration goes through with only `pipeline` extended, and in
        # particular width/height and K are left exactly as they came. A
        # consumer needs the field of view to turn `position` into an angle at
        # all, and the `id` on this port is what catches camera A's people being
        # paired with camera B's distances.
        if topics_out:
            from plugins.camera_info import inherit
            key = instance_id if instance_id in nodes else (
                next(iter(nodes), None) if nodes
                else (instance_id or input_topic or _DEFAULT_INSTANCE))
            with self._nodes_lock:
                upstream = self._upstream_camera.get(key) or {}
            declared = inherit(upstream, topic=topics_out[0]["topic"],
                               fmt="data/json", stage="perception/pose")
            if declared:
                info["camera_info"] = declared
            elif input_topic:
                info["camera_info_note"] = (
                    "上游相机没有声明 camera_info —— 本卡片报的 position 是归一化"
                    "横向偏移，下游拿不到视场角就没法换算成角度。相机卡片补上声明"
                    "即可，见 phanthymotus-driver/README_dev.md 的 Camera Parameters")
        return info

    def _migrate_backend(self, name: str) -> str:
        """Carry a withdrawn backend name onto its replacement, loudly.

        A card saved while `stgcn` was offered keeps working — refusing it would
        turn an upgrade into a broken card — and `hybrid` is what its owner
        wanted anyway: the learned labels, plus the postures that backend cannot
        produce at all.
        """
        replacement = WITHDRAWN_BACKENDS.get(name)
        if replacement is None:
            return name
        self._backend_migrated = (
            f"action_backend={name!r} has been withdrawn and this card now runs "
            f"{replacement!r}. Alone it has no `standing` or `sitting` class — "
            f"NTU-60 is built from actions and a motionless person is not one — "
            f"and a static clip does not make it abstain: a real person lying on "
            f"pavement came back as \"play with phone/tablet\" at 0.997.")
        log.warning("[pose] %s", self._backend_migrated)
        return replacement

    def _effective_backend(self) -> str:
        """The backend actually running, which is not always the configured one."""
        return "rules" if self._backend_fallback else self._action_backend

    def _start(self, args: dict, instance_id: str) -> dict:
        input_topic = args.get("input_topic")
        if not input_topic:
            topics_list = args.get("input_topics") or []
            if topics_list:
                input_topic = topics_list[0]
        # No topic is a supported mode, as in vop and tts: the card comes up
        # on-demand, loads the engine, owns its publishers and answers
        # recognize_by_photo. It simply has nothing to subscribe to.
        node_key = instance_id or input_topic or _DEFAULT_INSTANCE
        # Recorded before the node starts, and recorded even when empty, so a
        # restart that no longer carries a declaration replaces the old entry
        # rather than leaving one claiming a camera that is no longer wired.
        with self._nodes_lock:
            if self._shutting_down:
                return {"state": "idle"}
            if node_key in self._retiring:
                status = self._restart_status(node_key)
                if status.get("state") == "loading":
                    if input_topic:
                        from plugins.camera_info import for_topic as _camera_for_topic
                        self._upstream_camera[node_key] = _camera_for_topic(
                            args.get("camera_info"), input_topic)
                    self._pending_starts[node_key] = (input_topic or "", dict(args))
                return status
            if input_topic:
                from plugins.camera_info import for_topic as _camera_for_topic
                self._upstream_camera[node_key] = _camera_for_topic(
                    args.get("camera_info"), input_topic)
            running = self._nodes.get(node_key)
            if running is not None:
                return running._status()

        # Reserve the cold attempt under the state lock, so that concurrent
        # starts and retries see `loading` rather than each queueing a load
        # (and, on JP5, an admission wait) of their own. The lock is released
        # before any native work.
        previous = None
        with self._nodes_lock:
            if self._model is None:
                if self._model_loading:
                    return {"state": "loading",
                            "message": (self._model_load_status
                                        or "Engine is still loading, please wait...")}
                if self._model_load_error and not self._model_load_retryable:
                    return {"state": "error",
                            "message": f"Engine failed to load: {self._model_load_error}"}
                previous = (self._model_load_error, self._model_load_retryable,
                            self._model_load_status)
                self._model_loading = True
                self._model_load_error = None
                self._model_load_retryable = False
                self._model_load_status = None

        if previous is not None:
            def _bg_start():
                try:
                    self._ensure_model(input_topic)
                except Exception as error:  # noqa: BLE001
                    # The outcome is published before the reservation is
                    # dropped, so nobody sees "not loading, no error" and
                    # starts a second attempt on a failed first.
                    with self._nodes_lock:
                        self._model_load_retryable = isinstance(
                            error, PoseEngineAdmissionError)
                        self._model_load_error = str(error)
                        self._model_load_status = None
                        self._model_loading = False
                    log.error(f"[pose] engine load failed: {error}", exc_info=True)
                    return
                with self._nodes_lock:
                    self._model_load_status = None
                    self._model_loading = False
                try:
                    self._start_node(node_key, input_topic)
                except Exception as error:  # noqa: BLE001
                    with self._nodes_lock:
                        self._model_load_error = str(error)
                    log.error(f"[pose] engine load failed: {error}", exc_info=True)

            try:
                threading.Thread(target=_bg_start, daemon=True,
                                 name="pose_model_load").start()
            except Exception as error:  # noqa: BLE001 — e.g. no thread under pressure
                # Nothing was attempted: hand the reservation back exactly as
                # it was found, so a later start can try again.
                with self._nodes_lock:
                    (self._model_load_error, self._model_load_retryable,
                     self._model_load_status) = previous
                    self._model_loading = False
                log.error(f"[pose] could not start the engine load thread: {error}")
                return {"state": "error",
                        "message": f"Engine load could not be started: {error}"}
            return {"state": "loading", "input": input_topic or "",
                    "output": output_topic_for(input_topic),
                    "message": "Engine loading in background, will start automatically"}

        return self._start_node(node_key, input_topic)

    def _config(self, args: dict, instance_id: str) -> dict:
        cfg = {k: v for k, v in args.items()
               if k not in ('action', 'instance_id') and v is not None and v != ''}
        if instance_id:
            with self._nodes_lock:
                self._instance_configs[instance_id] = cfg
                running = instance_id in self._nodes
            # A running instance is retired; the next start picks the new config
            # up. Rebuilding thresholds under a live worker would change what
            # the rules mean halfway through a window.
            if running:
                self._retire_node(instance_id)
            return {"status": "configured", "instance_id": instance_id, "config": cfg}

        if "confidence" in cfg:
            self._confidence = float(cfg["confidence"])
        if "fps" in cfg:
            self._fps = _fps_number(_finite_fps(cfg["fps"], self._fps))
        if "kpt_confidence" in cfg:
            self._kpt_confidence = float(cfg["kpt_confidence"])
        # The fall thresholds reach a node through _merged_config, which falls
        # back to _plugin_cfg — so this branch has to write there rather than
        # to an attribute. They were the only three of the twenty-eight schema
        # fields with no branch here at all: set without an instance_id they
        # were dropped on the floor while the call still answered "configured".
        for key in _THRESHOLD_KEYS:
            if key != "kpt_confidence" and key in cfg:
                self._plugin_cfg[key] = float(cfg[key])
        if "max_persons" in cfg:
            self._max_persons = int(cfg["max_persons"])
        if "publish_keypoints" in cfg:
            self._publish_keypoints = _keypoint_level(cfg["publish_keypoints"])
        if "publish_bbox" in cfg:
            self._publish_bbox = bool(cfg["publish_bbox"])
        if "publish_overlay" in cfg:
            self._publish_overlay = bool(cfg["publish_overlay"])
        if "publish_gesture_events" in cfg:
            self._publish_gesture_events = bool(cfg["publish_gesture_events"])
        if "gesture_whitelist" in cfg:
            self._gesture_whitelist = _gesture_whitelist(cfg["gesture_whitelist"])
        if "gesture_hold_s" in cfg:
            self._gesture_hold_s = float(cfg["gesture_hold_s"])
        if "gesture_release_s" in cfg:
            self._gesture_release_s = float(cfg["gesture_release_s"])
        if "gesture_cooldown_s" in cfg:
            self._gesture_cooldown_s = float(cfg["gesture_cooldown_s"])
        if "gesture_min_score" in cfg:
            self._gesture_min_score = float(cfg["gesture_min_score"])
        if "hands" in cfg:
            self._hands = _hands_enabled(cfg["hands"])
        if "hand_interval_s" in cfg:
            self._hand_interval_s = float(cfg["hand_interval_s"])
        if "hand_max_rois" in cfg:
            self._hand_max_rois = int(cfg["hand_max_rois"])
        if "hand_min_forearm_px" in cfg:
            self._hand_min_forearm_px = float(cfg["hand_min_forearm_px"])
        if "hand_hold_s" in cfg:
            self._hand_hold_s = float(cfg["hand_hold_s"])
        if "hand_confidence" in cfg:
            self._hand_confidence = float(cfg["hand_confidence"])
        if "publish_hand_keypoints" in cfg:
            self._publish_hand_keypoints = _keypoint_level(
                cfg["publish_hand_keypoints"])
        if "action_window_s" in cfg:
            self._action_window_s = float(cfg["action_window_s"])
        if "action_backend" in cfg:
            self._action_backend = self._migrate_backend(str(cfg["action_backend"]))
        if "action_min_score" in cfg:
            self._action_min_score = float(cfg["action_min_score"])
        if "darvin_candidate" in cfg:
            self._darvin_candidate = str(cfg["darvin_candidate"])
        if "official_action_manifest" in cfg:
            self._official_action_manifest = str(cfg["official_action_manifest"])
        if "official_action_min_score" in cfg:
            self._official_action_min_score = float(cfg["official_action_min_score"])
        if "label_hold" in cfg:
            self._label_hold = int(cfg["label_hold"])
        if "activity_interval_s" in cfg:
            self._activity_interval_s = float(cfg["activity_interval_s"])
        if "activity_mode" in cfg:
            self._activity_mode = str(cfg["activity_mode"])
        if "activity_segment_pause_s" in cfg:
            self._activity_segment_pause_s = max(0.05, float(cfg["activity_segment_pause_s"]))
        if "activity_first_live_s" in cfg:
            self._activity_first_live_s = max(0.0, float(cfg["activity_first_live_s"]))
        if "activity_first_live_fallback_s" in cfg:
            self._activity_first_live_fallback_s = max(0.0, float(cfg["activity_first_live_fallback_s"]))
        if "activity_min_flush_gap_s" in cfg:
            self._activity_min_flush_gap_s = max(0.0, float(cfg["activity_min_flush_gap_s"]))
        if "activity_live_motion_thresh" in cfg:
            self._activity_live_motion_thresh = max(0.0, float(cfg["activity_live_motion_thresh"]))
        if "activity_suppress_early_none_s" in cfg:
            self._activity_suppress_early_none_s = max(0.0, float(cfg["activity_suppress_early_none_s"]))
        if "activity_max_unflushed_s" in cfg:
            self._activity_max_unflushed_s = max(0.0, float(cfg["activity_max_unflushed_s"]))
        if "activity_skip_stop_flush_if_emitted" in cfg:
            self._activity_skip_stop_flush_if_emitted = bool(cfg["activity_skip_stop_flush_if_emitted"])
        if "activity_cpu_first_live_ske" in cfg:
            self._activity_cpu_first_live_ske = bool(cfg["activity_cpu_first_live_ske"])
        if "activity_score_calibration" in cfg:
            self._activity_score_calibration = _parse_score_calibration(cfg["activity_score_calibration"])
        if "activity_suppress_live_none" in cfg:
            self._activity_suppress_live_none = bool(cfg["activity_suppress_live_none"])
        if "activity_none_score_cap" in cfg:
            self._activity_none_score_cap = _parse_none_score_cap(cfg["activity_none_score_cap"])
        if "activity_carry_min_span_s" in cfg:
            self._activity_carry_min_span_s = max(0.0, float(cfg["activity_carry_min_span_s"]))
        if "activity_none_min_prob" in cfg:
            self._activity_none_min_prob = max(0.0, float(cfg["activity_none_min_prob"]))
        if "activity_none_max_alt_prob" in cfg:
            self._activity_none_max_alt_prob = max(0.0, float(cfg["activity_none_max_alt_prob"]))
        if "activity_none_min_alt_prob" in cfg:
            self._activity_none_min_alt_prob = max(0.0, float(cfg["activity_none_min_alt_prob"]))
        if "activity_none_min_span_s" in cfg:
            self._activity_none_min_span_s = max(0.0, float(cfg["activity_none_min_span_s"]))
        if "activity_use_tensorrt" in cfg:
            self._activity_use_tensorrt = bool(cfg["activity_use_tensorrt"])
        if "shared_action_rpc" in cfg:
            self._shared_action_rpc = bool(cfg["shared_action_rpc"])
        for key in _THRESHOLD_KEYS:
            if key in cfg:
                self._plugin_cfg[key] = cfg[key]
        return {"status": "configured", "config": cfg}
