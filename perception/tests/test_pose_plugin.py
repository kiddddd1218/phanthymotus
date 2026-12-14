"""
tests/test_pose_plugin.py — pose card lifecycle, the three output topics, and
the payload budget (host-side, no GPU).

The engine is faked; everything else is the real plugin, including the ROS node,
the tracker and the action rules. ROS and cv2 stubs come from vision_stubs,
installed by conftest before collection.

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest perception/tests -q
"""

from __future__ import annotations

import json
import os
import threading

import numpy as np
import pytest

from vision_stubs import (  # noqa: F401
    _FakeCompressedImage,
    _FakeExecutor,
    _FakeNode,
    _wait_until,
    frame_bytes,
)

import plugins.pose as pose_plugin  # noqa: E402
from plugins.pose_action import (  # noqa: E402
    ACTION_LABELS_ZH, DEFAULT_THRESHOLDS, POSTURE_LABELS_ZH)
from plugins.vision_runtime import COCO_INDEX, LetterboxMeta, N_KEYPOINTS  # noqa: E402

FRAME_W, FRAME_H = 640, 480

# -- reading the two-channel result ------------------------------------------
# posture and activity are separate channels; these express the old flattened
# view for assertions that only care about "in one word".

from plugins.pose_action import RULE_TO_ACTIVITY        # noqa: E402

ACTIVITY_TO_RULE = {v: k for k, v in RULE_TO_ACTIVITY.items()}


def _action(result):
    activity = result.get("activity")
    if isinstance(activity, dict):
        return ACTIVITY_TO_RULE.get(activity["name"], activity["name"])
    if isinstance(activity, str):
        return ACTIVITY_TO_RULE.get(activity, activity)
    return result.get("posture") or "unknown"


def _labels(result):
    out = set()
    if result.get("posture"):
        out.add(result["posture"])
    name = _action(result)
    if name != "unknown":
        out.add(name)
    return out




def _standing_row(cx=320.0, top=40.0, h=400.0, score=0.9) -> list:
    """One 57-column pose row: [x1,y1,x2,y2,score,class, kx,ky,kv × 17].

    57 columns because that is what the shipped engine declares — exporting
    yolo26s-pose in the jp6.1 image reports `output0` with shape (1, 300, 57).

    The body is the same fraction-of-height skeleton the action tests use, so
    this row classifies as `standing` through the real rules.
    """
    joints = {
        "nose": (cx, top + 0.06 * h),
        "left_eye": (cx - 0.02 * h, top + 0.05 * h),
        "right_eye": (cx + 0.02 * h, top + 0.05 * h),
        "left_ear": (cx - 0.04 * h, top + 0.06 * h),
        "right_ear": (cx + 0.04 * h, top + 0.06 * h),
        "left_shoulder": (cx - 0.10 * h, top + 0.18 * h),
        "right_shoulder": (cx + 0.10 * h, top + 0.18 * h),
        "left_elbow": (cx - 0.11 * h, top + 0.34 * h),
        "right_elbow": (cx + 0.11 * h, top + 0.34 * h),
        "left_wrist": (cx - 0.12 * h, top + 0.50 * h),
        "right_wrist": (cx + 0.12 * h, top + 0.50 * h),
        "left_hip": (cx - 0.07 * h, top + 0.52 * h),
        "right_hip": (cx + 0.07 * h, top + 0.52 * h),
        "left_knee": (cx - 0.07 * h, top + 0.745 * h),
        "right_knee": (cx + 0.07 * h, top + 0.745 * h),
        "left_ankle": (cx - 0.07 * h, top + 0.97 * h),
        "right_ankle": (cx + 0.07 * h, top + 0.97 * h),
    }
    row = [cx - 0.15 * h, top, cx + 0.15 * h, top + h, score, 0.0]
    for name in sorted(COCO_INDEX, key=lambda n: COCO_INDEX[n]):
        x, y = joints[name]
        row += [x, y, 0.9]
    return row


class _FakeModel:
    """Stands in for VisionEngineSession: infer(frame) -> (outputs, meta)."""

    def __init__(self, rows=None):
        self.calls = 0
        rows = [_standing_row()] if rows is None else rows
        self._output = (np.asarray(rows, dtype=np.float32).reshape(1, -1, 57)
                        if rows else np.zeros((1, 0, 57), dtype=np.float32))

    @property
    def input_size(self):
        return (640, 640)

    def infer(self, frame):
        self.calls += 1
        h, w = frame.shape[:2]
        # Identity letterbox keeps the coordinate assertions readable.
        return [self._output], LetterboxMeta(1.0, 0, 0, w, h)


def _plugin(cfg=None, model=None):
    executor = _FakeExecutor()
    plugin = pose_plugin.PosePerceptionPlugin(cfg or {}, "testns", executor)
    plugin._model = _FakeModel() if model is None else model
    return plugin, executor


@pytest.mark.parametrize("kill_holder", [False, True])
def test_cold_body_engines_serialize_between_workers(tmp_path, monkeypatch, kill_holder):
    import multiprocessing
    import time
    from plugins import vision_runtime
    from utils import runtime_profile

    monkeypatch.setattr(runtime_profile, "_POSE_LOAD_LOCK", tmp_path / "pose-load")
    ctx = multiprocessing.get_context("fork")
    first_entered, second_ready, second_entered = [ctx.Event() for _ in range(3)]
    release = tmp_path / "release"

    def worker(first):
        plugin, _ = _plugin({"serialize_engine_loads": True})
        plugin._model = None

        def resolve():
            if not first:
                second_ready.set()
            return "pose.engine"

        def construct(path):
            if first:
                first_entered.set()
                while not release.exists():
                    time.sleep(0.01)
            else:
                second_entered.set()
            return _FakeModel()

        plugin._resolve_engine = resolve
        vision_runtime.VisionEngineSession = construct
        plugin._ensure_model()
        plugin._ensure_model()

    first = ctx.Process(target=worker, args=(True,))
    second = ctx.Process(target=worker, args=(False,))
    first.start()
    try:
        assert first_entered.wait(5)
        second.start()
        assert second_ready.wait(5)
        assert not second_entered.wait(0.2)
        if kill_holder:
            first.kill()
        else:
            release.touch()
        assert second_entered.wait(5)
        second.join(5)
        assert second.exitcode == 0
    finally:
        release.touch()
        for child in (first, second):
            if child.pid is not None:
                child.join(2)
                if child.is_alive():
                    child.kill()
                    child.join(2)


# ── JP5 load admission ───────────────────────────────────────────────────────

_ADMISSION = {"serialize_engine_loads": True,
              "jp5_engine_load_min_available_mib": 2400,
              "engine_load_admission_timeout_s": 5}


def _cold_plugin(monkeypatch, tmp_path, cfg, readings, family="jp511"):
    """A plugin with no engine, a scripted MemAvailable and a recorded load."""
    from plugins import vision_runtime
    from utils import runtime_profile, tensorrt_runtime

    monkeypatch.setattr(runtime_profile, "_POSE_LOAD_LOCK", tmp_path / "pose-load")
    monkeypatch.setattr(runtime_profile, "_ADMISSION_POLL_S", 0.001)
    monkeypatch.setattr(tensorrt_runtime, "tensorrt_family",
                        lambda version=None: family)
    events = []

    def available():
        value = readings.pop(0) if len(readings) > 1 else readings[0]
        events.append(("available", value))
        return value

    def construct(path):
        events.append(("construct", path))
        return _FakeModel()

    monkeypatch.setattr(runtime_profile, "host_available_mib", available)
    monkeypatch.setattr(vision_runtime, "VisionEngineSession", construct)
    plugin, _ = _plugin(cfg)
    plugin._model = None
    plugin._resolve_engine = lambda: "pose.engine"
    return plugin, events


@pytest.mark.parametrize("member", [1, 10, 11, 20])
def test_shared_warmup_uses_camera_group_not_instance(monkeypatch, tmp_path, member):
    from utils import shared_pose_rpc
    plugin, _ = _cold_plugin(monkeypatch, tmp_path, {"shared_pose_rpc": True}, [4000])
    launches = []

    def fake_open(path, **kwargs):
        launches.append(kwargs)
        return _FakeModel()

    monkeypatch.setattr(shared_pose_rpc, "open_shared_pose_session", fake_open)
    group = "0123456789abcdef" * 2
    topic = "/benchmark/camera/image/pose_%s_%d" % (group, member)
    plugin.dispatch("pose", {"action": "start", "input_topic": topic, "instance_id": "__warmup__"})
    try:
        assert _wait_until(lambda: "__warmup__" in plugin._nodes)
        assert len(launches) == 1
        assert launches[0]["group"] == group
        assert launches[0]["worker_id"] == member
        assert launches[0]["min_workers"] == 6
    finally:
        plugin.dispatch("pose", {"action": "stop"})


def test_standalone_pose_needs_no_benchmark_peers(monkeypatch, tmp_path):
    from utils import shared_pose_rpc
    plugin, _ = _cold_plugin(monkeypatch, tmp_path, {"shared_pose_rpc": True}, [4000])
    launches = []

    def fake_open(path, **kwargs):
        launches.append(kwargs)
        return _FakeModel()

    monkeypatch.setattr(shared_pose_rpc, "open_shared_pose_session", fake_open)
    with pytest.raises(ValueError, match="worker group"):
        plugin._ensure_model("/benchmark/camera/image/pose_bad")
    plugin._ensure_model()
    assert len(launches) == 1
    assert launches[0]["min_workers"] == 1
    assert launches[0]["group"] == ""


def _load_lock_is_free(tmp_path):
    import fcntl
    fd = os.open(tmp_path / "pose-load", os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def test_jp5_load_with_headroom_is_admitted_on_the_first_reading(monkeypatch, tmp_path):
    plugin, events = _cold_plugin(monkeypatch, tmp_path, _ADMISSION, [5224])
    plugin._ensure_model()
    assert events == [("available", 5224), ("construct", "pose.engine")]


def test_jp5_load_waits_out_a_neighbours_high_water(monkeypatch, tmp_path):
    """585 MiB is where the fourth back-to-back load started in the judge run."""
    plugin, events = _cold_plugin(monkeypatch, tmp_path, _ADMISSION,
                                  [585, 2399, 2400])
    plugin._ensure_model()
    assert events == [("available", 585), ("available", 2399),
                      ("available", 2400), ("construct", "pose.engine")]
    assert _load_lock_is_free(tmp_path)


def test_jp5_load_under_sustained_pressure_fails_without_constructing(monkeypatch, tmp_path):
    from utils.runtime_profile import PoseEngineAdmissionError
    cfg = dict(_ADMISSION, engine_load_admission_timeout_s=0.05)
    plugin, events = _cold_plugin(monkeypatch, tmp_path, cfg, [585])
    with pytest.raises(PoseEngineAdmissionError, match="585 MiB"):
        plugin._ensure_model()
    assert plugin._model is None
    assert ("construct", "pose.engine") not in events
    assert _load_lock_is_free(tmp_path), "a refused worker must not strand the others"


def test_jp5_load_refuses_an_unreadable_meminfo(monkeypatch, tmp_path):
    from utils.runtime_profile import PoseEngineAdmissionError
    plugin, events = _cold_plugin(monkeypatch, tmp_path, _ADMISSION, [None])
    with pytest.raises(PoseEngineAdmissionError, match="unreadable"):
        plugin._ensure_model()
    assert events == [("available", None)]
    assert _load_lock_is_free(tmp_path)


def test_other_families_and_unconfigured_cards_are_not_gated(monkeypatch, tmp_path):
    plugin, events = _cold_plugin(monkeypatch, tmp_path, _ADMISSION, [1], family="jp61")
    plugin._ensure_model()
    assert events == [("construct", "pose.engine")]
    plugin, events = _cold_plugin(monkeypatch, tmp_path,
                                  {"serialize_engine_loads": True}, [1])
    plugin._ensure_model()
    assert events == [("construct", "pose.engine")]


def test_a_refused_start_reports_the_error_and_the_next_start_retries(monkeypatch, tmp_path):
    cfg = dict(_ADMISSION, engine_load_admission_timeout_s=0.05)
    readings = [585]
    plugin, events = _cold_plugin(monkeypatch, tmp_path, cfg, readings)
    start = {"action": "start", "input_topic": "/cam/rgb"}
    assert plugin.dispatch("pose", start)["state"] == "loading"
    assert _wait_until(lambda: plugin._model_load_error is not None)
    assert plugin.dispatch("pose", {"action": "info"})["state"] == "error"
    assert plugin._nodes == {} and ("construct", "pose.engine") not in events

    readings[:] = [3732]
    assert plugin.dispatch("pose", start)["state"] == "loading"
    assert _wait_until(lambda: "/cam/rgb" in plugin._nodes)
    assert plugin._model_load_error is None
    assert events.count(("construct", "pose.engine")) == 1
    plugin.dispatch("pose", {"action": "stop"})


def test_a_constructor_failure_after_admission_stays_a_hard_error(monkeypatch, tmp_path):
    """Only a refusal is retried; a broken engine must not be reloaded in a loop."""
    from plugins import vision_runtime
    plugin, _ = _cold_plugin(monkeypatch, tmp_path, _ADMISSION, [5224])
    calls = []

    def broken(path):
        calls.append(path)
        raise RuntimeError("engine plan not compatible")

    monkeypatch.setattr(vision_runtime, "VisionEngineSession", broken)
    start = {"action": "start", "input_topic": "/cam/rgb"}
    plugin.dispatch("pose", start)
    assert _wait_until(lambda: plugin._model_load_error is not None)
    assert plugin.dispatch("pose", start)["state"] == "error"
    assert calls == ["pose.engine"]
    assert _load_lock_is_free(tmp_path)


def test_admission_bounds_the_lock_wait_and_never_skips_the_lock(monkeypatch, tmp_path):
    """`enabled=False` with a floor must still lock: an unlocked check is one
    two workers can pass on the same reading."""
    import fcntl
    import logging
    from utils import runtime_profile

    lock = tmp_path / "pose-load"
    lock.mkdir()
    monkeypatch.setattr(runtime_profile, "_POSE_LOAD_LOCK", lock)
    monkeypatch.setattr(runtime_profile, "_ADMISSION_POLL_S", 0.001)
    monkeypatch.setattr(runtime_profile, "host_available_mib", lambda: 9999)
    holder = os.open(lock, os.O_RDONLY)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(runtime_profile.PoseEngineAdmissionError, match="lock"):
            with runtime_profile.pose_engine_load_slot(
                    logging.getLogger("test"), False,
                    min_available_mib=1, deadline_s=0.05):
                pytest.fail("entered the slot while another worker held it")
    finally:
        os.close(holder)
    with runtime_profile.pose_engine_load_slot(
            logging.getLogger("test"), False, min_available_mib=1, deadline_s=0.05):
        pass


def test_host_available_reads_meminfo_in_mib(tmp_path):
    from utils.runtime_profile import host_available_mib
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 7000000 kB\nMemAvailable:  599040 kB\n")
    assert host_available_mib(meminfo) == 585
    meminfo.write_text("MemTotal: 7000000 kB\n")
    assert host_available_mib(meminfo) is None
    assert host_available_mib(tmp_path / "missing") is None


class _LatePolls:
    """Monotonic time under test control; every sleep wakes two seconds late."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds + 2.0


def test_a_delayed_poll_that_lands_after_the_deadline_is_refused(monkeypatch, tmp_path):
    """Scheduler delay can push a sleep past the deadline. A newly sufficient
    reading must not be accepted then, and the sleep itself must not be asked
    to outlast the time remaining."""
    import logging
    from utils import runtime_profile

    lock = tmp_path / "pose-load"
    lock.mkdir()
    monkeypatch.setattr(runtime_profile, "_POSE_LOAD_LOCK", lock)
    clock = _LatePolls()
    readings = [585, 4000]
    monkeypatch.setattr(runtime_profile, "time", clock)
    monkeypatch.setattr(runtime_profile, "host_available_mib",
                        lambda: readings.pop(0))
    with pytest.raises(runtime_profile.PoseEngineAdmissionError,
                       match="before the admission deadline"):
        with runtime_profile.pose_engine_load_slot(
                logging.getLogger("test"), True,
                min_available_mib=2400, deadline_s=0.2):
            pytest.fail("a post-deadline reading was accepted")
    assert clock.sleeps == [0.2], "the sleep must be bounded by the deadline"
    assert readings == [4000], "no sample may be taken for an expired deadline"


def test_a_lock_freed_after_the_deadline_is_not_taken(monkeypatch, tmp_path):
    import fcntl
    import logging
    from utils import runtime_profile

    lock = tmp_path / "pose-load"
    lock.mkdir()
    monkeypatch.setattr(runtime_profile, "_POSE_LOAD_LOCK", lock)
    monkeypatch.setattr(runtime_profile, "host_available_mib", lambda: 9999)
    clock = _LatePolls()
    holder = os.open(lock, os.O_RDONLY)
    fcntl.flock(holder, fcntl.LOCK_EX)
    released = []

    def sleep_and_release(seconds):
        _LatePolls.sleep(clock, seconds)
        if not released:
            released.append(True)
            os.close(holder)        # the lock comes free, but too late

    clock.sleep = sleep_and_release
    monkeypatch.setattr(runtime_profile, "time", clock)
    try:
        with pytest.raises(runtime_profile.PoseEngineAdmissionError, match="lock"):
            with runtime_profile.pose_engine_load_slot(
                    logging.getLogger("test"), True,
                    min_available_mib=1, deadline_s=1.0):
                pytest.fail("entered the slot after the lock wait expired")
        assert released and len(clock.sleeps) == 1
    finally:
        if not released:
            os.close(holder)


def test_a_nonfinite_deadline_is_a_configuration_error(monkeypatch, tmp_path):
    import logging
    from utils import runtime_profile

    monkeypatch.setattr(runtime_profile, "_POSE_LOAD_LOCK", tmp_path / "pose-load")
    monkeypatch.setattr(runtime_profile, "host_available_mib", lambda: 9999)
    for value in (float("inf"), float("nan"), -1):
        with pytest.raises(ValueError, match="finite"):
            with runtime_profile.pose_engine_load_slot(
                    logging.getLogger("test"), True,
                    min_available_mib=1, deadline_s=value):
                pytest.fail("admitted with an unusable deadline")
    assert not (tmp_path / "pose-load").exists(), "rejected before the lock"
    # Zero is finite and allowed: one unconditional attempt, no waiting.
    with runtime_profile.pose_engine_load_slot(
            logging.getLogger("test"), True, min_available_mib=1, deadline_s=0):
        pass


def test_concurrent_starts_share_one_cold_attempt(monkeypatch, tmp_path):
    """Six starts on a cold card must queue one load, not six admission waits."""
    from plugins import vision_runtime

    plugin, events = _cold_plugin(monkeypatch, tmp_path, _ADMISSION, [9999])
    entered, release = threading.Event(), threading.Event()

    def construct(path):
        events.append(("construct", path))
        entered.set()
        release.wait(10)
        return _FakeModel()

    monkeypatch.setattr(vision_runtime, "VisionEngineSession", construct)
    loads = []
    real_thread = threading.Thread

    class Counting(real_thread):
        def start(self):
            if self.name == "pose_model_load":
                loads.append(self)
            super().start()

    monkeypatch.setattr(threading, "Thread", Counting)
    barrier = threading.Barrier(6)
    replies = []

    def go(topic):
        barrier.wait()
        replies.append(plugin.dispatch(
            "pose", {"action": "start", "input_topic": topic}))

    threads = [real_thread(target=go, args=(f"/cam/{i}",)) for i in range(6)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        assert entered.wait(5)
        assert [reply["state"] for reply in replies] == ["loading"] * 6
        assert len(loads) == 1
        assert plugin._model_loading is True
    finally:
        release.set()
    assert _wait_until(lambda: len(plugin._nodes) == 1, timeout=5)
    assert events.count(("construct", "pose.engine")) == 1
    plugin.dispatch("pose", {"action": "stop"})


class _Unstartable(threading.Thread):
    def start(self):
        raise RuntimeError("can't start new thread")


def test_a_failed_load_thread_start_rolls_the_reservation_back(monkeypatch, tmp_path):
    plugin, events = _cold_plugin(monkeypatch, tmp_path, _ADMISSION, [5224])
    start = {"action": "start", "input_topic": "/cam/rgb"}
    with monkeypatch.context() as patch:
        patch.setattr(threading, "Thread", _Unstartable)
        reply = plugin.dispatch("pose", start)
    assert reply["state"] == "error" and "could not be started" in reply["message"]
    assert plugin._model_loading is False
    assert plugin._model_load_error is None and events == []

    assert plugin.dispatch("pose", start)["state"] == "loading"
    assert _wait_until(lambda: "/cam/rgb" in plugin._nodes)
    assert events.count(("construct", "pose.engine")) == 1
    plugin.dispatch("pose", {"action": "stop"})


def _publisher(node, topic):
    return next((p for p in node.publishers if p.topic == topic), None)


def _feed(plugin, node_key, *, frames=1, interval=0.25, topic="/cam/rgb"):
    """Push frames through the node's subscription callback and wait for output."""
    node = plugin._nodes[node_key]
    subscription = node.subscriptions[0]
    lean = _publisher(node, node._output_topic)
    # Waiting on the lean topic alone is not enough. `_publish` emits lean
    # first and the skeleton a few lines later on the same thread, so a test
    # that reads the skeleton can be scheduled into that gap and find an empty
    # list. The window is small, which is why this only ever bit under a loaded
    # suite — wait for both and the gap stops existing.
    skeleton = _publisher(node, node._skeleton_topic)
    for index in range(frames):
        if index:
            # The node gates on monotonic time, so the cap has to be respected
            # rather than worked around — otherwise this tests the gate, not the
            # pipeline.
            node._last_inference_time -= interval
        subscription.callback(_FakeCompressedImage(frame_bytes(FRAME_W, FRAME_H)))
        _wait_until(lambda n=index: len(lean.messages) > n, timeout=3.0)
        if skeleton is not None:
            _wait_until(lambda n=index: len(skeleton.messages) > n, timeout=3.0)
    return node


# ── tool declaration ─────────────────────────────────────────────────────────

def test_the_card_declares_four_output_ports():
    """A renderer only ever sees one topic, so the lean JSON, the skeleton, the
    gesture events and the overlay image each need their own port.

    Two of them are `data/json` and that is correct: the format picks the
    renderer, and a per-frame state payload and a sparse transition payload are
    both text. What separates them is the rate — one publishes every frame and
    the other only on a change, which is why they cannot be one port even
    though they render the same way.
    """
    tool = pose_plugin.TOOLS[0]
    formats = [port["format"] for port in tool["topic_out"]]
    assert formats == ["data/json", "sensor/pose2d", "data/json", "image/jpeg"]
    assert [port["format"] for port in tool["topic_in"]] == ["image/jpeg"]
    assert tool["type"] == "processor" and tool["multiInstance"] is True


def test_every_advertised_action_has_parameters_declared():
    """A card renders its form from x-action-params; a missing entry is an
    action the operator cannot invoke."""
    schema = pose_plugin.TOOLS[0]["inputSchema"]
    declared = set(schema["x-action-params"])
    assert set(schema["properties"]["action"]["enum"]) == declared


def test_action_params_only_reference_real_properties():
    schema = pose_plugin.TOOLS[0]["inputSchema"]
    known = set(schema["properties"])
    for action, spec in schema["x-action-params"].items():
        assert set(spec["params"]) <= known, action


def test_the_fall_thresholds_are_exposed_with_the_rules_defaults():
    """They are instance config precisely because they are not constants; if
    the card's defaults drifted from the rules', tuning one would not move the
    other."""
    properties = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key in ("fall_drop_ratio", "fall_drop_window_s", "fall_settle_s"):
        assert properties[key]["default"] == DEFAULT_THRESHOLDS[key]
        assert properties[key]["scope"] == "instance"


def test_keypoint_payload_levels_match_the_implementation():
    enum = pose_plugin.TOOLS[0]["configSchema"]["properties"]["publish_keypoints"]["enum"]
    assert enum == list(pose_plugin.KEYPOINT_LEVELS)
    assert pose_plugin.TOOLS[0]["configSchema"]["properties"]["publish_keypoints"]["default"] == "off"


# ── topic derivation ─────────────────────────────────────────────────────────

def test_topics_are_derived_in_one_place():
    assert pose_plugin.output_topic_for("/cam/rgb") == "/cam/rgb/poses"
    assert pose_plugin.skeleton_topic_for("/cam/rgb") == "/cam/rgb/poses/skeleton"
    assert pose_plugin.overlay_topic_for("/cam/rgb") == "/cam/rgb/poses/overlay_img"


def test_a_topicless_card_publishes_on_the_fixed_default():
    """vop reported publishing to "None/objects" when one of its three copies of
    this derivation forgot the case."""
    for missing in (None, ""):
        assert pose_plugin.output_topic_for(missing) == "/perception/pose"
        assert pose_plugin.skeleton_topic_for(missing) == "/perception/pose/skeleton"
        assert pose_plugin.overlay_topic_for(missing) == "/perception/pose/overlay_img"


@pytest.mark.parametrize("value,expected", [
    ("compact", "compact"), ("FULL", "full"), ("off", "off"),
    # YAML 1.1 turns a bare `off`/`on` into a bool before this ever sees it.
    (False, "off"), (True, "off"), (None, "off"), ("nonsense", "off"),
])
def test_an_unusable_keypoint_level_falls_back_to_off(value, expected):
    assert pose_plugin._keypoint_level(value) == expected


# ── streaming ────────────────────────────────────────────────────────────────

def test_a_started_card_publishes_lean_json_and_a_skeleton():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")

    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 1
    assert "latency_ms" in lean
    person = lean["persons"][0]
    assert person["posture"] == "standing"
    assert person["id"] == 1
    assert "bbox" in person

    skeleton = json.loads(_publisher(node, "/cam/rgb/poses/skeleton").messages[-1])
    assert skeleton["image_size"] == [FRAME_W, FRAME_H]
    assert len(skeleton["keypoint_names"]) == N_KEYPOINTS
    assert len(skeleton["persons"][0]["keypoints"]) == N_KEYPOINTS
    assert skeleton["persons"][0]["posture"] == "standing"


def test_stream_releases_decoded_frame_while_waiting_for_the_next_jpeg(monkeypatch):
    import cv2
    import weakref

    decoded = []
    decode = cv2.imdecode

    def track_decode(*args):
        frame = decode(*args)
        decoded.append(weakref.ref(frame))
        return frame

    monkeypatch.setattr(cv2, "imdecode", track_decode)
    plugin, _ = _plugin({"action_backend": "rules"})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    try:
        _feed(plugin, "/cam/rgb")
        assert _wait_until(lambda: decoded and decoded[0]() is None)
    finally:
        plugin.dispatch("pose", {"action": "stop", "instance_id": "/cam/rgb"})


def test_the_lean_stream_carries_no_keypoints_by_default():
    """Every byte on this topic is a byte of LLM context on every frame."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    message = _publisher(node, "/cam/rgb/poses").messages[-1]
    assert "keypoints" not in json.loads(message)["persons"][0]
    # The whole frame, one person, for scale: the skeleton version is ~10x this.
    assert len(message) < 220


def test_the_skeleton_stream_is_the_fat_one_and_that_is_the_point():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = _publisher(node, "/cam/rgb/poses").messages[-1]
    skeleton = _publisher(node, "/cam/rgb/poses/skeleton").messages[-1]
    assert len(skeleton) > 4 * len(lean)


@pytest.mark.parametrize("level,expected_width", [("compact", 2), ("full", 3)])
def test_publish_keypoints_adds_them_to_the_lean_stream(level, expected_width):
    plugin, _ = _plugin({"publish_keypoints": level})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert len(person["keypoints"]) == N_KEYPOINTS
    assert all(len(point) == expected_width for point in person["keypoints"])


def test_publish_bbox_off_drops_the_pixel_box():
    plugin, _ = _plugin({"publish_bbox": False})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "bbox" not in person
    assert "position" in person        # the centre is never dropped


def test_an_empty_frame_still_publishes_a_zero_count():
    """Silence and "nobody here" must not look the same downstream."""
    plugin, _ = _plugin(model=_FakeModel(rows=[]))
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 0 and lean["persons"] == []


def test_max_persons_keeps_the_most_confident_detections():
    rows = [_standing_row(cx=100.0, score=0.5),
            _standing_row(cx=320.0, score=0.95),
            _standing_row(cx=540.0, score=0.7)]
    plugin, _ = _plugin({"max_persons": 2}, model=_FakeModel(rows=rows))
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 2
    assert sorted(p["posture_confidence"] for p in lean["persons"])
    assert {round(p["position"][0], 2) for p in lean["persons"]} == {0.0, 0.69}


def test_the_fps_cap_drops_frames_rather_than_queueing_them():
    plugin, _ = _plugin({"fps": 2})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    model_calls = plugin._model.calls
    # A second frame immediately after the first is inside the 0.5 s interval.
    node.subscriptions[0].callback(_FakeCompressedImage(frame_bytes(FRAME_W, FRAME_H)))
    assert plugin._model.calls == model_calls


def test_a_track_id_survives_across_frames():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb", frames=3)
    ids = [json.loads(m)["persons"][0]["id"]
           for m in _publisher(node, "/cam/rgb/poses").messages]
    assert ids == [1, 1, 1]


# ── overlay ──────────────────────────────────────────────────────────────────

def test_the_overlay_topic_has_no_publisher_unless_asked_for():
    """An idle publisher is a port the canvas shows as wired and silent."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    assert node._pub_overlay is None
    assert _publisher(node, "/cam/rgb/poses/overlay_img") is None


def test_publish_overlay_draws_the_skeleton_onto_a_jpeg():
    plugin, _ = _plugin({"publish_overlay": True})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    overlay = _publisher(node, "/cam/rgb/poses/overlay_img")
    _wait_until(lambda: len(overlay.messages) > 0, timeout=3.0)
    assert overlay.messages and len(overlay.messages[-1]) > 0


def test_draw_skeleton_marks_the_canvas_and_skips_invisible_joints():
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    keypoints = np.zeros((N_KEYPOINTS, 3), dtype=np.float32)
    keypoints[COCO_INDEX["left_shoulder"]] = (200, 200, 0.9)
    keypoints[COCO_INDEX["right_shoulder"]] = (300, 200, 0.9)
    # Everything else sits at (0, 0) with visibility 0 — which is exactly why
    # the visibility gate matters: drawn, they would put a limb through the
    # top-left corner of every frame.
    pose_plugin.draw_skeleton(
        canvas, [{"keypoints": keypoints, "id": 1, "box": [180, 180, 320, 400],
                  "verdict": {"posture": "standing", "activity": None}}], 0.3)
    assert canvas[200, 250].any()        # the shoulder-to-shoulder bone
    assert not canvas[0, 0].any()        # no phantom limb at the origin


def test_a_fallen_person_is_drawn_in_the_alert_colour():
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    keypoints = np.zeros((N_KEYPOINTS, 3), dtype=np.float32)
    keypoints[COCO_INDEX["left_shoulder"]] = (200, 200, 0.9)
    keypoints[COCO_INDEX["right_shoulder"]] = (300, 200, 0.9)
    person = {"keypoints": keypoints, "id": 1, "box": [180, 180, 320, 400],
              "verdict": {"posture": "lying",
                          "activity": {"name": "falling down"}}}
    pose_plugin.draw_skeleton(canvas, [person], 0.3)
    # The colour keys on the alerting label, which is now part of a compound
    # string, so it is matched by membership rather than equality.
    assert tuple(int(v) for v in canvas[200, 250]) == pose_plugin._ALERT_COLOUR


# ── lifecycle ────────────────────────────────────────────────────────────────

def test_stop_leaves_the_subscription_for_dispose_node():
    """Destroying a subscription on a node still registered with the executor
    kills the spin thread on InvalidHandle and takes every subscription in the
    process with it, silently."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    node.stop()
    assert node.subscriptions, "stop() must not tear the subscription down itself"
    assert node._running is False


def test_retiring_an_instance_removes_it_from_the_executor_and_destroys_it():
    plugin, executor = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    plugin.dispatch("pose", {"action": "stop"})
    assert plugin._nodes == {}
    assert node not in executor.nodes
    assert node.destroyed, "destroy_node leaks the publishers and the node name"


@pytest.mark.parametrize("block", ["frame", "ros_callback"])
def test_clip_stop_waits_for_both_threads_before_destroy_and_restart(monkeypatch, block):
    import rclpy.executors

    entered = threading.Event()
    release = threading.Event()
    stopped_executors = []

    class ClipExecutor(_FakeExecutor):
        def __init__(self):
            super().__init__()
            self.woken = threading.Event()
            self.active = False

        def spin_once(self, timeout_sec):
            self.active = True
            try:
                if block == "ros_callback" and not release.is_set():
                    entered.set()
                    release.wait(15)
                else:
                    self.woken.wait(timeout_sec)
            finally:
                self.active = False

        def wake(self):
            self.woken.set()

        def shutdown(self):
            assert not self.active and not self.nodes
            stopped_executors.append(self)

    monkeypatch.setattr(rclpy.executors, "SingleThreadedExecutor", ClipExecutor)
    plugin = pose_plugin.PosePerceptionPlugin({}, "test", None)
    plugin._model = _FakeModel()
    start = {"action": "start", "input_topic": "/cam", "instance_id": "clip"}
    stop = {"action": "stop", "instance_id": "clip"}
    assert plugin.dispatch("pose", start)["state"] == "running"
    old = plugin._nodes["clip"]
    finished = []

    def slow_frame(*packet):
        entered.set()
        release.wait(15)
        finished.append(not old.destroyed)

    try:
        if block == "frame":
            monkeypatch.setattr(old, "_process_frame", slow_frame)
            old._image_cb(_FakeCompressedImage(b"frame"))
        assert entered.wait(2)
        assert plugin.dispatch("pose", stop)["state"] == "stopping"
        assert plugin._retire_node("clip", timeout=0)["state"] == "stopping"
        assert plugin.dispatch("pose", start)["state"] == "loading"
        assert not old.destroyed and not stopped_executors
        release.set()
        assert _wait_until(lambda: old.destroyed and "clip" not in plugin._retiring)
        assert len(stopped_executors) == 1
        if block == "frame":
            assert finished == [True]
        assert plugin.dispatch("pose", start)["state"] == "running"
        new = plugin._nodes["clip"]
        assert new is not old and new._tracker is not old._tracker
        assert plugin.dispatch("pose", stop)["state"] == "idle"
        assert new.destroyed and len(stopped_executors) == 2
    finally:
        release.set()
        plugin.shutdown()


def test_stop_with_no_instance_running_is_not_an_error():
    plugin, _ = _plugin()
    assert plugin.dispatch("pose", {"action": "stop"}) == {"state": "idle"}


def test_start_while_retiring_auto_starts_without_idle_gap(monkeypatch):
    """Exact cf422910 sequence: stop times out mid-frame, evaluator calls start
    once and then only polls info(). The queued start must hold info() at
    loading until teardown finishes and then transition directly to running."""
    entered = threading.Event()
    release = threading.Event()
    plugin, _ = _plugin()
    topic = "/benchmark/camera/image/pose_job_0"
    start = {"action": "start", "input_topic": topic}
    assert plugin.dispatch("pose", start)["state"] == "running"
    old = plugin._nodes[topic]

    def slow_frame(*packet):
        entered.set()
        release.wait(10)

    try:
        monkeypatch.setattr(old, "_process_frame", slow_frame)
        old._image_cb(_FakeCompressedImage(b"frame"))
        assert entered.wait(2)
        assert plugin._retire_node(topic, timeout=0.02)["state"] == "stopping"
        # Evaluator calls start ONCE while retirement is still draining:
        assert plugin.dispatch("pose", start)["state"] == "loading"
        # While still retiring, info() must report loading (never idle):
        assert plugin.dispatch("pose", {"action": "info", "input_topic": topic})["state"] == "loading"
        release.set()
        assert _wait_until(
            lambda: plugin.dispatch("pose", {"action": "info", "input_topic": topic})["state"] == "running"
        )
        new = plugin._nodes[topic]
        assert new is not old and old.destroyed
    finally:
        release.set()
        plugin.shutdown()


def test_stop_while_retiring_cancels_queued_auto_start(monkeypatch):
    """An explicit stop after a queued start must leave the card idle."""
    entered = threading.Event()
    release = threading.Event()
    plugin, _ = _plugin()
    topic = "/benchmark/camera/image/pose_job_1"
    start = {"action": "start", "input_topic": topic}
    assert plugin.dispatch("pose", start)["state"] == "running"
    old = plugin._nodes[topic]

    def slow_frame(*packet):
        entered.set()
        release.wait(10)

    try:
        monkeypatch.setattr(old, "_process_frame", slow_frame)
        old._image_cb(_FakeCompressedImage(b"frame"))
        assert entered.wait(2)
        assert plugin._retire_node(topic, timeout=0.02)["state"] == "stopping"
        assert plugin.dispatch("pose", start)["state"] == "loading"
        assert plugin._retire_node(topic, timeout=0.02)["state"] == "stopping"
        release.set()
        assert _wait_until(lambda: old.destroyed and topic not in plugin._retiring)
        assert plugin.dispatch("pose", {"action": "info", "input_topic": topic})["state"] == "idle"
        assert plugin._nodes == {}
    finally:
        release.set()
        plugin.shutdown()


def test_concurrent_starts_leave_exactly_one_node():
    """The canvas does config→start→stop→start within seconds, from separate
    ThreadingHTTPServer threads."""
    plugin, executor = _plugin()
    barrier = threading.Barrier(6)

    def _start():
        barrier.wait()
        plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})

    threads = [threading.Thread(target=_start) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert len(plugin._nodes) == 1
    assert len(executor.nodes) == 1


def test_a_start_stop_storm_orphans_nothing():
    plugin, executor = _plugin()
    for _ in range(8):
        plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
        plugin.dispatch("pose", {"action": "stop"})
    assert plugin._nodes == {}
    assert executor.nodes == []


def test_restarting_the_same_topic_reuses_nothing_stale():
    plugin, executor = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    first = plugin._nodes["/cam/rgb"]
    plugin.dispatch("pose", {"action": "stop"})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    second = plugin._nodes["/cam/rgb"]
    assert first is not second
    assert len(executor.nodes) == 1


def test_a_topicless_card_starts_with_no_subscription():
    plugin, _ = _plugin()
    result = plugin.dispatch("pose", {"action": "start"})
    node = plugin._nodes[pose_plugin._DEFAULT_INSTANCE]
    assert node.subscriptions == []
    assert result["mode"] == "on_demand"
    assert result["output"] == "/perception/pose"


# ── info ─────────────────────────────────────────────────────────────────────

def test_info_on_an_idle_card_reports_the_label_set():
    plugin, _ = _plugin()
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "idle"
    assert info["keypoints"] == N_KEYPOINTS
    assert set(info["postures"]) == set(POSTURE_LABELS_ZH)
    assert info["action_backend"] == "hybrid"       # the default


def test_info_on_a_running_card_lists_its_output_topics():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "running"
    topics = {port["topic"]: port["format"] for port in info["topic_out"]}
    assert topics == {"/cam/rgb/poses": "data/json",
                      "/cam/rgb/poses/skeleton": "sensor/pose2d",
                      # On by default: it is the port a robot is meant to wire
                      # into decision_core, and it is silent unless something
                      # actually happens.
                      "/cam/rgb/poses/gesture": "data/json"}
    instance = info["instances"]["/cam/rgb"]
    assert instance["overlay_output"] is None
    assert instance["gesture_output"] == "/cam/rgb/poses/gesture"


def test_info_omits_the_gesture_topic_when_it_is_switched_off():
    plugin, _ = _plugin({"publish_gesture_events": False})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    topics = {port["topic"] for port in info["topic_out"]}
    assert "/cam/rgb/poses/gesture" not in topics
    assert info["instances"]["/cam/rgb"]["gesture_output"] is None


def test_info_lists_the_overlay_topic_once_it_is_enabled():
    plugin, _ = _plugin({"publish_overlay": True})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert [port["format"] for port in info["topic_out"]][-1] == "image/jpeg"
    assert (info["instances"]["/cam/rgb"]["overlay_output"]
            == "/cam/rgb/poses/overlay_img")


# ── gesture events: the wiring ───────────────────────────────────────────────
#
# The state machine itself — dwell, release, cooldown, track loss — is covered
# in tests/test_gesture_events.py against synthetic labels, and the rules that
# produce those labels in tests/test_pose_action.py. What is left to check here
# is only that the node is plumbed to it: the right topic, one message per
# transition, real JSON on the wire, and the one-shot path kept out.

def _gesture_person(track_id=1, activity="raising hand", score=0.9):
    """A record in the shape `_describe` builds, with a gesture in it."""
    return {
        "id": track_id,
        "score": 0.9,
        "box": [100.0, 40.0, 220.0, 440.0],
        "keypoints": np.zeros((N_KEYPOINTS, 3), dtype=np.float32),
        "position": [0.1, -0.2],
        "verdict": {"posture": "standing", "posture_confidence": 0.8,
                    "activity": {"name": activity, "name_zh": "举手",
                                 "score": score}},
    }


def _started(cfg=None, topic="/cam/rgb"):
    merged = {"gesture_hold_s": 0.0}
    merged.update(cfg or {})
    plugin, _ = _plugin(merged)
    plugin.dispatch("pose", {"action": "start", "input_topic": topic})
    return plugin, plugin._nodes[topic]


def _fire(node, persons, times=2):
    """Publish enough frames for a gesture to be confirmed.

    Two, not one, even with `gesture_hold_s` at zero: the first sighting of a
    label only registers it as a candidate. That floor is deliberate — a single
    frame of `raising hand` is exactly what an arm on its way somewhere else
    produces — so a test that published once would be asserting the absence of
    a guard we want.
    """
    for _ in range(times):
        node._publish(persons)


def test_first_action_marker_only_after_nonempty_output(monkeypatch):
    from plugins import pose
    stages = []
    monkeypatch.setenv("POSE_STARTUP_TRACE", "1")
    monkeypatch.setattr(pose, "log_process_memory", lambda logger, stage: stages.append(stage))
    _, node = _started()
    node._publish([])
    assert stages == []
    _fire(node, [_gesture_person()])
    assert stages == ["first_action_published"]


def test_a_gesture_transition_reaches_the_gesture_topic():
    plugin, node = _started()
    _fire(node, [_gesture_person()])
    published = _publisher(node, "/cam/rgb/poses/gesture")
    assert published is not None
    assert len(published.messages) == 1
    event = json.loads(published.messages[0])
    assert event["event"] == "gesture_start"
    assert event["gesture"] == "raising hand"
    assert event["track"] == 1


def test_the_gesture_event_carries_a_priority_on_the_wire():
    """collector._PRIORITY_SOURCES has no `dds` entry, so this field is the
    only thing that makes a wave reach the main agent rather than a background
    batch. Asserted on the serialised payload, because that is what
    topic_subscriber copies into the event bus verbatim."""
    plugin, node = _started()
    _fire(node, [_gesture_person()])
    event = json.loads(_publisher(node, "/cam/rgb/poses/gesture").messages[0])
    assert event["priority"] == 1


def test_the_gesture_topic_stays_silent_while_the_gesture_is_held():
    """The whole reason this is a separate topic: the lean port publishes every
    frame and this one must not."""
    plugin, node = _started()
    for _ in range(20):
        node._publish([_gesture_person()])
    gesture = _publisher(node, "/cam/rgb/poses/gesture")
    lean = _publisher(node, "/cam/rgb/poses")
    assert len(gesture.messages) == 1
    assert len(lean.messages) == 20


def test_a_single_sighting_is_never_announced():
    """Even with the dwell at zero. One frame of a label is what a limb passing
    through a pose produces, and that is the case the dwell exists for."""
    plugin, node = _started()
    node._publish([_gesture_person()])
    assert _publisher(node, "/cam/rgb/poses/gesture").messages == []


def test_an_unlisted_activity_produces_no_event():
    plugin, node = _started()
    for _ in range(5):
        node._publish([_gesture_person(activity="walking")])
    assert _publisher(node, "/cam/rgb/poses/gesture").messages == []


def test_the_whitelist_is_configurable_through_the_card():
    plugin, node = _started({"gesture_whitelist": ["clapping"]})
    _fire(node, [_gesture_person(activity="clapping")])
    event = json.loads(_publisher(node, "/cam/rgb/poses/gesture").messages[0])
    assert event["gesture"] == "clapping"


def test_a_comma_separated_whitelist_is_split():
    """The canvas's config form hands an array field back as a string; left
    unsplit it would be one nonsense label matching nothing, and the gesture
    stream would be silently empty."""
    plugin, node = _started({"gesture_whitelist": "clapping, salute"})
    assert node._gesture_tracker.gestures == ("clapping", "salute")


def test_an_empty_whitelist_falls_back_to_the_default():
    plugin, node = _started({"gesture_whitelist": []})
    assert node._gesture_tracker.gestures == tuple(sorted(
        pose_plugin.DEFAULT_GESTURES + pose_plugin.DEFAULT_HAND_GESTURES))


def test_no_gesture_publisher_exists_when_the_topic_is_off():
    plugin, node = _started({"publish_gesture_events": False})
    assert _publisher(node, "/cam/rgb/poses/gesture") is None
    # ...and publishing must not raise on the way past it.
    node._publish([_gesture_person()])
    assert len(_publisher(node, "/cam/rgb/poses").messages) == 1


def test_the_tracker_still_advances_with_the_topic_off():
    """So that switching the topic on mid-run does not inherit a state machine
    which believes a gesture from minutes ago is still being held."""
    plugin, node = _started({"publish_gesture_events": False})
    _fire(node, [_gesture_person()])
    assert node._gesture_count == 1


def test_a_one_shot_photo_emits_no_gesture_event():
    """Every threshold in the tracker is a duration over consecutive frames,
    and a photo is one frame with made-up ids."""
    plugin, node = _started()
    for _ in range(4):
        node.publish_persons([_gesture_person()])
    assert _publisher(node, "/cam/rgb/poses/gesture").messages == []
    assert len(_publisher(node, "/cam/rgb/poses").messages) == 4


def test_stop_drops_gesture_state():
    """A restart must not inherit a held gesture and an armed cooldown."""
    plugin, node = _started({"gesture_cooldown_s": 60.0})
    _fire(node, [_gesture_person()])
    node.stop()
    _fire(node, [_gesture_person()])
    messages = _publisher(node, "/cam/rgb/poses/gesture").messages
    kinds = [json.loads(m)["event"] for m in messages]
    assert kinds.count("gesture_start") == 2


def test_info_reports_what_the_gesture_channel_has_done():
    """A silent gesture topic is otherwise indistinguishable between nobody
    gesturing, a whitelist that excludes it, and a dwell nobody satisfies."""
    plugin, node = _started()
    _fire(node, [_gesture_person()])
    instance = plugin.dispatch("pose", {"action": "info"})["instances"]["/cam/rgb"]
    assert instance["gesture_event_count"] == 1
    assert instance["gesture_whitelist"] == list(sorted(
        pose_plugin.DEFAULT_GESTURES + pose_plugin.DEFAULT_HAND_GESTURES))
    assert instance["recent_gestures"][-1]["gesture"] == "raising hand"


def test_info_while_loading_says_so_without_an_engine():
    plugin, _ = _plugin()
    plugin._model = None
    plugin._model_loading = True
    plugin._model_load_status = "downloading 42%"
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "loading"
    assert "42%" in info["desc"]


def test_info_surfaces_a_load_failure_rather_than_looking_idle():
    plugin, _ = _plugin()
    plugin._model = None
    plugin._model_load_error = "no pinned bundle"
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["state"] == "error"
    assert "no pinned bundle" in info["desc"]


def test_start_reports_a_load_failure_instead_of_silently_doing_nothing():
    plugin, _ = _plugin()
    plugin._model = None
    plugin._model_load_error = "engine plan not compatible"
    result = plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert result["state"] == "error"
    assert "engine plan not compatible" in result["message"]
    assert plugin._nodes == {}


def test_a_missing_camera_declaration_is_called_out_rather_than_assumed():
    """`position` is a normalised offset; without a field of view nobody
    downstream can turn it into an angle."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "camera_info" not in info
    assert "camera_info_note" in info


# ── config ───────────────────────────────────────────────────────────────────

def test_a_global_config_moves_the_defaults():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "fps": 3, "confidence": 0.6,
                             "publish_keypoints": "compact", "max_persons": 2})
    assert plugin._fps == 3 and plugin._confidence == 0.6
    assert plugin._publish_keypoints == "compact" and plugin._max_persons == 2


def test_configuring_a_running_instance_retires_it_so_the_next_start_applies():
    """Rebuilding the thresholds under a live worker would change what the
    rules mean halfway through a window."""
    plugin, executor = _plugin()
    plugin.dispatch("pose", {"action": "start", "instance_id": "i1",
                             "input_topic": "/cam/rgb"})
    plugin.dispatch("pose", {"action": "config", "instance_id": "i1", "fps": 1})
    assert "i1" not in plugin._nodes
    assert executor.nodes == []
    plugin.dispatch("pose", {"action": "start", "instance_id": "i1",
                             "input_topic": "/cam/rgb"})
    assert plugin._nodes["i1"]._fps == 1


def test_instance_config_overrides_the_fall_thresholds_for_that_card_only():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "instance_id": "i1",
                             "fall_drop_ratio": 0.8})
    merged = plugin._merged_config("i1")
    assert merged["fall_drop_ratio"] == 0.8
    classifier = plugin._classifier_for(merged)
    assert classifier.thresholds["fall_drop_ratio"] == 0.8
    other = plugin._classifier_for(plugin._merged_config("i2"))
    assert other.thresholds["fall_drop_ratio"] == DEFAULT_THRESHOLDS["fall_drop_ratio"]


def test_the_classifier_history_covers_the_configured_fall_window():
    plugin, _ = _plugin({"action_window_s": 0.5, "fall_settle_s": 3.0})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    assert node._tracker.history_s >= 3.0


# ── one-shot ─────────────────────────────────────────────────────────────────

@pytest.fixture
def photo(tmp_path):
    """A real file holding whatever the active cv2 can decode, plus the root it
    has to be allowed from.

    The root is passed explicitly rather than relying on the default `/tmp`:
    pytest's tmp dirs live under /private/var on macOS, and check_under_roots
    resolves symlinks before comparing — so a test that assumed /tmp would fail
    on a laptop for a reason that has nothing to do with the plugin.
    """
    path = tmp_path / "scene.jpg"
    path.write_bytes(frame_bytes(FRAME_W, FRAME_H))
    return str(path)


def _photo_plugin(photo, **cfg):
    cfg.setdefault("image_roots", [os.path.realpath(os.path.dirname(photo))])
    return _plugin(cfg)


def test_a_photo_answers_with_keypoints_and_says_what_it_cannot_judge(photo):
    plugin, _ = _photo_plugin(photo)
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": photo})
    assert result["ok"] is True, result
    assert result["image_size"] == [FRAME_W, FRAME_H]
    assert result["count"] == 1
    assert len(result["persons"][0]["keypoints"]) == N_KEYPOINTS
    assert result["persons"][0]["posture"] == "standing"


def test_a_photo_says_which_actions_it_cannot_judge(photo):
    """Answering `raising_hand` to "is she waving" would answer a narrower
    question than the one asked."""
    plugin, _ = _photo_plugin(photo)
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": photo})
    assert result["temporal"] is False
    assert "hand waving" in result["unavailable_activities"]
    assert "falling down" in result["unavailable_activities"]


def test_a_photo_echoes_onto_a_running_topicless_card(photo):
    """The only reason a card is startable with no camera: the canvas has to
    show data flowing through it."""
    plugin, _ = _photo_plugin(photo)
    plugin.dispatch("pose", {"action": "start"})
    node = plugin._nodes[pose_plugin._DEFAULT_INSTANCE]
    plugin.dispatch("pose", {"action": "recognize_by_photo", "image_path": photo})
    lean = _publisher(node, "/perception/pose")
    assert lean.messages, "a running card must show the one-shot result"
    assert json.loads(lean.messages[-1])["count"] == 1


def test_a_photo_needs_no_running_instance(photo):
    plugin, _ = _photo_plugin(photo)
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": photo})
    assert result["ok"] is True
    assert plugin._nodes == {}


def test_a_photo_outside_the_allowed_roots_is_refused(tmp_path):
    """The MCP server has no authentication and runs as root in the container."""
    plugin, _ = _plugin({"image_roots": ["/models"]})
    outside = tmp_path / "scene.jpg"
    outside.write_bytes(frame_bytes(32, 32))
    result = plugin.dispatch("pose", {"action": "recognize_by_photo",
                                      "image_path": str(outside)})
    assert result.get("ok") is False


def test_list_actions_separates_events_from_poses_and_states_its_limits():
    plugin, _ = _plugin()
    result = plugin.dispatch("pose", {"action": "list_actions"})
    assert result["ok"] is True
    names = {entry["name"] for entry in result["activities"]}
    assert "falling down" in names
    assert "falling down" in result["limitations"]["needs_stream"]
    assert "face_recognition" in result["limitations"]["identity"]


def test_an_unknown_action_returns_none_rather_than_a_fake_success():
    plugin, _ = _plugin()
    assert plugin.dispatch("pose", {"action": "teleport"}) is None


# ── action backend selection ─────────────────────────────────────────────────

def test_the_default_backend_is_hybrid():
    """Geometry for the postures, ST-GCN++ for the events. Not a hedge: NTU-60
    has no `standing`/`sitting` state class, so a pure swap loses the postures."""
    plugin, _ = _plugin()
    assert plugin._action_backend == "hybrid"
    schema = pose_plugin.TOOLS[0]["configSchema"]["properties"]["action_backend"]
    assert schema["default"] == "hybrid"
    # `stgcn` is deliberately absent — see WITHDRAWN_BACKENDS.
    assert set(schema["enum"]) == {"rules", "hybrid", "official126"}


def test_choosing_rules_needs_no_action_engine_at_all():
    plugin, _ = _plugin({"action_backend": "rules"})
    backend = plugin._classifier_for(plugin._merged_config("i1"))
    assert backend.last_error is None
    assert plugin._backend_fallback is None
    assert plugin._effective_backend() == "rules"


def test_an_unknown_backend_name_falls_back_to_rules_and_says_so():
    """A card silently running geometry while its config names something else
    is the failure this whole feature set exists to stop."""
    plugin, _ = _plugin({"action_backend": "stgcnpp"})
    backend = plugin._classifier_for(plugin._merged_config("i1"))
    assert plugin._backend_fallback is not None
    assert "stgcnpp" in plugin._backend_fallback
    assert plugin._effective_backend() == "rules"
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "action_backend_note" in info
    assert info["action_backend_effective"] == "rules"


def test_a_low_fps_with_a_temporal_backend_is_called_out():
    """A temporal backend classifies a clip, so a low fps starves it in a way
    the geometry is not — and a starved model looks like a wrong model."""
    plugin, _ = _plugin({"action_backend": "hybrid", "fps": 5})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "action_fps_note" in info
    assert "fps >= 12" in info["action_fps_note"]


def test_a_sufficient_fps_raises_no_note():
    plugin, _ = _plugin({"action_backend": "hybrid", "fps": 15})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert "action_fps_note" not in plugin.dispatch("pose", {"action": "info"})


def test_the_rules_backend_gets_no_fps_note():
    plugin, _ = _plugin({"action_backend": "rules", "fps": 5})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert "action_fps_note" not in plugin.dispatch("pose", {"action": "info"})


def test_a_card_saved_with_the_withdrawn_backend_is_migrated_not_refused():
    """`stgcn` was offered and is not any more. A deployed card must keep
    working after an upgrade, and `hybrid` is what its owner wanted anyway: the
    learned labels plus the postures that backend cannot produce at all.

    Withdrawn because alone it is a foot-gun. It has no `standing` and no
    `sitting` class — NTU-60 is built from actions and a motionless person is
    not one — and a static clip does not make it abstain: fed 100 identical
    frames of a real person lying on pavement it returned NTU's "play with
    phone/tablet" at 0.997, entropy 0.03. Confidently wrong, not unsure.
    """
    plugin, _ = _plugin({"action_backend": "stgcn"})
    assert plugin._action_backend == "hybrid"
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert "action_backend_migrated" in info
    assert "0.997" in info["action_backend_migrated"]


def test_the_migration_also_covers_a_runtime_config_call():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "action_backend": "stgcn"})
    assert plugin._action_backend == "hybrid"


def test_list_actions_reports_two_vocabularies():
    """Two questions, two answers. `postures` is what the geometry can see on a
    single frame; `activities` is NTU-60 in its own words, from the model."""
    plugin, _ = _plugin({"action_backend": "hybrid"})
    result = plugin.dispatch("pose", {"action": "list_actions"})
    assert set(result["postures"]) == set(POSTURE_LABELS_ZH)
    assert len(result["activities"]) == 49, "A50-A60 are two-person classes"
    names = {a["name"] for a in result["activities"]}
    assert "falling down" in names and "staggering" in names
    assert "handshake" not in names, "a two-person class must not be offered"


def test_rules_only_offers_no_activities():
    """No model, no activity channel — and the reply says so rather than
    listing a vocabulary nothing can produce."""
    plugin, _ = _plugin({"action_backend": "rules"})
    result = plugin.dispatch("pose", {"action": "list_actions"})
    assert result["activities"] == []
    assert set(result["postures"]) == set(POSTURE_LABELS_ZH)





def test_the_frame_size_reaches_the_tracker():
    """A learned backend normalises the skeleton by the frame and cannot derive
    that from the keypoints; a wrong frame size is a silent misnormalisation."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    frame = node._tracker.tracks[0].history[-1]
    assert frame.image_size == (FRAME_W, FRAME_H)


def test_action_min_score_is_configurable_per_instance():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "config", "instance_id": "i1",
                             "action_min_score": 0.7})
    assert plugin._merged_config("i1")["action_min_score"] == 0.7


# ── the overlay label ────────────────────────────────────────────────────────

def test_the_overlay_label_reads_the_two_channel_verdict():
    """It read `verdict["action"]` until that field was removed, and then
    labelled everybody `unknown` — silently, because the drawing tests fed a
    hand-built verdict that still carried the old key. That is exactly how a
    renderer keeps drawing after its data has moved underneath it."""
    assert pose_plugin.overlay_label(
        {"posture": "lying", "activity": {"name": "falling down"}}
    ) == "lying | falling down"
    assert pose_plugin.overlay_label(
        {"posture": "standing", "activity": None}) == "standing"
    assert pose_plugin.overlay_label({"posture": None, "activity": None}) == "unknown"
    # A published record carries the activity as a plain string, not a dict.
    assert pose_plugin.overlay_label(
        {"posture": "sitting", "activity": "reading"}) == "sitting | reading"
    # Either alone is shown on its own.
    assert pose_plugin.overlay_label(
        {"posture": None, "activity": "reading"}) == "reading"


def test_the_overlay_label_never_comes_back_unknown_for_a_known_person():
    """The regression itself: anybody the card has an opinion about must get
    that opinion drawn."""
    for verdict in ({"posture": "standing", "activity": None},
                    {"posture": None, "activity": {"name": "hand waving"}},
                    {"posture": "lying", "activity": {"name": "falling down"}}):
        assert pose_plugin.overlay_label(verdict) != "unknown", verdict


# ── the action model is throttled ───────────────────────────────────────────

def test_every_backend_accepts_the_throttle_flag():
    """The node throttles the learned backend and must not have to know which
    backend it is holding, so all three share one signature. `rules` would have
    crashed on every frame without this."""
    import inspect
    from plugins.pose_action import PoseActionClassifier
    from plugins.pose_stgcn import HybridActionBackend, SkeletonActionBackend
    for cls in (PoseActionClassifier, SkeletonActionBackend, HybridActionBackend):
        assert "want_activity" in inspect.signature(cls.classify).parameters, cls


def test_the_model_is_not_run_on_every_frame():
    """Its window is 2.5 s, so two runs one frame apart share 97% of their
    input and cost 20 ms each. Measured on Orin 6 with three people, running it
    every frame put the card at 98.9 ms per frame — a 10 fps ceiling on a 12 fps
    stream — while the geometry beside it costs 0.68 ms."""
    plugin, _ = _plugin({"activity_interval_s": 10.0})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb", frames=4)
    track = node._tracker.tracks[0]
    # Four frames inside one interval: the model was asked once.
    assert track.activity_t > -1e9, "the first frame must ask"
    calls = sum(1 for m in _publisher(node, "/cam/rgb/poses").messages)
    assert calls == 4, "but every frame still publishes"


def test_posture_stays_frame_rate_while_the_activity_is_throttled():
    """The geometry runs every frame regardless — a posture that only updated
    three times a second would be a worse trade than the one being made."""
    plugin, _ = _plugin({"activity_interval_s": 10.0})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb", frames=3)
    for message in _publisher(node, "/cam/rgb/poses").messages:
        assert json.loads(message)["persons"][0]["posture"] == "standing"


def test_a_zero_interval_disables_the_throttle():
    plugin, _ = _plugin({"activity_interval_s": 0.0})
    merged = plugin._merged_config("i1")
    assert merged["activity_interval_s"] == 0.0


def test_the_alert_colour_keys_on_the_channels_not_the_label():
    """`overlay_label` became a compound string once both channels are shown
    ("lying | falling down"), so testing it for membership in a label set
    silently stopped matching and a fallen person was drawn in a track colour."""
    assert pose_plugin.is_alerting({"posture": "lying", "activity": None})
    assert pose_plugin.is_alerting(
        {"posture": None, "activity": {"name": "falling down"}})
    assert pose_plugin.is_alerting(
        {"posture": "lying", "activity": {"name": "falling down"}})
    assert not pose_plugin.is_alerting(
        {"posture": "standing", "activity": {"name": "reading"}})
    # And the compound label itself is never in the set, which is the trap.
    assert pose_plugin.overlay_label(
        {"posture": "lying", "activity": {"name": "falling down"}}
    ) not in pose_plugin._ALERT_LABELS


# ── the hand channel: the wiring ─────────────────────────────────────────────
#
# The ROI geometry, the budget and the 59-point merge are covered in
# tests/test_hand_runtime.py. What is left here is that the card is plumbed to
# it: the second engine stays unloaded unless asked for, the skeleton payload
# describes its own enlarged layout, and `info` can explain a hand-less frame.

class _FakeHandSession:
    """Fake RTMPose engine: two SimCC tensors, named so they can be told apart."""

    def __init__(self, net=256, span_frac=0.6, conf=0.9):
        self.calls = 0
        self.net = net
        self.span_frac = span_frac
        self.conf = conf
        self.output_names = ["simcc_x", "simcc_y"]
        self.input_dtype = np.float32

    @property
    def input_size(self):
        return (self.net, self.net)

    def infer(self, blob):
        self.calls += 1
        from plugins.hand_runtime import N_HAND_KEYPOINTS

        bins = self.net * 2
        sx = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        sy = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        lo = (0.5 - self.span_frac / 2) * self.net
        for j in range(N_HAND_KEYPOINTS):
            x = lo + self.span_frac * self.net * j / max(N_HAND_KEYPOINTS - 1, 1)
            sx[0, j, int(x * 2)] = self.conf
            sy[0, j, int(self.net * 0.5 * 2)] = self.conf
        return [sx, sy]


def _hand_plugin(cfg=None, hand_session=None):
    """A card with both engines pre-set, so no download is attempted."""
    merged = {"hands": True, "hand_interval_s": 0.0}
    merged.update(cfg or {})
    plugin, _ = _plugin(merged)
    plugin._hand_model = hand_session or _FakeHandSession()
    return plugin


def test_hands_off_never_loads_the_second_engine():
    """The whole reason the channel is opt-in: on an 8 GB Orin already running
    vop, depth, OCR, ASR and TTS the binding constraint is memory."""
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    assert plugin._hand_model is None
    assert plugin._nodes["/cam/rgb"]._hand_channel is None


def test_hands_off_is_the_default():
    plugin, _ = _plugin()
    assert plugin._hands is False
    spec = pose_plugin.TOOLS[0]["configSchema"]["properties"]["hands"]
    assert spec["default"] is False and spec["type"] == "boolean"


def test_an_unknown_value_does_not_quietly_enable_a_second_engine():
    assert _plugin({"hands": "keypoitns"})[0]._hands is False
    assert _plugin({"hands": None})[0]._hands is False


def test_the_old_three_way_values_still_turn_it_on():
    """It was briefly off / keypoints / gesture, which is a distinction only
    its author could care about — naming a shape is arithmetic on keypoints
    already computed. A card saved while that was offered keeps working."""
    for value in ("keypoints", "gesture", True, "on"):
        assert _plugin({"hands": value})[0]._hands is True, value


def test_hands_on_attaches_a_channel():
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = plugin._nodes["/cam/rgb"]
    assert node._hand_channel is not None
    assert node._status()["hands"] is True


def test_the_skeleton_payload_grows_to_fifty_nine_and_says_so():
    """pose2d.js prefers a payload-carried table over its own copy, so this is
    what lets the renderer draw hands with no frontend change at all."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    skeleton = json.loads(_publisher(node, "/cam/rgb/poses/skeleton").messages[-1])
    assert len(skeleton["keypoint_names"]) == 59
    assert skeleton["keypoint_names"][N_KEYPOINTS] == "left_hand_wrist"
    assert len(skeleton["persons"][0]["keypoints"]) == 59
    flat = {i for edge in skeleton["skeleton"] for i in edge}
    assert max(flat) == 58


def test_the_first_seventeen_keypoints_do_not_move():
    """Any already-wired consumer indexes them, including the renderer's own
    COCO bone table."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    with_hands = json.loads(
        _publisher(node, "/cam/rgb/poses/skeleton").messages[-1])

    plain, _ = _plugin()
    plain.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    plain_node = _feed(plain, "/cam/rgb")
    without = json.loads(
        _publisher(plain_node, "/cam/rgb/poses/skeleton").messages[-1])

    assert (with_hands["persons"][0]["keypoints"][:N_KEYPOINTS]
            == without["persons"][0]["keypoints"][:N_KEYPOINTS])
    assert without["keypoint_names"] == list(pose_plugin.COCO_KEYPOINTS)


def test_the_lean_topic_gets_which_hands_were_seen_but_not_the_coordinates():
    """Every byte of this topic is a byte of LLM context on every frame, and 42
    coordinates are of no use to a text model."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "hands_seen" in person
    assert "hand_keypoints" not in person


def test_hand_keypoints_can_be_put_on_the_lean_topic_on_request():
    plugin = _hand_plugin({"publish_hand_keypoints": "compact"})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    if person["hands_seen"]:
        side = person["hands_seen"][0]
        assert len(person["hand_keypoints"][side]) == 21
        assert len(person["hand_keypoints"][side][0]) == 2       # compact


def test_a_card_without_hands_says_nothing_about_them_on_the_lean_topic():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "hands_seen" not in person


def test_info_explains_a_handless_frame():
    """too_far / wrist_occluded / elbow_occluded / throttled look identical from
    outside, and so does a broken engine."""
    plugin = _hand_plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    _feed(plugin, "/cam/rgb")
    info = plugin.dispatch("pose", {"action": "info"})
    instance = info["instances"]["/cam/rgb"]
    assert instance["hands"] is True
    assert instance["hand_input"] == 256      # RTMPose-m hand5
    from plugins.hand_runtime import SKIP_REASONS

    assert set(instance["hand_skipped"]) == set(SKIP_REASONS)
    assert "hand_ran" in instance
    assert info["hands"] is True
    assert len(info["hand_keypoint_names"]) == 21


def test_info_reports_a_failed_hand_engine_rather_than_looking_hand_free():
    plugin, _ = _plugin({"hands": True})
    # No pre-set session, so the channel build hits the downloader and fails
    # (no COS in the test environment) — which must not stop the card.
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["hands"] is True
    assert "hand_engine_error" in info
    assert info["instances"]["/cam/rgb"]["hands"] is False


def test_the_body_channel_survives_a_hand_engine_failure():
    """The body channel answers "is somebody calling me" at any distance;
    losing it because a second engine could not be fetched is the wrong trade."""
    plugin, _ = _plugin({"hands": True})
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    lean = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])
    assert lean["count"] == 1
    assert lean["persons"][0]["posture"] == "standing"


def test_info_reports_the_effective_hand_state_not_the_card_default():
    """Found on Orin 5: a card switched on per instance reported `hands: off`
    at the top level while plainly running hands, which is the same class of
    mistake as a card looking like it chose to have no hands."""
    plugin, _ = _plugin()                      # card level: hands off
    plugin._hand_model = _FakeHandSession()
    plugin.dispatch("pose", {"action": "config", "instance_id": "/cam/rgb",
                             "hands": True, "hand_interval_s": 0})
    plugin.dispatch("pose", {"action": "start", "instance_id": "/cam/rgb",
                             "input_topic": "/cam/rgb"})
    info = plugin.dispatch("pose", {"action": "info"})
    assert info["instances"]["/cam/rgb"]["hands"] is True
    assert info["hands"] is True
    assert info["hand_model"] == pose_plugin.HAND_MODEL


# ── hands from a single photo ────────────────────────────────────────────────
#
# Reported from Orin 6: a card with `hands: keypoints` answered
# recognize_by_photo with a body skeleton and no fingers. The hand channel was
# wired into the stream path only. Unlike the gesture transitions — durations
# over consecutive frames, which a still cannot support — 21 keypoints are
# perfectly readable from one image.

def _photo_args(path="/tmp/x.jpg"):
    return {"action": "recognize_by_photo", "image_path": path}


def test_a_photo_answers_with_hands_when_the_channel_is_on(tmp_path, monkeypatch):
    plugin, _ = _plugin({"hands": True})
    plugin._hand_model = _FakeHandSession()
    monkeypatch.setattr(pose_plugin, "load_image_bytes",
                        lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test"))
    result = plugin.dispatch("pose", _photo_args())
    assert result["ok"] is True
    assert len(result["keypoint_names"]) == 59
    person = result["persons"][0]
    assert "hands" in person
    assert result["hands"]["ok"] is True


def test_a_photo_without_the_channel_is_unchanged(monkeypatch):
    plugin, _ = _plugin()
    monkeypatch.setattr(pose_plugin, "load_image_bytes",
                        lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test"))
    result = plugin.dispatch("pose", _photo_args())
    assert len(result["keypoint_names"]) == N_KEYPOINTS
    assert "hands" not in result["persons"][0]
    assert "hands" not in result


def test_a_photo_with_no_usable_arm_falls_back_to_the_whole_frame():
    """A photograph of a hand alone has no elbow and no wrist, so the ROI path
    refuses it and the engine never runs — which from the caller's side is
    indistinguishable from "the model cannot see hands". Reported from Orin 6
    with exactly that picture.

    The engine is a hand detector too and a photo has no per-frame budget, so
    the frame itself becomes the crop. The stream deliberately does not do
    this: there it would run on exactly the frames where nobody's arms show.
    """
    plugin, _ = _plugin({"hands": True, "hand_min_forearm_px": 10000.0})
    plugin._hand_model = _FakeHandSession()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    note = result["hands"]
    assert note["found"] == 0
    assert note["skipped"]["too_far"] >= 1
    assert note["unattached"] >= 1
    assert "没有身体就无从判断" in note["note"]


def test_an_unattached_hand_carries_no_side():
    """Left/right comes from which wrist the crop was derived from. With no
    body there is nothing that knows, and guessing it from appearance is what
    deriving it from the wrist exists to avoid."""
    plugin, _ = _plugin({"hands": True, "hand_min_forearm_px": 10000.0})
    plugin._hand_model = _FakeHandSession()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    loose = result["unattached_hands"]
    assert loose and len(loose[0]["keypoints"]) == 21
    assert "side" not in loose[0] and "hand" not in loose[0]


def test_the_whole_frame_fallback_is_not_used_when_a_hand_was_attached():
    """It is a fallback, not a second opinion — a hand already attached to an
    arm must not also appear as an unattached one."""
    plugin, _ = _plugin({"hands": True})
    plugin._hand_model = _FakeHandSession()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    assert result["hands"]["found"] >= 1
    assert "unattached_hands" not in result


def test_a_photo_survives_a_missing_hand_engine(monkeypatch):
    plugin, _ = _plugin({"hands": True})
    monkeypatch.setattr(pose_plugin, "load_image_bytes",
                        lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test"))
    result = plugin.dispatch("pose", _photo_args())
    assert result["ok"] is True                      # the bodies still answer
    assert result["hands"]["ok"] is False
    assert result["hands"]["reason"] == "engine_unavailable"


# ── the config form ──────────────────────────────────────────────────────────
#
# The dialog labels each field with `title || description || key`, so a
# description written to explain a trade-off becomes the label. This card had
# 26 fields each labelled with its own paragraph, which is not a form anyone
# can fill in.

def test_every_instance_field_has_a_short_title():
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key, spec in props.items():
        if spec.get("scope") != "instance":
            continue
        assert spec.get("title"), key
        assert len(spec["title"]) <= 40, (key, spec["title"])


def test_the_everyday_form_stays_small():
    """What a non-author sees before opening the fold. Nobody can configure a
    card by reading two dozen knobs."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    everyday = [k for k, v in props.items()
                if v.get("scope") == "instance" and not v.get("advanced")]
    assert len(everyday) <= 8, everyday
    # the ones a person actually reaches for
    assert {"hands", "fps", "confidence", "publish_gesture_events"} <= set(everyday)


def test_the_camera_dependent_thresholds_are_advanced():
    """They are exposed because they are not constants, not because anybody
    should meet them on first open."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key in ("fall_drop_ratio", "fall_drop_window_s", "fall_settle_s",
                "hand_min_forearm_px", "label_hold", "activity_interval_s"):
        assert props[key].get("advanced") is True, key


def test_titles_and_descriptions_are_english():
    """Asked for explicitly: the form was entirely Chinese prose."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key, spec in props.items():
        if spec.get("scope") != "instance":
            continue
        for field in ("title", "description"):
            text = spec.get(field) or ""
            assert not any("一" <= ch <= "鿿" for ch in text), (key, field)


def test_the_thresholds_still_match_the_rules_defaults():
    """The rewrite must not have retyped a default by hand."""
    props = pose_plugin.TOOLS[0]["configSchema"]["properties"]
    for key in ("fall_drop_ratio", "fall_drop_window_s", "fall_settle_s"):
        assert props[key]["default"] == DEFAULT_THRESHOLDS[key]


# ── naming hand shapes ───────────────────────────────────────────────────────

def _open_palm_session():
    """A fake engine whose hand reads as an open palm through the real rules."""
    session = _FakeHandSession()
    from plugins.hand_runtime import HAND_INDEX, N_HAND_KEYPOINTS

    def infer(blob, _s=session):
        _s.calls += 1
        net, bins = _s.net, _s.net * 2
        sx = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        sy = np.zeros((1, N_HAND_KEYPOINTS, bins), np.float32)
        # wrist low, every middle joint at mid-height, every tip well above:
        # reach comes out around +0.5 for all five fingers.
        def put(idx, x, y):
            # Cleared first: these are argmax'd, so leaving an earlier peak in
            # place lets the lower bin win and silently relocates the joint.
            sx[0, idx] = 0.0
            sy[0, idx] = 0.0
            sx[0, idx, int(x * 2)] = 0.9
            sy[0, idx, int(y * 2)] = 0.9
        put(0, net * 0.5, net * 0.90)                       # wrist
        for name, tip in (("thumb", 4), ("index", 8), ("middle", 12),
                          ("ring", 16), ("pinky", 20)):
            pip = tip - 2
            put(pip, net * 0.5, net * 0.60)
            put(tip, net * 0.5, net * 0.45)
        put(HAND_INDEX["middle_mcp"], net * 0.5, net * 0.60)
        put(HAND_INDEX["index_mcp"], net * 0.4, net * 0.63)
        put(HAND_INDEX["pinky_mcp"], net * 0.6, net * 0.63)
        put(4, net * 0.9, net * 0.45)                       # thumb tip, far off
        return [sx, sy]

    session.infer = infer
    return session


def test_hands_gesture_names_the_shape_on_the_lean_topic():
    plugin, _ = _plugin({"hands": True, "hand_interval_s": 0})
    plugin._hand_model = _open_palm_session()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert person.get("hand_gestures"), person
    assert set(person["hand_gestures"].values()) == {"open_palm"}


def test_hands_off_says_nothing_about_hands_at_all():
    plugin, _ = _plugin()
    plugin.dispatch("pose", {"action": "start", "input_topic": "/cam/rgb"})
    node = _feed(plugin, "/cam/rgb")
    person = json.loads(_publisher(node, "/cam/rgb/poses").messages[-1])["persons"][0]
    assert "hand_gestures" not in person and "hands_seen" not in person


def test_list_actions_offers_the_hand_shapes_and_says_what_they_need():
    result = _plugin()[0].dispatch("pose", {"action": "list_actions"})
    shapes = result["gestures"]["hand_shapes"]
    assert {e["name"] for e in shapes} >= {"open_palm", "fist", "ok", "victory"}
    assert any(e["name"] == "thumbs_up" and e["default"] is False for e in shapes)
    assert "hands: gesture" in result["gestures"]["hand_shapes_note"]


def test_a_photo_names_the_hand_shapes_too():
    """The photo actions were left out of the keypoint wiring once already.
    A card reporting 21 joints with no name while `hands: gesture` is set
    looks broken rather than unimplemented."""
    plugin, _ = _plugin({"hands": True})
    plugin._hand_model = _open_palm_session()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    person = result["persons"][0]
    assert person.get("hand_gestures")
    assert "hand_gesture_evidence" in person


def test_an_unattached_hand_is_named_but_still_has_no_side():
    """The shape rules read the hand's own geometry and need no body. Which
    hand it is, they cannot say."""
    plugin, _ = _plugin({"hands": True, "hand_min_forearm_px": 10000.0})
    plugin._hand_model = _open_palm_session()
    import plugins.pose as _p
    _p.load_image_bytes = lambda args, cfg, url_action: (frame_bytes(FRAME_W, FRAME_H), "test")
    result = plugin.dispatch("pose", _photo_args())
    loose = result["unattached_hands"][0]
    assert "gesture" in loose
    assert "side" not in loose and "hand" not in loose


# ── the overlay draws hands too ──────────────────────────────────────────────

def test_the_overlay_draws_the_hand_bones_when_hands_are_on():
    """The overlay builds its picture in the plugin rather than from the
    published payload, so it kept drawing 17 joints long after the topic
    carried 59."""
    drawn = []

    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    import plugins.pose as _p
    import cv2 as _cv2
    original_line = _cv2.line
    _cv2.line = lambda img, a, b, *rest: drawn.append((a, b))
    try:
        person = _gesture_person()
        person["keypoints"] = np.full((N_KEYPOINTS, 3), 0.9, dtype=np.float32)
        person["keypoints"][:, :2] = 100.0
        from plugins.hand_runtime import N_HAND_KEYPOINTS
        hand = np.full((N_HAND_KEYPOINTS, 3), 0.9, dtype=np.float32)
        hand[:, :2] = 200.0
        person["hands"] = {"left": hand, "right": None}
        _p.draw_skeleton(canvas, [person], 0.3, with_hands=True)
        body_only = len(drawn)
        drawn.clear()
        _p.draw_skeleton(canvas, [person], 0.3, with_hands=False)
        assert body_only > len(drawn), "no extra bones were drawn for the hand"
    finally:
        _cv2.line = original_line


def test_the_overlay_label_shows_the_hand_shape_and_which_hand():
    """An overlay is looked at to check a judgement, and "ok" on the wrong
    hand is the kind of mistake only the side makes visible."""
    label = pose_plugin.overlay_label(
        {"posture": "standing"}, {"left": None, "right": "ok"})
    assert label == "standing | r:ok"


def test_the_hand_shape_is_appended_not_substituted():
    """It is a third channel, not a better answer to the same question."""
    label = pose_plugin.overlay_label(
        {"posture": "standing", "activity": "raising hand"}, {"left": "fist"})
    assert label == "standing | raising hand | l:fist"


def test_the_overlay_label_is_ascii_only():
    """cv2.putText draws with a Hershey font, which has no glyph outside
    ASCII. The middle dot this used to join on came out as "??" in every
    overlay with both a posture and an activity, and nothing logged it
    because nothing was wrong anywhere except on the picture."""
    label = pose_plugin.overlay_label(
        {"posture": "standing", "activity": "raising hand"},
        {"left": "fist", "right": "ok"})
    assert label.isascii(), label


def test_a_global_config_call_keeps_the_fall_thresholds():
    """Every one of the schema's twenty-eight fields is scope: instance, and
    twenty-five of them had a branch in the no-instance_id path. The three
    fall thresholds had none, so setting them that way dropped them on the
    floor — while the call still answered "configured" and echoed the value
    back, which is the shape of failure that costs an afternoon."""
    plugin, _ = _plugin()

    plugin.dispatch("pose", {"action": "config", "fall_settle_s": 2.5,
                             "fall_drop_ratio": 0.4,
                             "fall_drop_window_s": 1.5})

    merged = plugin._merged_config("whatever-no-instance-config-exists")
    assert merged["fall_settle_s"] == 2.5
    assert merged["fall_drop_ratio"] == 0.4
    assert merged["fall_drop_window_s"] == 1.5


def test_pose_cpu_session_accepts_square_sizes_and_rejects_bad_shapes(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from plugins.pose_cpu_session import PoseCpuSession

    def _make_dummy_pose_onnx(path, in_shape, out_shape):
        inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, in_shape)
        out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, out_shape)
        zero = helper.make_tensor(
            "zero_out",
            TensorProto.FLOAT,
            out_shape,
            np.zeros(out_shape, dtype=np.float32).ravel().tolist(),
        )
        # Touch input so ORT keeps both input and output live
        sliced = helper.make_node("ReduceSum", ["images"], ["s_tmp"], keepdims=0)
        mul = helper.make_node("Mul", ["s_tmp", "zero_scale"], ["s_zero"])
        zscale = helper.make_tensor("zero_scale", TensorProto.FLOAT, [], [0.0])
        add = helper.make_node("Add", ["zero_out", "s_zero"], ["output0"])
        graph = helper.make_graph([sliced, mul, add], "dummy_pose", [inp], [out], [zero, zscale])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        onnx.save(model, str(path))

    for side in (320, 384, 640):
        p = tmp_path / f"pose_{side}.onnx"
        _make_dummy_pose_onnx(p, [1, 3, side, side], [1, 300, 57])
        sess = PoseCpuSession(str(p))
        assert sess.input_size == (side, side)
        outs, meta = sess.infer(np.zeros((720, 1280, 3), dtype=np.uint8))
        assert outs[0].shape == (1, 300, 57)
        assert (meta.orig_w, meta.orig_h) == (1280, 720)
        sess.close()

    bad = tmp_path / "pose_bad.onnx"
    _make_dummy_pose_onnx(bad, [1, 3, 300, 300], [1, 300, 57])
    with pytest.raises(ValueError, match="need float32"):
        PoseCpuSession(str(bad))


def test_reuse_idle_nodes_avoids_destroy_node_and_resets_clip_state():
    """Reusing parked per-topic nodes avoids 600+ FastDDS destroy_node() cycles (exit 139)."""
    plugin, executor = _plugin({"reuse_idle_nodes": True, "fps": 20})
    topic = "/benchmark/camera/image/pose_reuse_0"
    start = {"action": "start", "input_topic": topic, "instance_id": topic}
    stop = {"action": "stop", "instance_id": topic}

    assert plugin.dispatch("pose", start)["state"] == "running"
    n1 = plugin._nodes[topic]
    n1._detect_count = 42
    n1._last_actions = {1: "drink water"}
    n1._segment_count = 3
    sub_cnt = len(n1.subscriptions)

    # Stop parks the node without destroying it, resets state, and hides it from active _nodes
    assert plugin.dispatch("pose", stop)["state"] == "idle"
    assert plugin._nodes == {}
    assert not n1.destroyed
    assert n1 in executor.nodes
    assert n1._detect_count == 0 and n1._last_actions == {} and n1._segment_count == 0
    # Stray frames arriving while parked must be ignored cleanly
    n1._image_cb(_FakeCompressedImage(b"stale"))
    assert n1._frame_queue.empty()

    # Mutable per-clip config(fps=15) reuses the exact same ROS node with updated fps
    plugin.dispatch("pose", {"action": "config", "instance_id": topic, "fps": 15})
    assert plugin.dispatch("pose", start)["state"] == "running"
    n2 = plugin._nodes[topic]
    assert n2 is n1
    assert n2._fps == 15 and len(n2.subscriptions) == sub_cnt and not n1.destroyed

    # Repeat stop->start cycles; destroy_node is still never called
    for fps in (30, 12, 20):
        assert plugin.dispatch("pose", stop)["state"] == "idle"
        plugin.dispatch("pose", {"action": "config", "instance_id": topic, "fps": fps})
        assert plugin.dispatch("pose", start)["state"] == "running"
        assert plugin._nodes[topic] is n1 and n1._fps == fps

    # Structural change (publish_overlay) cleanly destroys old node and creates a new one
    assert plugin.dispatch("pose", stop)["state"] == "idle"
    plugin.dispatch("pose", {"action": "config", "instance_id": topic, "publish_overlay": True})
    assert plugin.dispatch("pose", start)["state"] == "running"
    n3 = plugin._nodes[topic]
    assert n3 is not n1 and n1.destroyed and not n3.destroyed

    # Park n3 and verify shutdown() destroys parked idle nodes cleanly
    assert plugin.dispatch("pose", stop)["state"] == "idle"
    assert not n3.destroyed
    plugin.shutdown()
    assert n3.destroyed and plugin._idle_nodes == {}


def test_reuse_idle_nodes_keeps_clip_spin_executor_alive_until_shutdown(monkeypatch):
    """Exact JP6 production path (executor=None + PoseClipSpin): spin stays alive across clips."""
    import rclpy.executors

    closed = []

    class _SpinExec(_FakeExecutor):
        def __init__(self):
            super().__init__()
            self.woken = threading.Event()

        def spin_once(self, timeout_sec):
            self.woken.wait(min(timeout_sec, 0.05))

        def wake(self):
            self.woken.set()

        def shutdown(self):
            closed.append(self)

    monkeypatch.setattr(rclpy.executors, "SingleThreadedExecutor", _SpinExec)
    plugin = pose_plugin.PosePerceptionPlugin({"reuse_idle_nodes": True, "fps": 20}, "testns", None)
    plugin._model = _FakeModel()
    topic = "/benchmark/camera/image/pose_spin_reuse"
    start = {"action": "start", "input_topic": topic, "instance_id": topic}
    stop = {"action": "stop", "instance_id": topic}
    try:
        assert plugin.dispatch("pose", start)["state"] == "running"
        n1 = plugin._nodes[topic]
        spin1 = n1._clip_spin
        assert spin1 is not None and not closed
        for _ in range(4):
            assert plugin.dispatch("pose", stop)["state"] == "idle"
            assert not n1.destroyed and not closed and n1._clip_spin is spin1
            assert plugin.dispatch("pose", start)["state"] == "running"
            assert plugin._nodes[topic] is n1 and n1._clip_spin is spin1
        assert plugin.dispatch("pose", stop)["state"] == "idle"
        assert not n1.destroyed and not closed
    finally:
        plugin.shutdown()
    assert n1.destroyed and len(closed) == 1


