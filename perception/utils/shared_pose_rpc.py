"""Cross-container shared TensorRT pose server over Linux abstract Unix sockets.

On 8 GB Jetson Orins (especially JP5.1.1 / CUDA 11.4 where one TensorRT 8.5
deserialization costs ~1.59 GiB of host RAM), loading ten independent pose
engines exhausts RAM and kills 7/10 workers. On JP6.1, ten independent CUDA
contexts add ~2.5-3.0 GiB pressure and cause swap/CPU contention.

With this module enabled (`shared_pose_rpc: true`), workers in the same
network namespace elect a leader by binding the RPC address before CUDA
initialization. Each container may have its own /dev/shm.
  - One dedicated GPU worker thread loads and executes `VisionEngineSession`
    (preserving CUDA thread affinity across JP5 CUDA 11.4 and JP6 CUDA 12.2).
  - The other nine containers never import TensorRT or open a CUDA context:
    they letterbox frames on their own CPUs, send raw uint8 canvases over a
    persistent binary AF_UNIX stream (~0.3 ms IPC), and receive raw output
    tensors (~68 KB) to decode identically via `decode_poses`.
  - If the leader ever exits or crashes, Linux releases the address automatically
    and a surviving client promotes itself to leader on the next call.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import errno
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import socket
import struct
import threading
import time
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

_OP_HELLO = 1
_OP_INFER_CANVAS = 2
_OP_INFER_BLOB = 3
_OP_REGISTER_ACTION = 4
_OP_INFER_ACTION = 5
_OP_INFER_RGB = 6
_OP_ACTION_STATUS = 7
_OP_INFER_RGB_IF_READY = 8
_REQ_HDR = struct.Struct("<BIII")
_STATUS_U32 = struct.Struct("<BI")
_WAIT_FOR_PEERS = 2
_RGB_UNAVAILABLE = 3
# A stalled refinement must not hold a completed skeleton verdict for the
# general 45 s RPC timeout. Leave a little headroom on the client for IPC.
_RGB_WAIT_S = 0.50
_PEERCRED = struct.Struct("3i")
_U32 = struct.Struct("<I")
_FLAG_ACT_GPU = 1
_FLAG_RGB_GPU = 2
_FLAG_ALL_GPU = 4
_FLAG_CALL_GPU = 1

_DTYPE_TO_CODE = {
    np.dtype("float32"): 0,
    np.dtype("float16"): 1,
    np.dtype("int32"): 2,
    np.dtype("uint8"): 3,
    np.dtype("int64"): 4,
    np.dtype("float64"): 5,
}
_CODE_TO_DTYPE = {code: dt for dt, code in _DTYPE_TO_CODE.items()}


def _engine_key(engine_path: str) -> str:
    real = os.path.realpath(str(engine_path))
    h = hashlib.sha256()
    try:
        st = os.stat(real)
        h.update(("%s:%d:" % (real, st.st_size)).encode("utf-8"))
        with open(real, "rb") as fh:
            h.update(fh.read(65536))
    except OSError:
        h.update(real.encode("utf-8"))
    return h.hexdigest()[:12]


def _check_peer(conn: socket.socket) -> None:
    # Abstract addresses lack filesystem permissions. PIDs can appear as 0
    # across containers, so authorize by effective UID on both sides.
    cred = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEERCRED.size)
    if _PEERCRED.unpack(cred)[1] != os.geteuid():
        raise PermissionError(errno.EACCES, "shared pose peer UID mismatch")


def _await_peers(srv, worker_id, min_workers, deadline):
    """Require a majority of the configured ten-worker run before loading.

    The listener remains bound throughout. Each peer retries HELLO on the same
    address until ready. Retries and separate pose/action sockets count once.
    """
    if min_workers == 1:
        return
    members = {worker_id}
    log.info("[pose/shared] waiting for %d distinct workers before GPU load", min_workers)
    while len(members) < min_workers:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "shared pose reached %d/%d workers. Check network namespace and group. "
                "Refusing isolated GPU load." % (len(members), min_workers)
            )
        srv.settimeout(min(remaining, 1.0))
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            continue
        with conn:
            try:
                _check_peer(conn)
                conn.settimeout(min(remaining, 1.0))
                op, member, _, length = _REQ_HDR.unpack(_recv_exact(conn, _REQ_HDR.size))
                if op != _OP_HELLO or not member or length:
                    continue
                conn.sendall(_STATUS_U32.pack(_WAIT_FOR_PEERS, 0))
                members.add(member)
            except (OSError, EOFError):
                continue
    srv.settimeout(None)
    log.info("[pose/shared] confirmed %d distinct workers before GPU load", len(members))


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:])
        if r == 0:
            raise EOFError("shared pose peer closed connection")
        got += r
    return buf


def _as_uint8_view(arr: np.ndarray) -> memoryview:
    """Zero-copy 1-D byte view safe for float16 on Python 3.8 / NumPy 1.24."""
    c = np.ascontiguousarray(arr)
    return memoryview(c.reshape(-1).view(np.uint8))


def _encode_outputs(outputs) -> list:
    arrs = [np.ascontiguousarray(a) for a in (outputs if isinstance(outputs, (list, tuple)) else [outputs])]
    parts = [struct.pack("<BI", 0, len(arrs))]
    for arr in arrs:
        code = _DTYPE_TO_CODE.get(arr.dtype)
        if code is None:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            code = 0
        raw = _as_uint8_view(arr)
        parts.append(struct.pack("<BB", code, arr.ndim))
        if arr.ndim:
            parts.append(struct.pack("<%dI" % arr.ndim, *arr.shape))
        parts.append(struct.pack("<I", len(raw)))
        parts.append(raw)
    return parts


def _decode_outputs(sock: socket.socket) -> list:
    status, count = _STATUS_U32.unpack(_recv_exact(sock, _STATUS_U32.size))
    if status != 0:
        msg = bytes(_recv_exact(sock, count)).decode("utf-8", errors="replace")
        raise RuntimeError("shared pose server error: %s" % msg)
    out = []
    for _ in range(count):
        code, ndim = struct.unpack("<BB", _recv_exact(sock, 2))
        shape = struct.unpack("<%dI" % ndim, _recv_exact(sock, 4 * ndim)) if ndim else ()
        nbytes = struct.unpack("<I", _recv_exact(sock, 4))[0]
        raw = _recv_exact(sock, nbytes)
        dtype = _CODE_TO_DTYPE[code]
        out.append(np.frombuffer(raw, dtype=dtype).reshape(shape).copy())
    return out


def _encode_action_reply(logits: np.ndarray, flags: int) -> list:
    arr = np.ascontiguousarray(logits, dtype=np.float32).reshape(-1)
    raw = _as_uint8_view(arr)
    return [_STATUS_U32.pack(0, int(flags)), _U32.pack(len(raw)), raw]


def _decode_action_reply(sock: socket.socket, *, allow_skip: bool = False) -> tuple:
    status, flags = _STATUS_U32.unpack(_recv_exact(sock, _STATUS_U32.size))
    if allow_skip and status == _RGB_UNAVAILABLE:
        return None, int(flags)
    if status != 0:
        msg = bytes(_recv_exact(sock, flags)).decode("utf-8", errors="replace")
        raise RuntimeError("shared action rpc error: %s" % msg)
    nbytes = _U32.unpack(_recv_exact(sock, _U32.size))[0]
    raw = _recv_exact(sock, nbytes)
    logits = np.frombuffer(raw, dtype=np.float32).copy()
    return logits, int(flags)


def _action_spec_key(spec: dict) -> tuple:
    return (
        str(spec.get("action_onnx") or ""),
        str(spec.get("action_sha") or ""),
        str(spec.get("rgb_onnx") or ""),
        str(spec.get("rgb_sha") or ""),
        str(spec.get("taxonomy_hash") or ""),
        str(spec.get("normalization") or "fix"),
        tuple(int(x) for x in (spec.get("action_shape") or (1, 2, 100, 17, 3))),
        int((spec.get("rgb_meta") or {}).get("crop_hw", 0) or 0),
        int((spec.get("rgb_meta") or {}).get("n_person", 0) or 0),
        int((spec.get("rgb_meta") or {}).get("n_hand", 0) or 0),
        int((spec.get("rgb_meta") or {}).get("n_ctx", 0) or 0),
        bool(spec.get("use_tensorrt", False)),
    )


class _GpuPoseServer:
    """Single-process TensorRT pose leader serving local + AF_UNIX clients."""

    role = "leader"

    def __init__(
        self,
        sock_path: str,
        listener: socket.socket,
        session_factory: Callable,
        require_local_spec: bool = False,
        load_slot: Optional[Callable] = None,
        release_heap: bool = False,
        action_trt_loader: Optional[Callable] = None,
    ):
        self._sock_path = sock_path
        self._queue: queue.Queue = queue.Queue(maxsize=64)
        self._ready = threading.Event()
        self._load_error: Optional[BaseException] = None
        self._closed = False
        self._conns_lock = threading.Lock()
        self._conns: set = set()
        self._srv_sock = listener
        self._in_w = 640
        self._in_h = 640
        self._input_dtype = np.dtype("float32")
        self._has_raw_engine = False
        self._output_names: list = []
        self._metadata: dict = {}
        self._action_trt_loader = action_trt_loader
        self._action_lock = threading.Lock()
        self._require_local_spec = require_local_spec
        self._local_spec_ready = threading.Event()
        self._action_spec: Optional[dict] = None
        self._action_key: Optional[tuple] = None
        self._action_gen = 0
        self._trt_action_ready = False
        self._trt_rgb_ready = False
        self._action_build_thread: Optional[threading.Thread] = None
        self._cpu_action_lock = threading.Lock()
        self._cpu_action_slots = threading.BoundedSemaphore(2)
        self._cpu_action_engine = None
        self._cpu_action_key: Optional[tuple] = None
        self._cpu_rgb_engine = None
        self._cpu_rgb_key: Optional[tuple] = None
        self._infer_samples = {}
        self._infer_samples_lock = threading.Lock()

        self._gpu_thread = threading.Thread(
            target=self._gpu_loop,
            args=(session_factory, load_slot, release_heap),
            name="shared_pose_gpu",
            daemon=True,
        )
        self._gpu_thread.start()
        self._ready.wait()
        if self._load_error is not None:
            raise self._load_error

        self._hello_bytes = json.dumps({
            "in_w": self._in_w,
            "in_h": self._in_h,
            "input_dtype": str(self._input_dtype),
            "has_raw_engine": self._has_raw_engine,
            "output_names": self._output_names,
            "metadata": self._metadata,
        }).encode("utf-8")

        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="shared_pose_accept", daemon=True
        )
        self._accept_thread.start()
        log.info(
            "[pose/shared] leader ready sock=%s input=%dx%d dtype=%s",
            "@" + sock_path[1:], self._in_w, self._in_h, self._input_dtype,
        )

    def _gpu_loop(self, session_factory, load_slot, release_heap) -> None:
        session = None
        try:
            if load_slot is not None:
                with load_slot():
                    session = session_factory()
                    if release_heap:
                        from utils.runtime_profile import release_idle_heap
                        release_idle_heap()
            else:
                session = session_factory()
                if release_heap:
                    from utils.runtime_profile import release_idle_heap
                    release_idle_heap()
            self._in_w, self._in_h = int(session.input_size[0]), int(session.input_size[1])
            self._output_names = list(getattr(session, "output_names", []) or [])
            self._metadata = dict(getattr(session, "metadata", None) or {})
            raw_eng = getattr(session, "_engine", None)
            if raw_eng is not None and hasattr(raw_eng, "input_dtype"):
                self._input_dtype = np.dtype(raw_eng.input_dtype)
                self._has_raw_engine = True
        except BaseException as exc:
            self._load_error = exc
            self._ready.set()
            return
        self._ready.set()

        trt_action = None
        trt_rgb = None
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                op, payload, evt, box = item
                if "queued_at" in box:
                    started = time.monotonic()
                    if "deadline" in box and started >= box["deadline"]:
                        evt.set()
                        continue
                try:
                    if op == "pose_blob":
                        box["outputs"] = session._engine.infer(payload)
                    elif op == "pose_canvas":
                        outs, _ = session.infer(payload)
                        box["outputs"] = outs
                    elif op == "load_trt_action":
                        if trt_action is not None:
                            try:
                                trt_action.close()
                            except Exception:
                                pass
                            trt_action = None
                        eng = payload()
                        trt_action = eng
                        box["ok"] = True
                    elif op == "load_trt_rgb":
                        if trt_rgb is not None:
                            try:
                                trt_rgb.close()
                            except Exception:
                                pass
                            trt_rgb = None
                        eng = payload()
                        trt_rgb = eng
                        box["ok"] = True
                    elif op == "infer_trt_action":
                        if trt_action is None:
                            raise RuntimeError("trt action engine not loaded")
                        try:
                            out = trt_action.infer(payload)
                            arr = np.asarray(out[0] if isinstance(out, (list, tuple)) else out, dtype=np.float32).reshape(-1)
                            if arr.size != 126 or not np.isfinite(arr).all():
                                raise RuntimeError("invalid trt action logits")
                            box["outputs"] = arr
                        except BaseException:
                            try:
                                trt_action.close()
                            except Exception:
                                pass
                            trt_action = None
                            self._trt_action_ready = False
                            raise
                    elif op == "infer_trt_rgb":
                        if trt_rgb is None:
                            raise RuntimeError("trt rgb engine not loaded")
                        try:
                            out = trt_rgb.infer(payload)
                            arr = np.asarray(out[0] if isinstance(out, (list, tuple)) else out, dtype=np.float32).reshape(-1)
                            if arr.size != 126 or not np.isfinite(arr).all():
                                raise RuntimeError("invalid trt rgb logits")
                            box["outputs"] = arr
                        except BaseException:
                            try:
                                trt_rgb.close()
                            except Exception:
                                pass
                            trt_rgb = None
                            self._trt_rgb_ready = False
                            raise
                    elif op == "drop_trt_all":
                        for eng in (trt_action, trt_rgb):
                            if eng is not None:
                                try:
                                    eng.close()
                                except Exception:
                                    pass
                        trt_action = None
                        trt_rgb = None
                        box["ok"] = True
                except BaseException as exc:
                    box["error"] = exc
                finally:
                    if "queued_at" in box:
                        role = "action126" if op == "infer_trt_action" else "rgb126"
                        self._log_infer(role, "tensorrt_gpu", box["queued_at"], started, started,
                                        ok="error" not in box)
                    evt.set()
        finally:
            for eng in (trt_action, trt_rgb, session):
                if eng is not None and hasattr(eng, "close"):
                    try:
                        eng.close()
                    except Exception:
                        log.debug("[pose/shared] engine close error", exc_info=True)


    @property
    def input_size(self) -> tuple:
        return self._in_w, self._in_h

    @property
    def output_names(self) -> list:
        return list(self._output_names)

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    def class_names(self) -> list:
        names = self._metadata.get("names")
        if isinstance(names, dict):
            try:
                return [names[k] for k in sorted(names, key=lambda v: int(v))]
            except (ValueError, TypeError):
                return []
        return list(names) if isinstance(names, (list, tuple)) else []

    def _log_infer(self, role, runtime, queued, admitted, started, *, ok=True):
        end = time.monotonic()
        key = (role, runtime)
        with self._infer_samples_lock:
            count, last = self._infer_samples.get(key, (0, 0.0))
            count += 1
            sample = count <= 3 or end - last >= 60.0
            self._infer_samples[key] = (count, end if sample else last)
        if sample:
            log.info(
                "[pose/shared] infer role=%s runtime=%s count=%d wait_ms=%.2f setup_ms=%.2f "
                "exec_ms=%.2f ok=%s",
                role, runtime, count, (admitted - queued) * 1000, (started - admitted) * 1000,
                (end - started) * 1000, ok,
            )

    def _gpu_call(self, op: str, payload, *, optional_rgb=False):
        if self._closed:
            raise RuntimeError("shared pose server is closed")
        evt = threading.Event()
        box: dict = {}
        if op in ("infer_trt_action", "infer_trt_rgb"):
            box["queued_at"] = time.monotonic()
        if optional_rgb:
            box["deadline"] = box["queued_at"] + _RGB_WAIT_S
            try:
                self._queue.put_nowait((op, payload, evt, box))
            except queue.Full:
                return None
            # An already running kernel must finish on its owner thread. Its
            # result is private to this request and is discarded on timeout.
            if not evt.wait(_RGB_WAIT_S):
                return None
        else:
            self._queue.put((op, payload, evt, box))
            evt.wait()
        if "error" in box:
            raise box["error"]
        return box.get("outputs")

    def _infer_blob(self, blob: np.ndarray) -> list:
        return self._gpu_call("pose_blob", blob)

    def _infer_canvas(self, canvas: np.ndarray) -> list:
        if self._has_raw_engine:
            from plugins.vision_runtime import to_blob
            return self._infer_blob(to_blob(canvas, self._input_dtype))
        return self._gpu_call("pose_canvas", canvas)

    def infer(self, frame: np.ndarray) -> tuple:
        from plugins.vision_runtime import letterbox
        canvas, meta = letterbox(frame, self._in_w, self._in_h)
        return self._infer_canvas(canvas), meta

    def action_status_flags(self) -> int:
        spec = self._action_spec
        if spec is None:
            return 0
        has_rgb = bool(spec.get("rgb_onnx"))
        act_ok = bool(self._trt_action_ready)
        rgb_ok = bool(self._trt_rgb_ready) if has_rgb else True
        flags = 0
        if act_ok:
            flags |= _FLAG_ACT_GPU
        if has_rgb and rgb_ok:
            flags |= _FLAG_RGB_GPU
        if act_ok and rgb_ok:
            flags |= _FLAG_ALL_GPU
        return flags

    def is_action_gpu_ready(self) -> bool:
        return bool(self.action_status_flags() & _FLAG_ALL_GPU)

    def is_rgb_gpu_ready(self) -> bool:
        return not self._closed and bool(self.action_status_flags() & _FLAG_RGB_GPU)

    @contextmanager
    def _cpu_exclusive(self):
        # Always take the admission lock first. No two exclusive operations
        # can split the permits, and active ORT calls need no lock to finish.
        with self._cpu_action_lock, self._cpu_action_slots, self._cpu_action_slots:
            yield

    def _clear_cpu_locked(self, role=None) -> None:
        """Caller owns both permits, so no inference can use a retired session."""
        if role in (None, "action126"):
            self._cpu_action_engine = None
            self._cpu_action_key = None
        if role in (None, "rgb126"):
            self._cpu_rgb_engine = None
            self._cpu_rgb_key = None
        gc.collect()
        try:
            from utils.runtime_profile import release_idle_heap
            release_idle_heap()
        except Exception:
            pass

    def register_action_spec(self, spec: dict) -> int:
        if not isinstance(spec, dict) or not spec.get("action_onnx"):
            raise ValueError("invalid action spec")
        norm_spec = dict(spec)
        key = _action_spec_key(norm_spec)
        start_thread = None
        drop_old_trt = False
        with self._action_lock:
            if self._closed:
                raise RuntimeError("shared pose server is closed")
            if self._action_key == key:
                return self.action_status_flags()
            if self._action_key is not None:
                if self._require_local_spec:
                    raise ValueError("action bundle changed during shared pose run")
                drop_old_trt = True
            with self._cpu_exclusive():
                if drop_old_trt:
                    self._clear_cpu_locked()
                self._action_gen += 1
                gen = self._action_gen
                self._action_spec = norm_spec
                self._action_key = key
                self._trt_action_ready = False
                self._trt_rgb_ready = False
            if norm_spec.get("use_tensorrt", False) and not self._closed:
                start_thread = threading.Thread(
                    target=self._action_build_worker,
                    args=(norm_spec, key, gen),
                    name="shared_action_trt_build",
                    daemon=True,
                )
                self._action_build_thread = start_thread
        if drop_old_trt:
            try:
                self._gpu_call("drop_trt_all", None)
            except Exception:
                pass
        if start_thread is not None:
            start_thread.start()
        self._local_spec_ready.set()
        return self.action_status_flags()

    def _register_peer(self, spec: dict) -> int:
        if not self._require_local_spec:
            return self.register_action_spec(spec)
        # A client may complete pose initialization first. In a grouped run,
        # only the leader's local manifest can supply model paths or start TRT.
        if not self._local_spec_ready.wait(10.0) or self._closed:
            raise RuntimeError("leader has no local action bundle")
        if _action_spec_key(spec) != self._action_key:
            raise ValueError("client action bundle differs from leader")
        return self.action_status_flags()

    def _load_one_trt_role(self, role: str, spec: dict, key: tuple, gen: int, deadline: float) -> str:
        if self._closed or self._action_gen != gen or self._action_key != key:
            return "stale"
        action_shape = tuple(int(x) for x in (spec.get("action_shape") or (1, 2, 100, 17, 3)))
        rgb_meta = spec.get("rgb_meta") or {}
        n_views = int(rgb_meta.get("n_person", 3)) + int(rgb_meta.get("n_hand", 3)) + int(rgb_meta.get("n_ctx", 2))
        crop_hw = int(rgb_meta.get("crop_hw", 160))
        shape = action_shape if role == "action126" else (1, n_views, 3, crop_hw, crop_hw)
        load_op = "load_trt_action" if role == "action126" else "load_trt_rgb"

        if self._action_trt_loader is not None:
            def _make_custom():
                eng = self._action_trt_loader(role, spec)
                chk = eng.infer(np.zeros(shape, dtype=np.float32))
                arr = np.asarray(chk[0] if isinstance(chk, (list, tuple)) else chk, dtype=np.float32).reshape(-1)
                if arr.size != 126 or not np.isfinite(arr).all():
                    eng.close()
                    raise RuntimeError("custom trt %s failed sanity check" % role)
                return eng
            self._gpu_call(load_op, _make_custom)
            return "ok"

        from plugins.trt_action_cache import (
            LOAD_MIN_AVAIL_MIB,
            _GLOBAL_TRT_ACTION_MGR,
            engine_cache_paths,
            read_verified_plan_bytes,
            trt_runtime_available,
        )
        from utils.runtime_profile import PoseEngineAdmissionError, pose_engine_load_slot, release_idle_heap
        from utils.tensorrt_runtime import TensorRTEngine

        trt_ver = trt_runtime_available()
        if not trt_ver:
            return "unavailable"
        onnx_p = Path(spec["action_onnx"] if role == "action126" else spec["rgb_onnx"])
        onnx_sha = str(spec["action_sha"] if role == "action126" else spec["rgb_sha"])
        eng_p, fail_p, lock_p = engine_cache_paths(role, onnx_sha, trt_ver)
        item = {
            "role": role, "onnx_path": onnx_p, "onnx_sha": onnx_sha,
            "taxonomy_hash": str(spec["taxonomy_hash"]),
            "normalization": str(spec.get("normalization", "fix")),
            "shape": shape, "engine_p": eng_p, "failed_p": fail_p, "lock_p": lock_p,
            "prefer_fp16": (role != "action126"),
        }
        st = _GLOBAL_TRT_ACTION_MGR._ensure_plan_on_shm(item, trt_ver=trt_ver, serialize_loads=True, deadline=deadline)
        if st != "ok":
            return st
        if self._closed or self._action_gen != gen or self._action_key != key:
            return "stale"
        rem = deadline - time.monotonic()
        if rem <= 5.0:
            return "transient"
        try:
            with pose_engine_load_slot(log, True, min_available_mib=LOAD_MIN_AVAIL_MIB, deadline_s=min(rem - 2.0, 30.0)):
                plan_bytes = read_verified_plan_bytes(eng_p, onnx_sha, trt_ver)
                if plan_bytes is None:
                    raise RuntimeError("cached %s plan failed receipt verification" % role)
                def _make_trt():
                    eng = TensorRTEngine(str(eng_p), serialized_bytes=plan_bytes, share_device_scratch=True)
                    chk = eng.infer(np.zeros(shape, dtype=np.float32))
                    arr = np.asarray(chk[0] if isinstance(chk, (list, tuple)) else chk, dtype=np.float32).reshape(-1)
                    if arr.size != 126 or not np.isfinite(arr).all():
                        eng.close()
                        raise RuntimeError("deserialized %s TRT engine failed sanity check" % role)
                    return eng
                self._gpu_call(load_op, _make_trt)
                del plan_bytes
                gc.collect()
                release_idle_heap()
            return "ok"
        except PoseEngineAdmissionError as exc:
            log.warning("[pose/shared] %s TRT load admission refused: %s", role, exc)
            return "transient"

    def _action_build_worker(self, spec: dict, key: tuple, gen: int) -> None:
        # Prepare one fallback session before checking host headroom for the
        # first TRT build. Use only the grouped leader's verified local spec.
        if self._require_local_spec and spec.get("preload_cpu_action"):
            try:
                with self._cpu_action_lock:
                    if self._closed or self._action_gen != gen or self._action_spec is not spec:
                        return
                    self._ensure_cpu_action_locked(spec)
                log.info("[pose/shared] CPU action session ready during TRT build")
            except Exception as exc:
                log.warning("[pose/shared] CPU action preload failed (%s), retry on demand", type(exc).__name__)
        roles = ["action126"] + (["rgb126"] if spec.get("rgb_onnx") else [])
        for attempt in range(3):
            if self._closed or self._action_gen != gen or self._action_key != key:
                return
            deadline = time.monotonic() + 240.0
            need_retry = False
            for role in roles:
                already = self._trt_action_ready if role == "action126" else self._trt_rgb_ready
                if already:
                    continue
                try:
                    st = self._load_one_trt_role(role, spec, key, gen, deadline)
                except Exception as exc:
                    log.warning("[pose/shared] %s TRT promotion failed; leader stays on CPU ORT: %s", role, exc)
                    st = "failed"
                if st == "ok":
                    with self._action_lock, self._cpu_exclusive():
                        if self._closed or self._action_gen != gen or self._action_key != key:
                            return
                        self._clear_cpu_locked(role)
                        if role == "action126":
                            self._trt_action_ready = True
                        else:
                            self._trt_rgb_ready = True
                    log.info("[pose/shared] leader promoted %s to GPU TensorRT (all_gpu=%s)", role, self.is_action_gpu_ready())
                elif st == "transient":
                    need_retry = True
                elif st in ("stale", "unavailable", "unreaped"):
                    return
            if not need_retry or self.is_action_gpu_ready():
                return
            for _ in range(20):
                if self._closed or self._action_gen != gen:
                    return
                time.sleep(1.0)

    def _run_cpu(self, role, infer, tensor, queued, admitted):
        started = time.monotonic()
        ok = False
        try:
            out = infer(tensor)
            arr = np.asarray(out[0] if isinstance(out, (list, tuple)) else out, dtype=np.float32).reshape(-1)
            if arr.size != 126 or not np.isfinite(arr).all():
                raise RuntimeError("leader CPU %s returned invalid logits" % role)
            ok = True
            return arr
        finally:
            self._log_infer(role, "onnx_cpu", queued, admitted, started, ok=ok)

    def _ensure_cpu_action_locked(self, spec: dict) -> None:
        key = (spec["action_onnx"], spec.get("action_sha", ""), spec["taxonomy_hash"], spec.get("normalization", "fix"))
        if self._cpu_action_engine is None or self._cpu_action_key != key:
            from plugins.official_action import _OnnxEngine
            self._cpu_action_engine = _OnnxEngine(
                Path(spec["action_onnx"]), spec["taxonomy_hash"], spec.get("normalization", "fix")
            )
            self._cpu_action_key = key

    def _infer_action_cpu(self, blob: np.ndarray, *, fallback=False) -> Optional[np.ndarray]:
        spec = self._action_spec
        if spec is None:
            raise RuntimeError("no action spec registered on leader")
        queued = time.monotonic()
        # Keep one permit through Run(), releasing the admission lock directly
        # after lazy construction. The other slot shares this exact ORT session.
        with ExitStack() as slot:
            with self._cpu_action_lock:
                slot.enter_context(self._cpu_action_slots)
                admitted = time.monotonic()
                if self._closed or spec is not self._action_spec:
                    raise RuntimeError("shared action session changed while waiting for CPU")
                if self._trt_action_ready and not fallback:
                    return None
                self._ensure_cpu_action_locked(spec)
            return self._run_cpu("action126", self._cpu_action_engine.infer, blob, queued, admitted)

    def _infer_rgb_cpu(self, rgb_tensor: np.ndarray, *, fallback=False) -> Optional[np.ndarray]:
        spec = self._action_spec
        if spec is None or not spec.get("rgb_onnx"):
            raise RuntimeError("no rgb spec registered on leader")
        key = (spec["rgb_onnx"], spec.get("rgb_sha", ""), spec["taxonomy_hash"])
        queued = time.monotonic()
        with self._cpu_exclusive():
            admitted = time.monotonic()
            if self._closed or spec is not self._action_spec:
                raise RuntimeError("shared RGB session changed while waiting for CPU")
            if self._trt_rgb_ready and not fallback:
                return None
            if self._cpu_rgb_engine is None or self._cpu_rgb_key != key:
                from plugins.official_segment import _RgbOnnxEngine
                self._cpu_rgb_engine = _RgbOnnxEngine(Path(spec["rgb_onnx"]), spec["taxonomy_hash"])
                self._cpu_rgb_key = key
            return self._run_cpu("rgb126", self._cpu_rgb_engine.infer_logits, rgb_tensor, queued, admitted)

    def infer_action(self, blob: np.ndarray) -> tuple:
        arr = np.ascontiguousarray(blob, dtype=np.float32)
        if not self._trt_action_ready:
            out = self._infer_action_cpu(arr)
            if out is not None:
                return out, "onnx_cpu"
        try:
            return self._gpu_call("infer_trt_action", arr), "tensorrt_gpu"
        except Exception as exc:
            log.warning("[pose/shared] leader TRT action infer failed; falling back to CPU ORT: %s", exc)
        return self._infer_action_cpu(arr, fallback=True), "onnx_cpu"

    def infer_rgb(self, rgb_tensor: np.ndarray) -> tuple:
        arr = np.ascontiguousarray(rgb_tensor, dtype=np.float32)
        if not self._trt_rgb_ready:
            out = self._infer_rgb_cpu(arr)
            if out is not None:
                return out, "onnx_cpu"
        result = self._try_gpu_rgb(arr, optional=False)
        return result if result is not None else (self._infer_rgb_cpu(arr, fallback=True), "onnx_cpu")

    def infer_rgb_if_ready(self, rgb_tensor: np.ndarray) -> Optional[tuple]:
        """Never enter the CPU queue, even if TRT fails after the readiness check."""
        return self._try_gpu_rgb(rgb_tensor, optional=True)

    def _try_gpu_rgb(self, rgb_tensor: np.ndarray, *, optional: bool) -> Optional[tuple]:
        if not self.is_rgb_gpu_ready():
            return None
        arr = np.ascontiguousarray(rgb_tensor, dtype=np.float32)
        try:
            out = self._gpu_call("infer_trt_rgb", arr, optional_rgb=optional)
            return None if out is None else (out, "tensorrt_gpu")
        except Exception as exc:
            log.warning("[pose/shared] leader TRT rgb infer failed: %s", exc)
            return None

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._srv_sock.accept()
            except OSError:
                break
            try:
                _check_peer(conn)
            except OSError:
                conn.close()
                continue
            with self._conns_lock:
                if self._closed:
                    conn.close()
                    break
                self._conns.add(conn)
            threading.Thread(
                target=self._handle_conn, args=(conn,), name="shared_pose_conn", daemon=True
            ).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(None)
            while not self._closed:
                hdr = _recv_exact(conn, _REQ_HDR.size)
                op, arg1, arg2, plen = _REQ_HDR.unpack(hdr)
                if plen > 32 * 1024 * 1024:
                    raise ValueError("shared pose payload too large: %d" % plen)
                if op == _OP_HELLO:
                    if plen:
                        _recv_exact(conn, plen)
                    conn.sendall(_STATUS_U32.pack(0, len(self._hello_bytes)))
                    conn.sendall(self._hello_bytes)
                elif op == _OP_INFER_BLOB:
                    raw = _recv_exact(conn, plen)
                    try:
                        expected = 3 * int(arg1) * int(arg2) * self._input_dtype.itemsize
                        if not self._has_raw_engine or plen != expected:
                            raise ValueError("blob mismatch %d != %d" % (plen, expected))
                        blob = np.frombuffer(raw, dtype=self._input_dtype).reshape((1, 3, arg1, arg2))
                        outs = self._infer_blob(blob)
                        for part in _encode_outputs(outs):
                            conn.sendall(part)
                    except Exception as exc:
                        err_b = str(exc).encode("utf-8", errors="replace")
                        conn.sendall(_STATUS_U32.pack(1, len(err_b)))
                        conn.sendall(err_b)
                elif op == _OP_INFER_CANVAS:
                    raw = _recv_exact(conn, plen)
                    try:
                        expected = int(arg1) * int(arg2) * 3
                        if plen != expected:
                            raise ValueError("canvas byte mismatch %d != %d" % (plen, expected))
                        canvas = np.frombuffer(raw, dtype=np.uint8).reshape((arg1, arg2, 3))
                        outs = self._infer_canvas(canvas)
                        for part in _encode_outputs(outs):
                            conn.sendall(part)
                    except Exception as exc:
                        err_b = str(exc).encode("utf-8", errors="replace")
                        conn.sendall(_STATUS_U32.pack(1, len(err_b)))
                        conn.sendall(err_b)
                elif op == _OP_REGISTER_ACTION:
                    raw = _recv_exact(conn, plen)
                    try:
                        spec = json.loads(bytes(raw).decode("utf-8"))
                        flags = self._register_peer(spec)
                        conn.sendall(_STATUS_U32.pack(0, flags))
                    except Exception as exc:
                        err_b = str(exc).encode("utf-8", errors="replace")
                        conn.sendall(_STATUS_U32.pack(1, len(err_b)))
                        conn.sendall(err_b)
                elif op == _OP_INFER_ACTION:
                    raw = _recv_exact(conn, plen)
                    try:
                        expected = int(arg1) * int(arg2) * 17 * 3 * 4
                        if plen != expected:
                            raise ValueError("action blob mismatch %d != %d" % (plen, expected))
                        blob = np.frombuffer(raw, dtype=np.float32).reshape((1, int(arg1), int(arg2), 17, 3))
                        logits, rt = self.infer_action(blob)
                        flags = (self.action_status_flags() & ~_FLAG_CALL_GPU) | (_FLAG_CALL_GPU if rt == "tensorrt_gpu" else 0)
                        for part in _encode_action_reply(logits, flags):
                            conn.sendall(part)
                    except Exception as exc:
                        err_b = str(exc).encode("utf-8", errors="replace")
                        conn.sendall(_STATUS_U32.pack(1, len(err_b)))
                        conn.sendall(err_b)
                elif op in (_OP_INFER_RGB, _OP_INFER_RGB_IF_READY):
                    raw = _recv_exact(conn, plen)
                    try:
                        expected = int(arg1) * 3 * int(arg2) * int(arg2) * 4
                        if plen != expected:
                            raise ValueError("rgb tensor mismatch %d != %d" % (plen, expected))
                        rgb_t = np.frombuffer(raw, dtype=np.float32).reshape((1, int(arg1), 3, int(arg2), int(arg2)))
                        if op == _OP_INFER_RGB_IF_READY:
                            result = self.infer_rgb_if_ready(rgb_t)
                            if result is None:
                                conn.sendall(_STATUS_U32.pack(_RGB_UNAVAILABLE, self.action_status_flags()))
                                continue
                            logits, rt = result
                        else:
                            logits, rt = self.infer_rgb(rgb_t)
                        flags = (self.action_status_flags() & ~_FLAG_CALL_GPU) | (_FLAG_CALL_GPU if rt == "tensorrt_gpu" else 0)
                        for part in _encode_action_reply(logits, flags):
                            conn.sendall(part)
                    except Exception as exc:
                        err_b = str(exc).encode("utf-8", errors="replace")
                        conn.sendall(_STATUS_U32.pack(1, len(err_b)))
                        conn.sendall(err_b)
                elif op == _OP_ACTION_STATUS:
                    if plen:
                        _recv_exact(conn, plen)
                    conn.sendall(_STATUS_U32.pack(0, self.action_status_flags()))
                else:
                    err_b = ("unknown op %d" % op).encode("utf-8")
                    conn.sendall(_STATUS_U32.pack(1, len(err_b)))
                    conn.sendall(err_b)
        except (EOFError, OSError):
            pass
        finally:
            with self._conns_lock:
                self._conns.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._local_spec_ready.set()
        # Interrupt accept(), retaining the address until teardown completes.
        try:
            self._srv_sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                c.close()
            except OSError:
                pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._gpu_thread.is_alive():
            self._gpu_thread.join(timeout=5.0)
        with self._cpu_exclusive():
            self._clear_cpu_locked()
        self._srv_sock.close()


def _connect_and_hello(sock_path: str, timeout_s: float = 5.0, worker_id: int = 0) -> tuple:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout_s)
        sock.connect(sock_path)
        _check_peer(sock)
        sock.sendall(_REQ_HDR.pack(_OP_HELLO, worker_id, 0, 0))
        status, length = _STATUS_U32.unpack(_recv_exact(sock, _STATUS_U32.size))
        if status == _WAIT_FOR_PEERS:
            raise BlockingIOError(errno.EAGAIN, "leader waiting for peers")
        if length > 1024 * 1024:
            raise ValueError("shared pose hello too large")
        body = bytes(_recv_exact(sock, length))
        if status != 0:
            raise RuntimeError("shared pose hello failed: %s" % body.decode("utf-8", errors="replace"))
        info = json.loads(body.decode("utf-8"))
        return sock, info
    except Exception:
        try:
            sock.close()
        except OSError:
            pass
        raise


class _RemoteSharedPoseClient:
    """Zero-CUDA AF_UNIX client matching VisionEngineSession, with leader failover."""

    role = "client"

    def __init__(
        self,
        sock: socket.socket,
        info: dict,
        *,
        sock_path: str,
        reopen: Callable,
        worker_id: int,
        rpc_timeout_s: float = 15.0,
        action_rpc_timeout_s: float = 45.0,
    ):
        self._lock = threading.Lock()
        self._action_lock = threading.Lock()
        self._promote_lock = threading.Lock()
        self._sock: Optional[socket.socket] = sock
        self._action_sock: Optional[socket.socket] = None
        self._in_w = int(info["in_w"])
        self._in_h = int(info["in_h"])
        self._input_dtype = np.dtype(info.get("input_dtype", "float32"))
        self._has_raw_engine = bool(info.get("has_raw_engine", False))
        self._output_names = list(info.get("output_names") or [])
        self._metadata = dict(info.get("metadata") or {})
        self._sock_path = sock_path
        self._reopen = reopen
        self._worker_id = worker_id
        self._rpc_timeout_s = float(rpc_timeout_s)
        self._action_rpc_timeout_s = float(action_rpc_timeout_s)
        self._action_spec: Optional[dict] = None
        self._action_flags = 0
        self._last_status_poll_mono = 0.0
        self._promoted: Optional[_GpuPoseServer] = None
        self._closed = False
        log.info(
            "[pose/shared] client connected sock=%s input=%dx%d (zero local CUDA)",
            "@" + sock_path[1:], self._in_w, self._in_h,
        )

    @property
    def input_size(self) -> tuple:
        return self._in_w, self._in_h

    @property
    def output_names(self) -> list:
        return list(self._output_names)

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    def class_names(self) -> list:
        names = self._metadata.get("names")
        if isinstance(names, dict):
            try:
                return [names[k] for k in sorted(names, key=lambda v: int(v))]
            except (ValueError, TypeError):
                return []
        return list(names) if isinstance(names, (list, tuple)) else []

    def _drop_sock_locked(self) -> None:
        s = self._sock
        self._sock = None
        if s is not None:
            try:
                s.close()
            except OSError:
                pass

    def _drop_action_sock_locked(self) -> None:
        s = self._action_sock
        self._action_sock = None
        self._action_flags = 0
        if s is not None:
            try:
                s.close()
            except OSError:
                pass

    def _adopt_promoted_locked(self, handle: _GpuPoseServer) -> None:
        self._promoted = handle
        self.role = "leader"
        self._in_w, self._in_h = handle.input_size
        if self._action_spec is not None:
            try:
                self._action_flags = handle.register_action_spec(self._action_spec)
            except Exception as exc:
                log.warning("[pose/shared] promoted leader failed to re-register action spec: %s", exc)
        log.warning("[pose/shared] client promoted to leader after peer disconnect")

    def _reconnect_or_promote_locked(self) -> None:
        self._drop_sock_locked()
        with self._promote_lock:
            if self._promoted is not None:
                return
            handle = self._reopen(30.0)
            if isinstance(handle, _GpuPoseServer):
                self._adopt_promoted_locked(handle)
            else:
                self._sock = handle._sock
                handle._sock = None
                self._in_w, self._in_h = handle.input_size
                self._input_dtype = handle._input_dtype
                self._has_raw_engine = handle._has_raw_engine

    def _send_register_on_sock(self, sock: socket.socket, spec: dict) -> int:
        body = json.dumps(spec).encode("utf-8")
        sock.settimeout(self._action_rpc_timeout_s)
        sock.sendall(_REQ_HDR.pack(_OP_REGISTER_ACTION, 0, 0, len(body)))
        sock.sendall(body)
        status, flags = _STATUS_U32.unpack(_recv_exact(sock, _STATUS_U32.size))
        if status != 0:
            msg = bytes(_recv_exact(sock, flags)).decode("utf-8", errors="replace")
            raise RuntimeError("shared action register failed: %s" % msg)
        return int(flags)

    def _ensure_action_sock_locked(self) -> Optional[socket.socket]:
        if self._promoted is not None:
            return None
        if self._action_sock is not None:
            return self._action_sock
        with self._promote_lock:
            if self._promoted is not None:
                return None
            try:
                sock, _ = _connect_and_hello(self._sock_path, timeout_s=5.0, worker_id=self._worker_id)
            except (OSError, EOFError):
                handle = self._reopen(30.0)
                if isinstance(handle, _GpuPoseServer):
                    self._adopt_promoted_locked(handle)
                    return None
                sock = handle._sock
                handle._sock = None
            if self._action_spec is not None:
                self._action_flags = self._send_register_on_sock(sock, self._action_spec)
            self._action_sock = sock
            return sock

    def infer(self, frame: np.ndarray) -> tuple:
        from plugins.vision_runtime import letterbox, to_blob

        with self._lock:
            if self._closed:
                raise RuntimeError("shared pose client is closed")
            if self._promoted is not None:
                return self._promoted.infer(frame)
            canvas, meta = letterbox(frame, self._in_w, self._in_h)
            if self._has_raw_engine:
                blob = np.ascontiguousarray(to_blob(canvas, self._input_dtype))
                raw = _as_uint8_view(blob)
                hdr = _REQ_HDR.pack(_OP_INFER_BLOB, self._in_h, self._in_w, len(raw))
            else:
                canvas_c = np.ascontiguousarray(canvas, dtype=np.uint8)
                raw = _as_uint8_view(canvas_c)
                hdr = _REQ_HDR.pack(_OP_INFER_CANVAS, canvas_c.shape[0], canvas_c.shape[1], len(raw))
            last_err: Optional[Exception] = None
            for attempt in range(3):
                if self._promoted is not None:
                    return self._promoted.infer(frame)
                try:
                    if self._sock is None:
                        self._reconnect_or_promote_locked()
                        if self._promoted is not None:
                            return self._promoted.infer(frame)
                    self._sock.settimeout(self._rpc_timeout_s)
                    self._sock.sendall(hdr)
                    self._sock.sendall(raw)
                    return _decode_outputs(self._sock), meta
                except (OSError, EOFError) as exc:
                    last_err = exc
                    log.warning("[pose/shared] rpc error (attempt %d/3): %s", attempt + 1, exc)
                    self._drop_sock_locked()
                    if attempt < 2:
                        self._reconnect_or_promote_locked()
            raise RuntimeError("shared pose rpc failed after retries: %s" % last_err)

    def register_action_spec(self, spec: dict) -> int:
        with self._action_lock:
            if self._closed:
                raise RuntimeError("shared pose client is closed")
            self._action_spec = dict(spec)
            if self._promoted is not None:
                self._action_flags = self._promoted.register_action_spec(self._action_spec)
                return self._action_flags
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    sock = self._ensure_action_sock_locked()
                    if self._promoted is not None:
                        self._action_flags = self._promoted.register_action_spec(self._action_spec)
                        return self._action_flags
                    self._action_flags = self._send_register_on_sock(sock, self._action_spec)
                    self._last_status_poll_mono = time.monotonic()
                    return self._action_flags
                except (OSError, EOFError) as exc:
                    last_err = exc
                    self._drop_action_sock_locked()
            raise RuntimeError("shared action register failed after retries: %s" % last_err)

    def is_action_gpu_ready(self) -> bool:
        return self._gpu_ready(_FLAG_ALL_GPU)

    def is_rgb_gpu_ready(self) -> bool:
        """A hint for skipping tensor assembly. The server rechecks at inference."""
        return self._gpu_ready(_FLAG_RGB_GPU)

    def _gpu_ready(self, flag: int) -> bool:
        if self._closed:
            return False
        promoted = self._promoted
        if promoted is not None:
            return bool(promoted.action_status_flags() & flag)
        if self._action_flags & flag:
            return True
        now = time.monotonic()
        if (now - self._last_status_poll_mono) < 1.5 or self._closed:
            return False
        if not self._action_lock.acquire(blocking=False):
            return bool(self._action_flags & flag)
        try:
            self._last_status_poll_mono = now
            if self._promoted is not None:
                return bool(self._promoted.action_status_flags() & flag)
            sock = self._action_sock
            if sock is None:
                return bool(self._action_flags & flag)
            sock.settimeout(2.0)
            sock.sendall(_REQ_HDR.pack(_OP_ACTION_STATUS, 0, 0, 0))
            status, flags = _STATUS_U32.unpack(_recv_exact(sock, _STATUS_U32.size))
            if status == 0:
                self._action_flags = int(flags)
        except (OSError, EOFError):
            self._drop_action_sock_locked()
        finally:
            self._action_lock.release()
        return bool(self._action_flags & flag)

    def _call_action_tensor(self, op: int, arg1: int, arg2: int, tensor: np.ndarray) -> Optional[tuple]:
        optional_rgb = op == _OP_INFER_RGB_IF_READY
        arr = np.ascontiguousarray(tensor, dtype=np.float32)
        raw = _as_uint8_view(arr)
        hdr = _REQ_HDR.pack(op, int(arg1), int(arg2), len(raw))
        with self._action_lock:
            if self._closed:
                if optional_rgb:
                    return None
                raise RuntimeError("shared pose client is closed")
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    # An optional refinement must never wait for leader election.
                    sock = self._action_sock if optional_rgb else self._ensure_action_sock_locked()
                    if self._promoted is not None:
                        if optional_rgb:
                            return self._promoted.infer_rgb_if_ready(arr)
                        return (
                            self._promoted.infer_action(arr)
                            if op == _OP_INFER_ACTION
                            else self._promoted.infer_rgb(arr)
                        )
                    if optional_rgb and sock is None:
                        return None
                    timeout = self._action_rpc_timeout_s
                    sock.settimeout(min(timeout, _RGB_WAIT_S + 0.15) if optional_rgb else timeout)
                    sock.sendall(hdr)
                    sock.sendall(raw)
                    logits, flags = _decode_action_reply(sock, allow_skip=optional_rgb)
                    self._action_flags = flags
                    self._last_status_poll_mono = time.monotonic()
                    if optional_rgb and (logits is None or not (flags & _FLAG_CALL_GPU)):
                        return None
                    rt = "tensorrt_gpu" if (flags & _FLAG_CALL_GPU) else "onnx_cpu"
                    return logits, rt
                except RuntimeError:
                    if not optional_rgb:
                        raise
                    self._drop_action_sock_locked()
                    return None
                except (OSError, EOFError) as exc:
                    last_err = exc
                    if optional_rgb:
                        self._drop_action_sock_locked()
                        return None
                    log.warning("[pose/shared] action rpc error (attempt %d/3): %s", attempt + 1, exc)
                    self._drop_action_sock_locked()
            raise RuntimeError("shared action rpc failed after retries: %s" % last_err)

    def infer_action(self, blob: np.ndarray) -> tuple:
        arr = np.ascontiguousarray(blob, dtype=np.float32)
        if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[3:] != (17, 3):
            raise ValueError("unexpected action blob shape %r" % (arr.shape,))
        return self._call_action_tensor(_OP_INFER_ACTION, arr.shape[1], arr.shape[2], arr)

    def infer_rgb(self, rgb_tensor: np.ndarray) -> tuple:
        return self._call_rgb(_OP_INFER_RGB, rgb_tensor)

    def infer_rgb_if_ready(self, rgb_tensor: np.ndarray) -> Optional[tuple]:
        if not self.is_rgb_gpu_ready():
            return None
        return self._call_rgb(_OP_INFER_RGB_IF_READY, rgb_tensor)

    def _call_rgb(self, op: int, rgb_tensor: np.ndarray) -> Optional[tuple]:
        arr = np.ascontiguousarray(rgb_tensor, dtype=np.float32)
        if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[2] != 3 or arr.shape[3] != arr.shape[4]:
            raise ValueError("unexpected rgb tensor shape %r" % (arr.shape,))
        return self._call_action_tensor(op, arr.shape[1], arr.shape[3], arr)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._drop_sock_locked()
        with self._action_lock:
            self._drop_action_sock_locked()
        with self._promote_lock:
            if self._promoted is not None:
                self._promoted.close()
                self._promoted = None


def open_shared_pose_session(
    engine_path: str,
    *,
    session_factory: Callable,
    load_slot: Optional[Callable] = None,
    release_heap: bool = False,
    timeout_s: float = 180.0,
    shm_dir: str = "/dev/shm",
    rpc_timeout_s: float = 15.0,
    action_rpc_timeout_s: float = 45.0,
    action_trt_loader: Optional[Callable] = None,
    group: str = "",
    worker_id: int = 0,
    min_workers: int = 1,
):
    """Bind once, before CUDA. Legacy shm_dir is accepted but never used for election."""
    if not hasattr(socket, "SO_PEERCRED"):
        raise RuntimeError("shared pose requires Linux abstract AF_UNIX and SO_PEERCRED")
    if min_workers < 1 or not 0 <= worker_id <= 0xFFFFFFFF:
        raise ValueError("invalid shared pose worker count or identifier")
    if min_workers > 1 and (not worker_id or not group):
        raise ValueError("shared pose quorum requires group and worker ID")
    scope = hashlib.sha256(group.encode("utf8")).hexdigest()[:24]
    sock_path = "\0phanthy-pose-v2-%s-%s" % (_engine_key(engine_path), scope)

    def elect(timeout):
        deadline = time.monotonic() + float(timeout)
        while True:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv.bind(sock_path)
            except OSError as exc:
                srv.close()
                if exc.errno != errno.EADDRINUSE:
                    raise
            else:
                try:
                    srv.listen(64)
                    _await_peers(srv, worker_id, min_workers, deadline)
                    return _GpuPoseServer(
                        sock_path, srv, session_factory, load_slot=load_slot,
                        require_local_spec=min_workers > 1,
                        release_heap=release_heap, action_trt_loader=action_trt_loader,
                    )
                except BaseException:
                    srv.close()
                    raise

            try:
                sock, info = _connect_and_hello(
                    sock_path, timeout_s=max(0.01, deadline - time.monotonic()), worker_id=worker_id,
                )
            except PermissionError:
                raise
            except (OSError, EOFError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("timed out waiting for shared pose leader @%s" % sock_path[1:])
                time.sleep(0.10)
                continue
            return _RemoteSharedPoseClient(
                sock, info, sock_path=sock_path, reopen=elect, worker_id=worker_id,
                rpc_timeout_s=rpc_timeout_s, action_rpc_timeout_s=action_rpc_timeout_s,
            )

    return elect(timeout_s)
