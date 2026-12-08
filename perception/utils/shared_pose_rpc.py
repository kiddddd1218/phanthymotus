"""Cross-container shared TensorRT pose server over /dev/shm Unix sockets.

On 8 GB Jetson Orins (especially JP5.1.1 / CUDA 11.4 where one TensorRT 8.5
deserialization costs ~1.59 GiB of host RAM), loading ten independent pose
engines exhausts RAM and kills 7/10 workers. On JP6.1, ten independent CUDA
contexts add ~2.5-3.0 GiB pressure and cause swap/CPU contention.

With this module enabled (`shared_pose_rpc: true`), the first container to
acquire an exclusive flock in /dev/shm becomes the single GPU leader:
  - One dedicated GPU worker thread loads and executes `VisionEngineSession`
    (preserving CUDA thread affinity across JP5 CUDA 11.4 and JP6 CUDA 12.2).
  - The other nine containers never import TensorRT or open a CUDA context:
    they letterbox frames on their own CPUs, send raw uint8 canvases over a
    persistent binary AF_UNIX stream (~0.3 ms IPC), and receive raw output
    tensors (~68 KB) to decode identically via `decode_poses`.
  - If the leader ever exits or crashes, Linux drops its flock automatically
    and a surviving client promotes itself to leader on the next call.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import logging
import os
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
_REQ_HDR = struct.Struct("<BIII")
_STATUS_U32 = struct.Struct("<BI")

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


class _GpuPoseServer:
    """Single-process TensorRT pose leader serving local + AF_UNIX clients."""

    role = "leader"

    def __init__(
        self,
        sock_path: str,
        lock_fd: int,
        session_factory: Callable,
        load_slot: Optional[Callable] = None,
        release_heap: bool = False,
    ):
        self._sock_path = sock_path
        self._lock_fd = lock_fd
        self._queue: queue.Queue = queue.Queue(maxsize=64)
        self._ready = threading.Event()
        self._load_error: Optional[BaseException] = None
        self._closed = False
        self._conns_lock = threading.Lock()
        self._conns: set = set()
        self._srv_sock: Optional[socket.socket] = None
        self._in_w = 640
        self._in_h = 640
        self._input_dtype = np.dtype("float32")
        self._has_raw_engine = False
        self._output_names: list = []
        self._metadata: dict = {}

        self._gpu_thread = threading.Thread(
            target=self._gpu_loop,
            args=(session_factory, load_slot, release_heap),
            name="shared_pose_gpu",
            daemon=True,
        )
        # Clear any stale socket left by an earlier crashed run before the 1-4s load starts.
        try:
            os.unlink(sock_path)
        except FileNotFoundError:
            pass
        self._gpu_thread.start()
        self._ready.wait()
        if self._load_error is not None:
            self._release_lock()
            raise self._load_error

        self._hello_bytes = json.dumps({
            "in_w": self._in_w,
            "in_h": self._in_h,
            "input_dtype": str(self._input_dtype),
            "has_raw_engine": self._has_raw_engine,
            "output_names": self._output_names,
            "metadata": self._metadata,
        }).encode("utf-8")

        try:
            try:
                os.unlink(sock_path)
            except FileNotFoundError:
                pass
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            try:
                os.chmod(sock_path, 0o666)
            except OSError:
                pass
            srv.listen(64)
            self._srv_sock = srv
        except Exception:
            self.close()
            raise

        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="shared_pose_accept", daemon=True
        )
        self._accept_thread.start()
        log.info(
            "[pose/shared] leader ready sock=%s input=%dx%d dtype=%s",
            sock_path, self._in_w, self._in_h, self._input_dtype,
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

        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                payload, is_blob, evt, box = item
                try:
                    if is_blob:
                        box["outputs"] = session._engine.infer(payload)
                    else:
                        outs, _ = session.infer(payload)
                        box["outputs"] = outs
                except BaseException as exc:
                    box["error"] = exc
                finally:
                    evt.set()
        finally:
            if session is not None and hasattr(session, "close"):
                try:
                    session.close()
                except Exception:
                    log.debug("[pose/shared] session close error", exc_info=True)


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

    def _infer_blob(self, blob: np.ndarray) -> list:
        if self._closed:
            raise RuntimeError("shared pose server is closed")
        evt = threading.Event()
        box: dict = {}
        self._queue.put((blob, True, evt, box))
        evt.wait()
        if "error" in box:
            raise box["error"]
        return box["outputs"]

    def _infer_canvas(self, canvas: np.ndarray) -> list:
        if self._closed:
            raise RuntimeError("shared pose server is closed")
        if self._has_raw_engine:
            from plugins.vision_runtime import to_blob
            return self._infer_blob(to_blob(canvas, self._input_dtype))
        evt = threading.Event()
        box: dict = {}
        self._queue.put((canvas, False, evt, box))
        evt.wait()
        if "error" in box:
            raise box["error"]
        return box["outputs"]

    def infer(self, frame: np.ndarray) -> tuple:
        from plugins.vision_runtime import letterbox
        canvas, meta = letterbox(frame, self._in_w, self._in_h)
        return self._infer_canvas(canvas), meta

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._srv_sock.accept()
            except OSError:
                break
            with self._conns_lock:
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

    def _release_lock(self) -> None:
        fd = self._lock_fd
        self._lock_fd = -1
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        srv = self._srv_sock
        self._srv_sock = None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        try:
            os.unlink(self._sock_path)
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
        self._release_lock()


def _connect_and_hello(sock_path: str, timeout_s: float = 5.0) -> tuple:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout_s)
        sock.connect(sock_path)
        sock.sendall(_REQ_HDR.pack(_OP_HELLO, 0, 0, 0))
        status, length = _STATUS_U32.unpack(_recv_exact(sock, _STATUS_U32.size))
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
        engine_path: str,
        sock_path: str,
        lock_path: str,
        session_factory: Callable,
        load_slot: Optional[Callable] = None,
        release_heap: bool = False,
        rpc_timeout_s: float = 15.0,
    ):
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = sock
        self._in_w = int(info["in_w"])
        self._in_h = int(info["in_h"])
        self._input_dtype = np.dtype(info.get("input_dtype", "float32"))
        self._has_raw_engine = bool(info.get("has_raw_engine", False))
        self._output_names = list(info.get("output_names") or [])
        self._metadata = dict(info.get("metadata") or {})
        self._engine_path = engine_path
        self._sock_path = sock_path
        self._lock_path = lock_path
        self._session_factory = session_factory
        self._load_slot = load_slot
        self._release_heap = release_heap
        self._rpc_timeout_s = float(rpc_timeout_s)
        self._promoted: Optional[_GpuPoseServer] = None
        self._closed = False
        log.info(
            "[pose/shared] client connected sock=%s input=%dx%d (zero local CUDA)",
            sock_path, self._in_w, self._in_h,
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

    def _reconnect_or_promote_locked(self) -> None:
        self._drop_sock_locked()
        handle = open_shared_pose_session(
            self._engine_path,
            session_factory=self._session_factory,
            load_slot=self._load_slot,
            release_heap=self._release_heap,
            timeout_s=30.0,
            shm_dir=os.path.dirname(self._sock_path),
            rpc_timeout_s=self._rpc_timeout_s,
        )
        if isinstance(handle, _GpuPoseServer):
            self._promoted = handle
            self.role = "leader"
            self._in_w, self._in_h = handle.input_size
            log.warning("[pose/shared] client promoted to leader after peer disconnect")
        else:
            self._sock = handle._sock
            handle._sock = None
            self._in_w, self._in_h = handle.input_size
            self._input_dtype = handle._input_dtype
            self._has_raw_engine = handle._has_raw_engine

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

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._drop_sock_locked()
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
):
    """Elect one GPU leader across containers sharing `shm_dir`; others join as clients."""
    os.makedirs(shm_dir, exist_ok=True)
    key = _engine_key(engine_path)
    lock_path = os.path.join(shm_dir, "phanthy-pose-rpc-%s.lock" % key)
    sock_path = os.path.join(shm_dir, "phanthy-pose-rpc-%s.sock" % key)
    deadline = time.monotonic() + max(5.0, float(timeout_s or 180.0))

    while True:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                os.close(fd)
                raise
            os.close(fd)
            acquired = False

        if acquired:
            return _GpuPoseServer(
                sock_path, fd, session_factory, load_slot=load_slot, release_heap=release_heap
            )

        # Another container holds the leader lock; connect as a zero-CUDA client.
        try:
            sock, info = _connect_and_hello(sock_path, timeout_s=min(5.0, max(1.0, deadline - time.monotonic())))
            return _RemoteSharedPoseClient(
                sock, info,
                engine_path=engine_path,
                sock_path=sock_path,
                lock_path=lock_path,
                session_factory=session_factory,
                load_slot=load_slot,
                release_heap=release_heap,
                rpc_timeout_s=rpc_timeout_s,
            )
        except OSError:
            if time.monotonic() >= deadline:
                raise RuntimeError("timed out waiting for shared pose leader at %s" % sock_path)
            time.sleep(0.10)
