"""Shared-/dev/shm TensorRT engine cache & isolated subprocess builder for official126 ONNX models.

Design invariants (audited for 10-container Jetson Orin 8GB `--runtime nvidia --ipc=host`):
- Fail-closed memory admission via `pose_engine_load_slot(..., min_available_mib=...)` for BOTH
  cold build (960 MiB floor, winner only, 64 MiB workspace) and cached deserialization (512 MiB floor,
  re-checked before RGB allocation).
- Isolated process-group (`start_new_session=True`) subprocesses with explicit SIGTERM->SIGKILL
  reap on timeout so zero `trtexec` grandchildren can outlive locks and Linux reclaims 100% of
  builder memory immediately on exit.
- Full SHA-256 + TensorRT version + verify_rev cache keys with verified `.verified.json` receipts,
  strict non-empty finite parity validation, retryable TTL `.failed.json` sentinels, and atomic
  immutable `(key, action_adapter, rgb_adapter)` publication with seamless CPU ORT fallback.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional

import numpy as np

from utils.runtime_profile import (
    PoseEngineAdmissionError,
    host_available_mib,
    pose_engine_load_slot,
    release_idle_heap,
)

log = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = "/dev/shm/phanthymotus_trt_cache"
VERIFY_REV = "v4_fold_ws64"
FAILED_TTL_S = 300.0
ADMISSION_RETRY_S = 20.0
BUILD_MIN_AVAIL_MIB = 960
LOAD_MIN_AVAIL_MIB = 512
END_TO_END_DEADLINE_S = 240.0
TEARDOWN_RESERVE_S = 8.0


def cache_dir() -> Path:
    return Path(os.environ.get("ACTION_TRT_CACHE_DIR", DEFAULT_CACHE_DIR))


def trt_runtime_available() -> Optional[str]:
    """Return TensorRT version string if TensorRT + CUDA runtime are importable, else None."""
    try:
        from utils.tensorrt_runtime import tensorrt_version
        ver = tensorrt_version()
        return ver if ver else None
    except Exception:
        return None


def _trt_major(version: str) -> int:
    try:
        return int(str(version).split(".", 1)[0])
    except Exception:
        return 0


def _sanitize_ver(version: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(version)).replace(".", "_")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def engine_cache_paths(role: str, onnx_sha256: str, trt_ver: str) -> tuple:
    """Return `(engine_path, failed_path, lock_path)` keyed by full digest, TRT version, & rev."""
    root = cache_dir()
    stem = "%s_%s_trt%s_%s" % (role, str(onnx_sha256).lower(), _sanitize_ver(trt_ver), VERIFY_REV)
    return (
        root / (stem + ".engine"),
        root / (stem + ".failed.json"),
        root / (stem + ".build.lock"),
    )


def verified_receipt_path(engine_path: Path) -> Path:
    return engine_path.with_suffix(".verified.json")


def _receipt_matches_metadata(rec: dict, engine_path: Path, onnx_sha256: str, trt_ver: str) -> bool:
    if (
        rec.get("ok") is not True
        or rec.get("verify_rev") != VERIFY_REV
        or str(rec.get("onnx_sha256", "")).lower() != str(onnx_sha256).lower()
        or str(rec.get("trt_version", "")) != str(trt_ver)
        or not rec.get("engine_sha256")
    ):
        return False
    rec_uid = rec.get("uid")
    if rec_uid is not None and int(rec_uid) != os.getuid():
        return False
    st = engine_path.stat()
    if st.st_size <= 0:
        return False
    exp_bytes = rec.get("engine_bytes")
    if exp_bytes is not None and int(exp_bytes) != int(st.st_size):
        return False
    return True


def has_verified_cache_metadata(engine_path: Path, onnx_sha256: str, trt_ver: str) -> bool:
    """Metadata-only cache readiness check (allocates zero plan bytes before admission)."""
    rpath = verified_receipt_path(engine_path)
    if not engine_path.is_file() or not rpath.is_file():
        return False
    try:
        rec = json.loads(rpath.read_text(encoding="utf-8"))
        return _receipt_matches_metadata(rec, engine_path, onnx_sha256, trt_ver)
    except Exception:
        return False


def read_verified_plan_bytes(engine_path: Path, onnx_sha256: str, trt_ver: str) -> Optional[bytes]:
    """Read & cryptographically verify a cached plan against its `.verified.json` receipt."""
    rpath = verified_receipt_path(engine_path)
    if not engine_path.is_file() or not rpath.is_file():
        return None
    try:
        rec = json.loads(rpath.read_text(encoding="utf-8"))
        if not _receipt_matches_metadata(rec, engine_path, onnx_sha256, trt_ver):
            return None
        raw = engine_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != str(rec["engine_sha256"]):
            return None
        return raw
    except Exception:
        return None


def is_verified_cached_plan(engine_path: Path, onnx_sha256: str, trt_ver: str) -> bool:
    """Verify cached plan exists AND matches its atomic `.verified.json` receipt + SHA-256."""
    return read_verified_plan_bytes(engine_path, onnx_sha256, trt_ver) is not None


def _is_active_failure(failed_path: Path) -> bool:
    if not failed_path.is_file():
        return False
    try:
        age_s = time.time() - failed_path.stat().st_mtime
        if age_s > FAILED_TTL_S:
            return False
        data = json.loads(failed_path.read_text(encoding="utf-8"))
        return data.get("verify_rev") == VERIFY_REV
    except Exception:
        return False


def _deterministic_probes(role: str, shape: tuple) -> list:
    """Generate 3 realistic deterministic float32 inputs for numerical parity verification."""
    rng = np.random.RandomState(314159 if role == "action126" else 271828)
    probes = []
    if role == "action126":
        t_axis = np.linspace(0.0, 2.0 * np.pi, shape[2], dtype=np.float32)[:, None]
        for idx in range(3):
            arr = np.zeros(shape, dtype=np.float32)
            base_x = rng.uniform(-0.35, 0.35, size=(1, shape[3])).astype(np.float32)
            base_y = np.linspace(-0.7, 0.7, shape[3], dtype=np.float32)[None, :]
            wave = (0.12 + 0.08 * idx) * np.sin((1.0 + idx) * t_axis)
            arr[0, 0, :, :, 0] = np.clip(base_x + wave, -0.95, 0.95)
            arr[0, 0, :, :, 1] = np.clip(base_y + 0.06 * np.cos((1.0 + idx) * t_axis), -0.95, 0.95)
            arr[0, 0, :, :, 2] = 0.85 if idx < 2 else 0.70
            probes.append(np.ascontiguousarray(arr, dtype=np.float32))
    else:
        for idx in range(3):
            arr = rng.normal(loc=0.0, scale=0.8 + 0.2 * idx, size=shape).astype(np.float32)
            arr = np.clip(arr, -2.2, 2.5)
            probes.append(np.ascontiguousarray(arr, dtype=np.float32))
    return probes


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def check_logits_parity(ref_list: list, test_list: list, *, fp16: bool) -> tuple:
    """Return `(ok, metrics_dict)` verifying non-empty finite TRT logits match CPU ORT."""
    if not ref_list or len(ref_list) != len(test_list):
        return False, {"reason": "empty_or_length_mismatch", "n_ref": len(ref_list), "n_test": len(test_list)}
    max_diff = 0.0
    min_cos = 1.0
    top1_ok = True
    max_top1_gap = 0.0
    for ref, tst in zip(ref_list, test_list):
        r = np.asarray(ref, dtype=np.float32).reshape(-1)
        t = np.asarray(tst, dtype=np.float32).reshape(-1)
        if r.size == 0 or r.shape != t.shape or not np.isfinite(r).all() or not np.isfinite(t).all():
            return False, {"reason": "nonfinite_or_shape_mismatch", "ref_shape": list(r.shape), "test_shape": list(t.shape)}
        diff = float(np.max(np.abs(r - t)))
        cos = _cosine_sim(r, t)
        max_diff = max(max_diff, diff)
        min_cos = min(min_cos, cos)
        ri, ti = int(np.argmax(r)), int(np.argmax(t))
        if ri != ti:
            gap = float(r[ri] - r[ti])
            max_top1_gap = max(max_top1_gap, gap)
            if gap > (0.15 if fp16 else 0.05):
                top1_ok = False
    diff_limit = 0.50 if fp16 else 0.05
    cos_limit = 0.995 if fp16 else 0.999
    ok = bool(top1_ok and max_diff <= diff_limit and min_cos >= cos_limit)
    return ok, {
        "fp16": fp16, "max_abs_diff": round(max_diff, 5), "min_cosine": round(min_cos, 6),
        "top1_ok": top1_ok, "max_top1_gap": round(max_top1_gap, 5),
    }


def _pg_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _wait_group_dead(proc: subprocess.Popen, pgid: Optional[int], wait_s: float) -> bool:
    end = time.monotonic() + max(0.1, float(wait_s))
    while True:
        if proc.poll() is None:
            rem = max(0.01, min(0.1, end - time.monotonic()))
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                pass
        leader_dead = proc.poll() is not None
        group_dead = True if pgid is None else (not _pg_alive(pgid))
        if leader_dead and group_dead:
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)


def _kill_and_reap(proc: subprocess.Popen, *, kill_pg: bool, pgid: Optional[int]) -> bool:
    """Terminate and reap a child (and its entire process group when `kill_pg=True`)."""
    target_pg = pgid if (kill_pg and pgid is not None) else None
    for sig, wait_s in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 5.0)):
        if proc.poll() is not None and (target_pg is None or not _pg_alive(target_pg)):
            return True
        try:
            if target_pg is not None:
                os.killpg(target_pg, sig)
            elif proc.poll() is None:
                proc.send_signal(sig)
        except OSError:
            pass
        if _wait_group_dead(proc, target_pg, wait_s):
            return True
    return bool(proc.poll() is not None and (target_pg is None or not _pg_alive(target_pg)))


def _set_pdeathsig_sigkill() -> None:
    """Ensure Linux SIGKILLs this child immediately if its parent dies (Linux-only best effort)."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, int(signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _run_pg_subprocess(
    cmd: list, *, env: Optional[dict] = None, timeout_s: float = 120.0,
    new_session: bool = True, pdeathsig: bool = False,
) -> tuple:
    """Run `cmd` with guaranteed terminate->SIGKILL->reap cleanup on timeout or error."""
    popen_kw = {
        "env": env, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
        "text": True, "start_new_session": bool(new_session),
    }
    if pdeathsig:
        popen_kw["preexec_fn"] = _set_pdeathsig_sigkill
    proc = subprocess.Popen(cmd, **popen_kw)
    pgid = proc.pid if new_session else None
    try:
        out, err = proc.communicate(timeout=max(1.0, float(timeout_s)))
        if new_session and pgid is not None and _pg_alive(pgid):
            reaped = _kill_and_reap(proc, kill_pg=True, pgid=pgid)
            if not reaped:
                return -2, out or "", (err or "") + "\n[unreaped process group after leader exit]"
        return proc.returncode, out or "", err or ""
    except subprocess.TimeoutExpired:
        reaped = _kill_and_reap(proc, kill_pg=bool(new_session), pgid=pgid)
        if not reaped and new_session and pgid is not None:
            reaped = _kill_and_reap(proc, kill_pg=True, pgid=pgid)
        try:
            out, err = proc.communicate(timeout=1.0)
        except Exception:
            out, err = "", ""
        suffix = f"\n[timeout after {timeout_s:.1f}s; reaped={reaped}]"
        return (-1 if reaped else -2), out or "", (err or "") + suffix
    except Exception:
        _kill_and_reap(proc, kill_pg=bool(new_session), pgid=pgid)
        raise


def _find_trtexec() -> Optional[str]:
    cand = "/usr/src/tensorrt/bin/trtexec"
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    found = shutil.which("trtexec")
    return found if found else None


_SENSITIVE = re.compile(
    r"token|password|passwd|secret|credential|cookie|authorization|bearer|api[-_]?key|"
    r"access[-_]?key|private[-_]?key|signature\s*=|(?:gh[pousr]|hf)_[\w-]+", re.I,
)
_TRT_ERROR = re.compile(
    r"\[E\]|\berror\b|failed|unsupported|workspace|out of memory|no implementation|"
    r"\bexception\b|cannot|not supported|timed? ?out|invalid|insufficient|skipping tactic", re.I,
)


def _diagnostic(text: str, limit: int = 512) -> str:
    """Bound and sanitize child diagnostics, favoring actual TensorRT errors."""
    if not text:
        return ""
    # Drop incomplete lines at the cut so a detached credential value cannot
    # appear without its prefix. Never scan arbitrary-size trtexec output.
    if len(text) > 32768:
        text = text[:16384].rpartition("\n")[0] + "\n" + text[-16384:].partition("\n")[2]
    lines = text.splitlines()
    messages = []
    for line in lines:
        if len(line) > 2048 or _SENSITIVE.search(line):
            continue
        line = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", line)
        line = re.sub(r"\S*://\S+|[\w.+-]+@[\w.-]+", "<url>", line)
        line = re.sub(r"[\w.~-]*[/\\][^\s,;)'\"<>]+", "<path>", line)
        line = re.sub(r"[A-Za-z0-9_+=-]{32,}", "<id>", line)
        line = " ".join("".join(c if c.isprintable() else " " for c in line).split())
        if line:
            messages.append(line[:320])
    faults = [line for line in messages if _TRT_ERROR.search(line)]
    selected = list(dict.fromkeys(faults or messages[-2:]))
    return " | ".join(selected[:2] + (selected[-1:] if len(selected) > 2 else []))[:limit]


def _report_build(role: str, rc: int, out: str, err: str) -> None:
    """Report stderr separately so a trailing JSON envelope cannot bury the cause."""
    report = log.info if rc == 0 else log.warning
    if err:
        report("[trt-action] %s stderr: %s", role, _diagnostic(err, 900) or "<redacted>")
    try:
        result = json.loads(out.rstrip().rsplit("\n", 1)[-1])
    except ValueError:
        result = None
    if not isinstance(result, dict):
        if out:
            report("[trt-action] %s stdout: %s", role, _diagnostic(out) or "<redacted>")
        return
    report("[trt-action] %s build input=%s elapsed=%ss trt=%s", role,
           _diagnostic(str(result.get("build_input", "unknown")), 64),
           _diagnostic(str(result.get("elapsed_s", "?")), 16),
           _diagnostic(str(result.get("trt_version", "?")), 24))
    attempts = result.get("attempts")
    if not isinstance(attempts, list):
        return
    for attempt in attempts[:6]:
        if not isinstance(attempt, dict):
            continue
        fields = ("precision", "builder", "stage", "ok", "max_abs_diff", "min_cosine", "error")
        summary = " ".join("%s=%s" % (k, _diagnostic(str(attempt[k]), 768) or "<redacted>")
                           for k in fields if k in attempt)
        report("[trt-action] %s attempt: %.900s", role, summary)


def _build_plan_with_trtexec(
    onnx_path: Path, engine_tmp: Path, *, fp16: bool, trt_ver: str, workspace_mib: int = 128,
    deadline: Optional[float] = None, timeout_s: float = 90.0,
) -> tuple:
    trtexec = _find_trtexec()
    if not trtexec:
        return False, "trtexec not found"
    major = _trt_major(trt_ver)
    ws_flag = f"--memPoolSize=workspace:{int(workspace_mib)}M" if major >= 10 else f"--workspace={int(workspace_mib)}"
    skip_flag = "--skipInference" if major >= 10 else "--buildOnly"
    # Keep workspace cap on EVERY attempt (never drop memory bound on fallback!)
    base_cmd = [trtexec, f"--onnx={onnx_path}", f"--saveEngine={engine_tmp}", ws_flag]
    if fp16:
        base_cmd.append("--fp16")
    opt_cmd = list(base_cmd) + [skip_flag]
    if major >= 10:
        opt_cmd.append("--builderOptimizationLevel=2")

    diagnostics = []
    abs_deadline = float(deadline) if deadline is not None else (time.monotonic() + float(timeout_s))
    for cmd in (opt_cmd, base_cmd):
        rem = abs_deadline - time.monotonic() - TEARDOWN_RESERVE_S
        if rem < 5.0:
            return False, f"trtexec deadline exhausted ({rem:.1f}s left)"
        if engine_tmp.exists():
            engine_tmp.unlink()
        # Keep trtexec inside the builder subprocess's process group (new_session=False) with
        # PR_SET_PDEATHSIG=SIGKILL so both supervisor killpg AND unexpected parent exit kill it.
        rc, out, err = _run_pg_subprocess(
            cmd, timeout_s=min(rem, float(timeout_s)), new_session=False, pdeathsig=True
        )
        if rc == 0 and engine_tmp.is_file() and engine_tmp.stat().st_size > 1024:
            return True, "trtexec"
        if rc == -2:
            return False, "unreaped"
        if rc < -2 or rc >= 128:
            return False, "signal_killed:%d" % rc
        diagnostics.append("rc=%d stderr=%s stdout=%s" % (
            rc, _diagnostic(err, 192) or "-", _diagnostic(out, 120) or "-",
        ))
    return False, "trtexec failed: " + " | ".join(diagnostics)


def _build_plan_with_python_trt(onnx_path: Path, engine_tmp: Path, *, fp16: bool, workspace_mib: int = 64) -> tuple:
    try:
        import tensorrt as trt
    except Exception as error:
        return False, "import tensorrt failed: " + _diagnostic(str(error))
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    parsed = parser.parse_from_file(str(onnx_path)) if hasattr(parser, "parse_from_file") else parser.parse(onnx_path.read_bytes())
    if not parsed:
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        return False, "OnnxParser failed: " + _diagnostic("\n".join(errs[:3]))
    config = builder.create_builder_config()
    pool_bytes = int(workspace_mib) * 1024 * 1024
    if hasattr(config, "set_memory_pool_limit") and hasattr(trt, "MemoryPoolType"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, pool_bytes)
    elif hasattr(config, "max_workspace_size"):
        config.max_workspace_size = pool_bytes
    if hasattr(config, "builder_optimization_level"):
        try:
            config.builder_optimization_level = 2
        except Exception:
            pass
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        return False, "build_serialized_network returned None"
    engine_tmp.write_bytes(bytes(plan))
    return True, "python_trt"


def _compute_cpu_reference(role: str, onnx_path: Path, taxonomy_hash: str, normalization: str, probes: list) -> list:
    if role == "action126":
        from plugins.official_action import _OnnxEngine
        eng = _OnnxEngine(onnx_path, taxonomy_hash, normalization)
        refs = [np.asarray(eng.infer(p)[0], dtype=np.float32).reshape(-1) for p in probes]
    else:
        from plugins.official_segment import _RgbOnnxEngine
        eng = _RgbOnnxEngine(onnx_path, taxonomy_hash)
        refs = [np.asarray(eng.infer_logits(p), dtype=np.float32).reshape(-1) for p in probes]
    del eng
    gc.collect()
    release_idle_heap()
    return refs


def _fold_for_trt(source: Path, target: Path, *, role: str, taxonomy_hash: str,
                  normalization: str, probes: list, references: list, deadline: float) -> Path:
    """Materialize constant Cast/Mul weights for TRT inside the isolated child.

    BASIC keeps standard ONNX operators. Compare the reloaded graph to the
    original ORT outputs before either TensorRT builder can use it.
    """
    if deadline - time.monotonic() <= TEARDOWN_RESERVE_S + 10.0:
        return source
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_cpu_mem_arena = opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.optimized_model_filepath = str(target)
        session = ort.InferenceSession(str(source), opts, providers=["CPUExecutionProvider"])
        del session
        gc.collect()
        release_idle_heap()
        if not target.is_file() or target.stat().st_size == 0:
            raise ValueError("empty optimized ONNX")
        target.chmod(0o400)
        if deadline - time.monotonic() <= TEARDOWN_RESERVE_S + 10.0:
            return source
        folded = _compute_cpu_reference(role, target, taxonomy_hash, normalization, probes)
        ok, metrics = check_logits_parity(references, folded, fp16=False)
        if not ok:
            raise ValueError("folded CPU parity failed %s" % metrics)
        return target
    except Exception as error:
        log.warning("[trt-action] %s fold unavailable, using verified original: %s %s",
                    role, type(error).__name__, _diagnostic(str(error), 256))
        return source
    finally:
        gc.collect()
        release_idle_heap()


def build_and_verify_trt_engine(
    *, role: str, onnx_path: Path, onnx_sha256: str, taxonomy_hash: str, normalization: str,
    expected_shape: tuple, engine_out: Path, failed_out: Path, prefer_fp16: bool = True,
    workspace_mib: int = 64, deadline_s: float = 160.0,
) -> dict:
    """Build + parity-verify one TensorRT engine (runs inside an isolated subprocess)."""
    t0 = time.monotonic()
    deadline = t0 + max(20.0, float(deadline_s))
    trt_ver = trt_runtime_available()
    if not trt_ver:
        raise RuntimeError("TensorRT runtime unavailable")
    onnx_bytes = onnx_path.read_bytes()
    actual_onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
    if actual_onnx_sha != str(onnx_sha256).lower():
        raise RuntimeError(
            f"ONNX SHA-256 mismatch for {onnx_path}: expected {onnx_sha256}, got {actual_onnx_sha}"
        )
    engine_out.parent.mkdir(parents=True, exist_ok=True)
    probes = _deterministic_probes(role, expected_shape)
    from utils.tensorrt_runtime import TensorRTEngine
    attempts = []
    signal_killed = False
    unreaped = False
    precisions = (True, False) if prefer_fp16 else (False,)
    tmp_path = engine_out.with_suffix(".engine.tmp.%d" % os.getpid())
    sandbox = tempfile.TemporaryDirectory(prefix=".trt-input-", dir=str(engine_out.parent))
    try:
        # Both cache identity and parity use the same verified original bytes.
        onnx_snap = Path(sandbox.name) / "verified.onnx"
        onnx_snap.write_bytes(onnx_bytes)
        onnx_snap.chmod(0o400)
        del onnx_bytes
        ref_logits = _compute_cpu_reference(role, onnx_snap, taxonomy_hash, normalization, probes)
        build_path = _fold_for_trt(
            onnx_snap, Path(sandbox.name) / "folded.onnx", role=role, taxonomy_hash=taxonomy_hash,
            normalization=normalization, probes=probes, references=ref_logits, deadline=deadline,
        )
        build_input = "original" if build_path == onnx_snap else "ort_basic"
        for use_fp16 in precisions:
            if signal_killed or unreaped:
                break
            prec_name = "fp16" if use_fp16 else "fp32"
            for builder_kind in ("trtexec", "python_trt"):
                rem = deadline - time.monotonic() - TEARDOWN_RESERVE_S
                if rem < 10.0:
                    attempts.append({"precision": prec_name, "builder": builder_kind, "stage": "deadline"})
                    break
                if tmp_path.exists():
                    tmp_path.unlink()
                try:
                    if builder_kind == "trtexec":
                        ok_b, method = _build_plan_with_trtexec(
                            build_path, tmp_path, fp16=use_fp16, trt_ver=trt_ver,
                            workspace_mib=workspace_mib, deadline=deadline, timeout_s=min(rem, 90.0),
                        )
                    else:
                        ok_b, method = _build_plan_with_python_trt(
                            build_path, tmp_path, fp16=use_fp16, workspace_mib=workspace_mib
                        )
                except Exception as error:
                    ok_b, method = False, "%s: %s" % (type(error).__name__, _diagnostic(str(error)))
                if not ok_b:
                    if str(method) == "unreaped":
                        attempts.append({"precision": prec_name, "builder": builder_kind, "stage": "unreaped", "error": method})
                        unreaped = True
                        break
                    if str(method).startswith("signal_killed:"):
                        attempts.append({"precision": prec_name, "builder": builder_kind, "stage": "signal_killed", "error": method})
                        signal_killed = True
                        break
                    st_name = "deadline" if "deadline" in str(method) or "timeout" in str(method) else "build"
                    attempts.append({"precision": prec_name, "builder": builder_kind, "stage": st_name,
                                     "error": _diagnostic(str(method), 768)})
                    continue

                if time.monotonic() >= deadline:
                    attempts.append({"precision": prec_name, "builder": builder_kind, "stage": "deadline"})
                    break

                trt_eng = None
                try:
                    trt_eng = TensorRTEngine(str(tmp_path), share_device_scratch=False)
                    trt_eng.infer(probes[0])
                    tst_logits, times_ms = [], []
                    for p in probes:
                        ts = time.perf_counter()
                        out = trt_eng.infer(p)
                        times_ms.append((time.perf_counter() - ts) * 1000.0)
                        arr = out[0] if isinstance(out, (list, tuple)) else out
                        tst_logits.append(np.asarray(arr, dtype=np.float32).reshape(-1))
                except Exception as error:
                    attempts.append({"precision": prec_name, "builder": builder_kind, "stage": "infer",
                                     "error": _diagnostic(str(error))})
                    continue
                finally:
                    if trt_eng is not None:
                        trt_eng.close()
                    gc.collect()

                ok_p, metrics = check_logits_parity(ref_logits, tst_logits, fp16=use_fp16)
                metrics["method"] = method
                metrics["median_ms"] = round(float(np.median(times_ms)), 3)
                metrics["engine_bytes"] = int(tmp_path.stat().st_size)
                attempts.append({"precision": prec_name, "builder": builder_kind, "stage": "parity", "ok": ok_p, **metrics})
                if ok_p:
                    if time.monotonic() >= deadline:
                        attempts.append({"precision": prec_name, "builder": builder_kind, "stage": "deadline"})
                        break
                    eng_bytes = tmp_path.read_bytes()
                    eng_sha = hashlib.sha256(eng_bytes).hexdigest()
                    metrics["engine_bytes"] = len(eng_bytes)
                    del eng_bytes
                    rpath = verified_receipt_path(engine_out)
                    # Invalidate any prior receipt BEFORE publishing the replacement plan.
                    if rpath.exists():
                        rpath.unlink()
                    os.replace(tmp_path, engine_out)
                    info = {
                        "ok": True, "verify_rev": VERIFY_REV, "role": role, "trt_version": trt_ver,
                        "precision": prec_name, "onnx_sha256": str(onnx_sha256).lower(),
                        "build_input": build_input, "attempts": attempts,
                        "engine_sha256": eng_sha, "uid": os.getuid(),
                        "elapsed_s": round(time.monotonic() - t0, 2), **metrics,
                    }
                    rtmp = rpath.with_suffix(".tmp.%d" % os.getpid())
                    rtmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
                    os.replace(rtmp, rpath)
                    if failed_out.exists():
                        failed_out.unlink()
                    log.info(
                        "[trt-action] built %s (%s, %s, %.2f MB, %.2f ms, max_diff=%.4f, cos=%.5f) in %.1fs",
                        role, prec_name, method, metrics["engine_bytes"] / 1e6,
                        metrics["median_ms"], metrics["max_abs_diff"], metrics["min_cosine"], info["elapsed_s"],
                    )
                    return info
                log.warning("[trt-action] %s %s/%s parity failed: %s", role, prec_name, builder_kind, metrics)
                if tmp_path.exists():
                    tmp_path.unlink()
    finally:
        sandbox.cleanup()
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    all_deadline = (not signal_killed) and (not unreaped) and bool(attempts) and all(a.get("stage") == "deadline" for a in attempts)
    fail_payload = {
        "ok": False, "transient": all_deadline, "signal_killed": signal_killed, "unreaped": unreaped,
        "build_input": build_input,
        "verify_rev": VERIFY_REV, "role": role, "trt_version": trt_ver,
        "onnx_sha256": str(onnx_sha256).lower(), "elapsed_s": round(time.monotonic() - t0, 2), "attempts": attempts,
    }
    if not all_deadline:
        tmp_fail = failed_out.with_suffix(".tmp.%d" % os.getpid())
        tmp_fail.write_text(json.dumps(fail_payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_fail, failed_out)
    return fail_payload


class _TrtActionAdapter:
    """Thin wrapper making `TensorRTEngine` match `_OnnxEngine.infer(blob)`."""

    def __init__(self, engine, input_shape: tuple):
        self._engine = engine
        self.input_shape = tuple(input_shape)

    def infer(self, blob: np.ndarray):
        return self._engine.infer(np.ascontiguousarray(blob, dtype=np.float32))

    def close(self) -> None:
        self._engine.close()


class _TrtRgbAdapter:
    """Thin wrapper making `TensorRTEngine` match `_RgbOnnxEngine.infer_logits(views)`."""

    def __init__(self, engine, *, crop_hw: int, n_person: int, n_hand: int, n_ctx: int):
        self._engine = engine
        self.crop_hw = int(crop_hw)
        self.n_person = int(n_person)
        self.n_hand = int(n_hand)
        self.n_ctx = int(n_ctx)
        self.total_views = self.n_person + self.n_hand + self.n_ctx

    def infer_logits(self, views_norm: np.ndarray) -> np.ndarray:
        out = self._engine.infer(np.ascontiguousarray(views_norm, dtype=np.float32))
        arr = np.asarray(out[0] if isinstance(out, (list, tuple)) else out, dtype=np.float32)
        if arr.shape != (1, 126) or not np.isfinite(arr).all():
            raise RuntimeError("TRT RGB returned invalid logits")
        return arr[0]

    def close(self) -> None:
        self._engine.close()


class _PublishedBundle:
    """Refcounted immutable `(action_adapter, rgb_adapter)` bundle with deferred retirement close."""

    def __init__(self, key: tuple, gen: int, action_adapter, rgb_adapter):
        self.key = key
        self.gen = int(gen)
        self.action_adapter = action_adapter
        self.rgb_adapter = rgb_adapter
        self._lock = threading.Lock()
        self._refs = 0
        self._retired = False
        self._closed = False

    @property
    def retired(self) -> bool:
        with self._lock:
            return self._retired

    def try_acquire(self) -> bool:
        with self._lock:
            if self._retired:
                return False
            self._refs += 1
            return True

    def release(self) -> None:
        do_close = False
        with self._lock:
            self._refs = max(0, self._refs - 1)
            if self._retired and self._refs == 0 and not self._closed:
                self._closed = True
                do_close = True
        if do_close:
            self._close_adapters()

    def retire(self) -> None:
        do_close = False
        with self._lock:
            self._retired = True
            if self._refs == 0 and not self._closed:
                self._closed = True
                do_close = True
        if do_close:
            self._close_adapters()

    def _close_adapters(self) -> None:
        for eng in (self.action_adapter, self.rgb_adapter):
            if eng is not None:
                try:
                    eng.close()
                except Exception:
                    pass


class TrtActionEngineManager:
    """Process-wide async promoter from CPU ORT to shared-`/dev/shm` TensorRT GPU engines."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._gen = 0
        self._published: Optional[_PublishedBundle] = None
        self._thread: Optional[threading.Thread] = None
        self._retry_after_mono = 0.0
        self._pending_callbacks: list = []
        self._last_start_kwargs: Optional[dict] = None

    def acquire_engines(self, key: tuple) -> Optional[_PublishedBundle]:
        """Acquire a refcounted published TRT bundle (caller MUST call `bundle.release()`)."""
        with self._lock:
            pub = self._published
            if pub is not None and pub.key == key and pub.try_acquire():
                return pub
            return None

    def get_engines_if_ready(self, key: tuple):
        """O(1) status/read of active published `(action_adapter, rgb_adapter)` or `None`."""
        pub = self._published
        if pub is not None and pub.key == key and not pub.retired:
            return pub.action_adapter, pub.rgb_adapter
        return None

    def mark_failed(self, key: tuple, *, gen: Optional[int] = None, retry_after_s: float = FAILED_TTL_S) -> None:
        retired = None
        with self._lock:
            if self._key == key and (gen is None or self._gen == gen):
                self._gen += 1
                self._retry_after_mono = time.monotonic() + max(0.0, float(retry_after_s))
                self._pending_callbacks = []
                retired = self._published
                self._published = None
        if retired is not None:
            retired.retire()

    def maybe_retry_if_due(self, key: tuple) -> None:
        """O(1) check allowing a running stream to retry once a transient/TTL deadline expires."""
        if self._published is not None or self._key != key:
            return
        if self._retry_after_mono <= 0.0 or time.monotonic() < self._retry_after_mono:
            return
        kw = self._last_start_kwargs
        if kw is not None:
            self.ensure_started(**kw)

    def ensure_started(
        self, *, action_onnx: Path, action_sha: str, taxonomy_hash: str, normalization: str,
        action_shape: tuple, rgb_onnx: Optional[Path] = None, rgb_sha: Optional[str] = None,
        rgb_meta: Optional[dict] = None, serialize_loads: bool = True, on_promoted=None,
    ) -> None:
        key = (str(action_onnx), str(action_sha), str(rgb_onnx or ""), str(rgb_sha or ""))
        start_kwargs = {
            "action_onnx": Path(action_onnx), "action_sha": str(action_sha),
            "taxonomy_hash": str(taxonomy_hash), "normalization": str(normalization),
            "action_shape": tuple(action_shape),
            "rgb_onnx": Path(rgb_onnx) if rgb_onnx is not None else None,
            "rgb_sha": str(rgb_sha) if rgb_sha is not None else None,
            "rgb_meta": dict(rgb_meta or {}), "serialize_loads": bool(serialize_loads),
            "on_promoted": on_promoted,
        }
        retired = None
        immediate_cb = None
        already_ready = False
        my_thread = None
        with self._lock:
            now = time.monotonic()
            if self._key == key:
                if self._published is not None:
                    already_ready = True
                    immediate_cb = on_promoted
                elif self._thread is not None and self._thread.is_alive():
                    if callable(on_promoted) and on_promoted not in self._pending_callbacks:
                        self._pending_callbacks.append(on_promoted)
                    return
                elif now < self._retry_after_mono:
                    if callable(on_promoted) and on_promoted not in self._pending_callbacks:
                        self._pending_callbacks.append(on_promoted)
                    self._last_start_kwargs = start_kwargs
                    return
            else:
                retired = self._published
                self._published = None
                self._retry_after_mono = 0.0
                self._pending_callbacks = []

            if not already_ready:
                self._gen += 1
                my_gen = self._gen
                self._key = key
                self._last_start_kwargs = start_kwargs
                if callable(on_promoted) and on_promoted not in self._pending_callbacks:
                    self._pending_callbacks.append(on_promoted)
                trt_ver = trt_runtime_available()
                if not trt_ver:
                    self._retry_after_mono = float("inf")
                    my_thread = None
                else:
                    self._retry_after_mono = 0.0
                    my_thread = threading.Thread(
                        target=self._promote_worker,
                        kwargs={
                            "key": key, "gen": my_gen, "trt_ver": trt_ver,
                            "action_onnx": start_kwargs["action_onnx"], "action_sha": start_kwargs["action_sha"],
                            "taxonomy_hash": start_kwargs["taxonomy_hash"], "normalization": start_kwargs["normalization"],
                            "action_shape": start_kwargs["action_shape"], "rgb_onnx": start_kwargs["rgb_onnx"],
                            "rgb_sha": start_kwargs["rgb_sha"], "rgb_meta": start_kwargs["rgb_meta"],
                            "serialize_loads": start_kwargs["serialize_loads"],
                        },
                        daemon=True, name="trt_action_promote",
                    )
                    self._thread = my_thread
        if retired is not None:
            retired.retire()
        if callable(immediate_cb):
            try:
                immediate_cb()
            except Exception:
                log.debug("[trt-action] immediate on_promoted callback failed", exc_info=True)
        if my_thread is not None:
            my_thread.start()

    def _run_isolated_build(
        self, *, role: str, onnx_path: Path, onnx_sha: str, taxonomy_hash: str, normalization: str,
        shape: tuple, engine_out: Path, failed_out: Path, timeout_s: float, prefer_fp16: bool = True,
    ) -> str:
        # Reserve TEARDOWN_RESERVE_S so killpg + reap completes inside timeout_s and BEFORE lock release.
        exec_budget = max(10.0, float(timeout_s) - TEARDOWN_RESERVE_S)
        cmd = [
            sys.executable, "-B", "-m", "plugins.trt_action_cache",
            "--role", role, "--onnx", str(onnx_path), "--sha256", onnx_sha,
            "--taxonomy-hash", taxonomy_hash, "--normalization", normalization,
            "--shape", ",".join(str(int(x)) for x in shape),
            "--out", str(engine_out), "--failed", str(failed_out),
            "--workspace-mib", "64",
            "--deadline-s", str(max(10.0, exec_budget - 4.0)),
        ]
        if not prefer_fp16:
            cmd.append("--no-fp16")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        perception_root = str(Path(__file__).resolve().parents[1])
        old_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = perception_root + (":" + old_pp if old_pp else "")
        try:
            rc, out, err = _run_pg_subprocess(cmd, env=env, timeout_s=exec_budget, new_session=True)
            _report_build(role, rc, out, err)
            if rc == 0 and engine_out.is_file():
                log.info("[trt-action] isolated build ok for %s", role)
                return "ok"
            log.warning("[trt-action] isolated build failed for %s (rc=%s)", role, rc)
            if rc in (-2, 76):
                return "unreaped"
            if rc < -2 or rc >= 128:
                return "signal_killed"
            return "transient" if rc in (-1, 75) else "failed"
        except Exception as error:
            log.warning("[trt-action] isolated build exception for %s: %s", role, _diagnostic(str(error)))
            return "failed"

    def _ensure_plan_on_shm(self, spec: dict, *, trt_ver: str, serialize_loads: bool, deadline: float) -> str:
        engine_p, failed_p, lock_p = spec["engine_p"], spec["failed_p"], spec["lock_p"]
        # Metadata-only check BEFORE memory admission so 10 concurrent containers allocate 0 plan bytes.
        if has_verified_cache_metadata(engine_p, spec["onnx_sha"], trt_ver):
            return "ok"
        if _is_active_failure(failed_p):
            return "failed"

        import fcntl

        try:
            engine_p.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_p), os.O_CREAT | os.O_RDWR, 0o644)
        except OSError as error:
            log.warning("[trt-action] cannot open lock %s: %s", lock_p, error)
            return "transient"

        try:
            while time.monotonic() < deadline:
                if has_verified_cache_metadata(engine_p, spec["onnx_sha"], trt_ver):
                    return "ok"
                if _is_active_failure(failed_p):
                    return "failed"
                got_lock = False
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    got_lock = True
                except BlockingIOError:
                    got_lock = False

                if got_lock:
                    try:
                        if has_verified_cache_metadata(engine_p, spec["onnx_sha"], trt_ver):
                            return "ok"
                        if _is_active_failure(failed_p):
                            return "failed"
                        rem = deadline - time.monotonic()
                        if rem < 25.0:
                            return "transient"
                        # Memory admission floor is ALWAYS mandatory (even if serialize_loads=False).
                        # Keep wait bounded <=30s so background TRT promotion never stalls pose startup.
                        admit_budget = min(rem * 0.35, 30.0)
                        try:
                            with pose_engine_load_slot(
                                log, True, min_available_mib=BUILD_MIN_AVAIL_MIB, deadline_s=admit_budget
                            ):
                                build_rem = deadline - time.monotonic()
                                if build_rem < 20.0:
                                    return "transient"
                                status = self._run_isolated_build(
                                    role=spec["role"], onnx_path=spec["onnx_path"], onnx_sha=spec["onnx_sha"],
                                    taxonomy_hash=spec["taxonomy_hash"], normalization=spec["normalization"],
                                    shape=spec["shape"], engine_out=engine_p, failed_out=failed_p,
                                    timeout_s=min(build_rem, 120.0),
                                    prefer_fp16=bool(spec.get("prefer_fp16", True)),
                                )
                                if status == "ok" and has_verified_cache_metadata(engine_p, spec["onnx_sha"], trt_ver):
                                    return "ok"
                                if status in ("unreaped", "signal_killed"):
                                    reason = (
                                        "unreaped_builder_process_group"
                                        if status == "unreaped"
                                        else "builder_signal_killed_oom"
                                    )
                                    tmp_f = failed_p.with_suffix(".tmp.%d" % os.getpid())
                                    tmp_f.write_text(json.dumps({
                                        "ok": False, "verify_rev": VERIFY_REV, "role": spec["role"],
                                        "reason": reason,
                                    }) + "\n", encoding="utf-8")
                                    os.replace(tmp_f, failed_p)
                                    return "unreaped" if status == "unreaped" else "failed"
                                return "transient" if status == "transient" else "failed"
                        except PoseEngineAdmissionError as error:
                            log.warning("[trt-action] build admission refused (%s); staying on CPU ORT", error)
                            return "transient"
                    finally:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
            return "ok" if has_verified_cache_metadata(engine_p, spec["onnx_sha"], trt_ver) else "transient"
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def _record_retry(self, key: tuple, gen: int, delay_s: float) -> None:
        with self._lock:
            if self._key == key and self._gen == gen:
                self._retry_after_mono = time.monotonic() + max(0.0, float(delay_s))

    def _promote_worker(
        self, *, key: tuple, gen: int, trt_ver: str, action_onnx: Path, action_sha: str, taxonomy_hash: str,
        normalization: str, action_shape: tuple, rgb_onnx: Optional[Path], rgb_sha: Optional[str],
        rgb_meta: dict, serialize_loads: bool,
    ) -> None:
        deadline = time.monotonic() + END_TO_END_DEADLINE_S
        act_adapter = None
        rgb_adapter = None
        try:
            act_eng_p, act_fail_p, act_lock_p = engine_cache_paths("action126", action_sha, trt_ver)
            specs = [{
                "role": "action126", "onnx_path": action_onnx, "onnx_sha": action_sha,
                "taxonomy_hash": taxonomy_hash, "normalization": normalization, "shape": action_shape,
                "engine_p": act_eng_p, "failed_p": act_fail_p, "lock_p": act_lock_p,
            }]
            rgb_eng_p = None
            if rgb_onnx is not None and rgb_sha:
                n_p, n_h, n_c = int(rgb_meta.get("n_person", 3)), int(rgb_meta.get("n_hand", 3)), int(rgb_meta.get("n_ctx", 2))
                hw = int(rgb_meta.get("crop_hw", 160))
                rgb_eng_p, rgb_fail_p, rgb_lock_p = engine_cache_paths("rgb126", rgb_sha, trt_ver)
                specs.append({
                    "role": "rgb126", "onnx_path": rgb_onnx, "onnx_sha": rgb_sha,
                    "taxonomy_hash": taxonomy_hash, "normalization": normalization,
                    "shape": (1, n_p + n_h + n_c, 3, hw, hw),
                    "engine_p": rgb_eng_p, "failed_p": rgb_fail_p, "lock_p": rgb_lock_p,
                })

            for spec in specs:
                st = self._ensure_plan_on_shm(spec, trt_ver=trt_ver, serialize_loads=serialize_loads, deadline=deadline)
                if st != "ok":
                    delay = float("inf") if st == "unreaped" else (ADMISSION_RETRY_S if st == "transient" else FAILED_TTL_S)
                    self._record_retry(key, gen, delay)
                    return

            rem = deadline - time.monotonic()
            if rem <= 5.0:
                self._record_retry(key, gen, ADMISSION_RETRY_S)
                return

            from utils.tensorrt_runtime import TensorRTEngine

            # Mandatory fail-closed memory admission (512 MiB floor); plan bytes read ONLY inside slot.
            with pose_engine_load_slot(log, True, min_available_mib=LOAD_MIN_AVAIL_MIB, deadline_s=min(rem - 2.0, 30.0)):
                if time.monotonic() >= deadline:
                    raise PoseEngineAdmissionError("promotion deadline expired after load admission")
                act_bytes = read_verified_plan_bytes(act_eng_p, action_sha, trt_ver)
                if act_bytes is None:
                    raise RuntimeError("cached action126 plan failed receipt/SHA-256 verification")
                if time.monotonic() >= deadline:
                    del act_bytes
                    raise PoseEngineAdmissionError("promotion deadline expired after reading action126 plan")
                trt_act = TensorRTEngine(str(act_eng_p), serialized_bytes=act_bytes, share_device_scratch=True)
                del act_bytes
                act_adapter = _TrtActionAdapter(trt_act, action_shape)
                chk_a = act_adapter.infer(np.zeros(action_shape, dtype=np.float32))
                arr_a = np.asarray(chk_a[0] if isinstance(chk_a, (list, tuple)) else chk_a, dtype=np.float32)
                if arr_a.shape != (1, 126) or not np.isfinite(arr_a).all():
                    raise RuntimeError("deserialized action126 TRT engine failed sanity check")

                if rgb_eng_p is not None:
                    if time.monotonic() >= deadline:
                        raise PoseEngineAdmissionError("promotion deadline expired before rgb126 load")
                    avail_rgb = host_available_mib()
                    if avail_rgb is None or avail_rgb < LOAD_MIN_AVAIL_MIB:
                        raise PoseEngineAdmissionError(
                            "insufficient host MemAvailable before rgb126 load (%r < %d MiB)"
                            % (avail_rgb, LOAD_MIN_AVAIL_MIB)
                        )
                    rgb_bytes = read_verified_plan_bytes(rgb_eng_p, str(rgb_sha), trt_ver)
                    if rgb_bytes is None:
                        raise RuntimeError("cached rgb126 plan failed receipt/SHA-256 verification")
                    if time.monotonic() >= deadline:
                        del rgb_bytes
                        raise PoseEngineAdmissionError("promotion deadline expired after reading rgb126 plan")
                    trt_rgb = TensorRTEngine(str(rgb_eng_p), serialized_bytes=rgb_bytes, share_device_scratch=True)
                    del rgb_bytes
                    rgb_adapter = _TrtRgbAdapter(
                        trt_rgb, crop_hw=int(rgb_meta.get("crop_hw", 160)),
                        n_person=int(rgb_meta.get("n_person", 3)),
                        n_hand=int(rgb_meta.get("n_hand", 3)),
                        n_ctx=int(rgb_meta.get("n_ctx", 2)),
                    )
                    chk_r = rgb_adapter.infer_logits(
                        np.zeros((1, rgb_adapter.total_views, 3, rgb_adapter.crop_hw, rgb_adapter.crop_hw), dtype=np.float32)
                    )
                    if chk_r.shape != (126,) or not np.isfinite(chk_r).all():
                        raise RuntimeError("deserialized rgb126 TRT engine failed sanity check")
                gc.collect()
                release_idle_heap()

            has_rgb = rgb_adapter is not None
            callbacks = []
            expired_pub = False
            with self._lock:
                expired_pub = time.monotonic() >= deadline
                if expired_pub or self._key != key or self._gen != gen:
                    stale = (act_adapter, rgb_adapter)
                    act_adapter = rgb_adapter = None
                    stale_close = True
                    if expired_pub and self._key == key and self._gen == gen:
                        self._retry_after_mono = time.monotonic() + ADMISSION_RETRY_S
                else:
                    self._published = _PublishedBundle(key, gen, act_adapter, rgb_adapter)
                    act_adapter = rgb_adapter = None
                    callbacks = list(self._pending_callbacks)
                    self._pending_callbacks = []
                    stale = ()
                    stale_close = False
            if stale_close:
                for eng in stale:
                    if eng is not None:
                        eng.close()
                return
            log.info("[trt-action] promoted official126 segment backend to TensorRT GPU (shared scratch, rgb=%s)", has_rgb)
            for cb in callbacks:
                if callable(cb):
                    try:
                        cb()
                    except Exception:
                        log.debug("[trt-action] on_promoted callback failed", exc_info=True)
        except PoseEngineAdmissionError as error:
            for eng in (act_adapter, rgb_adapter):
                if eng is not None:
                    try:
                        eng.close()
                    except Exception:
                        pass
            log.warning("[trt-action] load admission refused; retryable on CPU ORT: %s", error)
            self._record_retry(key, gen, ADMISSION_RETRY_S)
        except Exception as error:
            for eng in (act_adapter, rgb_adapter):
                if eng is not None:
                    try:
                        eng.close()
                    except Exception:
                        pass
            log.warning("[trt-action] promotion failed; staying on CPU ORT: %s", error)
            self._record_retry(key, gen, FAILED_TTL_S)


_GLOBAL_TRT_ACTION_MGR = TrtActionEngineManager()


def main(argv: Optional[list] = None) -> int:
    _set_pdeathsig_sigkill()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Isolated TensorRT builder for official126 ONNX action/RGB models")
    ap.add_argument("--role", required=True, choices=("action126", "rgb126"))
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--taxonomy-hash", required=True)
    ap.add_argument("--normalization", default="fix")
    ap.add_argument("--shape", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--failed", required=True, type=Path)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--workspace-mib", type=int, default=64)
    ap.add_argument("--deadline-s", type=float, default=160.0)
    args = ap.parse_args(argv)
    shape = tuple(int(x) for x in args.shape.split(","))
    res = build_and_verify_trt_engine(
        role=args.role, onnx_path=args.onnx, onnx_sha256=args.sha256, taxonomy_hash=args.taxonomy_hash,
        normalization=args.normalization, expected_shape=shape, engine_out=args.out, failed_out=args.failed,
        prefer_fp16=(not args.no_fp16), workspace_mib=args.workspace_mib, deadline_s=args.deadline_s,
    )
    print(json.dumps(res, sort_keys=True))
    if res.get("ok"):
        return 0
    if res.get("unreaped"):
        return 76
    if res.get("signal_killed"):
        return 137
    return 75 if res.get("transient") else 1


if __name__ == "__main__":
    raise SystemExit(main())
