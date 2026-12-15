"""CPU tests for the isolated action TensorRT builder and its parent process."""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from plugins import trt_action_cache as cache
from utils import tensorrt_runtime


def test_build_diagnostics_keep_stderr_and_each_attempt(monkeypatch, tmp_path, caplog):
    payload = dict(build_input="ort_basic", trt_version="10.4.0", elapsed_s=33, attempts=[
        dict(builder="trtexec", precision="fp16", stage="build", error="no implementation"),
        dict(builder="python_trt", precision="fp32", stage="build",
             error="build_serialized_network returned None"),
    ])
    output = "extra output\n" + json.dumps(payload) + "\n"
    err = ("[E] insufficient workspace at /tmp/fixture/model.onnx\n"
           "authorization: do-not-log\n" + "irrelevant warning\n" * 3000)
    run = Mock(return_value=(1, output, err))
    monkeypatch.setattr(cache, "_run_pg_subprocess", run)
    rc = cache.TrtActionEngineManager()._run_isolated_build(
        role="rgb126", onnx_path=tmp_path / "rgb.onnx", onnx_sha="a" * 64,
        taxonomy_hash="taxonomy", normalization="fix", shape=(1, 11, 3, 224, 224),
        engine_out=tmp_path / "rgb.engine", failed_out=tmp_path / "fail.json", timeout_s=90,
    )
    assert rc == "failed"
    cmd = run.call_args[0][0]
    assert cmd[cmd.index("--workspace-mib") + 1] == "64"
    assert "insufficient workspace" in caplog.text
    assert "do-not-log" not in caplog.text and "/tmp/fixture" not in caplog.text
    assert "input=ort_basic" in caplog.text
    assert "precision=fp16 builder=trtexec" in caplog.text
    assert "precision=fp32 builder=python_trt" in caplog.text
    assert "no implementation" in caplog.text
    assert "build_serialized_network returned None" in caplog.text
    assert all(len(record.getMessage()) < 1000 for record in caplog.records)


def test_trtexec_retries_are_bounded_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_find_trtexec", lambda: "trtexec")
    run = Mock(side_effect=[(1, "", "[E] unsupported tactic"), (1, "", "workspace exceeded")])
    monkeypatch.setattr(cache, "_run_pg_subprocess", run)
    ok, reason = cache._build_plan_with_trtexec(
        tmp_path / "model", tmp_path / "engine", fp16=True, trt_ver="10.4.0", workspace_mib=64)
    assert not ok and "unsupported tactic" in reason and "workspace exceeded" in reason
    for args, kwargs in run.call_args_list:
        assert "--memPoolSize=workspace:64M" in args[0] and "--fp16" in args[0]
        assert kwargs["pdeathsig"] and not kwargs["new_session"]


def mock_basic_session(monkeypatch):
    def create(path, opts, providers):
        assert Path(path).read_bytes() == b"verified"
        assert providers == ["CPUExecutionProvider"]
        assert opts.graph_optimization_level == "basic"
        Path(opts.optimized_model_filepath).write_bytes(b"folded")

    ort = SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=create,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_BASIC="basic"),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)


@pytest.mark.parametrize("fold_ok,trt_ok", [(True, True), (False, True), (True, False)])
def test_build_keeps_original_digest_and_parity(tmp_path, monkeypatch, fold_ok, trt_ok):
    mock_basic_session(monkeypatch)
    monkeypatch.setattr(cache, "trt_runtime_available", lambda: "10.4.0")
    source = tmp_path / "action.onnx"
    source.write_bytes(b"verified")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    engine = tmp_path / "action.engine"
    failed = tmp_path / "action.failed.json"
    logits = np.linspace(-2, 2, 126, dtype=np.float32)
    used = []

    def reference(role, path, taxonomy_hash, normalization, probes):
        is_original = path.read_bytes() == b"verified"
        return [logits if (is_original or fold_ok) else -logits for _ in probes]

    def build(path, target, **kwargs):
        assert kwargs["workspace_mib"] == 64 and not kwargs["fp16"]
        assert path.stat().st_mode & 0o222 == 0
        used.append(path.read_bytes())
        target.write_bytes(b"simulated plan")
        return True, "mock"

    monkeypatch.setattr(cache, "_compute_cpu_reference", reference)
    monkeypatch.setattr(cache, "_build_plan_with_trtexec", build)
    monkeypatch.setattr(cache, "_build_plan_with_python_trt", build)
    fake = Mock()
    fake.infer.return_value = [logits if trt_ok else -logits]
    monkeypatch.setattr(tensorrt_runtime, "TensorRTEngine", Mock(return_value=fake))

    def run(sha):
        return cache.build_and_verify_trt_engine(
            role="action126", onnx_path=source, onnx_sha256=sha,
            taxonomy_hash="taxonomy", normalization="fix", expected_shape=(1, 2, 100, 17, 3),
            engine_out=engine, failed_out=failed, prefer_fp16=False)

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        run("0" * 64)
    assert not used
    result = run(digest)
    assert result["build_input"] == ("ort_basic" if fold_ok else "original")
    assert result["ok"] is trt_ok
    assert used == [b"folded" if fold_ok else b"verified"] * (1 if trt_ok else 2)
    assert cache.is_verified_cached_plan(engine, digest, "10.4.0") is trt_ok
    assert failed.is_file() is not trt_ok
    assert not list(tmp_path.glob(".trt-input-*"))
    assert source.read_bytes() == b"verified"


def test_near_deadline_skips_optimization(tmp_path):
    src, dst = tmp_path / "verified.onnx", tmp_path / "folded.onnx"
    assert cache._fold_for_trt(
        src, dst, role="action126", normalization="fix", taxonomy_hash="taxonomy", probes=[],
        references=[], deadline=time.monotonic() + 1.0,
    ) == src
    assert not dst.exists()
