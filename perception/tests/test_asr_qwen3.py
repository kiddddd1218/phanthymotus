"""Unit tests for Qwen3ASRAdapter protocol, native None silence, loop retry, and installer."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

PERCEPTION_ROOT = Path(__file__).resolve().parents[1]
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))

from plugins.qwen3_asr import Qwen3ASRAdapter, _is_echo_or_loop  # noqa: E402
from utils import install_qwen3_asr as inst  # noqa: E402


def _wav_bytes(seconds: float = 0.2, amplitude: int = 4000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        arr = np.full(int(16000 * seconds), amplitude, dtype="<i2")
        out.writeframes(arr.tobytes())
    return buf.getvalue()


def _scripted_worker(path: Path, log_path: Path, replies: list, ready: dict | None = None) -> None:
    rdy = ready if ready is not None else {"ready": True, "gpu": True, "load_s": 0.05, "hwm_mib": 1413.0}
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"REPLIES = {replies!r}\n"
        f"LOG = {str(log_path)!r}\n"
        f"print(json.dumps({rdy!r}), flush=True)\n"
        "idx = 0\n"
        "for line in sys.stdin:\n"
        "    with open(LOG, 'a') as f:\n"
        "        f.write(line)\n"
        "    rep = REPLIES[min(idx, len(REPLIES) - 1)]\n"
        "    idx += 1\n"
        "    print(json.dumps(rep), flush=True)\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def test_qwen3_cpu_rejected():
    with pytest.raises(ValueError):
        Qwen3ASRAdapter("/nonexistent", "cpu", 2)


def test_qwen3_transcribe_rich_and_digital_zero(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.tsv"
    _scripted_worker(worker, log_path, [{"ok": True, "text": "hello world", "lang": " English", "loop": False}])
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        # Exact digital zero must skip the worker cleanly
        assert adapter.transcribe_rich(_wav_bytes(amplitude=0), "auto") == ("", {})
        assert not log_path.exists()
        text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=5000), "auto")
    finally:
        adapter.close()
    assert text == "hello world"
    assert tags == {"lang": "en"}
    assert adapter.last_language == "en"
    cols = log_path.read_text().strip().split("\t")
    assert cols[1] == "0" and cols[10] == "1" and cols[12] == "1"


def test_qwen3_native_none_returns_empty(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.tsv"
    _scripted_worker(worker, log_path, [{"ok": True, "text": "", "lang": " None", "loop": False}])
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=200), "auto")
    finally:
        adapter.close()
    assert text == ""
    assert tags == {}
    assert adapter.last_language is None


def test_qwen3_cuda_fail_closed(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.tsv"
    _scripted_worker(worker, log_path, [], ready={"ready": True, "gpu": False, "load_s": 0.01})
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        with pytest.raises(RuntimeError, match="CUDA"):
            adapter.transcribe(_wav_bytes(amplitude=5000), "auto")
    finally:
        adapter.close()


def test_qwen3_loop_and_echo_retry_clears_context(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.tsv"
    replies = [
        {"ok": True, "text": "電圧5555555555555555", "lang": " Japanese", "loop": True},
        {"ok": True, "text": "電圧5Vです。", "lang": " Japanese", "loop": False},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(seconds=2.0, amplitude=5000), "auto")
    finally:
        adapter.close()
    assert text == "電圧5Vです。"
    assert tags == {"lang": "ja"}
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2
    c1, c2 = lines[0].split("\t"), lines[1].split("\t")
    assert c1[4] != "" and c1[5] == "1.0"
    assert c2[1] == "10769" and c2[4] == "" and c2[5] == "1.18" and c2[7] == "0.0"


def test_qwen3_fixed_language_disables_lid_rescue(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.tsv"
    _scripted_worker(worker, log_path, [{"ok": True, "text": "Привет", "lang": " Russian", "loop": False}])
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=5000), "ru")
    finally:
        adapter.close()
    assert text == "Привет"
    assert tags == {"lang": "ru"}
    cols = log_path.read_text().strip().split("\t")
    assert cols[1] == "8522" and cols[7] == "0.0"


def test_echo_and_cycle_loop_detector():
    # Legitimate 5-term technical list must NOT false-trigger
    legit = "This briefing mentions PyTorch, TensorFlow, JAX, Transformers, and Diffusers."
    assert not _is_echo_or_loop(legit, 6.0)
    # Gapped cycle loop like known:91 MUST trigger
    cycle = ("PyTorch, TensorFlow, JAX, Transformers, Diffusers, vLLM, SGLang, llama.cpp, "
             "large-v3, PyTorch, TensorFlow, JAX, Transformers, Diffusers")
    assert _is_echo_or_loop(cycle, 10.0)
    # Digit/character loop MUST trigger
    assert _is_echo_or_loop("電圧5555555555", 5.0)


def test_installer_jp511_requires_cuda_compat(tmp_path, monkeypatch):
    manifest = {
        "files": [
            {"path": "jp511/bin/qwen3_asr_worker", "size": 3, "sha256": hashlib.sha256(b"bin").hexdigest()},
            {"path": "model/qwen3-asr-1.7b-q5_0.gguf", "size": 4, "sha256": hashlib.sha256(b"gguf").hexdigest()},
        ],
        "cuda_runtime_packages": {"jp511": []},
    }
    raw = json.dumps(manifest).encode("utf-8")
    mfile = tmp_path / "rel.json"
    monkeypatch.setattr(inst, "MANIFEST_PATH", mfile)
    monkeypatch.setattr(inst, "fetch", lambda url, dest, **kw: dest.write_bytes(raw))
    monkeypatch.setattr(sys, "argv", ["install_qwen3_asr.py", "--base-url", "http://127.0.0.1:9", "--revision", "r1", "--jp", "511"])
    with pytest.raises(RuntimeError, match="cuda_runtime_packages.jp511"):
        inst.main()
