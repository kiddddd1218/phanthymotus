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


def test_qwen3_transcribe_rich_and_silence_gate(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    _scripted_worker(worker, log_path, [{"text": "hello world", "lang": "en", "truncated": False, "error": ""}])
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        # Digital zero and <-42 dBFS / <0.05 peak low-level noise must skip the worker cleanly
        assert adapter.transcribe_rich(_wav_bytes(amplitude=0), "auto") == ("", {})
        assert adapter.transcribe_rich(_wav_bytes(amplitude=200), "auto") == ("", {})
        assert not log_path.exists()
        text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=5000), "auto")
    finally:
        adapter.close()
    assert text == "hello world"
    assert tags == {"lang": "en"}
    assert adapter.last_language == "en"
    req = json.loads(log_path.read_text().strip())
    assert "audio" in req and "language" not in req


def test_qwen3_native_none_returns_empty(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    _scripted_worker(worker, log_path, [{"text": "", "lang": "None", "truncated": False, "error": ""}])
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=5000), "auto")
    finally:
        adapter.close()
    assert text == ""
    assert tags == {}
    assert adapter.last_language is None


def test_qwen3_cuda_fail_closed(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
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
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {"text": "電圧5555555555555555", "lang": "ja", "truncated": True, "error": ""},
        {"text": "電圧5Vです。", "lang": "ja", "truncated": False, "error": ""},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    monkeypatch.setenv("QWEN3_CONTEXT_PROMPT", "4Paradigm, HAMi")
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(seconds=2.0, amplitude=5000), "auto")
    finally:
        adapter.close()
    assert text == "電圧5Vです。"
    assert tags == {"lang": "ja"}
    reqs = [json.loads(ln) for ln in log_path.read_text().strip().splitlines()]
    assert len(reqs) == 2
    assert reqs[0].get("prompt") == "4Paradigm, HAMi"
    assert reqs[1].get("language") == "ja" and "prompt" not in reqs[1]


def test_qwen3_bcp47_and_fixed_language_fallback(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    # Fixed-language worker returns lang="" -> adapter must preserve normalized "fr"
    _scripted_worker(worker, log_path, [{"text": "Bonjour", "lang": "", "truncated": False, "error": ""}])
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=5000), "fr-FR")
    finally:
        adapter.close()
    assert text == "Bonjour"
    assert tags == {"lang": "fr"}
    req = json.loads(log_path.read_text().strip())
    assert req.get("language") == "fr"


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


def test_qwen3_defaults_lid8_zero_and_handles_cantonese(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    env_log = tmp_path / "env.json"
    worker.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"open({str(env_log)!r}, 'w').write(json.dumps({{'QWEN3_FAST_LID': os.environ.get('QWEN3_FAST_LID'), 'QWEN3_LID8': os.environ.get('QWEN3_LID8')}}))\n"
        "print(json.dumps({'ready': True, 'gpu': True, 'load_s': 0.01, 'hwm_mib': 100.0}), flush=True)\n"
        "for _ in sys.stdin:\n"
        "    print(json.dumps({'text': '唔該晒', 'lang': 'Cantonese', 'truncated': False, 'error': ''}), flush=True)\n",
        encoding="utf-8",
    )
    worker.chmod(0o755)
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    monkeypatch.delenv("QWEN3_FAST_LID", raising=False)
    monkeypatch.delenv("QWEN3_LID8", raising=False)
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=5000), "auto")
    finally:
        adapter.close()
    assert json.loads(env_log.read_text()) == {"QWEN3_FAST_LID": "1", "QWEN3_LID8": "0"}
    assert text == "唔該晒"
    assert tags == {"lang": "yue"}
    assert adapter.last_language == "yue"


def test_qwen3_emits_zh_en_yue_lang_tags(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    cases = [
        ("auto", {"text": "你好", "lang": "zh", "truncated": False, "error": ""}, "zh"),
        ("auto", {"text": "hello", "lang": "en", "truncated": False, "error": ""}, "en"),
        ("auto", {"text": "唔該", "lang": "yue", "truncated": False, "error": ""}, "yue"),
        ("auto", {"text": "谢谢", "lang": "Chinese", "truncated": False, "error": ""}, "zh"),
        ("auto", {"text": "thanks", "lang": "English", "truncated": False, "error": ""}, "en"),
        ("auto", {"text": "多謝", "lang": "Cantonese", "truncated": False, "error": ""}, "yue"),
        ("yue", {"text": "早晨", "lang": "", "truncated": False, "error": ""}, "yue"),
    ]
    _scripted_worker(worker, log_path, [rep for _, rep, _ in cases])
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("QWEN3_ASR_WORKER", str(worker))
    adapter = Qwen3ASRAdapter(str(tmp_path), "gpu", 2)
    try:
        for i, (req_lang, rep, expected) in enumerate(cases):
            if i % 2 == 0:
                text, tags = adapter.transcribe_rich(_wav_bytes(amplitude=5000), req_lang)
            else:
                text, tags, align = adapter.transcribe_aligned(_wav_bytes(amplitude=5000), req_lang)
                assert align is None
            assert text == rep["text"]
            assert tags == {"lang": expected}
            assert adapter.last_language == expected
    finally:
        adapter.close()
    reqs = [json.loads(ln) for ln in log_path.read_text().strip().splitlines()]
    assert reqs[-1].get("language") == "yue"
