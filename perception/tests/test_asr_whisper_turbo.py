"""Protocol, adaptive sub-chunking, and numeric behaviour of the CUDA Whisper Turbo adapter.

The real worker needs CUDA and the 548 MB GGML model; these tests replace it
with a tiny executable that speaks the same JSON lines, so the adapter's
process lifecycle, language tag, overflow/collapse sub-chunking, and numeric
rendering are covered without a Jetson or a model.
"""
from __future__ import annotations

import io
import json
import sys
import wave
from pathlib import Path

import numpy as np

PERCEPTION_ROOT = Path(__file__).resolve().parents[1]
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))

from plugins.whisper_turbo import WhisperTurboAdapter, _split_pcm_quiet  # noqa: E402


def _wav_bytes(seconds: float = 0.1, pcm: bytes | None = None) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        if pcm is None:
            output.writeframes(b"\x00\x00" * int(16000 * seconds))
        else:
            output.writeframes(pcm)
    return buffer.getvalue()


def _fake_worker(path: Path, text: str = "hello 2024", language: str = "en") -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "print(json.dumps({'ready': True, 'gpu': True, 'load_s': 0.01}), flush=True)\n"
        "for line in sys.stdin:\n"
        f"    print(json.dumps({{'raw_text': {text!r}, 'predicted_language': {language!r}}}), flush=True)\n")
    path.chmod(0o755)


def _scripted_worker(path: Path, log_path: Path, replies: list) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"REPLIES = {replies!r}\n"
        f"LOG = {str(log_path)!r}\n"
        "print(json.dumps({'ready': True, 'gpu': True, 'load_s': 0.01}), flush=True)\n"
        "idx = 0\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    with open(LOG, 'a') as f:\n"
        "        f.write(json.dumps(req) + '\\n')\n"
        "    rep = REPLIES[min(idx, len(REPLIES) - 1)]\n"
        "    idx += 1\n"
        "    print(json.dumps(rep), flush=True)\n")
    path.chmod(0o755)


def test_transcribe_rich_returns_text_and_language(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    _fake_worker(worker)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(), "auto")
    finally:
        adapter.close()
    assert text == "hello 2024"
    assert tags == {"lang": "en"}
    assert adapter.last_language == "en"


def test_unknown_language_is_not_published(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    _fake_worker(worker, text="plain", language="xx")
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(), "auto")
    finally:
        adapter.close()
    assert text == "plain"
    assert tags == {}


def test_cpu_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        WhisperTurboAdapter("/does/not/exist", "cpu", 2)


def test_split_pcm_quiet_chooses_quiet_valley_and_preserves_bytes():
    sr = 16000
    # 20 s loud signal with a clear silent valley around 9.0 s
    arr = np.full(20 * sr, 8000, dtype="<i2")
    arr[int(8.7 * sr) : int(9.3 * sr)] = 0
    pcm = arr.tobytes()
    chunks = _split_pcm_quiet(pcm, max_sec=12.0, min_sec=5.0)
    assert len(chunks) == 2
    assert b"".join(chunks) == pcm
    first_sec = len(chunks[0]) / float(sr * 2)
    assert 8.4 <= first_sec <= 9.6


def _speech_with_valley_wav(seconds: float, valley_sec: float) -> bytes:
    sr = 16000
    arr = np.full(int(seconds * sr), 6000, dtype="<i2")
    lo = max(0, int((valley_sec - 0.3) * sr))
    hi = min(len(arr), int((valley_sec + 0.3) * sr))
    arr[lo:hi] = 0
    return _wav_bytes(pcm=arr.tobytes())


def test_thai_overflow_triggers_subchunk_retry(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "garbage",
            "predicted_language": "th",
            "base_lid": "th",
            "segments": [{"t0": 0, "t1": 2200, "n_tokens": 300}],
        },
        {"raw_text": "ส่วนแรก", "predicted_language": "th"},
        {"raw_text": "ส่วนสอง", "predicted_language": "th"},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_speech_with_valley_wav(18.0, 9.0), "auto")
    finally:
        adapter.close()
    reqs = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(reqs) == 3
    assert reqs[1]["decode_language"] == "th"
    assert reqs[1]["adapter_language"] == "th"
    assert reqs[1]["temperature_inc"] == 0.0
    assert text == "ส่วนแรกส่วนสอง"
    assert tags == {"lang": "th"}


def test_cross_language_collapse_triggers_15s_retry_with_space_join(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "short",
            "predicted_language": "es",
            "base_lid": "es",
            "segments": [{"t0": 0, "t1": 2400, "n_tokens": 12}],
        },
        {"raw_text": "primera parte", "predicted_language": "es"},
        {"raw_text": "segunda parte", "predicted_language": "es"},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_speech_with_valley_wav(24.0, 12.0), "auto")
    finally:
        adapter.close()
    reqs = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(reqs) == 3
    assert reqs[1]["decode_language"] == "es"
    assert reqs[1]["temperature_inc"] == 0.2
    assert text == "primera parte segunda parte"
    assert tags == {"lang": "es"}


def test_clean_long_packet_does_not_rechunk(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "clean german sentence",
            "predicted_language": "de",
            "base_lid": "de",
            "segments": [{"t0": 0, "t1": 2000, "n_tokens": 90}],
        }
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(seconds=20.0), "auto")
    finally:
        adapter.close()
    reqs = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(reqs) == 1
    assert text == "clean german sentence"
    assert tags == {"lang": "de"}
