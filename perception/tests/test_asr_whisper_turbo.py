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


def test_timeout_reaps_worker_and_next_call_gets_fresh_reply(tmp_path, monkeypatch):
    import pytest
    import plugins.whisper_turbo as wt

    state_file = tmp_path / "boot_count.txt"
    worker = tmp_path / "worker"
    worker.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys, time\n"
        f"state = {str(state_file)!r}\n"
        "try:\n"
        "    n = int(open(state).read()) + 1\n"
        "except FileNotFoundError:\n"
        "    n = 1\n"
        "open(state, 'w').write(str(n))\n"
        "print(json.dumps({'ready': True, 'gpu': True, 'load_s': 0.01}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    if n == 1:\n"
        "        time.sleep(0.5)\n"
        "        print(json.dumps({'raw_text': 'stale first', 'predicted_language': 'en'}), flush=True)\n"
        "    else:\n"
        "        print(json.dumps({'raw_text': 'fresh second', 'predicted_language': 'en'}), flush=True)\n"
    )
    worker.chmod(0o755)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    monkeypatch.setattr(wt, "CALL_TIMEOUT_S", 0.15)
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        with pytest.raises(TimeoutError):
            adapter.transcribe_rich(_wav_bytes(), "auto")
        text, tags = adapter.transcribe_rich(_wav_bytes(), "auto")
    finally:
        adapter.close()
    assert text == "fresh second"
    assert tags == {"lang": "en"}
    assert int(state_file.read_text()) == 2


def test_retry_all_empty_keeps_first_pass_text(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "usable first pass",
            "predicted_language": "es",
            "base_lid": "es",
            "segments": [{"t0": 0, "t1": 2400, "n_tokens": 12}],
        },
        {"raw_text": "", "predicted_language": "es"},
        {"raw_text": "   ", "predicted_language": "es"},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_speech_with_valley_wav(24.0, 12.0), "auto")
    finally:
        adapter.close()
    assert text == "usable first pass"
    assert tags == {"lang": "es"}


def test_retry_subchunk_error_keeps_first_pass_text(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "usable first pass",
            "predicted_language": "es",
            "base_lid": "es",
            "segments": [{"t0": 0, "t1": 2400, "n_tokens": 12}],
        },
        {"raw_text": "chunk one", "predicted_language": "es"},
        {"error": "whisper_full_failed", "raw_text": "", "predicted_language": None},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_speech_with_valley_wav(24.0, 12.0), "auto")
    finally:
        adapter.close()
    assert text == "usable first pass"
    assert tags == {"lang": "es"}


def test_collapse_boundary_14s_no_retry_and_16s_retries():
    from plugins.whisper_turbo import _needs_subchunk_retry

    low_reply = {"segments": [{"t0": 0, "t1": 1400, "n_tokens": 10}]}
    assert _needs_subchunk_retry(low_reply, "es", 14.0) == (False, 0.0)
    assert _needs_subchunk_retry(low_reply, "es", 15.0) == (False, 0.0)
    assert _needs_subchunk_retry(low_reply, "es", 16.0) == (True, 15.0)
    th_overflow = {"segments": [{"t0": 0, "t1": 1300, "n_tokens": 260}]}
    assert _needs_subchunk_retry(th_overflow, "th", 12.0) == (False, 0.0)
    assert _needs_subchunk_retry(th_overflow, "th", 12.5) == (True, 12.0)


def test_is_direct_url_rfc1918_exact():
    from utils.install_whisper_turbo import _is_direct_url

    assert _is_direct_url("http://172.28.4.81:34567/wangxinghong/asr/releases/release.json") is True
    assert _is_direct_url("http://10.0.0.5/file") is True
    assert _is_direct_url("http://127.0.0.1:8000/file") is True
    assert _is_direct_url("http://172.32.0.1/public") is False
    assert _is_direct_url("https://developer.download.nvidia.com/compute/cuda/a.deb") is False


def test_startup_timeout_reaps_worker_and_preserves_order(tmp_path, monkeypatch):
    import pytest
    import plugins.whisper_turbo as wt

    state_file = tmp_path / "start_count.txt"
    worker = tmp_path / "worker"
    worker.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys, time\n"
        f"state = {str(state_file)!r}\n"
        "try:\n"
        "    n = int(open(state).read()) + 1\n"
        "except FileNotFoundError:\n"
        "    n = 1\n"
        "open(state, 'w').write(str(n))\n"
        "if n == 1:\n"
        "    time.sleep(0.5)\n"
        "print(json.dumps({'ready': True, 'gpu': True, 'load_s': 0.01}), flush=True)\n"
        "k = 0\n"
        "for line in sys.stdin:\n"
        "    k += 1\n"
        "    print(json.dumps({'raw_text': f'reply-{n}-{k}', 'predicted_language': 'en'}), flush=True)\n"
    )
    worker.chmod(0o755)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    monkeypatch.setattr(wt, "LOAD_TIMEOUT_S", 0.15)
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        with pytest.raises(TimeoutError):
            adapter.transcribe_rich(_wav_bytes(), "auto")
        t1, _ = adapter.transcribe_rich(_wav_bytes(), "auto")
        t2, _ = adapter.transcribe_rich(_wav_bytes(), "auto")
    finally:
        adapter.close()
    assert t1 == "reply-2-1"
    assert t2 == "reply-2-2"
    assert int(state_file.read_text()) == 2


def test_retry_partial_empty_speech_chunk_keeps_first_pass(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "usable first pass",
            "predicted_language": "es",
            "base_lid": "es",
            "segments": [{"t0": 0, "t1": 2400, "n_tokens": 12}],
        },
        {"raw_text": "only first half", "predicted_language": "es"},
        {"raw_text": "", "predicted_language": "es"},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_speech_with_valley_wav(24.0, 12.0), "auto")
    finally:
        adapter.close()
    assert text == "usable first pass"
    assert tags == {"lang": "es"}


def test_silence_peak_thold_validation_and_forwarding(tmp_path, monkeypatch):
    import json
    import pytest

    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "short",
            "predicted_language": "es",
            "base_lid": "es",
            "segments": [{"t0": 0, "t1": 2400, "n_tokens": 12}],
        },
        {"raw_text": "part one", "predicted_language": "es"},
        {"raw_text": "part two", "predicted_language": "es"},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))

    for bad in (True, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            WhisperTurboAdapter(str(tmp_path), "gpu", 2, silence_peak_thold=bad)

    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2, silence_peak_thold=0.0)
    try:
        text, _ = adapter.transcribe_rich(_speech_with_valley_wav(24.0, 12.0), "auto")
    finally:
        adapter.close()
    assert text == "part one part two"
    sent = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    assert len(sent) == 3
    assert all(req.get("silence_peak_thold") == 0.0 for req in sent)


def test_lid_rescue_predicted_language_used_for_retry_and_metadata(tmp_path, monkeypatch):
    import json

    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "短い",
            "predicted_language": "ja",
            "base_lid": "en",
            "lid_rescue_attempted": True,
            "lid_rescue_accepted": True,
            "lid_rescue_lang": "ja",
            "segments": [{"t0": 0, "t1": 2400, "n_tokens": 12}],
        },
        {"raw_text": "前半", "predicted_language": "ja"},
        {"raw_text": "後半", "predicted_language": "ja"},
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))

    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_speech_with_valley_wav(24.0, 12.0), "auto")
    finally:
        adapter.close()
    assert text == "前半後半"
    assert tags == {"lang": "ja"}
    assert adapter.last_language == "ja"
    sent = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    assert len(sent) == 3
    assert "decode_language" not in sent[0]
    assert sent[1]["decode_language"] == "ja" and sent[1]["adapter_language"] == "ja"
    assert sent[2]["decode_language"] == "ja" and sent[2]["adapter_language"] == "ja"


def test_lid_rescue_rejected_keeps_pass1_language(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "Hello world",
            "predicted_language": "en",
            "base_lid": "en",
            "lid_rescue_attempted": True,
            "lid_rescue_accepted": False,
            "lid_rescue_lang": "es",
            "lid_rescue_timeout": False,
        },
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))

    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(1.0), "auto")
    finally:
        adapter.close()
    assert text == "Hello world"
    assert tags == {"lang": "en"}
    assert adapter.last_language == "en"


def test_installer_fails_closed_when_jp5_cuda_runtime_missing(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    import pytest
    from utils import install_whisper_turbo as inst

    monkeypatch.setattr(inst, "MANIFEST_PATH", tmp_path / "release.json")
    monkeypatch.setattr(inst, "make_symlinks", lambda _lib: None)

    for bad_pkgs, expected_missing in [
        ({}, "cuda-compat-"),
        ({"jp511": [{"filename": "cuda-cudart-11-8_11.8.89-1_arm64.deb"}]}, "libcublas-"),
    ]:
        manifest = {
            "version": 4,
            "files": [
                {"path": "jp511/bin/whisper_turbo_worker", "size": 3, "sha256": hashlib.sha256(b"bin").hexdigest()},
                {"path": "include/whisper.h", "size": 3, "sha256": hashlib.sha256(b"hdr").hexdigest()},
                {"path": "model/ggml-large-v3-turbo-q5_0.bin", "size": 3, "sha256": hashlib.sha256(b"mdl").hexdigest()},
            ],
            "cuda_runtime_packages": bad_pkgs,
        }
        mbytes = json.dumps(manifest).encode("utf-8")
        msha = hashlib.sha256(mbytes).hexdigest()
        fetched = []

        def fake_fetch(url, destination, size=None, sha256=None, direct=False):
            del size, sha256, direct
            fetched.append(url)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(mbytes if url.endswith("/release.json") else b"x")

        monkeypatch.setattr(inst, "fetch", fake_fetch)
        monkeypatch.setattr(sys, "argv", [
            "install_whisper_turbo.py",
            "--base-url", "http://127.0.0.1:9999/releases",
            "--revision", "bad-jp5",
            "--manifest-sha256", msha,
            "--jp", "511",
            "--destination", str(tmp_path / "dest"),
            "--model", str(tmp_path / "model" / "ggml-large-v3-turbo-q5_0.bin"),
        ])
        with pytest.raises(RuntimeError, match=expected_missing):
            inst.main()
        # Must fail immediately after manifest parse before fetching payload files
        assert len(fetched) == 1 and fetched[0].endswith("/release.json")


def test_lid_rescue_rank2_candidate_propagates_rescued_language(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    log_path = tmp_path / "reqs.jsonl"
    replies = [
        {
            "raw_text": "El vuelo número 223345.",
            "predicted_language": "es",
            "base_lid": "en",
            "lid_rescue_attempted": True,
            "lid_rescue_accepted": True,
            "lid_rescue_lang": "es",
            "lid_rescue_timeout": False,
        },
    ]
    _scripted_worker(worker, log_path, replies)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))

    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(1.0), "auto")
    finally:
        adapter.close()
    assert text == "El vuelo número 223345."
    assert tags == {"lang": "es"}
    assert adapter.last_language == "es"


def test_worker_source_tiered_top2_lid_rescue_defaults_and_bounds():
    src = (Path(__file__).resolve().parents[1] / "native" / "whisper_turbo_worker.cc").read_text(encoding="utf-8")
    for token in (
        "kLidRescueMaxLp = -0.50",
        "kLidRescueMinP2 = 0.005",
        "kLidRescueHighP2 = 0.02",
        "kLidRescueLowP2MinAltLp = -0.45",
        "kLidRescueEarlyStopLp = -0.40",
        "kLidRescueMaxCandidates = 2",
        'ParseBoundedInt(q, "lid_rescue_max_candidates", kLidRescueMaxCandidates, 1, 2)',
    ):
        assert token in src, f"missing expected tiered LID rescue contract: {token}"
