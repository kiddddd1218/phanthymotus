"""Whisper large-v3-turbo Q5 adapter for the ASR plugin.

One persistent whisper.cpp CUDA worker holds the model; the plugin sends each
VAD segment as a temporary WAV and receives text plus whisper's own language
decision. No separate LID model is loaded for this profile.
"""
from __future__ import annotations

import atexit
import ctypes.util
import io
import json
import logging
import os
import select
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from plugins.asr_numeric import NumericOutputNormalizer
from plugins.numeric_dictation import normalize_long_numeric_dictation

log = logging.getLogger(__name__)

DEFAULT_WORKER = "/opt/whisper-turbo/bin/whisper_turbo_worker"
DEFAULT_NUMERIC_MANIFEST = "/opt/asr-models/icefall/manifest.json"
LANGUAGES = ("en", "zh", "ja", "fr", "de", "es", "ru", "th")
SPACE_LANGUAGES = ("en", "fr", "de", "es", "ru")
CALL_TIMEOUT_S = 130.0
LOAD_TIMEOUT_S = 60.0
SAMPLE_RATE = 16000
MAX_AUDIO_SAMPLES = SAMPLE_RATE * 600  # 10 min cap matching native worker
CHUNK_SPEECH_RMS_THRESHOLD = 0.002


def _split_pcm_quiet(
    pcm: bytes,
    max_sec: float = 12.0,
    min_sec: float = 5.0,
    win_ms: int = 200,
    sr: int = SAMPLE_RATE,
) -> List[bytes]:
    """Split mono 16 kHz PCM16 bytes > max_sec at lowest-RMS quiet valleys."""
    samples = np.frombuffer(pcm, dtype="<i2")
    n = len(samples)
    max_s = int(max_sec * sr)
    min_s = int(min_sec * sr)
    if n <= max_s:
        return [pcm]

    hop = int(0.020 * sr)  # 320 samples (20 ms)
    win_frames = max(1, win_ms // 20)
    n_frames = n // hop
    if n_frames <= win_frames:
        return [pcm]

    floats = samples[: n_frames * hop].astype(np.float32) / 32768.0
    frame_e = np.mean(floats.reshape(n_frames, hop) ** 2, axis=1)
    kernel = np.ones(win_frames, dtype=np.float32) / win_frames
    smooth_e = np.convolve(frame_e, kernel, mode="same")

    chunks: List[bytes] = []
    pos = 0
    tail_guard = int(3.0 * sr)
    while n - pos > max_s:
        lo_s = pos + min_s
        hi_s = min(pos + max_s, n - tail_guard)
        if hi_s <= lo_s:
            hi_s = pos + max_s
        lo_f = max(0, lo_s // hop)
        hi_f = min(n_frames - 1, hi_s // hop)
        if hi_f <= lo_f:
            cut = min(n, pos + max_s)
        else:
            best_f = lo_f + int(np.argmin(smooth_e[lo_f : hi_f + 1]))
            cut = min(n, best_f * hop)
        if cut <= pos:
            cut = min(n, pos + max_s)
        chunks.append(samples[pos:cut].tobytes())
        pos = cut
    if pos < n:
        chunks.append(samples[pos:].tobytes())
    return chunks


def _needs_subchunk_retry(reply: dict, detected: str, dur_s: float) -> Tuple[bool, float]:
    """Return (should_retry, max_chunk_sec) for overflowed or collapsed long packets."""
    segs = reply.get("segments")
    if not isinstance(segs, list) or not segs or dur_s < 12.0:
        return False, 0.0
    toks = sum(int(s.get("n_tokens", 0)) for s in segs if isinstance(s, dict))
    max_t1 = max((int(s.get("t1", 0)) for s in segs if isinstance(s, dict)), default=0) / 100.0
    tok_rate = toks / max(0.5, dur_s)
    nseg = len(segs)

    # Thai GPT-2 BPE window overflow (n_text_ctx / 2 = 224 tokens) or dense-segment loop
    if detected == "th" and dur_s > 12.0 and (
        (toks > 240 and (tok_rate > 13.0 or max_t1 > dur_s + 2.0)) or nseg >= 18
    ):
        return True, 12.0

    # Cross-language severe under-coverage collapse (e.g., 12 tokens across 25 s speech).
    # Trigger strictly above the 15 s sub-chunk limit so retries always split into >=2 chunks.
    if dur_s > 15.0 and toks > 0 and tok_rate < 1.8:
        return True, 15.0

    return False, 0.0


class WhisperTurboAdapter:
    """Offline multilingual ASR with Whisper's built-in language identification."""

    def __init__(self, model_dir: str, device: str = "gpu", num_threads: int = 2,
                 silence_peak_thold: Optional[float] = None):
        if device != "gpu":
            raise ValueError("Whisper Turbo Q5 requires the CUDA worker")
        if silence_peak_thold is not None:
            if isinstance(silence_peak_thold, bool) or not isinstance(silence_peak_thold, (int, float)):
                raise ValueError("silence_peak_thold must be a finite float in [0.0, 1.0]")
            val = float(silence_peak_thold)
            if not np.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError("silence_peak_thold must be a finite float in [0.0, 1.0]")
            silence_peak_thold = val
        self._root = Path(model_dir)
        self._model = self._root / "model.bin"
        self._worker = Path(os.environ.get("WHISPER_TURBO_WORKER", DEFAULT_WORKER))
        self._num_threads = int(num_threads)
        self._silence_peak_thold = silence_peak_thold
        self._lock = threading.RLock()
        self._process = None
        self._read_buf = b""
        self._numeric = None
        self.last_language = None
        self.last_language_probability = None
        self._load_numeric()
        atexit.register(self.close)

    def _load_numeric(self):
        manifest = self._root / "numeric.json"
        source = manifest if manifest.is_file() else Path(DEFAULT_NUMERIC_MANIFEST)
        if not source.is_file():
            log.warning("[asr] whisper-turbo: no numeric manifest at %s; "
                        "using the legacy numeric dictation normalizer", source)
            return
        try:
            data = json.loads(source.read_text())
            config = data.get("numeric_output") if "numeric_output" in data else data
            if not isinstance(config, dict):
                return
            grammar_dir = config.get("grammar_dir")
            if not isinstance(grammar_dir, str):
                return
            base = source.parent
            path = (base / grammar_dir) if not os.path.isabs(grammar_dir) else Path(grammar_dir)
            self._numeric = NumericOutputNormalizer(path, config.get("model_names", ()))
            log.info("[asr] whisper-turbo numeric normalizer: %s", path)
        except Exception as exc:
            log.warning("[asr] whisper-turbo numeric normalizer unavailable: %s", exc)
            self._numeric = None

    def _render(self, text: str, language: str) -> str:
        if self._numeric is not None:
            return self._numeric.normalize(text, language)
        return normalize_long_numeric_dictation(text, language)

    @staticmethod
    def _terminate_process(process, immediate: bool = False) -> None:
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
        except OSError:
            pass
        if immediate:
            try:
                process.terminate()
            except OSError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def _read_from(self, process, buf: bytearray, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        fd = process.stdout.fileno()
        while True:
            while b"\n" in buf:
                idx = buf.index(b"\n")
                raw_line = bytes(buf[:idx])
                del buf[: idx + 1]
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    log.warning("[asr] whisper-turbo ignored non-JSON worker line: %r", line[:200])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("whisper-turbo worker response timeout")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError("whisper-turbo worker response timeout")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("whisper-turbo worker exited")
            buf.extend(chunk)

    def _start(self, timeout: float = LOAD_TIMEOUT_S):
        if self._process is not None and self._process.poll() is None:
            return
        if timeout <= 0:
            raise TimeoutError("whisper-turbo worker startup deadline exhausted")
        if not self._worker.is_file():
            raise FileNotFoundError("Whisper Turbo worker not found: %s" % self._worker)
        if not self._model.is_file():
            raise FileNotFoundError("Whisper Turbo model not found: %s" % self._model)
        env = dict(os.environ)
        env.setdefault("CUDA_CACHE_PATH", "/tmp/whisper-turbo")
        # libggml-cuda.so is linked without a DT_NEEDED on the driver API; the
        # Jetson runtime provides libcuda.so.1 but the loader will not pull it
        # in unless something asks. The product CMD already preloads libgomp,
        # so append rather than replace.
        preload = [item for item in env.get("LD_PRELOAD", "").split() if item]
        libcuda = ctypes.util.find_library("cuda")
        if libcuda and libcuda not in preload:
            preload.append(libcuda)
        if preload:
            env["LD_PRELOAD"] = " ".join(preload)
        proc = subprocess.Popen(
            [str(self._worker), str(self._model)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=0, env=env)
        buf = bytearray()
        try:
            ready = self._read_from(proc, buf, timeout)
            if not ready.get("ready") or not ready.get("gpu"):
                raise RuntimeError("Whisper Turbo worker did not open on CUDA: %r" % ready)
        except Exception:
            self._terminate_process(proc, immediate=True)
            raise
        self._process = proc
        self._read_buf = bytes(buf)
        log.info("[asr] whisper-turbo worker ready: load=%.2fs model=%s",
                 ready.get("load_s", 0.0), self._model)

    def _read(self, timeout: float) -> dict:
        buf = bytearray(self._read_buf)
        try:
            return self._read_from(self._process, buf, timeout)
        finally:
            self._read_buf = bytes(buf)

    def _call_worker(
        self, pcm: bytes, extra: Optional[dict] = None, timeout: float = CALL_TIMEOUT_S
    ) -> dict:
        if timeout <= 0:
            raise TimeoutError("whisper-turbo packet deadline exhausted")
        handle, path = tempfile.mkstemp(prefix="whisper-turbo-", suffix=".wav")
        os.close(handle)
        try:
            with wave.open(path, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(SAMPLE_RATE)
                out.writeframes(pcm)
            payload = {"audio": path}
            if extra:
                payload.update(extra)
            try:
                self._process.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
                self._process.stdin.flush()
                reply = self._read(timeout)
            except (TimeoutError, OSError, RuntimeError):
                # Reap a timed-out or broken worker immediately so a late
                # buffered reply can never bleed into the next caller's request.
                self.close(immediate=True)
                raise
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if reply.get("error"):
            raise RuntimeError("whisper-turbo worker error: " + str(reply["error"]))
        return reply

    def _transcribe(self, wav_bytes: bytes, language: str) -> tuple[str, str]:
        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError("ASR expects mono 16kHz PCM16 WAV audio")
            nframes = audio.getnframes()
            if nframes > MAX_AUDIO_SAMPLES:
                raise ValueError("ASR audio exceeds maximum packet length (%d samples)" % MAX_AUDIO_SAMPLES)
            pcm = audio.readframes(nframes)
        if not pcm:
            return "", ""

        dur_s = len(pcm) / float(SAMPLE_RATE * 2)
        lang_arg = (language or "auto").strip().lower()
        req_extra = {}
        if lang_arg in LANGUAGES:
            req_extra["decode_language"] = lang_arg
            req_extra["adapter_language"] = lang_arg
        if self._silence_peak_thold is not None:
            req_extra["silence_peak_thold"] = self._silence_peak_thold

        with self._lock:
            self._start(timeout=LOAD_TIMEOUT_S)
            packet_deadline = time.monotonic() + CALL_TIMEOUT_S
            remaining = packet_deadline - time.monotonic()
            reply = self._call_worker(pcm, req_extra if req_extra else None, timeout=remaining)
            detected = str(reply.get("predicted_language") or reply.get("base_lid") or "").strip().lower()
            if detected not in LANGUAGES:
                detected = lang_arg if lang_arg in LANGUAGES else ""
            text = str(reply.get("raw_text") or "").strip()

            retry, max_chunk_sec = _needs_subchunk_retry(reply, detected, dur_s)
            if retry and detected in LANGUAGES:
                chunks = _split_pcm_quiet(pcm, max_sec=max_chunk_sec)
                if len(chunks) > 1:
                    t_inc = 0.0 if detected == "th" else 0.2
                    parts = []
                    retry_ok = True
                    for ch_pcm in chunks:
                        if not ch_pcm:
                            continue
                        remaining = packet_deadline - time.monotonic()
                        if remaining <= 1.0:
                            log.warning("[asr] whisper-turbo retry budget exhausted; keeping first pass")
                            retry_ok = False
                            break
                        try:
                            self._start(timeout=min(LOAD_TIMEOUT_S, remaining))
                            remaining = packet_deadline - time.monotonic()
                            if remaining <= 0.5:
                                retry_ok = False
                                break
                            sub_extra = {
                                "adapter_language": detected,
                                "decode_language": detected,
                                "temperature_inc": t_inc,
                            }
                            if self._silence_peak_thold is not None:
                                sub_extra["silence_peak_thold"] = self._silence_peak_thold
                            sub_reply = self._call_worker(
                                ch_pcm,
                                sub_extra,
                                timeout=remaining,
                            )
                        except Exception as exc:
                            log.warning("[asr] whisper-turbo sub-chunk retry failed (%s); keeping first pass", exc)
                            retry_ok = False
                            break
                        part = str(sub_reply.get("raw_text") or "").strip()
                        if not part and not sub_reply.get("silence_skipped"):
                            ch_arr = np.frombuffer(ch_pcm, dtype="<i2").astype(np.float32) / 32768.0
                            ch_rms = float(np.sqrt(np.mean(ch_arr ** 2))) if len(ch_arr) else 0.0
                            if ch_rms >= CHUNK_SPEECH_RMS_THRESHOLD:
                                log.warning("[asr] whisper-turbo speech sub-chunk returned empty (rms=%.4f); keeping first pass", ch_rms)
                                retry_ok = False
                                break
                        else:
                            parts.append(part)
                    if retry_ok and parts:
                        joiner = " " if detected in SPACE_LANGUAGES else ""
                        retry_text = joiner.join(parts).strip()
                        if retry_text:
                            text = retry_text

        self.last_language = detected or None
        self.last_language_probability = None
        return self._render(text, detected), detected

    def transcribe(self, wav_bytes: bytes, language: str = "auto") -> str:
        return self._transcribe(wav_bytes, language)[0]

    def transcribe_rich(self, wav_bytes: bytes, language: str = "auto",
                        include_emotion: bool = False) -> tuple[str, dict]:
        text, detected = self._transcribe(wav_bytes, language)
        return text, ({"lang": detected} if detected else {})

    def transcribe_aligned(self, wav_bytes: bytes, language: str = "auto",
                           include_emotion: bool = False):
        text, detected = self._transcribe(wav_bytes, language)
        tags = {"lang": detected} if detected else {}
        return text, tags, None

    def close(self, immediate: bool = False):
        with self._lock:
            process, self._process = self._process, None
            self._read_buf = b""
        self._terminate_process(process, immediate=immediate)

    def __del__(self):
        if hasattr(self, "_lock"):
            self.close()
