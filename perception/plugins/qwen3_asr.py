"""Qwen3-ASR-0.6B Q5_K_M adapter for the ASR plugin (accelerated transcribe.cpp backend).

One persistent pure-C++/CUDA asr_fast_worker process holds the GGUF model
(ggml 1.1.0, FlashAttention, dynamic KV cache starting at 512, Fast-LID 8-lang+None
mask, <|endoftext|> early silence stop, and pre-inference -42 dBFS silence gate).
"""
from __future__ import annotations

import atexit
import io
import json
import logging
import math
import os
import re
import select
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from plugins.asr_numeric import NumericOutputNormalizer
from plugins.numeric_dictation import normalize_long_numeric_dictation

log = logging.getLogger(__name__)

DEFAULT_WORKER = "/opt/qwen3-asr/bin/qwen3_asr_worker"
DEFAULT_NUMERIC_MANIFEST = "/opt/asr-models/icefall/manifest.json"
LANGUAGES = (
    "zh", "en", "yue", "ja", "th", "ru", "fr", "de", "es",
    "ar", "pt", "id", "it", "ko", "vi", "tr", "hi", "ms",
    "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa", "el",
    "ro", "hu", "mk",
)
LANG_NAME_TO_CODE = {
    "chinese": "zh", "mandarin": "zh", "english": "en", "cantonese": "yue",
    "japanese": "ja", "thai": "th", "russian": "ru", "french": "fr",
    "german": "de", "spanish": "es", "arabic": "ar", "portuguese": "pt",
    "indonesian": "id", "italian": "it", "korean": "ko", "vietnamese": "vi",
    "turkish": "tr", "hindi": "hi", "malay": "ms", "dutch": "nl",
    "swedish": "sv", "danish": "da", "finnish": "fi", "polish": "pl",
    "czech": "cs", "filipino": "fil", "persian": "fa", "greek": "el",
    "romanian": "ro", "hungarian": "hu", "macedonian": "mk", "none": "none",
    **{code: code for code in LANGUAGES},
}
CALL_TIMEOUT_S = 130.0
LOAD_TIMEOUT_S = 60.0
SAMPLE_RATE = 16000
MAX_AUDIO_SAMPLES = SAMPLE_RATE * 600  # 10 min cap
SILENCE_RMS_DBFS = -42.0
SILENCE_PEAK_NORM = 0.05


def _normalize_lang(language: str | None) -> str:
    raw = (language or "").strip().lower()
    if not raw or raw == "auto":
        return ""
    if raw in LANG_NAME_TO_CODE:
        return LANG_NAME_TO_CODE[raw]
    primary = re.split(r"[-_]", raw, maxsplit=1)[0]
    return LANG_NAME_TO_CODE.get(primary, "")

# Pre-encoded Qwen3-ASR company + AI/ML infrastructure biasing context (139 tokens).
# Keeps zero runtime dependency on transformers/tokenizers inside Jetson containers.
DEFAULT_CONTEXT_STR = (
    "4Paradigm, 4Paradigm Group, HAMi, HAMi vGPU, Rise vGPU, EngineX, Token Factory, "
    "ModelHub, ModelHub XC, PhanthyCloud, Sage AIOS, Phanthy Pantheon, PhanRouter, "
    "PhanClaw, PhanthyMotus, AI Agent, AI Platform, Agentic AI, Whisper large-v3, "
    "Whisper large-v3-turbo, PyTorch, TensorFlow, JAX, Transformers, Diffusers, "
    "vLLM, SGLang, llama.cpp, TensorRT, ONNX, Kubernetes, CNCF, CUDA, "
    "Frost & Sullivan, Hugging Face, GitHub"
)
DEFAULT_CONTEXT_TOKENS = (
    "19,4272,329,24129,11,220,19,4272,329,24129,5737,11,472,1402,72,11,"
    "472,1402,72,348,49891,11,42677,348,49891,11,8200,55,11,9660,16937,11,"
    "4903,19316,11,4903,19316,60342,11,2350,276,26422,16055,11,53284,15235,"
    "3126,11,2350,276,26422,10990,63010,11,2350,276,9523,11,2350,276,5066,"
    "672,11,2350,276,26422,59932,355,11,15235,20713,11,15235,17458,11,4598,"
    "4256,15235,11,96974,3460,8273,18,11,96974,3460,8273,18,2385,324,749,11,"
    "5355,51,21584,11,94986,11,619,2954,11,80532,11,28369,4218,11,348,4086,"
    "44,11,328,3825,524,11,93676,7208,11,26036,5350,11,6197,43304,11,66374,"
    "11,24872,9650,11,54809,11,41220,609,41989,11,472,35268,18596,11,32095"
)
_CONTEXT_TERMS = tuple(t.strip().lower() for t in DEFAULT_CONTEXT_STR.split(",") if len(t.strip()) >= 3)
_ECHO_RE = re.compile(
    r"4Paradigm.{0,6}4Paradigm Group|HAMi.{0,5}HAMi vGPU.{0,5}Rise vGPU|"
    r"ModelHub.{0,5}ModelHub XC|Google.{0,5}DeepMind.{0,5}Meta"
)
_SHORT_LOOP_RE = re.compile(r"(.{1,16}?)\1{5,}")
_CYCLE_LOOP_RE = re.compile(r"(.{24,140}?)(?:.{0,40})\1")


def _is_echo_or_loop(text: str, dur_s: float) -> bool:
    """Detect context-list echo dumps or repetitive decoding loops across all 8 scripts."""
    if not text:
        return False
    if _ECHO_RE.search(text):
        return True
    tl = text.lower()
    for i in range(len(_CONTEXT_TERMS) - 7):
        pos = tl.find(_CONTEXT_TERMS[i])
        if pos < 0:
            continue
        cur, matched = pos + len(_CONTEXT_TERMS[i]), 1
        for j in range(1, 8):
            nxt = tl.find(_CONTEXT_TERMS[i + j], cur)
            if 0 <= nxt - cur <= 8:
                cur = nxt + len(_CONTEXT_TERMS[i + j])
                matched += 1
            else:
                break
        if matched >= 8:
            return True
    if len(text) > max(90, dur_s * 30.0):
        return True
    toks = text.split()
    if len(toks) >= 12 and len(set(toks[-10:])) <= 2:
        return True
    if _SHORT_LOOP_RE.search(text):
        return True
    if len(text) >= 55 and _CYCLE_LOOP_RE.search(text):
        return True
    return False


class Qwen3ASRAdapter:
    """Offline multilingual Qwen3-ASR-1.7B Q5_0 adapter with native 8-lang+None LID."""

    def __init__(
        self,
        model_dir: str,
        device: str = "gpu",
        num_threads: int = 2,
        silence_peak_thold: Optional[float] = None,
    ):
        if device != "gpu":
            raise ValueError("Qwen3-ASR Q5 requires the CUDA worker")
        if silence_peak_thold is not None:
            if isinstance(silence_peak_thold, bool) or not isinstance(silence_peak_thold, (int, float)):
                raise ValueError("silence_peak_thold must be a finite float in [0.0, 1.0]")
            val = float(silence_peak_thold)
            if not np.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError("silence_peak_thold must be a finite float in [0.0, 1.0]")
            silence_peak_thold = val
        self._root = Path(model_dir)
        self._model = self._root / "model.gguf"
        self._worker = Path(os.environ.get("QWEN3_ASR_WORKER", DEFAULT_WORKER))
        self._num_threads = max(1, int(num_threads))
        self._n_ctx = int(os.environ.get("QWEN3_N_CTX", "2048"))
        self._silence_peak_thold = silence_peak_thold
        self._silence_gate = os.environ.get("QWEN3_SILENCE_GATE", "1") != "0"
        self._silence_rms_dbfs = float(os.environ.get("QWEN3_SILENCE_RMS_DBFS", str(SILENCE_RMS_DBFS)))
        self._silence_peak_norm = float(os.environ.get("QWEN3_SILENCE_PEAK", str(SILENCE_PEAK_NORM)))
        self._en_scale = float(os.environ.get("QWEN3_EN_SCALE", "0.25"))
        self._en_min_p2 = float(os.environ.get("QWEN3_EN_MIN_P2", "0.10"))
        self._context_prompt = os.environ.get("QWEN3_CONTEXT_PROMPT", "").strip()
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
            log.warning("[asr] qwen3-asr: no numeric manifest at %s; using legacy normalizer", source)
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
            log.info("[asr] qwen3-asr numeric normalizer: %s", path)
        except Exception as exc:
            log.warning("[asr] qwen3-asr numeric normalizer unavailable: %s", exc)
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
                    log.warning("[asr] qwen3-asr ignored non-JSON worker line: %r", line[:200])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("qwen3-asr worker response timeout")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError("qwen3-asr worker response timeout")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("qwen3-asr worker exited")
            buf.extend(chunk)

    def _start(self, timeout: float = LOAD_TIMEOUT_S):
        if self._process is not None and self._process.poll() is None:
            return
        if timeout <= 0:
            raise TimeoutError("qwen3-asr worker startup deadline exhausted")
        if not self._worker.is_file():
            raise FileNotFoundError("Qwen3-ASR worker not found: %s" % self._worker)
        if not self._model.is_file():
            raise FileNotFoundError("Qwen3-ASR model not found: %s" % self._model)
        env = dict(os.environ)
        env.setdefault("CUDA_CACHE_PATH", "/tmp/qwen3-asr")
        env.setdefault("CUDA_MODULE_LOADING", "LAZY")
        env.setdefault("GGML_CUDA_DISABLE_GRAPHS", "1")
        env.setdefault("QWEN3_FAST_LID", "1")
        env.setdefault("QWEN3_LID8", "0")
        env.setdefault("QWEN3_MIN_KV", "512")
        env.setdefault("QWEN3_EN_SCALE", str(self._en_scale))
        env.setdefault("QWEN3_EN_MIN_P2", str(self._en_min_p2))
        proc = subprocess.Popen(
            [
                str(self._worker),
                str(self._model),
                "--n-ctx", str(self._n_ctx),
                "--threads", str(self._num_threads),
                "--backend", "cuda",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=0, env=env,
        )
        buf = bytearray()
        try:
            ready = self._read_from(proc, buf, timeout)
            if not ready.get("ready") or not ready.get("gpu"):
                raise RuntimeError("Qwen3-ASR worker did not open on CUDA: %r" % ready)
        except Exception:
            self._terminate_process(proc, immediate=True)
            raise
        self._process = proc
        self._read_buf = bytes(buf)
        log.info("[asr] qwen3-asr worker ready: load=%.2fs hwm=%.1fMiB model=%s",
                 ready.get("load_s", 0.0), ready.get("hwm_mib", 0.0), self._model)

    def _read(self, timeout: float) -> dict:
        buf = bytearray(self._read_buf)
        try:
            return self._read_from(self._process, buf, timeout)
        finally:
            self._read_buf = bytes(buf)

    def _call_worker(
        self,
        wav_path: str,
        language: str,
        prompt: str,
        timeout: float,
    ) -> dict:
        if timeout <= 0:
            raise TimeoutError("qwen3-asr packet deadline exhausted")
        payload = {"audio": wav_path}
        if language:
            payload["language"] = language
        if prompt:
            payload["prompt"] = prompt
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            self._process.stdin.write(line.encode("utf-8"))
            self._process.stdin.flush()
            reply = self._read(timeout)
        except (TimeoutError, OSError, RuntimeError):
            self.close(immediate=True)
            raise
        if reply.get("error"):
            raise RuntimeError("qwen3-asr worker error: " + str(reply["error"]))
        return reply

    def _is_silent(self, samples: np.ndarray) -> bool:
        if not samples.size:
            return True
        peak = int(np.max(np.abs(samples)))
        min_peak = 16
        if self._silence_peak_thold is not None:
            min_peak = max(min_peak, int(round(self._silence_peak_thold * 32767.0)))
        if peak < min_peak:
            return True
        if self._silence_gate:
            peak_norm = peak / 32768.0
            if peak_norm < self._silence_peak_norm:
                rms = math.sqrt(float(np.mean(samples.astype(np.float64) ** 2))) / 32768.0
                rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
                if rms_dbfs < self._silence_rms_dbfs:
                    return True
        return False

    def _transcribe(self, wav_bytes: bytes, language: str) -> tuple[str, str]:
        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError("ASR expects mono 16kHz PCM16 WAV audio")
            nframes = audio.getnframes()
            if nframes > MAX_AUDIO_SAMPLES:
                raise ValueError("ASR audio exceeds maximum packet length (%d samples)" % MAX_AUDIO_SAMPLES)
            pcm = audio.readframes(nframes)
        if not pcm:
            self.last_language = None
            self.last_language_probability = None
            return "", ""

        samples = np.frombuffer(pcm, dtype="<i2")
        if self._is_silent(samples):
            self.last_language = None
            self.last_language_probability = None
            return "", ""

        dur_s = len(pcm) / float(SAMPLE_RATE * 2)
        lang_arg = _normalize_lang(language)
        if lang_arg not in LANGUAGES:
            lang_arg = ""

        handle, path = tempfile.mkstemp(prefix="qwen3-asr-", suffix=".wav")
        os.close(handle)
        try:
            with wave.open(path, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(SAMPLE_RATE)
                out.writeframes(pcm)
            with self._lock:
                self._start(timeout=LOAD_TIMEOUT_S)
                packet_deadline = time.monotonic() + CALL_TIMEOUT_S
                reply = self._call_worker(
                    path, lang_arg, self._context_prompt,
                    timeout=packet_deadline - time.monotonic(),
                )
                detected = _normalize_lang(str(reply.get("lang") or ""))
                if not detected and lang_arg in LANGUAGES:
                    detected = lang_arg
                if detected == "none":
                    self.last_language = None
                    self.last_language_probability = None
                    return "", ""
                text = str(reply.get("text") or "").strip()
                if (reply.get("truncated") or _is_echo_or_loop(text, dur_s)) and self._context_prompt:
                    remaining = packet_deadline - time.monotonic()
                    if remaining > 1.0:
                        try:
                            reply2 = self._call_worker(
                                path, detected if detected in LANGUAGES else lang_arg, "",
                                timeout=remaining,
                            )
                            text2 = str(reply2.get("text") or "").strip()
                            if text2 or not text:
                                text = text2
                        except Exception as exc:
                            log.warning("[asr] qwen3-asr loop/echo retry failed (%s); keeping first pass", exc)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

        if detected not in LANGUAGES:
            detected = ""
        self.last_language = detected or None
        self.last_language_probability = None
        return self._render(text, detected), detected

    def transcribe(self, wav_bytes: bytes, language: str = "auto") -> str:
        return self._transcribe(wav_bytes, language)[0]

    def transcribe_rich(
        self, wav_bytes: bytes, language: str = "auto", include_emotion: bool = False
    ) -> tuple[str, dict]:
        text, detected = self._transcribe(wav_bytes, language)
        return text, ({"lang": detected} if detected else {})

    def transcribe_aligned(
        self, wav_bytes: bytes, language: str = "auto", include_emotion: bool = False
    ):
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
