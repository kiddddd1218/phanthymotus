# Fun-ASR-MLT-Nano-2512 Investigation Report (2026-12-10)

## 1. Scope & Sources Verified (Read-Only)
- **Supervisor brief**: `/home/wangxinghong/asr/fun-asr.md` (note: pasted twice and truncated at line 14/30 before Section 2; missing 7th file and `/mnt/disk3` paths were independently located).
- **Business integration worktree**: `/mnt/disk1/zengzhitao/embodied-ai/.tmp/asr-funasr-mlt-judge` (`zhitao-zeng/phanthymotus` branch `codex/asr-funasr-mlt-ggml-judge` @ `8c3e34e7`, branched from `99dabc76`). All 7 modified/added files verified via diff against `99dabc76`:
  - `perception/plugins/funasr_mlt_ggml.py` (`+463`), `perception/native/funasr_mlt_worker.cpp` (`+405`), `perception/utils/install_funasr_mlt.py` (`+131`), `perception/plugins/asr.py` (`+8/-2`), `perception/Dockerfile.jetson` (`+18/-2`), `perception/tests/test_asr_funasr_mlt_ggml.py` (`+170`), and the truncated 7th file **`perception/tests/test_asr_device_registry.py` (`+2/-2`)**.
- **Experiment & fine-tuning artifacts** (`/mnt/disk3/zengzhitao/asr-experiments/`):
  1. `funasr-mlt-nano-ggml-jp5-20261210/` — JP5.1.1 GGML feasibility, speed/memory/CUDA 11.8 LAZY, silence gate, license audit, `transcribe.cpp@fcdf11c`.
  2. `funasr-mlt-judge-20261210/` — universal numeric post-processing, JP6 single & 3-instance Docker stress test, Darvin Subnet 277 submission #56 (`job_id: f3705de4305d3ecc15a69e19abe93d2e`).
  3. `funasr-mlt-ft-20261210/` — zero-leak 60–66h fine-tuning (`ft-v1..v4`, WiSE-FT), BF16->GGUF self-conversion, JP6 full eval (negative result, `<71.00` gate).
- **Independent verification**: Re-scored saved Fun-ASR predictions (`k238_q8_default.json`, `k238_q4_default.json`, `ft-v1..v4`) under our exact personal metric (`approx_score` in `experiments/leaderboard-r01/run_ablation.py`) for direct apples-to-apples comparison with `Qwen3-ASR-0.6B` and `Qwen3-ASR-1.7B`.

## 2. Model Architecture, Language Scope & Licensing
- **Upstream checkpoint**: `FunAudioLLM/Fun-ASR-MLT-Nano-2512` (HF rev `2c088f535108689beff7e11cdc3d792af7d56552`, `model.pt` `1.97 GB` BF16).
- **Architecture (~829.8M unique params, tied embeddings)**:
  - **Frontend**: 16 kHz Kaldi 80-mel fbank (25ms/10ms Hamming) + `LFR(7,6)` (no CMVN) -> 560-dim @ **16.67 Hz** (60ms/frame).
  - **Audio Encoder**: 70-layer SAN-M `SenseVoiceEncoderSmall` (**`221.1M`**: 50 base layers + 20 `tp_encoders`=`63.16M`, `d=512`, 4 heads, `ffn=2048`, FSMN `k=11`).
  - **Audio Adaptor**: 2-layer Transformer (`12.60M`, `512->2048->1024`, `downsample_rate=1`, bottleneck FFN 256).
  - **LLM Decoder**: **`Qwen3-0.6B`** (`596.05M` unique tied params, 28 layers, `h=1024`, 16/8 GQA, `ffn=3072`, 151,936 vocab) — **identical LLM backbone to our `Qwen3-ASR-0.6B`** (`782.4M` unique = `186.4M` 18L `AuT` encoder @ 12.5 Hz + `596.05M` `Qwen3-0.6B`).
  - **Dead CTC head**: `ctc_decoder` layers 2–4 and `ctc.ctc_lo` are missing from released `model.pt`; skipped at GGUF conversion.
- **Critical language coverage gap**: Official 31 languages (verified in `README.md` & `README_zh.md`) cover `zh, en, ja, th` + SE Asian + 19 smaller EU languages, but **omit `fr, de, es, ru`** (4/8 of our Subnet 277/312 target languages). By contrast, `Qwen3-ASR-0.6B` natively supports **all 8/8** target languages in its 30 official languages.
- **License**: HF model card & `QwenAudio/Fun-ASR` specify **`Apache-2.0`**; `handy-computer/transcribe.cpp` is **`MIT`**. Third-party GGUF repos cite `FunASR MODEL_LICENSE v1.1` (non-standard anti-disparagement & unilateral-amendment clauses); self-converting from HF `model.pt` cleanly preserves Apache-2.0 provenance.

## 3. Apples-to-Apples Accuracy (`known238`, 238 cases / 8 languages)
Both scorers are unclamped (`100*(1 - err/len)`). Personal `approx_score` (word-level EN, char-level others) runs `+0.23` to `+0.27` pts above frozen `evaluation-metrics.py` (word-level EN/FR/DE/ES/RU).

| Model | Disk Size | Official 8-Lang | `known238` (Personal) | `known238` (Eval) | Err | `zh` | `en` | `ja` | `th` | `fr` | `de` | `es` | `ru` |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FunASR Base `Q4_K_M`** | 557 MB | 4/8 | 59.57 | 59.31 | 13,273 | 87.8 | 27.4 | 38.2 | 46.3 | 63.5 | 78.0 | 75.4 | 59.6 |
| **FunASR Base `Q8_0`** | 891 MB | 4/8 | 69.88 | 69.65 | 11,152 | 88.6 | 79.0 | 43.0 | 49.3 | 72.7 | 80.0 | 77.4 | 68.2 |
| **FunASR `ft-v2` `Q8_0`** | 891 MB | 4/8+FT | 70.45 | 70.18 | 11,280 | 88.4 | 82.8 | 46.2 | 43.8 | 70.7 | 82.1 | 78.5 | 70.3 |
| **FunASR `ft-v4` (`tp_enc`)** | 891 MB | 4/8+FT | 68.07 | 67.82 | 11,179 | 88.4 | 82.5 | 43.5 | 38.0 | 71.1 | 83.0 | 79.7 | 57.8 |
| **Qwen3-ASR-0.6B Base** | BF16 | **8/8** | 69.73 | — | 11,762 | 86.3 | 81.3 | 48.0 | 49.2 | 74.0 | 80.2 | 78.3 | 59.8 |
| **Qwen3-ASR-0.6B `v12` (ours)** | **734 MB** | **8/8** | **76.19** | — | **9,258** | **89.9** | **89.6** | **50.1** | **56.0** | **79.1** | **87.0** | **84.0** | **73.0** |
| **Qwen3-ASR-1.7B `v12` (ours)** | 1,414 MB | **8/8** | **79.69** | — | **7,475** | **90.1** | **91.5** | **55.5** | **63.5** | **83.9** | **87.5** | **91.1** | **73.8** |

**Why `Qwen3-ASR-0.6B` gained `+6.46` pts on ~61.5h while `Fun-ASR-MLT-Nano` plateaued at `+0.57` pts on ~63.6h**:
1. **Native 8-language `AuT` acoustic encoder** vs `SenseVoiceEncoderSmall` (missing `fr/de/es/ru`, weak on JA/TH-accented English tech speech; `ft-v4` proved unfreezing top 20 `tp_encoders` on 60h read speech regressed `ja` `-2.64` and `known238` `-1.83`).
2. **Training data & recipe**: our `TRAIN_POOL_V5_FULL` (`61.52h`) includes `2,134` QA-passed S2-Pro L2 accented JA/TH/RU code-switching clips, acoustic augmentation, multi-clip stitching, full-parameter FT, and 3-arm model soup (`b40`), whereas Fun-ASR FT relied mainly on FLEURS/CV17 read speech + LoRA + un-souped `audio_adaptor` (WiSE-FT 0.5 collapsed `Phone(6)` to `-89.39` due to adaptor-LLM coupling).
3. **Structured LID + ITN**: Qwen3-ASR emits native `language <lang><asr_text>` (0/100 wrong LID on `ordinary100`), whereas Fun-ASR has no native LID tag and suffers extreme variance on 6 short phone-number cases (`known:111 ru`, `known:227 th`, `known:3 es` swinging `-300` to `+100`).

## 4. Jetson Runtime Performance & Memory (`transcribe.cpp` GGML CUDA)
- **JP5.1.1 (`jetson-orin-03`, CUDA 11.8 compat + `CUDA_MODULE_LOADING=LAZY`)**:
  - `LAZY` saves `1.43–1.50 GiB` vs EAGER / system CUDA 11.4 (`2605 -> 1108 MiB` HWM for `Q4_K_M`).
  - `Q8_0` (`850 MiB`): load `0.94s` (warm `0.73s`), `ds1_vad30` p50 **`182.1 ms`** / p90 `419.1 ms` (**RTF `0.1059`**, `47.7–53.9 tok/s`, ~4.9x faster than Whisper C1 `895 ms`), peak HWM **`1409.9 MiB`**, host `MemAvail min 4329 MiB`. Slightly faster than `Q4_K_M` (`183.6 ms`, HWM `1108.4 MiB`) due to Ampere `sm_87` `__dp4a` dequant efficiency.
  - Long audio scales linearly (`23.87s` ZH in `1.72s`, `58.24s` ES in `5.69s` without 30s chunking).
- **JP6.1 (`jetson-orin-02`, CUDA 12.6 LAZY)**:
  - Single-instance `known238` (272 packets, `Q8_0`): p50 `1183.9 ms`, max `4222.6 ms`, **`RTF 0.0701`**, HWM `422.3 MiB`.
  - 3-instance full Docker (ROS2 + Silero VAD + MCP): `33/33` speech pass, `0/3` silence hallucination, `0` OOM, `4337.1 MiB` total peak delta (`1445.7 MiB`/container).

## 5. Code & Integration Audit (`8c3e34e7` Gaps / Bugs to Fix Before Any Product Use)
1. **UTF-8 crash bug (confirmed in `ft-v4`)**: `funasr_mlt_worker.cpp::json_escape()` passes raw bytes `>= 0x20` without UTF-8 validation, while `funasr_mlt_ggml.py:344` opens stdout with strict `text=True` (no `errors="replace"`). A truncated BPE byte (`0x90` on `known:184 de` in `ft-v4`) crashes `stdout.readline()`.
2. **Fixed-language mode ignored + prompt mismatch**: `FunAsrMltGgmlAdapter._transcribe(wav_bytes, language)` omits `language` from the worker JSON request (`funasr_mlt_ggml.py:398`). Furthermore, `transcribe.cpp/src/arch/funasr_nano/model.cpp:205-208` concatenates `lang` directly after `"语音转写成"`, requiring Chinese names (`"中文"`, `"日文"`) rather than ISO codes (`"zh"`, `"ja"`).
3. **Crude script-only LID**: `estimate_script_language()` maps all Latin scripts (`fr/de/es`) to `"en"` and kanji-only Japanese to `"zh"`.
4. **JP5 packaging incomplete**: `release.json` only bundles `jp61/bin/funasr_mlt_worker` (no `jp511` binary or CUDA 11.8 compat wrapper); `ctypes.util.find_library("cuda")` will not find private CUDA 11.8 unless `LD_LIBRARY_PATH` is pre-set.
5. **Operational & branch gaps**: `stderr=subprocess.DEVNULL` hides CUDA/OOM errors; writes a temp WAV to `/tmp` per utterance; `8c3e34e7` branched from `99dabc76` and lacks wangxinghong's Nov 24 fixes (`4546d45`: `publish_background`, VAD-before-audio race fix, wake-word boundary trim).
6. **Silence gate & numeric rule tradeoffs**: `-42 dBFS && peak < 0.05` clears `19/19` `ds3_neg` hallucinations (`0/272` `known238`, `0/30` `ds1_vad30` false rejections) but drops `3/3` far-field whispers (`-49~-63 dBFS`) and `7/80` low-gain FLEURS clips — should fuse with Silero VAD probability in production. Rule 5b of `normalize_funasr_numeric` drops non-digit Thai tokens when `>=60%` of tokens are digits.

## 6. Strategic Verdict & Actionable Recommendations
1. **Do NOT pivot the Darvin Subnet 277/312 leaderboard track to `Fun-ASR-MLT-Nano-2512`**:
   - At `Q8_0` (`891 MB` > `800 MB` = `100 MB/lang` target), its best FT (`70.45`) trails our **`v12-qwen3-06b`** (`734 MB`, `76.19`) by **`-5.74` pts** and **`v12-qwen3-17b`** (`1,414 MB`, `79.69`) by **`-9.24` pts**; at `Q4_K_M` (`557 MB`), it collapses to `59.57`.
2. **HIGH-LEVERAGE DISCOVERY — `transcribe.cpp` ALREADY has native `src/arch/qwen3_asr/` + `scripts/convert-qwen3_asr.py`!**
   - `transcribe.cpp` (MIT, `ggml 1.1.0`, FlashAttention, dynamic pow2 KV cache, built-in repetition guard, dynamic decode budget, vocabulary/context prompt support, CUDA 11.8 LAZY) supports **Qwen3-ASR** directly.
   - Next high-ROI experiment (if user approves): benchmark our **`v12-qwen3-06b`** (`76.19`, `734 MB`) and **`v12-qwen3-17b`** (`79.69`) inside `transcribe.cpp` to see if we get Fun-ASR's **`RTF ~0.07–0.11` / ~200ms** Jetson latency while keeping our **`+6 to +9.5` pt** accuracy lead and native 8/8 language + LID support!
3. **Reusable lessons from Fun-ASR experiments**:
   - Adopt pre-inference energy+VAD silence gating and clean universal numeric dictation post-processing where helpful.
   - Keep zero-leak guardrails: avoid Whisper-truncated pseudo-labels (early EOS) and CV17 Thai spelled/spaced transcripts; do not expect small ~60h read-speech encoder unfreezing to beat domain-matched accented L2 code-switching data.
