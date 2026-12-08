#!/bin/sh
set -eu
SRC_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
GGML_INC=${1:-/opt/whisper-turbo/include}
GGML_LIB=${2:-/opt/whisper-turbo/lib}
OUT_BIN=${3:-/opt/qwen3-asr/bin/qwen3_asr_worker}
EXTRA_FLAGS=${4--DQWEN3_GGML_095}
mkdir -p "$(dirname "$OUT_BIN")"
g++ -O3 -std=c++17 -pthread $EXTRA_FLAGS \
  -I"$SRC_DIR/include" -I"$SRC_DIR/src" -I"$GGML_INC" -I"$SRC_DIR/compat" \
  "$SRC_DIR/src/gguf_loader.cpp" \
  "$SRC_DIR/src/mel_spectrogram.cpp" \
  "$SRC_DIR/src/audio_encoder.cpp" \
  "$SRC_DIR/src/text_decoder.cpp" \
  "$SRC_DIR/src/qwen3_asr.cpp" \
  "$SRC_DIR/cli/qwen3_worker.cpp" \
  -L"$GGML_LIB" \
  -Wl,-rpath-link,"$GGML_LIB" \
  -Wl,-rpath,"$GGML_LIB" \
  -Wl,--allow-shlib-undefined \
  -lggml -lggml-base -lggml-cpu -lggml-cuda -lm \
  -o "$OUT_BIN"
chmod 755 "$OUT_BIN"
echo "[qwen3-asr] built $OUT_BIN"
