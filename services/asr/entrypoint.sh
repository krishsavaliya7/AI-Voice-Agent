#!/usr/bin/env bash
set -euo pipefail

MODEL="${ASR_MODEL:-/models/ggml-apex-hinglish-q8_0.bin}"
VAD_MODEL="${ASR_VAD_MODEL:-/models/ggml-silero-v5.1.2.bin}"

if [ ! -f "$MODEL" ]; then
  echo "ERROR: ASR model not found at $MODEL. Run scripts/download-models.sh first." >&2
  exit 1
fi
if [ ! -f "$VAD_MODEL" ]; then
  echo "ERROR: VAD model not found at $VAD_MODEL. Run scripts/download-models.sh first." >&2
  exit 1
fi

exec /src/build/bin/whisper-server \
  --model "$MODEL" \
  --host 0.0.0.0 \
  --port 8080 \
  --vad \
  --vad-model "$VAD_MODEL" \
  --convert \
  "$@"
