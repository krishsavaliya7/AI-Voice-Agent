#!/usr/bin/env bash
# Download all Phase 1 model files and check every SHA-256.
# Run from anywhere: bash scripts/download-models.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="$ROOT/models"
HF="https://huggingface.co"

# path|url|sha256|approx size
FILES="
asr/ggml-apex-hinglish-q8_0.bin|$HF/Marquestra/Whisper-Hindi2Hinglish-Apex-GGML/resolve/main/ggml-apex-hinglish-q8_0.bin|bef6d9d571e9e7bd3cd2ebba8b2d5c9cc4731e210d6750ae6a9c621a87e60d4c|834 MB
asr/ggml-silero-v5.1.2.bin|$HF/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin|29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf|864 KB
llm/qwen3-0.6b-assistant-Q4_K_M.gguf|$HF/kiishan/qwen3-0.6b-assistant-gguf/resolve/main/qwen3-0.6b-assistant-Q4_K_M.gguf|4c721a526a4703fdde1fd0ee45791cd8b319ce6a7df16a3b5becf3085010d01f|378 MB
llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf|$HF/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf|8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc|2.5 GB
tts/t3_turbo_finetuned.safetensors|$HF/ketav/chatterbox-turbo-hinglish/resolve/main/t3_turbo_finetuned.safetensors|a0ce1dd72db44baa59f4aa1996a64ca4ac5f69113117927f93b4236021f6c87f|1.6 GB
tts/reference.wav|$HF/ketav/chatterbox-turbo-hinglish/resolve/main/reference.wav|ad65adc16d23ab41aa6e2f32ec19e51400acdb862e1055a724a776bd02997f71|271 KB
"

check() { # file sha
  printf '%s  %s\n' "$2" "$1" | sha256sum -c --status
}

echo "$FILES" | while IFS='|' read -r rel url sha size; do
  [ -z "${rel:-}" ] && continue
  dest="$MODELS/$rel"
  if [ -f "$dest" ] && check "$dest" "$sha"; then
    echo "OK        $rel"
    continue
  fi
  if [ -f "$dest" ]; then
    echo "BAD HASH  $rel -> download again"
    rm -f "$dest"
  fi
  mkdir -p "$(dirname "$dest")"
  echo "GET       $rel ($size)"
  curl -fL --retry 3 --retry-delay 2 --progress-bar "$url" -o "$dest.part"
  if ! check "$dest.part" "$sha"; then
    echo "ERROR: SHA-256 mismatch for $rel. File kept as $dest.part" >&2
    exit 1
  fi
  mv "$dest.part" "$dest"
  echo "OK        $rel"
done

echo
echo "All model files present and verified in $MODELS"
