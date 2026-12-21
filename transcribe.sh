#!/usr/bin/env bash
# Wrapper script for OpenClaw audio transcription via Parakeet STT server
# Usage: transcribe.sh <audio_file_path>
# Prints plain transcript text to stdout on success, exits non-zero on failure

set -euo pipefail

AUDIO_FILE="${1:?Usage: transcribe.sh <audio_file>}"
PARAKEET_URL="${PARAKEET_URL:-http://localhost:8000}"

# Check server is up
if ! curl -sf "${PARAKEET_URL}/health" > /dev/null 2>&1; then
  echo "Parakeet server not running at ${PARAKEET_URL}" >&2
  exit 1
fi

# POST audio file and extract transcript text
curl -sf \
  -X POST "${PARAKEET_URL}/v1/audio/transcriptions" \
  -F "file=@${AUDIO_FILE}" \
  | python3 -c "import sys, json; print(json.load(sys.stdin)['text'])"
