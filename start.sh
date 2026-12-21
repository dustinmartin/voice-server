#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
UV_BINARY="${UV_BINARY:-/usr/bin/uv}"
FFMPEG_BINARY="${FFMPEG_BINARY:-/usr/bin/ffmpeg}"
export FFMPEG_BINARY

exec "$UV_BINARY" run uvicorn server:app --host "$HOST" --port "$PORT"
