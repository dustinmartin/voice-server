#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
UV_BINARY="${UV_BINARY:-/home/linuxbrew/.linuxbrew/bin/uv}"
FFMPEG_BINARY="${FFMPEG_BINARY:-/home/dustinmartin/OpenAudible/bin/linux_x86_64/ffmpeg}"
export FFMPEG_BINARY

exec "$UV_BINARY" run uvicorn server:app --host "$HOST" --port "$PORT"
