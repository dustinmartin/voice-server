# Voice Server

A lightweight, self-hosted **OpenAI-compatible voice API server** providing both local **Speech-to-Text (STT)** via [NVIDIA Parakeet TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (`nano-parakeet`) and **Text-to-Speech (TTS)** via [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).

Designed for any app or script that speaks the OpenAI `/v1/audio/*` API (Open WebUI, OpenBot, custom Python/Node clients, home automation, etc.) without needing the heavy NVIDIA NeMo toolkit or cloud subscriptions.

## Features

- **Fast local Speech-to-Text:** Uses `nano-parakeet` (pure PyTorch `bfloat16` on CUDA, no NeMo required) with automatic `ffmpeg` format conversion and long-audio chunking.
- **Natural local Text-to-Speech:** Uses `kokoro` (Kokoro-82M, ~550 MB VRAM) with 27 American and British English voices plus automatic mapping for standard OpenAI voice names (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`, `coral`, `sage`, `ash`).
- **OpenAI-compatible endpoints:**
  - `POST /v1/audio/transcriptions` (plus `/openai/v1/audio/transcriptions` and `/v2/audio/transcriptions` for strict OpenAI response schemas including `json`, `text`, `verbose_json`, `srt`, `vtt`, `diarized_json`, and word/segment timestamps)
  - `POST /v1/audio/speech` (plus `/openai/v1/audio/speech`) supporting `mp3`, `wav`, `opus`, `flac`, `aac`, and `pcm`
  - `GET /v1/audio/voices` (plus `/openai/v1/audio/voices`)
  - `GET /v1/models` (plus `/openai/v1/models`)
  - `GET /health`
- **Lazy loading & automatic GPU VRAM unload:** Boots using 0 VRAM, loads STT or TTS on demand, and frees GPU VRAM automatically after a configurable idle timeout.

## Requirements

- Linux (or compatible environment) with an NVIDIA GPU (CUDA) recommended; CPU fallback works for TTS
- [uv](https://docs.astral.sh/uv/)
- `ffmpeg` installed and on `PATH` (or set via `FFMPEG_BINARY`)

## Quick Start

```bash
git clone https://github.com/dustinmartin/voice-server.git
cd voice-server
uv sync
uv run uvicorn server:app --host 0.0.0.0 --port 8000
```

Or run via the helper script:

```bash
./start.sh
```

## Usage Examples

### Speech-to-Text (Transcription)

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@recording.wav" \
  -F "model=whisper-1"
```

With word/segment timestamps (full OpenAI schema):

```bash
curl -X POST http://localhost:8000/openai/v1/audio/transcriptions \
  -F "file=@recording.wav" \
  -F "model=whisper-1" \
  -F "response_format=verbose_json" \
  -F "timestamp_granularities[]=word" \
  -F "timestamp_granularities[]=segment"
```

### Text-to-Speech

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kokoro",
    "voice": "af_heart",
    "input": "Hello from your local voice server.",
    "response_format": "mp3"
  }' \
  --output speech.mp3
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")

# Transcribe
with open("recording.wav", "rb") as f:
    transcript = client.audio.transcriptions.create(model="whisper-1", file=f)
print(transcript.text)

# Speak
speech = client.audio.speech.create(
    model="kokoro",
    voice="af_heart",
    input="Hello world!",
)
speech.stream_to_file("hello.mp3")
```

## Configuration

| Environment variable | Default | Description |
| --- | --- | --- |
| `PARAKEET_MODEL` | `nvidia/parakeet-tdt-0.6b-v3` | Hugging Face Parakeet STT model ID |
| `KOKORO_MODEL` | `hexgrad/Kokoro-82M` | Hugging Face Kokoro TTS model ID |
| `KOKORO_DEFAULT_VOICE` | `af_heart` | Default Kokoro voice when none is specified |
| `PARAKEET_LAZY_LOAD` | `1` | Start with 0 VRAM (`1`) or preload STT on startup (`0`) |
| `PARAKEET_IDLE_TIMEOUT` | `30` | Seconds of inactivity before unloading models (`0` = never unload; `900`–`1800` recommended for interactive chat) |
| `PARAKEET_UNLOAD_MODE` | `full` | Unload strategy (`full` cleanly releases VRAM and RAM) |
| `PARAKEET_CHUNK_SECONDS` | `300` | Chunk duration in seconds for long audio files |
| `FFMPEG_BINARY` | `ffmpeg` | Path to `ffmpeg` binary |
| `HOST` | `0.0.0.0` | Listen address (used by `start.sh`) |
| `PORT` | `8000` | Listen port (used by `start.sh`) |

## Running as a systemd User Service

Create `~/.config/systemd/user/voice-server.service`:

```ini
[Unit]
Description=Local OpenAI-Compatible Voice Server
After=network.target

[Service]
Type=simple
WorkingDirectory=/path/to/voice-server
ExecStart=/usr/bin/uv run uvicorn server:app --host 0.0.0.0 --port 8000
Restart=on-failure
RestartSec=5
Environment=PARAKEET_IDLE_TIMEOUT=1800
Environment=PARAKEET_UNLOAD_MODE=full
Environment=PARAKEET_LAZY_LOAD=1

[Install]
WantedBy=default.target
```

Then enable and start it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now voice-server.service
```

## Tests

```bash
uv run python -m unittest discover -s . -p 'test_*.py' -v
```
