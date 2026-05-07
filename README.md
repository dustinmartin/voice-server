# Parakeet STT Server

Local speech-to-text HTTP server using [NVIDIA Parakeet TDT v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), exposed as an OpenAI-compatible API.

Uses [nano-parakeet](https://github.com/andimarafioti/nano-parakeet) for lightweight pure-PyTorch inference (5 dependencies, ~3s cold start, no NeMo required).

## Prerequisites

- Linux with NVIDIA GPU (CUDA)
- [uv](https://github.com/astral-sh/uv) installed
- ffmpeg installed (`sudo apt install ffmpeg`)

## Setup

```bash
# Install dependencies (first run downloads PyTorch + CUDA wheels — may take a few minutes)
uv sync
```

## Usage

```bash
# Start the server
./start.sh

# Or with custom host/port
HOST=127.0.0.1 PORT=9000 ./start.sh
```

The first request triggers a one-time model download (~1.1 GB).

### Transcribe audio

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@recording.wav"
```

Response:

```json
{"text": "the transcribed text appears here"}
```

### Supported parameters

| Parameter         | Default               | Description                    |
|-------------------|-----------------------|--------------------------------|
| `file`            | *(required)*          | Audio file (wav, mp3, m4a, etc.) |
| `model`           | `parakeet-tdt-0.6b-v2`| Ignored — always uses Parakeet |
| `language`        | `en`                  | Ignored — English only         |
| `response_format` | `json`                | `json` or `text`               |

### Health check

```bash
curl http://localhost:8000/health
```

## Lazy mode (default)

The server automatically unloads the model from VRAM after a period of inactivity (default: 5 minutes). When a new transcription request arrives and the model is unloaded, it reloads automatically (~3s delay).

This is useful when the GPU is shared with other workloads — the model only occupies VRAM while actively in use.

The `/health` endpoint includes a `model_loaded` field so callers can check whether the model is currently in VRAM:

```json
{"status": "ok", "model": "nvidia/parakeet-tdt-0.6b-v2", "model_loaded": true}
```

Set `PARAKEET_IDLE_TIMEOUT=0` to disable lazy mode (model stays loaded forever).

## Configuration

| Environment variable     | Default                         | Description                                      |
|--------------------------|---------------------------------|--------------------------------------------------|
| `PARAKEET_MODEL`         | `nvidia/parakeet-tdt-0.6b-v3`  | HuggingFace model ID                             |
| `PARAKEET_IDLE_TIMEOUT`  | `300`                           | Seconds of inactivity before unloading model (0 = never) |
| `FFMPEG_BINARY`          | `ffmpeg`                        | Path to ffmpeg binary used for audio conversion  |
| `PARAKEET_CHUNK_SECONDS` | `300`                           | Long-audio chunk size to avoid GPU OOM           |
| `UV_BINARY`              | `/home/linuxbrew/.linuxbrew/bin/uv` | Path to uv binary used by `start.sh`             |
| `HOST`                   | `0.0.0.0`                       | Bind address                                     |
| `PORT`                   | `8000`                          | Listen port                                      |

## Notes

- **English only** — Parakeet TDT v2 supports English. For multilingual, look at v3.
- **nano-parakeet** handles model loading and inference without the full NeMo toolkit. If you need timestamps, streaming, or fine-tuning, switch to `nemo_toolkit[asr]` instead.
- Audio is converted to 16 kHz mono WAV via ffmpeg before transcription, so any format ffmpeg supports will work.
