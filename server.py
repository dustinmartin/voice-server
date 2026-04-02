"""Parakeet STT Server — OpenAI-compatible speech-to-text API."""

import asyncio
import os
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse

MODEL_ID = os.environ.get("PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v2")
IDLE_TIMEOUT = int(os.environ.get("PARAKEET_IDLE_TIMEOUT", "300"))


def convert_to_wav(input_path: str) -> str:
    """Convert any audio file to 16kHz mono WAV via ffmpeg."""
    output_path = input_path + ".wav"
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_path,
            "-ar", "16000", "-ac", "1", "-f", "wav", output_path,
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return output_path


def _load_model():
    """Load the Parakeet model into VRAM."""
    from nano_parakeet import from_pretrained

    print(f"Loading model: {MODEL_ID}")
    model = from_pretrained(MODEL_ID)
    print("Model loaded — ready to transcribe")
    return model


def _unload_model(app: FastAPI):
    """Unload the model and free VRAM."""
    import torch

    if app.state.model is None:
        return
    del app.state.model
    app.state.model = None
    torch.cuda.empty_cache()
    print("Model unloaded — VRAM freed")


async def _idle_watchdog(app: FastAPI):
    """Background task that unloads the model after IDLE_TIMEOUT seconds of inactivity."""
    if IDLE_TIMEOUT <= 0:
        return
    while True:
        await asyncio.sleep(10)
        if app.state.model is None:
            continue
        elapsed = time.monotonic() - app.state.last_activity
        if elapsed >= IDLE_TIMEOUT:
            print(f"Idle for {int(elapsed)}s — unloading model")
            _unload_model(app)


def _ensure_model(app: FastAPI):
    """Ensure the model is loaded, reloading if it was unloaded due to inactivity."""
    if app.state.model is None:
        app.state.model = _load_model()
    app.state.last_activity = time.monotonic()
    return app.state.model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = _load_model()
    app.state.last_activity = time.monotonic()
    watchdog = asyncio.create_task(_idle_watchdog(app))
    yield
    watchdog.cancel()
    _unload_model(app)


app = FastAPI(title="Parakeet STT", version="0.1.0", lifespan=lifespan)


@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(default="parakeet-tdt-0.6b-v2"),
    language: str = Form(default="en"),
    response_format: str = Form(default="json"),
):
    suffix = Path(file.filename).suffix if file.filename else ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    wav_path = None
    try:
        wav_path = convert_to_wav(tmp_path)
        stt_model = _ensure_model(request.app)
        text = stt_model.transcribe(wav_path)

        if response_format == "text":
            return PlainTextResponse(text)
        return {"text": text}
    except RuntimeError:
        raise HTTPException(
            status_code=400,
            detail="Audio conversion failed — is ffmpeg installed?",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)


@app.get("/health")
async def health(request: Request):
    return {
        "status": "ok",
        "model": MODEL_ID,
        "model_loaded": request.app.state.model is not None,
    }


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host=host, port=port)
