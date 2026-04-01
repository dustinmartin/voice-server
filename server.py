"""Parakeet STT Server — OpenAI-compatible speech-to-text API."""

import os
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse

MODEL_ID = os.environ.get("PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v2")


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    from nano_parakeet import from_pretrained

    print(f"Loading model: {MODEL_ID}")
    app.state.model = from_pretrained(MODEL_ID)
    print("Model loaded — ready to transcribe")
    yield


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
        text = request.app.state.model.transcribe(wav_path)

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
    return {"status": "ok", "model": MODEL_ID}


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host=host, port=port)
