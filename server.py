"""Parakeet STT Server — OpenAI-compatible speech-to-text API."""

import asyncio
import os
import subprocess
import tempfile
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse

MODEL_ID = os.environ.get("PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v3")
IDLE_TIMEOUT = int(os.environ.get("PARAKEET_IDLE_TIMEOUT", "300"))
CHUNK_SECONDS = int(os.environ.get("PARAKEET_CHUNK_SECONDS", "300"))


def convert_to_wav(input_path: str) -> str:
    """Convert any audio file to 16kHz mono WAV via ffmpeg."""
    output_path = input_path + ".wav"
    ffmpeg_binary = os.environ.get("FFMPEG_BINARY", "ffmpeg")
    result = subprocess.run(
        [
            ffmpeg_binary, "-y", "-i", input_path,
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


def _timestamp_granularities_from_form(form) -> set[str]:
    """Parse OpenAI-style timestamp_granularities multipart fields."""
    values = []
    for key in ("timestamp_granularities[]", "timestamp_granularities"):
        values.extend(form.getlist(key))
    return {str(value).strip() for value in values if str(value).strip()}


def _segments_for_response(timestamp: dict) -> list[dict]:
    """Convert nano_parakeet segment timestamps to OpenAI-style segment objects."""
    segments = []
    for segment in timestamp.get("segment", []):
        text = segment.get("text", segment.get("segment", ""))
        segments.append({
            "text": text,
            "start": segment.get("start"),
            "end": segment.get("end"),
        })
    return segments


def _offset_timestamp_result(result, offset: float):
    """Return a timestamp result with all start/end values shifted by offset seconds."""
    shifted = {}
    for key, items in (getattr(result, "timestamp", {}) or {}).items():
        shifted_items = []
        for item in items:
            updated = dict(item)
            for field in ("start", "end"):
                if updated.get(field) is not None:
                    updated[field] = round(float(updated[field]) + offset, 3)
            shifted_items.append(updated)
        shifted[key] = shifted_items
    return SimpleNamespace(text=getattr(result, "text", ""), timestamp=shifted)


def _merge_timestamp_results(results: list):
    """Merge chunk-level timestamp results into one transcript-like object."""
    merged = {"char": [], "word": [], "segment": []}
    text_parts = []
    for result in results:
        text = getattr(result, "text", "").strip()
        if text:
            text_parts.append(text)
        timestamp = getattr(result, "timestamp", {}) or {}
        for key in merged:
            merged[key].extend(timestamp.get(key, []) or [])
    return SimpleNamespace(text=" ".join(text_parts).strip(), timestamp=merged)


def _transcribe_wav_in_chunks(stt_model, wav_path: str, timestamps: bool, chunk_seconds: int = 300):
    """Transcribe a 16 kHz mono WAV in bounded chunks to avoid long-audio GPU OOM."""
    chunk_results = []
    chunk_texts = []
    temp_paths = []
    with wave.open(wav_path, "rb") as src:
        frame_rate = src.getframerate()
        channels = src.getnchannels()
        sample_width = src.getsampwidth()
        frames_per_chunk = max(1, int(frame_rate * chunk_seconds))
        total_frames = src.getnframes()
        if total_frames <= frames_per_chunk:
            return stt_model.transcribe(wav_path, timestamps=timestamps)

        offset = 0.0
        while True:
            frames = src.readframes(frames_per_chunk)
            if not frames:
                break
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                chunk_path = tmp.name
            temp_paths.append(chunk_path)
            with wave.open(chunk_path, "wb") as dst:
                dst.setnchannels(channels)
                dst.setsampwidth(sample_width)
                dst.setframerate(frame_rate)
                dst.writeframes(frames)
            result = stt_model.transcribe(chunk_path, timestamps=timestamps)
            duration = len(frames) / (frame_rate * channels * sample_width)
            if timestamps:
                chunk_results.append(_offset_timestamp_result(result, offset))
            else:
                chunk_texts.append(str(result).strip())
            offset += duration
    for path in temp_paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    if timestamps:
        return _merge_timestamp_results(chunk_results)
    return " ".join(part for part in chunk_texts if part).strip()


@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(default="parakeet-tdt-0.6b-v2"),
    language: str = Form(default="en"),
    response_format: str = Form(default="json"),
):
    form = await request.form()
    timestamp_granularities = _timestamp_granularities_from_form(form)
    suffix = Path(file.filename).suffix if file.filename else ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    wav_path = None
    try:
        wav_path = convert_to_wav(tmp_path)
        stt_model = _ensure_model(request.app)
        wants_timestamps = response_format == "verbose_json"
        result = _transcribe_wav_in_chunks(stt_model, wav_path, timestamps=wants_timestamps, chunk_seconds=CHUNK_SECONDS)

        if wants_timestamps:
            text = result.text
        else:
            text = result

        if response_format == "text":
            return PlainTextResponse(text)
        if response_format == "verbose_json":
            timestamp = getattr(result, "timestamp", {}) or {}
            payload = {"text": text}
            if "word" in timestamp_granularities:
                payload["words"] = timestamp.get("word", [])
            if "segment" in timestamp_granularities or not timestamp_granularities:
                payload["segments"] = _segments_for_response(timestamp)
            return payload
        return {"text": text}
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Audio conversion or transcription failed: {exc}",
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
