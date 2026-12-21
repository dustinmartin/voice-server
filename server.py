"""Parakeet STT Server — OpenAI-compatible speech-to-text API."""

import asyncio
import gc
import io
import math
import os
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

MODEL_ID = os.environ.get("PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v3")
TTS_MODEL_ID = os.environ.get("KOKORO_MODEL", "hexgrad/Kokoro-82M")
TTS_DEFAULT_VOICE = os.environ.get("KOKORO_DEFAULT_VOICE", "af_heart")
IDLE_TIMEOUT = int(os.environ.get("PARAKEET_IDLE_TIMEOUT", "30"))
UNLOAD_MODE = os.environ.get("PARAKEET_UNLOAD_MODE", "full").strip().lower()
LAZY_LOAD = os.environ.get("PARAKEET_LAZY_LOAD", "1").strip().lower() not in {"0", "false", "no"}
CHUNK_SECONDS = int(os.environ.get("PARAKEET_CHUNK_SECONDS", "300"))
_MODEL_LOCK = threading.Lock()
_TTS_LOCK = threading.Lock()

KOKORO_VOICES = [
    "af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_nova",
    "af_alloy", "af_aoede", "af_jessica", "af_kore", "af_river",
    "am_adam", "am_michael", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_onyx", "am_puck",
    "bf_emma", "bf_isabella", "bf_alice", "bf_lily",
    "bm_george", "bm_lewis", "bm_daniel", "bm_fable",
]

OPENAI_VOICE_MAP = {
    "alloy": "af_alloy",
    "echo": "am_echo",
    "fable": "bm_fable",
    "onyx": "am_onyx",
    "nova": "af_nova",
    "shimmer": "af_sky",
    "coral": "af_heart",
    "sage": "af_bella",
    "ash": "am_michael",
}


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


def _unload_model(app: FastAPI, force_full: bool = False):
    """Release GPU VRAM by offloading to CPU RAM (fast ~150ms reload) or fully unloading."""
    import nano_parakeet
    import torch

    if getattr(app.state, "model", None) is None:
        return
    if not force_full and UNLOAD_MODE == "offload":
        if getattr(app.state, "model_on_gpu", False):
            app.state.model.to("cpu")
            app.state.model_on_gpu = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("Model offloaded to CPU RAM — GPU VRAM freed")
        return

    del app.state.model
    app.state.model = None
    app.state.model_on_gpu = False
    nano_parakeet._MODEL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Model fully unloaded — VRAM and RAM freed")


def _unload_tts(app: FastAPI):
    """Unload Kokoro TTS pipelines and free VRAM."""
    import torch

    pipelines = getattr(app.state, "tts_pipelines", None)
    if not pipelines:
        return
    pipelines.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("TTS unloaded — VRAM and RAM freed", flush=True)


def _ensure_tts_pipeline(app: FastAPI, lang_code: str):
    """Ensure the Kokoro KPipeline for lang_code is loaded on GPU."""
    import torch
    from kokoro import KPipeline

    pipelines = getattr(app.state, "tts_pipelines", None)
    if pipelines is None:
        pipelines = {}
        app.state.tts_pipelines = pipelines
    if lang_code not in pipelines:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading TTS pipeline ({TTS_MODEL_ID}, lang={lang_code}, device={device})", flush=True)
        pipelines[lang_code] = KPipeline(lang_code=lang_code, repo_id=TTS_MODEL_ID, device=device)
        print("TTS pipeline loaded — ready to speak", flush=True)
    app.state.tts_last_activity = time.monotonic()
    return pipelines[lang_code]


async def _idle_watchdog(app: FastAPI):
    """Background task that frees GPU VRAM after IDLE_TIMEOUT seconds of inactivity."""
    if IDLE_TIMEOUT <= 0:
        return
    check_interval = max(1, min(5, IDLE_TIMEOUT // 2))
    while True:
        await asyncio.sleep(check_interval)
        with _MODEL_LOCK:
            if getattr(app.state, "model", None) is not None and getattr(app.state, "model_on_gpu", False):
                if getattr(app.state, "in_flight", 0) == 0:
                    elapsed = time.monotonic() - getattr(app.state, "last_activity", 0.0)
                    if elapsed >= IDLE_TIMEOUT:
                        print(f"Idle for {int(elapsed)}s — freeing STT GPU VRAM", flush=True)
                        _unload_model(app)
        with _TTS_LOCK:
            if getattr(app.state, "tts_pipelines", None):
                if getattr(app.state, "tts_in_flight", 0) == 0:
                    elapsed = time.monotonic() - getattr(app.state, "tts_last_activity", 0.0)
                    if elapsed >= IDLE_TIMEOUT:
                        print(f"TTS idle for {int(elapsed)}s — freeing TTS GPU VRAM", flush=True)
                        _unload_tts(app)


def _ensure_model(app: FastAPI):
    """Ensure the model is loaded on GPU, reloading from CPU RAM or disk if needed."""
    if getattr(app.state, "model", None) is None:
        app.state.model = _load_model()
        app.state.model_on_gpu = True
    elif not getattr(app.state, "model_on_gpu", True):
        import torch

        if torch.cuda.is_available():
            app.state.model.to("cuda")
        app.state.model_on_gpu = True
    app.state.last_activity = time.monotonic()
    return app.state.model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_on_gpu = False
    app.state.in_flight = 0
    app.state.last_activity = time.monotonic()
    app.state.tts_pipelines = {}
    app.state.tts_in_flight = 0
    app.state.tts_last_activity = time.monotonic()
    if not LAZY_LOAD:
        with _MODEL_LOCK:
            app.state.model = _load_model()
            app.state.model_on_gpu = True
            app.state.last_activity = time.monotonic()
    watchdog = asyncio.create_task(_idle_watchdog(app))
    yield
    watchdog.cancel()
    with _MODEL_LOCK:
        _unload_model(app, force_full=True)
    with _TTS_LOCK:
        _unload_tts(app)


app = FastAPI(title="Parakeet STT", version="0.1.0", lifespan=lifespan)


def _form_values(form, *keys: str) -> list[str]:
    """Return string values for repeated OpenAI-style multipart fields."""
    values = []
    for key in keys:
        values.extend(form.getlist(key))
    return [str(value).strip() for value in values if str(value).strip()]


def _timestamp_granularities_from_form(form) -> set[str]:
    """Parse OpenAI-style timestamp_granularities multipart fields."""
    return set(_form_values(form, "timestamp_granularities[]", "timestamp_granularities"))


def _duration_seconds(wav_path: str) -> float:
    """Return WAV duration in seconds."""
    with wave.open(wav_path, "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    if rate <= 0:
        return 0.0
    return frames / float(rate)


def _usage_duration(duration: float) -> dict:
    """Return OpenAI duration usage shape."""
    return {"type": "duration", "seconds": int(math.ceil(duration))}


def _format_timestamp(seconds: float, separator: str) -> str:
    """Format seconds for SRT/VTT timestamps."""
    milliseconds = int(round(float(seconds) * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{separator}{millis:03}"


def _segments_for_openai_verbose(timestamp: dict) -> list[dict]:
    """Convert Parakeet segment timestamps to OpenAI verbose_json segment objects."""
    segments = []
    for index, segment in enumerate(timestamp.get("segment", [])):
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") if segment.get("end") is not None else start)
        text = segment.get("text", segment.get("segment", ""))
        segments.append({
            "id": index,
            "seek": int(round(start * 100)),
            "start": start,
            "end": end,
            "text": text,
            "tokens": [],
            "temperature": 0.0,
            "avg_logprob": 0.0,
            "compression_ratio": 0.0,
            "no_speech_prob": 0.0,
        })
    return segments


def _segments_for_openai_diarized(timestamp: dict) -> list[dict]:
    """Convert Parakeet segment timestamps to OpenAI diarized_json segment objects."""
    segments = []
    for index, segment in enumerate(timestamp.get("segment", [])):
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") if segment.get("end") is not None else start)
        text = segment.get("text", segment.get("segment", ""))
        segments.append({
            "type": "transcript.text.segment",
            "id": f"seg_{index:03}",
            "start": start,
            "end": end,
            "text": text,
            "speaker": "A",
        })
    return segments


def _subtitle_segments(text: str, segments: list[dict], duration: float) -> list[dict]:
    """Return subtitle-ready segments, falling back to a single full-duration cue."""
    if segments:
        return segments
    return [{"text": text, "start": 0.0, "end": duration}]


def _srt_response(text: str, segments: list[dict], duration: float) -> str:
    """Return an SRT transcription response."""
    blocks = []
    for index, segment in enumerate(_subtitle_segments(text, segments, duration), start=1):
        start = _format_timestamp(segment.get("start", 0.0), ",")
        end = _format_timestamp(segment.get("end", duration), ",")
        blocks.append(f"{index}\n{start} --> {end}\n{segment.get('text', '')}")
    return "\n\n".join(blocks) + "\n"


def _vtt_response(text: str, segments: list[dict], duration: float) -> str:
    """Return a VTT transcription response."""
    cues = []
    for segment in _subtitle_segments(text, segments, duration):
        start = _format_timestamp(segment.get("start", 0.0), ".")
        end = _format_timestamp(segment.get("end", duration), ".")
        cues.append(f"{start} --> {end}\n{segment.get('text', '')}")
    return "WEBVTT\n\n" + "\n\n".join(cues) + "\n"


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
        wants_timestamps = response_format == "verbose_json"
        with _MODEL_LOCK:
            request.app.state.in_flight = getattr(request.app.state, "in_flight", 0) + 1
            try:
                stt_model = _ensure_model(request.app)
                result = _transcribe_wav_in_chunks(stt_model, wav_path, timestamps=wants_timestamps, chunk_seconds=CHUNK_SECONDS)
            finally:
                request.app.state.last_activity = time.monotonic()
                request.app.state.in_flight = max(0, getattr(request.app.state, "in_flight", 1) - 1)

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
        print(f"ERROR in transcription: {exc}", flush=True)
        raise HTTPException(
            status_code=400,
            detail=f"Audio conversion or transcription failed: {exc}",
        )
    except Exception as e:
        print(f"ERROR in transcription: {e}", flush=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)


async def _openai_compatible_transcribe_impl(
    request: Request,
    file: UploadFile,
    model: str,
    language: str = "en",
    prompt: str | None = None,
    response_format: str = "json",
    temperature: float = 0,
    stream: bool | None = False,
):
    """OpenAI-compatible transcription implementation.

    The local Parakeet backend accepts OpenAI transcription options for client
    compatibility. Unsupported options are intentionally ignored while the
    response shape follows OpenAI's documented transcription schemas.
    """
    del model, language, prompt, temperature, stream
    form = await request.form()
    timestamp_granularities = _timestamp_granularities_from_form(form)
    valid_response_formats = {"json", "text", "srt", "verbose_json", "vtt", "diarized_json"}
    if response_format not in valid_response_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format '{response_format}'. Expected one of: {', '.join(sorted(valid_response_formats))}",
        )

    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    wav_path = None
    try:
        wav_path = convert_to_wav(tmp_path)
        duration = _duration_seconds(wav_path)
        wants_timestamps = response_format in {"verbose_json", "diarized_json", "srt", "vtt"}
        with _MODEL_LOCK:
            request.app.state.in_flight = getattr(request.app.state, "in_flight", 0) + 1
            try:
                stt_model = _ensure_model(request.app)
                result = _transcribe_wav_in_chunks(stt_model, wav_path, timestamps=wants_timestamps, chunk_seconds=CHUNK_SECONDS)
            finally:
                request.app.state.last_activity = time.monotonic()
                request.app.state.in_flight = max(0, getattr(request.app.state, "in_flight", 1) - 1)

        if wants_timestamps:
            text = result.text
            timestamp = getattr(result, "timestamp", {}) or {}
            old_style_segments = _segments_for_response(timestamp)
        else:
            text = result
            timestamp = {}
            old_style_segments = []

        if response_format == "text":
            return PlainTextResponse(text)
        if response_format == "srt":
            return PlainTextResponse(_srt_response(text, old_style_segments, duration))
        if response_format == "vtt":
            return PlainTextResponse(_vtt_response(text, old_style_segments, duration))
        if response_format == "verbose_json":
            payload = {
                "task": "transcribe",
                "language": "english",
                "duration": duration,
                "text": text,
                "usage": _usage_duration(duration),
            }
            if "word" in timestamp_granularities:
                payload["words"] = timestamp.get("word", [])
            if "segment" in timestamp_granularities or not timestamp_granularities:
                payload["segments"] = _segments_for_openai_verbose(timestamp)
            return payload
        if response_format == "diarized_json":
            return {
                "task": "transcribe",
                "duration": duration,
                "text": text,
                "segments": _segments_for_openai_diarized(timestamp),
                "usage": _usage_duration(duration),
            }
        return {"text": text, "usage": _usage_duration(duration)}
    except RuntimeError as exc:
        print(f"ERROR in transcription: {exc}", flush=True)
        raise HTTPException(
            status_code=400,
            detail=f"Audio conversion or transcription failed: {exc}",
        )
    except Exception as e:
        print(f"ERROR in transcription: {e}", flush=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)


@app.post("/openai/v1/audio/transcriptions")
async def openai_compatible_transcribe(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str = Form(default="en"),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0),
    stream: bool | None = Form(default=False),
):
    return await _openai_compatible_transcribe_impl(
        request=request,
        file=file,
        model=model,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        stream=stream,
    )


@app.post("/v2/audio/transcriptions")
async def openai_compatible_transcribe_v2_alias(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str = Form(default="en"),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0),
    stream: bool | None = Form(default=False),
):
    return await _openai_compatible_transcribe_impl(
        request=request,
        file=file,
        model=model,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        stream=stream,
    )


class SpeechRequest(BaseModel):
    model: str = Field(default="kokoro")
    input: str
    voice: str = Field(default=TTS_DEFAULT_VOICE)
    response_format: str = Field(default="mp3")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


def _resolve_kokoro_voice(voice: str | None) -> tuple[str, str]:
    """Map requested voice name to (kokoro_voice, lang_code)."""
    raw = (voice or TTS_DEFAULT_VOICE).strip().lower()
    mapped = OPENAI_VOICE_MAP.get(raw, raw)
    if not mapped:
        mapped = TTS_DEFAULT_VOICE
    lang_code = "b" if mapped.startswith(("bf_", "bm_")) else "a"
    return mapped, lang_code


def _encode_tts_audio(samples, response_format: str, sample_rate: int = 24000) -> tuple[bytes, str]:
    """Encode float32 mono samples into the requested OpenAI audio format."""
    import numpy as np
    import soundfile as sf

    fmt = (response_format or "mp3").strip().lower()
    if fmt == "pcm":
        pcm = np.clip(samples, -1.0, 1.0)
        return (pcm * 32767.0).astype("<i2").tobytes(), "audio/pcm"

    wav_buf = io.BytesIO()
    sf.write(wav_buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    wav_bytes = wav_buf.getvalue()
    if fmt == "wav":
        return wav_bytes, "audio/wav"

    ffmpeg_map = {
        "mp3": (["-f", "mp3", "-b:a", "192k"], "audio/mpeg"),
        "opus": (["-f", "ogg", "-c:a", "libopus", "-b:a", "96k"], "audio/opus"),
        "flac": (["-f", "flac"], "audio/flac"),
        "aac": (["-f", "adts", "-c:a", "aac", "-b:a", "192k"], "audio/aac"),
    }
    if fmt not in ffmpeg_map:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format '{fmt}'. Expected one of: mp3, wav, opus, flac, aac, pcm",
        )
    args, media_type = ffmpeg_map[fmt]
    ffmpeg_binary = os.environ.get("FFMPEG_BINARY", "ffmpeg")
    proc = subprocess.run(
        [ffmpeg_binary, "-y", "-f", "wav", "-i", "pipe:0", *args, "pipe:1"],
        input=wav_bytes,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    return proc.stdout, media_type


async def _speech_impl(request: Request, body: SpeechRequest) -> Response:
    """Generate OpenAI-compatible speech audio using Kokoro-82M."""
    import numpy as np

    text = body.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text must not be empty.")

    voice, lang_code = _resolve_kokoro_voice(body.voice)
    try:
        with _TTS_LOCK:
            request.app.state.tts_in_flight = getattr(request.app.state, "tts_in_flight", 0) + 1
            try:
                pipe = _ensure_tts_pipeline(request.app, lang_code)
                chunks = []
                for _, _, audio in pipe(text, voice=voice, speed=float(body.speed)):
                    arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
                    if arr.size:
                        chunks.append(arr.astype(np.float32, copy=False))
            finally:
                request.app.state.tts_last_activity = time.monotonic()
                request.app.state.tts_in_flight = max(0, getattr(request.app.state, "tts_in_flight", 1) - 1)

        if not chunks:
            raise RuntimeError("TTS generated empty audio.")
        samples = np.concatenate(chunks)
        payload, media_type = _encode_tts_audio(samples, body.response_format)
        return Response(content=payload, media_type=media_type)
    except HTTPException:
        raise
    except Exception as exc:
        print(f"ERROR in /v1/audio/speech: {exc}", flush=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/v1/audio/speech")
async def create_speech(request: Request, body: SpeechRequest):
    return await _speech_impl(request, body)


@app.post("/openai/v1/audio/speech")
async def create_openai_speech(request: Request, body: SpeechRequest):
    return await _speech_impl(request, body)


@app.get("/v1/audio/voices")
async def list_voices():
    return {"voices": KOKORO_VOICES}


@app.get("/openai/v1/audio/voices")
async def list_openai_voices():
    return {"voices": KOKORO_VOICES}


def _models_payload() -> dict:
    """Return an OpenAI-compatible model list payload."""
    model_ids = [
        MODEL_ID,
        MODEL_ID.split("/")[-1],
        "whisper-1",
        "kokoro",
        TTS_MODEL_ID,
        "tts-1",
        "tts-1-hd",
    ]
    seen = set()
    data = []
    for mid in model_ids:
        if mid not in seen:
            seen.add(mid)
            data.append({"id": mid, "object": "model", "created": 0, "owned_by": "local"})
    return {"object": "list", "data": data}


@app.get("/v1/models")
async def list_models():
    return _models_payload()


@app.get("/openai/v1/models")
async def list_openai_models():
    return _models_payload()


@app.get("/health")
async def health(request: Request):
    return {
        "status": "ok",
        "model": MODEL_ID,
        "tts_model": TTS_MODEL_ID,
        "model_loaded": getattr(request.app.state, "model", None) is not None,
        "model_on_gpu": bool(getattr(request.app.state, "model_on_gpu", False)),
        "tts_loaded": bool(getattr(request.app.state, "tts_pipelines", None)),
        "unload_mode": UNLOAD_MODE,
        "idle_timeout": IDLE_TIMEOUT,
    }


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host=host, port=port)
