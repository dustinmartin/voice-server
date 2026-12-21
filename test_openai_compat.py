import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import server


class FakeTimestampResult:
    def __init__(self, text="hello there", duration=1.25):
        self.text = text
        self.timestamp = {
            "word": [
                {"word": "hello", "start": 0.0, "end": 0.4},
                {"word": "there", "start": 0.45, "end": 0.9},
            ],
            "segment": [
                {"segment": text, "start": 0.0, "end": duration},
            ],
            "char": [],
        }


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, wav_path, timestamps=False):
        self.calls.append({"wav_path": wav_path, "timestamps": timestamps})
        if timestamps:
            return FakeTimestampResult()
        return "hello there"


class OpenAICompatibleTranscriptionEndpointTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)
        self.fake_model = FakeModel()
        self.wav_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        self.wav_file.close()
        with wave.open(self.wav_file.name, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 20000)
        self.addCleanup(lambda: Path(self.wav_file.name).exists() and Path(self.wav_file.name).unlink())

    def _temporary_converted_wav_path(self):
        converted = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        converted.close()
        with wave.open(converted.name, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 20000)
        return converted.name

    def post_openai_audio(self, data):
        with patch.object(server, "convert_to_wav", side_effect=lambda _path: self._temporary_converted_wav_path()), patch.object(
            server, "_ensure_model", return_value=self.fake_model
        ):
            return self.client.post(
                "/openai/v1/audio/transcriptions",
                files={"file": ("sample.wav", b"fake audio", "audio/wav")},
                data=data,
            )

    def test_new_openai_endpoint_does_not_change_existing_v1_endpoint_shape(self):
        with patch.object(server, "convert_to_wav", return_value=self.wav_file.name), patch.object(
            server, "_ensure_model", return_value=self.fake_model
        ):
            response = self.client.post(
                "/v1/audio/transcriptions",
                files={"file": ("sample.wav", b"fake audio", "audio/wav")},
                data={"response_format": "verbose_json", "timestamp_granularities[]": ["word", "segment"]},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["segments"], [{"text": "hello there", "start": 0.0, "end": 1.25}])
        self.assertNotIn("language", payload)
        self.assertNotIn("duration", payload)
        self.assertNotIn("usage", payload)

    def test_json_response_matches_openai_transcription_object_and_accepts_ignored_options(self):
        response = self.post_openai_audio({
            "model": "whisper-1",
            "language": "es",
            "prompt": "domain vocabulary",
            "temperature": "0.2",
            "include[]": "logprobs",
            "stream": "false",
            "chunking_strategy": "auto",
            "response_format": "json",
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "text": "hello there",
            "usage": {"type": "duration", "seconds": 2},
        })
        self.assertEqual(self.fake_model.calls[0]["timestamps"], False)

    def test_text_srt_and_vtt_response_formats_are_accepted(self):
        text_response = self.post_openai_audio({"model": "gpt-4o-transcribe", "response_format": "text"})
        srt_response = self.post_openai_audio({"model": "gpt-4o-transcribe", "response_format": "srt"})
        vtt_response = self.post_openai_audio({"model": "gpt-4o-transcribe", "response_format": "vtt"})

        self.assertEqual(text_response.status_code, 200)
        self.assertEqual(text_response.text, "hello there")
        self.assertEqual(text_response.headers["content-type"].split(";")[0], "text/plain")
        self.assertEqual(srt_response.status_code, 200)
        self.assertIn("1\n00:00:00,000 --> 00:00:01,250\nhello there", srt_response.text)
        self.assertEqual(vtt_response.status_code, 200)
        self.assertTrue(vtt_response.text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.250\nhello there"))

    def test_verbose_json_matches_openai_required_fields_and_timestamp_arrays(self):
        response = self.post_openai_audio({
            "model": "whisper-1",
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["word", "segment"],
        })

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["task"], "transcribe")
        self.assertEqual(payload["language"], "english")
        self.assertEqual(payload["duration"], 1.25)
        self.assertEqual(payload["text"], "hello there")
        self.assertEqual(payload["words"], [
            {"word": "hello", "start": 0.0, "end": 0.4},
            {"word": "there", "start": 0.45, "end": 0.9},
        ])
        self.assertEqual(payload["segments"], [
            {
                "id": 0,
                "seek": 0,
                "start": 0.0,
                "end": 1.25,
                "text": "hello there",
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 0.0,
                "no_speech_prob": 0.0,
            }
        ])
        self.assertEqual(payload["usage"], {"type": "duration", "seconds": 2})

    def test_diarized_json_is_accepted_with_openai_shape_without_speaker_annotation(self):
        response = self.post_openai_audio({
            "model": "gpt-4o-transcribe-diarize",
            "response_format": "diarized_json",
            "known_speaker_names[]": ["agent", "customer"],
            "known_speaker_references[]": ["data:audio/wav;base64,AAAA"],
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "task": "transcribe",
            "duration": 1.25,
            "text": "hello there",
            "segments": [
                {
                    "type": "transcript.text.segment",
                    "id": "seg_000",
                    "start": 0.0,
                    "end": 1.25,
                    "text": "hello there",
                    "speaker": "A",
                }
            ],
            "usage": {"type": "duration", "seconds": 2},
        })

    def test_missing_model_is_rejected_like_openai_request_validation(self):
        response = self.post_openai_audio({"response_format": "json"})

        self.assertEqual(response.status_code, 422)
        self.assertIn("model", response.text)

    def test_invalid_response_format_is_rejected(self):
        response = self.post_openai_audio({"model": "whisper-1", "response_format": "xml"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("response_format", response.text)


if __name__ == "__main__":
    unittest.main()
