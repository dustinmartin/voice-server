import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import server


class FakeTimestampResult:
    def __init__(self, text="hello there", start_offset=0.0):
        self.text = text
        self.timestamp = {
            "word": [
                {"word": text.split()[0], "start": 0.0 + start_offset, "end": 0.4 + start_offset},
            ],
            "segment": [
                {"segment": text, "start": 0.0 + start_offset, "end": 0.9 + start_offset},
            ],
            "char": [
                {"char": text[0], "start": 0.0 + start_offset, "end": 0.1 + start_offset},
            ],
        }


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, wav_path, timestamps=False):
        self.calls.append({"wav_path": wav_path, "timestamps": timestamps})
        if timestamps:
            return FakeTimestampResult()
        return "hello there"


class AudioConversionTest(unittest.TestCase):
    def test_convert_to_wav_uses_ffmpeg_binary_environment_override(self):
        completed = type("Completed", (), {"returncode": 0, "stderr": b""})()
        with patch.dict(os.environ, {"FFMPEG_BINARY": "/custom/ffmpeg"}), patch.object(
            server.subprocess, "run", return_value=completed
        ) as run:
            output = server.convert_to_wav("/tmp/input.m4a")

        self.assertEqual(output, "/tmp/input.m4a.wav")
        self.assertEqual(run.call_args.args[0][0], "/custom/ffmpeg")


class ChunkedTranscriptionTest(unittest.TestCase):
    def test_offset_timestamp_result_shifts_words_segments_and_chars(self):
        result = FakeTimestampResult(text="hello there")

        shifted = server._offset_timestamp_result(result, offset=10.0)

        self.assertEqual(shifted.text, "hello there")
        self.assertEqual(shifted.timestamp["word"][0]["start"], 10.0)
        self.assertEqual(shifted.timestamp["word"][0]["end"], 10.4)
        self.assertEqual(shifted.timestamp["segment"][0]["start"], 10.0)
        self.assertEqual(shifted.timestamp["char"][0]["end"], 10.1)

    def test_merge_timestamp_results_joins_text_and_timestamp_lists(self):
        first = FakeTimestampResult(text="first chunk")
        second = FakeTimestampResult(text="second chunk")
        shifted_second = server._offset_timestamp_result(second, offset=300.0)

        merged = server._merge_timestamp_results([first, shifted_second])

        self.assertEqual(merged.text, "first chunk second chunk")
        self.assertEqual(len(merged.timestamp["word"]), 2)
        self.assertEqual(merged.timestamp["word"][1]["start"], 300.0)


class TranscriptionEndpointTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)
        self.fake_model = FakeModel()
        self.wav_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        self.wav_file.close()
        with wave.open(self.wav_file.name, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 1600)
        self.addCleanup(lambda: Path(self.wav_file.name).exists() and Path(self.wav_file.name).unlink())

    def post_audio(self, data):
        with patch.object(server, "convert_to_wav", return_value=self.wav_file.name), patch.object(
            server, "_ensure_model", return_value=self.fake_model
        ):
            return self.client.post(
                "/v1/audio/transcriptions",
                files={"file": ("sample.wav", b"fake audio", "audio/wav")},
                data=data,
            )

    def test_json_response_preserves_openai_compatible_text_only_default(self):
        response = self.post_audio({"response_format": "json"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"text": "hello there"})
        self.assertEqual(self.fake_model.calls[0]["timestamps"], False)

    def test_text_response_preserves_plain_text_behavior(self):
        response = self.post_audio({"response_format": "text"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "hello there")
        self.assertEqual(self.fake_model.calls[0]["timestamps"], False)

    def test_verbose_json_word_and_segment_timestamps_uses_parakeet_timestamps(self):
        response = self.post_audio(
            {
                "response_format": "verbose_json",
                "timestamp_granularities[]": ["word", "segment"],
            }
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["text"], "hello there")
        expected = FakeTimestampResult().timestamp
        self.assertEqual(payload["words"], expected["word"])
        self.assertEqual(payload["segments"], [{"text": "hello there", "start": 0.0, "end": 0.9}])
        self.assertNotIn("chars", payload)
        self.assertEqual(self.fake_model.calls[0]["timestamps"], True)

    def test_verbose_json_accepts_non_bracket_timestamp_granularities_field(self):
        response = self.post_audio(
            {
                "response_format": "verbose_json",
                "timestamp_granularities": ["word"],
            }
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("words", payload)
        self.assertNotIn("segments", payload)


if __name__ == "__main__":
    unittest.main()
