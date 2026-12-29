import tempfile
from tests.memory_fixture import ample_memory
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import pipeline


@ample_memory
class PipelineCTCTests(unittest.TestCase):
    def test_romanized_lyrics_use_ctc_without_selected_clip_whisper(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.wav"
            source.write_bytes(b"audio")

            aligned = [{
                "text": "ma timilai",
                "original_text": "ma timilai",
                "display_text": "ma timilai",
                "start_seconds": 42.6,
                "end_seconds": 43.5,
                "original_start_seconds": 42.6,
                "original_end_seconds": 43.5,
                "words": [
                    {
                        "text": "ma",
                        "display_text": "ma",
                        "start_seconds": 42.6,
                        "end_seconds": 42.9,
                        "original_start_seconds": 42.6,
                        "original_end_seconds": 42.9,
                        "confidence": 0.8,
                        "uncertain": False,
                        "matched": True,
                    },
                    {
                        "text": "timilai",
                        "display_text": "timilai",
                        "start_seconds": 43.0,
                        "end_seconds": 43.5,
                        "original_start_seconds": 43.0,
                        "original_end_seconds": 43.5,
                        "confidence": 0.8,
                        "uncertain": False,
                        "matched": True,
                    },
                ],
            }]

            validation = {
                "status": "aligned_unverified",
                "alignment_confidence": 0.8,
                "model": "mimia-student-aligner-int8",
                "matched_words": 2,
                "reference_words": 2,
            }

            payload = {
                "audio_path": str(source),
                "attempt_dir": str(Path(tmp) / "attempt"),
                "request_id": "ctc-test",
                "target_duration_seconds": 30,
                "start_seconds": 42.5,
                "end_seconds": 72.5,
                "romanized_lyrics": "ma timilai",
                "lyrics": "म तिमीलाई",
                "language": "ne",
                "synchronization_offset_ms": 25,
                "width": 720,
                "height": 1280,
                "fps": 30,
            }

            def fake_ffmpeg(args, **kwargs):
                Path(args[-1]).write_bytes(b"mock wav")

            with (
                patch.object(
                    pipeline, "probe",
                    return_value={
                        "duration_seconds": 100,
                        "sample_rate": 44100,
                        "channels": 2,
                        "codec": "pcm_s16le",
                    },
                ),
                patch.object(pipeline, "transcribe",
                             side_effect=AssertionError("Whisper must be bypassed")),
                patch.object(
                    pipeline, "align_audio_reference",
                    return_value=(aligned, validation),
                ) as ctc,
                patch.object(
                    pipeline, "render",
                    return_value={
                        "path": "mock.mp4",
                        "filename": "lyric_reel.mp4",
                        "content_type": "video/mp4",
                        "width": 720,
                        "height": 1280,
                        "duration_seconds": 30,
                        "codec": "h264/aac",
                    },
                ),
                patch.object(
                    pipeline, "probe_video",
                    return_value={
                        "duration_seconds": 30,
                        "width": 720,
                        "height": 1280,
                        "has_audio": True,
                    },
                ),
                patch("subprocess.run", side_effect=fake_ffmpeg),
            ):
                result = pipeline.process_job(payload, lambda *_: None)

            ctc.assert_called_once()
            self.assertEqual(ctc.call_args.args[1], "म तिमीलाई")
            self.assertEqual(ctc.call_args.kwargs["offset_seconds"], 0.0)
            self.assertEqual(ctc.call_args.kwargs["calibration_ms"], 0.0)
            self.assertEqual(ctc.call_args.kwargs["language"], "ne")
            self.assertEqual(ctc.call_args.kwargs["display_text"], "ma timilai")
            self.assertEqual(result["lyrics"]["segments"][0]["display_text"], "ma timilai")
            self.assertEqual(result["lyrics"]["alignment_method"], "ctc_forced_alignment")
            self.assertEqual(result["transcription"]["engine"], "ctc_forced_alignment")
            self.assertEqual(result["lyrics"]["original_supplied_lyrics"], "म तिमीलाई")
            self.assertEqual(result["lyrics"]["segments"][0]["words"][0]["start_seconds"], 0.125)

    def test_automatic_section_selection_uses_supplied_lyrics_without_whisper(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "song.wav"
            source.write_bytes(b"audio")
            words = [
                {"text": "I", "original_text": "I", "display_text": "I", "start_seconds": 10.2, "end_seconds": 10.5, "original_start_seconds": 10.2, "original_end_seconds": 10.5, "alignment_confidence": .8, "timestamp_assigned": True},
                {"text": "love", "original_text": "love", "display_text": "love", "start_seconds": 10.7, "end_seconds": 11.1, "original_start_seconds": 10.7, "original_end_seconds": 11.1, "alignment_confidence": .8, "timestamp_assigned": True},
                {"text": "you", "original_text": "you", "display_text": "you", "start_seconds": 11.3, "end_seconds": 11.7, "original_start_seconds": 11.3, "original_end_seconds": 11.7, "alignment_confidence": .8, "timestamp_assigned": True},
            ]
            aligned = [{"text": "I love you", "original_text": "I love you", "display_text": "I love you", "start_seconds": 10.2, "end_seconds": 11.7, "original_start_seconds": 10.2, "original_end_seconds": 11.7, "words": words}]
            validation = {"status": "aligned_unverified", "alignment_confidence": .8, "model": "student.onnx", "matched_words": 3, "reference_words": 3, "thresholds": {}}
            payload = {"audio_path": str(source), "attempt_dir": str(Path(tmp) / "attempt"), "request_id": "auto-lyrics", "target_duration_seconds": 30, "lyrics": "I love you", "language": "en", "width": 720, "height": 1280, "fps": 30}

            def fake_ffmpeg(command, **_kwargs):
                Path(command[-1]).write_bytes(b"clip")

            with (
                patch.object(pipeline, "probe", return_value={"duration_seconds": 120, "sample_rate": 44100, "channels": 2, "codec": "pcm_s16le"}),
                patch.object(pipeline, "align_audio_reference", return_value=(aligned, validation)) as align,
                patch.object(pipeline, "transcribe", side_effect=AssertionError("supplied lyrics must bypass Whisper")),
                patch.object(pipeline, "loudness_windows", return_value=[]),
                patch.object(pipeline, "select_section", return_value=[{"start_seconds": 10, "end_seconds": 25, "duration_seconds": 15, "score": .7, "metadata": {"method": "test"}}]),
                patch.object(pipeline, "render", return_value={"path": "mock.mp4", "filename": "lyric_reel.mp4", "content_type": "video/mp4", "width": 720, "height": 1280, "duration_seconds": 15, "codec": "h264/aac"}),
                patch.object(pipeline, "probe_video", return_value={"duration_seconds": 15, "width": 720, "height": 1280, "has_audio": True}),
                patch("subprocess.run", side_effect=fake_ffmpeg),
            ):
                result = pipeline.process_job(payload, lambda *_: None)

            self.assertEqual(align.call_args.args[1], "I love you")
            self.assertEqual(result["selected_section"]["start_seconds"], 10)
            self.assertEqual(result["lyrics"]["segments"][0]["words"][0]["start_seconds"], .2)


if __name__ == "__main__":
    unittest.main()
