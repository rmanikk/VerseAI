import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import pipeline


class PipelineCTCTests(unittest.TestCase):
    def test_romanized_lyrics_use_ctc_without_selected_clip_whisper(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.wav"
            source.write_bytes(b"audio")

            aligned = [{
                "text": "ma timilai",
                "original_text": "ma timilai",
                "display_text": "ma timilai",
                "start_seconds": 0.1,
                "end_seconds": 1.0,
                "original_start_seconds": 42.6,
                "original_end_seconds": 43.5,
                "words": [
                    {
                        "text": "ma",
                        "display_text": "ma",
                        "start_seconds": 0.1,
                        "end_seconds": 0.4,
                        "original_start_seconds": 42.6,
                        "original_end_seconds": 42.9,
                        "confidence": 0.8,
                        "uncertain": False,
                        "matched": True,
                    },
                    {
                        "text": "timilai",
                        "display_text": "timilai",
                        "start_seconds": 0.5,
                        "end_seconds": 1.0,
                        "original_start_seconds": 43.0,
                        "original_end_seconds": 43.5,
                        "confidence": 0.8,
                        "uncertain": False,
                        "matched": True,
                    },
                ],
            }]

            validation = {
                "status": "aligned",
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
            self.assertEqual(ctc.call_args.kwargs["offset_seconds"], 42.5)
            self.assertEqual(ctc.call_args.kwargs["calibration_ms"], 25)
            self.assertEqual(result["lyrics"]["segments"][0]["display_text"], "ma timilai")
            self.assertEqual(result["lyrics"]["alignment_method"], "ctc_forced_alignment")
            self.assertEqual(result["transcription"]["engine"], "ctc_forced_alignment")


if __name__ == "__main__":
    unittest.main()
