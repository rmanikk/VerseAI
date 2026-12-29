import dataclasses
from tests.memory_fixture import ample_memory
import shutil
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.core.config import settings
from app.services import memory_monitor
from app.services import pipeline
from app.services.jobs import manager as jobs
from app.services.lyrics import transcriber
from app.services.lyrics.verification import verify_reference
from app.services.synchronization import ctc_aligner as ctc
from app.services.video_generation.background import generate_background


class ChunkTests(unittest.TestCase):
    def test_overlapping_windows_keep_one_absolute_frame_grid(self):
        samples = np.arange(16000 * 5 + 560, dtype="<f4")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.wav"
            source.touch()

            def decode(command, **_kwargs):
                samples.tofile(command[-1])

            class Session:
                def get_inputs(self):
                    return [SimpleNamespace(name="audio")]

                def run(self, _outputs, inputs):
                    audio = inputs["audio"][0]
                    frame_count = len(audio) // 320
                    first = int(audio[0]) // 320
                    result = np.full((1, frame_count, 3), -8, dtype=np.float32)
                    for i in range(frame_count):
                        result[0, i, (first + i) % 3] = 8
                    return [result]

            config = dataclasses.replace(settings, alignment_chunk_seconds=2, alignment_overlap_seconds=1)
            with patch.object(ctc, "settings", config), patch.object(ctc.subprocess, "run", side_effect=decode):
                emissions, columns, duration = ctc._infer_emissions(source, Session(), [1, 2], 3)
            self.assertAlmostEqual(duration, len(samples) / 16000)
            self.assertEqual(len(emissions), len(samples) // 320)
            self.assertEqual(columns, {0: 0, 1: 1, 2: 2})
            np.testing.assert_array_equal(emissions.argmax(axis=1), np.arange(len(emissions)) % 3)
            self.assertEqual(list(Path(tmp).iterdir()), [source])

    def test_overlong_decode_is_rejected_and_cleaned(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.wav"
            source.touch()
            config = dataclasses.replace(settings, alignment_max_audio_seconds=1)
            def decode(command, **_kwargs):
                np.zeros(16001, dtype="<f4").tofile(command[-1])
            with patch.object(ctc, "settings", config), patch.object(ctc.subprocess, "run", side_effect=decode):
                with self.assertRaises(ctc.AlignmentAudioTooLong):
                    list(ctc._iter_audio_chunks(source))
            self.assertEqual(list(Path(tmp).iterdir()), [source])

    def test_score_budget_fails_without_truncating(self):
        config = dataclasses.replace(settings, alignment_max_emission_mb=1)
        chunk = [(np.zeros((1, 320), dtype=np.float32), 0, 1, 5000.0)]
        with patch.object(ctc, "settings", config), patch.object(ctc, "_iter_audio_chunks", return_value=chunk):
            with self.assertRaisesRegex(ValueError, "memory budget"):
                ctc._infer_emissions("unused", None, [1, 2], 3)


class DiagnosticsTests(unittest.TestCase):
    def test_stage_measurements_and_memory_pressure(self):
        snapshot = {"rss_bytes": 123, "available_bytes": 0, "process_peak_rss_bytes": 123}
        with patch.object(memory_monitor, "memory_snapshot", return_value=snapshot):
            with self.assertRaises(memory_monitor.MemoryPressureError):
                memory_monitor.check_memory()
            with memory_monitor.StageMonitor() as monitor:
                monitor.mark("alignment")
            self.assertEqual([s["name"] for s in monitor.stages], ["audio_validation", "alignment"])
            self.assertEqual(monitor.stages[1]["sampled_peak_rss_bytes"], 123)
            self.assertFalse(monitor.thread.is_alive())

    def test_verification_never_treats_alignment_as_proof(self):
        words = [{"text": t, "timestamp_assigned": True} for t in ("love", "you", "love")]
        aligned = [{"words": words}]
        self.assertEqual(verify_reference(aligned)["status"], "unverified")
        result = verify_reference(aligned, [{"words": [{"text": "love"}, {"text": "me"}]}])
        self.assertEqual(result["status"], "partially_verified")
        self.assertEqual(result["repeated_word_count"], 1)
        self.assertGreater(result["suspicious_word_count"] + result["missing_word_count"], 0)
        self.assertEqual(verify_reference([{"words": [{"text": "no", "matched": False}]}])["status"], "failed")

    def test_selection_windows_preserve_absolute_offsets(self):
        def recognize(path, *_args):
            # Window two begins at 28s, so 3s is owned by its 30s core.
            return [{"text": "word", "words": [{"text": "word", "start_seconds": 3., "end_seconds": 4.}]}], {"detected_language": "en"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(transcriber, "transcribe", side_effect=recognize), \
                patch.object(transcriber.subprocess, "run"):
            segments, meta = transcriber.transcribe_for_selection("song", 45, tmp, "tiny", tmp, "int8")
            self.assertEqual([s["start_seconds"] for s in segments], [3., 31.])
            self.assertEqual(meta["selection_method"], "overlapping_30_second_asr_windows")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_procedural_background_and_missing_diffusion_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "background.jpg"
            _, _, _, meta = generate_background({"mood": "sad", "segments": []}, 180, 320, path, "procedural")
            with Image.open(path) as image:
                self.assertEqual(image.size, (180, 320))
            self.assertEqual(meta["provider"], "procedural")
            with patch("app.services.video_generation.local_diffusion.generate_local_background", side_effect=MemoryError("out of memory")):
                _, _, _, meta = generate_background({"segments": []}, 180, 320, path, "diffusers_local")
            self.assertTrue(meta["fallback_used"])
            self.assertEqual(meta["provider"], "procedural")


class TranscriptionPipelineTests(unittest.TestCase):
    @ample_memory
    def test_missing_ctc_keeps_actual_transcription_times_and_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "song.wav"
            source.touch()
            segments = [{"text": "I love you", "start_seconds": .1, "end_seconds": .9,
                         "words": [{"text": "I", "start_seconds": .1, "end_seconds": .2},
                                   {"text": "love", "start_seconds": .3, "end_seconds": .6},
                                   {"text": "you", "start_seconds": .7, "end_seconds": .9}]}]
            meta = {"detected_language": "en", "word_timestamp_method": "faster-whisper_attention_alignment"}
            payload = {"audio_path": str(source), "attempt_dir": str(Path(tmp) / "attempt"),
                       "request_id": "asr", "start_seconds": 2, "end_seconds": 3,
                       "target_duration_seconds": 1, "synchronization_offset_ms": 0}
            with (
                patch.object(pipeline, "probe", return_value={"duration_seconds": 5}),
                patch.object(pipeline, "_extract_canonical_clip"),
                patch.object(pipeline, "transcribe", return_value=(segments, meta)),
                patch.object(pipeline, "align_audio_reference", side_effect=ctc.AlignmentModelUnavailable("missing")),
                patch.object(pipeline, "render", return_value={"path": "video.mp4"}),
                patch.object(pipeline, "probe_video", return_value={"duration_seconds": 1}),
            ):
                result = pipeline.process_job(payload, lambda *_: None)
            words = result["lyrics"]["segments"][0]["words"]
            self.assertEqual([w["text"] for w in words], ["I", "love", "you"])
            self.assertEqual((words[1]["start_seconds"], words[1]["original_start_seconds"]), (.3, 2.3))
            self.assertIn("using transcription timestamps", result["lyrics"]["supplied_lyrics_validation"]["warning"])
            self.assertEqual(result["lyrics"]["alignment_method"], "faster-whisper_attention_alignment")


class WorkerTests(unittest.TestCase):
    def test_serialization_cancellation_and_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dataclasses.replace(settings, data_dir=root, database_path=root / "jobs.sqlite3", max_concurrent_jobs=2)
            source = root / "source.wav"
            source.touch()
            entered, resume = threading.Event(), threading.Event()
            def fail(payload, _progress):
                Path(payload["attempt_dir"]).mkdir(parents=True)
                (Path(payload["attempt_dir"]) / "partial").touch()
                entered.set()
                resume.wait(5)
                raise ValueError("synthetic failure")
            manager = jobs.JobManager()
            with patch.object(jobs, "settings", config), patch("app.services.pipeline.process_job", side_effect=fail):
                manager.start()
                try:
                    first, _ = manager.create("first", None, {}, source)
                    self.assertTrue(entered.wait(5))
                    second, _ = manager.create("second", None, {}, source)
                    self.assertEqual(manager.cancel(second), (True, "cancelled"))
                    resume.set()
                    deadline = time.monotonic() + 5
                    while manager.status(first)["status"] == "PROCESSING" and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertEqual(manager.status(first)["status"], "FAILED")
                    self.assertEqual(manager.status(second)["status"], "CANCELLED")
                    self.assertFalse((root / first / "attempt-1").exists())
                    self.assertTrue(source.exists())
                finally:
                    resume.set()
                    manager.stop()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
class PipelineRenderTests(unittest.TestCase):
    @ample_memory
    def test_supplied_lyrics_render_and_probe_without_changing_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "tone.wav"
            with wave.open(str(source), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(np.zeros(32000, dtype="<i2").tobytes())
            word = {"text": "hello", "original_text": "hello", "display_text": "hello",
                    "start_seconds": .5, "end_seconds": .9, "original_start_seconds": .5,
                    "original_end_seconds": .9, "alignment_confidence": .8,
                    "matched": True, "timestamp_assigned": True}
            aligned = [{"text": "hello", "original_text": "hello", "start_seconds": .5,
                        "end_seconds": .9, "words": [word]}]
            validation = {"status": "aligned_unverified", "model": "synthetic",
                          "alignment_confidence": .8, "matched_words": 1, "reference_words": 1}
            payload = {"audio_path": str(source), "attempt_dir": str(root / "attempt"),
                       "request_id": "synthetic", "lyrics": "hello", "language": "en",
                       "start_seconds": .3, "end_seconds": 1.5, "target_duration_seconds": 2,
                       "width": 360, "height": 640, "fps": 24, "background": "dark_gradient",
                       "background_provider": "procedural", "synchronization_offset_ms": 0}
            with patch.object(pipeline, "align_audio_reference", return_value=(aligned, validation)):
                result = pipeline.process_job(payload, lambda *_: None)
            timed = result["lyrics"]["segments"][0]["words"][0]
            self.assertEqual((timed["start_seconds"], timed["end_seconds"]), (.2, .6))
            self.assertEqual((timed["original_start_seconds"], timed["original_end_seconds"]), (.5, .9))
            self.assertEqual(result["lyrics"]["verification"]["status"], "unverified")
            self.assertEqual(result["background_generation"]["provider"], "solid_black")
            self.assertAlmostEqual(result["video"]["duration_seconds"], 1.2, delta=.25)
            ass = (root / "attempt" / "lyric_reel.ass").read_text(encoding="utf-8")
            self.assertIn("0:00:00.20,0:00:00.60", ass)
