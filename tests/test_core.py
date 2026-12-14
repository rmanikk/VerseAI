import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.models.schemas import JobOptions, RevisionRequest
from app.services.song_selection.selector import select_section
from app.services.synchronization.aligner import normalize_segments, apply_supplied_lyrics
from app.services.video_generation import renderer
from app.services import pipeline


class CoreTests(unittest.TestCase):
    def test_timestamp_pair_required_and_validated(self):
        with self.assertRaises(ValueError): JobOptions(start_seconds=2)
        with self.assertRaises(ValueError): JobOptions(start_seconds=3,end_seconds=2)
        self.assertEqual(JobOptions(start_seconds=2,end_seconds=5).end_seconds,5)

    def test_video_output_must_be_vertical_9_by_16(self):
        with self.assertRaises(ValueError): JobOptions(width=720,height=720)

    def test_versioned_karaoke_schema_is_valid_json(self):
        schema=json.loads((Path(__file__).parents[1]/"docs"/"karaoke-schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema_version"]["const"],"1.0")

    def test_revision_requires_correction_content(self):
        with self.assertRaises(ValueError): RevisionRequest(revision_idempotency_key="r1",reason="incorrect_lyrics")
        self.assertEqual(RevisionRequest(revision_idempotency_key="r2",reason="general").reason,"general")

    def test_section_selector_returns_bounded_ranked_alternatives(self):
        windows=[{"start_seconds":i*5,"end_seconds":i*5+5,"rms":v} for i,v in enumerate([.1,.2,.9,.4,.3,.6])]
        result=select_section(windows,30,10)
        self.assertLessEqual(len(result),5)
        self.assertGreaterEqual(result[0]["score"],result[-1]["score"])
        self.assertLessEqual(result[0]["end_seconds"],30)
        self.assertFalse(result[0]["metadata"]["vocal_presence_assessed"])

    def test_lyrics_keep_relative_and_original_offsets(self):
        data=normalize_segments([{"text":"नमस्ते","start_seconds":.35,"end_seconds":.8,"words":[{"text":"नमस्ते","start_seconds":.35,"end_seconds":.8,"confidence":.9}]}],42.5,30)
        word=data["segments"][0]["words"][0]
        self.assertEqual(word["start_seconds"],.35)
        self.assertEqual(word["original_start_seconds"],42.85)
        self.assertEqual(data["schema_version"],"1.0")

    def test_supplied_lyrics_mismatch_is_reported_without_fabricating_times(self):
        segments=[{"text":"hello","start_seconds":0,"end_seconds":.5,"words":[{"text":"hello","start_seconds":0,"end_seconds":.5}]}]
        same,meta=apply_supplied_lyrics(segments,"namaste")
        self.assertEqual(meta["status"],"lyrics_mismatch")
        self.assertEqual(same[0]["words"][0]["text"],"hello")

    def test_pipeline_honors_explicit_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"source.wav"; source.write_bytes(b"audio")
            payload={"audio_path":str(source),"attempt_dir":str(Path(tmp)/"attempt"),"request_id":"flow","target_duration_seconds":30,"start_seconds":42.5,"end_seconds":72.5,"width":720,"height":1280,"fps":30}
            transcript=([{"text":"hello","start_seconds":.1,"end_seconds":.5,"words":[{"text":"hello","start_seconds":.1,"end_seconds":.5,"confidence":.9}]}],{"detected_language":"en","language_probability":.9,"engine":"mock","model":"mock"})
            def fake_ffmpeg(args,**kwargs):
                Path(args[-1]).write_bytes(b"mock wav")
            with patch.object(pipeline,"probe",return_value={"duration_seconds":100,"sample_rate":44100,"channels":2,"codec":"pcm_s16le"}), patch.object(pipeline,"loudness_windows",side_effect=AssertionError("explicit timestamp must skip auto selection")), patch.object(pipeline,"transcribe",return_value=transcript), patch.object(pipeline,"render",return_value={"path":"x","filename":"lyric_reel.mp4","content_type":"video/mp4","width":720,"height":1280,"duration_seconds":30,"codec":"h264/aac"}), patch.object(pipeline,"probe_video",return_value={"duration_seconds":30,"width":720,"height":1280,"has_audio":True}), patch("subprocess.run",side_effect=fake_ffmpeg):
                result=pipeline.process_job(payload,lambda *_:None)
            self.assertEqual(result["selected_section"]["start_seconds"],42.5)
            self.assertEqual(result["selected_section"]["metadata"]["method"],"admin_timestamp")

    def test_pipeline_rejects_timestamp_beyond_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"source.wav"; source.write_bytes(b"audio")
            payload={"audio_path":str(source),"attempt_dir":str(Path(tmp)/"attempt"),"request_id":"flow","target_duration_seconds":30,"start_seconds":90,"end_seconds":110}
            with patch.object(pipeline,"probe",return_value={"duration_seconds":100}):
                with self.assertRaisesRegex(ValueError,"exceeds the audio duration"):
                    pipeline.process_job(payload,lambda *_:None)

    def test_renderer_writes_unicode_ass_and_uses_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"out.mp4"
            karaoke={"duration_seconds":1.0,"source_start_seconds":42.5,"segments":[{"text":"नमस्ते","start_seconds":0.1,"end_seconds":.8,"words":[{"text":"नमस्ते","start_seconds":.1,"end_seconds":.8}]}]}
            def fake_run(cmd,**kwargs):
                Path(cmd[-1]).write_bytes(b"fake")
            with patch.object(renderer.subprocess,"run",side_effect=fake_run) as mocked:
                renderer.render("song.wav",karaoke,out,720,1280,30)
            self.assertIn("नमस्ते",out.with_suffix(".ass").read_text(encoding="utf-8"))
            self.assertTrue(out.with_suffix(".ppm").exists())
            self.assertTrue(out.exists())
            self.assertEqual(mocked.call_args.kwargs["cwd"],Path(tmp))


if __name__=="__main__": unittest.main()
