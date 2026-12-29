import json
from tests.memory_fixture import ample_memory
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image

from app.models.schemas import JobOptions, RevisionRequest
from app.services.song_selection.selector import select_section
from app.services.synchronization.aligner import normalize_segments, apply_supplied_lyrics, align_reference_lyrics
from app.services.video_generation import renderer
from app.services.video_generation import background as background_module
from app.services.video_generation import local_diffusion
from app.services.video_generation.prompt_builder import build_image_prompt
from app.services import pipeline
from app.services.lyrics.romanizer import romanize_text, romanize_segments
from app.services.lyrics import transcriber


class CoreTests(unittest.TestCase):
    def test_timestamp_pair_required_and_validated(self):
        with self.assertRaises(ValueError): JobOptions(start_seconds=2)
        with self.assertRaises(ValueError): JobOptions(start_seconds=3,end_seconds=2)
        self.assertEqual(JobOptions(start_seconds=2,end_seconds=5).end_seconds,5)

    def test_video_output_must_be_vertical_9_by_16(self):
        with self.assertRaises(ValueError): JobOptions(width=720,height=720)

    def test_devanagari_source_lyrics_allow_optional_language(self):
        self.assertIsNone(JobOptions(lyrics="तुमसे मुझे प्यार है").language)
        self.assertEqual(JobOptions(lyrics="तुमसे मुझे प्यार है", language="hi").language, "hi")
        self.assertEqual(JobOptions(lyrics="म तिमीलाई माया गर्छु", language="ne").language, "ne")

    def test_versioned_karaoke_schema_is_valid_json(self):
        schema=json.loads((Path(__file__).parents[1]/"docs"/"karaoke-schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema_version"]["const"],"1.0")

    def test_revision_requires_correction_content(self):
        with self.assertRaises(ValueError): RevisionRequest(revision_idempotency_key="r1",reason="incorrect_lyrics")
        self.assertEqual(RevisionRequest(revision_idempotency_key="r2",reason="general").reason,"general")

    def test_section_selector_returns_bounded_ranked_alternatives(self):
        windows=[{"start_seconds":i*5,"end_seconds":i*5+5,"rms":v} for i,v in enumerate([.1,.2,.9,.4,.3,.6])]
        segments=[
            {"start_seconds":1,"end_seconds":7},
            {"start_seconds":8,"end_seconds":16},
            {"start_seconds":20,"end_seconds":29},
        ]
        result=select_section(segments,windows,30,20)
        self.assertLessEqual(len(result),5)
        self.assertGreaterEqual(result[0]["score"],result[-1]["score"])
        self.assertLessEqual(result[0]["end_seconds"],30)
        self.assertIn("vocal_coverage", result[0]["metadata"])
        self.assertIn("normalized_energy", result[0]["metadata"])

    def test_lyrics_keep_relative_and_original_offsets(self):
        data=normalize_segments([{"text":"नमस्ते","start_seconds":.35,"end_seconds":.8,"words":[{"text":"नमस्ते","start_seconds":.35,"end_seconds":.8,"confidence":.9}]}],42.5,30)
        word=data["segments"][0]["words"][0]
        self.assertEqual(word["start_seconds"],.35)
        self.assertEqual(word["original_start_seconds"],42.85)
        self.assertEqual(data["schema_version"],"1.0")

    def test_synchronization_calibration_and_source_offset_are_applied_once(self):
        src=[{"text":"hello","start_seconds":1.02,"end_seconds":1.32,"words":[{"text":"hello","start_seconds":1.02,"end_seconds":1.32,"confidence":.9}]}]
        data=normalize_segments(src,42.5,10,calibration_ms=-30)
        word=data["segments"][0]["words"][0]
        self.assertAlmostEqual(word["start_seconds"],.99)
        self.assertAlmostEqual(word["original_start_seconds"],43.49)
        self.assertEqual(data["synchronization_offset_ms"],-30)

    def test_many_word_timestamps_do_not_accumulate_drift(self):
        words=[{"text":f"w{i}","start_seconds":i*.2+.1,"end_seconds":i*.2+.18,"confidence":.9} for i in range(100)]
        segment={"text":"","start_seconds":.1,"end_seconds":19.98,"words":words}
        result=normalize_segments([segment],13.25,20,calibration_ms=25)["segments"][0]["words"]
        self.assertAlmostEqual(result[0]["start_seconds"],.125)
        self.assertAlmostEqual(result[-1]["start_seconds"],19.925)
        self.assertAlmostEqual(result[-1]["original_start_seconds"],33.175)

    def test_romanization_is_colloquial_and_preserves_english(self):
        self.assertEqual(romanize_text("म तिमीलाई माया गर्छु", "ne"),"ma timilai maya garxu")
        self.assertEqual(romanize_text("तुमसे मुझे प्यार है", "hi"),"tumse mujhe pyaar hai")
        self.assertEqual(romanize_text("I love तिमीलाई!", "ne"),"I love timilai!")

    def test_romanization_keeps_original_transcription_separate(self):
        source=[{"text":"माया गर्छु","start_seconds":0,"end_seconds":1,"words":[{"text":"माया","start_seconds":0,"end_seconds":.4,"confidence":.9},{"text":"गर्छु","start_seconds":.5,"end_seconds":1,"confidence":.3}]}]
        output=romanize_segments(source,"ne")
        self.assertEqual(output[0]["text"],"माया गर्छु")
        self.assertEqual(output[0]["display_text"],"maya garxu")
        self.assertEqual(output[0]["words"][1]["display_text"],"garxu")
        self.assertTrue(output[0]["words"][1]["uncertain"])

    def test_corrected_romanized_lyrics_get_only_exact_matched_times(self):
        original=[{"text":"म तिमीलाई माया गर्छु","start_seconds":0,"end_seconds":2,"words":[
            {"text":"म","start_seconds":0,"end_seconds":.2,"confidence":.9},
            {"text":"तिमीलाई","start_seconds":.3,"end_seconds":.8,"confidence":.8},
            {"text":"माया","start_seconds":.9,"end_seconds":1.3,"confidence":.9},
            {"text":"गर्छु","start_seconds":1.4,"end_seconds":2,"confidence":.8},
        ]}]
        heard=romanize_segments(original,"ne")
        normalized=normalize_segments(heard,42.5,3)
        aligned,meta=align_reference_lyrics(normalized["segments"],"ma timilai maya garxu","ne")
        self.assertEqual(meta["status"],"aligned")
        self.assertEqual(aligned[0]["display_text"],"ma timilai maya garxu")
        self.assertEqual(aligned[0]["words"][0]["original_text"],"म")

        partial,partial_meta=align_reference_lyrics(normalized["segments"],"ma timilai wrong garxu","ne")
        self.assertEqual(partial_meta["status"],"partial_alignment")
        self.assertIsNone(partial[0]["words"][2]["start_seconds"])

    def test_alignment_allows_only_conservative_high_confidence_near_matches(self):
        recognized = [{
            "text": "timilaii na",
            "start_seconds": 0.0,
            "end_seconds": 1.0,
            "words": [
                {"text": "timilaii", "display_text": "timilaii", "start_seconds": 0.1,
                 "end_seconds": 0.5, "confidence": 0.9},
                {"text": "na", "display_text": "na", "start_seconds": 0.6,
                 "end_seconds": 0.9, "confidence": 0.9},
            ],
        }]

        aligned, meta = align_reference_lyrics(
            recognized, "timilai ma", "ne"
        )

        self.assertEqual(meta["approximate_matches"], 1)
        self.assertTrue(aligned[0]["words"][0]["matched"])
        self.assertTrue(aligned[0]["words"][0]["approximate_match"])
        self.assertTrue(aligned[0]["words"][0]["uncertain"])
        self.assertIsNotNone(aligned[0]["words"][0]["start_seconds"])
        self.assertFalse(aligned[0]["words"][1]["matched"])
        self.assertIsNone(aligned[0]["words"][1]["start_seconds"])

        low_confidence = [{
            "text": "timilaii",
            "start_seconds": 0.0,
            "end_seconds": 0.5,
            "words": [{
                "text": "timilaii", "display_text": "timilaii",
                "start_seconds": 0.1, "end_seconds": 0.5, "confidence": 0.5,
            }],
        }]
        rejected, rejected_meta = align_reference_lyrics(
            low_confidence, "timilai", "ne"
        )
        self.assertEqual(rejected_meta["approximate_matches"], 0)
        self.assertFalse(rejected[0]["words"][0]["matched"])
        self.assertIsNone(rejected[0]["words"][0]["start_seconds"])

    def test_transcriber_uses_music_friendly_config_and_user_lyrics_prompt(self):
        word=SimpleNamespace(word="hello",start=0.1,end=.5,probability=.9)
        segment=SimpleNamespace(text="hello",start=.1,end=.5,avg_logprob=-.2,words=[word])
        info=SimpleNamespace(language="en",language_probability=.95)
        class MockModel:
            def transcribe(self,*args,**kwargs):
                self.kwargs=kwargs
                return iter([segment]),info
        model=MockModel()
        with patch.object(transcriber,"_get_model",return_value=model):
            segments,meta=transcriber.transcribe("clip.wav","small",Path("models"),"int8",language="English",initial_prompt="my verified lyric")
        self.assertEqual(model.kwargs["language"],"en")
        self.assertFalse(model.kwargs["vad_filter"])
        self.assertFalse(model.kwargs["condition_on_previous_text"])
        self.assertEqual(model.kwargs["initial_prompt"],"my verified lyric")
        self.assertEqual(segments[0]["words"][0]["confidence"],.9)
        self.assertEqual(meta["language_source"],"explicit")

    def test_image_prompt_uses_mood_without_sending_lyrics_as_text(self):
        context=build_image_prompt({"duration_seconds":20,"segments":[{"text":"","display_text":"I love you","words":[]}],"language":{"detected":"en"}},"cherry blossoms at dusk")
        self.assertEqual(context["mood"],"love")
        self.assertIn("no text",context["prompt"])
        self.assertNotIn("I love you",context["prompt"])

    def test_local_diffusion_interface_saves_resized_image_without_model_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Path(tmp)/"model"; model.mkdir()
            out=Path(tmp)/"background.jpg"
            old_settings=local_diffusion.settings
            local_diffusion.settings=SimpleNamespace(background_model_path=model,background_license_note="reviewed local license",background_steps=2,background_guidance_scale=0)
            class MockPipe:
                def __call__(self,**kwargs):
                    self.kwargs=kwargs
                    return SimpleNamespace(images=[Image.new("RGB",(32,32),(80,100,130))])
            fake=MockPipe()
            try:
                with patch.object(local_diffusion,"_load_pipeline",return_value=fake), patch.object(local_diffusion,"_seed_generator",return_value="seed"):
                    saved=local_diffusion.generate_local_background("a prompt","no words",out,360,640)
                self.assertEqual(saved,out)
                self.assertEqual(Image.open(out).size,(360,640))
                self.assertEqual(fake.kwargs["width"],432)
                self.assertEqual(fake.kwargs["num_inference_steps"],2)
            finally:
                local_diffusion.settings=old_settings

    def test_diffusion_failure_uses_procedural_fallback_and_reports_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"background.jpg"
            try:
                test_settings=SimpleNamespace(background_provider="diffusers_local",background_fallback=True,background_model_path=Path(tmp)/"missing",background_license_note="")
                with patch("app.core.config.settings",test_settings), patch("app.services.video_generation.local_diffusion.generate_local_background",side_effect=RuntimeError("optional backend unavailable")):
                    image,_,mood,meta=background_module.generate_background({"mood":"love","segments":[]},360,640,path,provider="diffusers_local")
                self.assertTrue(image.exists())
                self.assertEqual(mood,"love")
                self.assertTrue(meta["fallback_used"])
                self.assertEqual(meta["provider"],"procedural")
            finally: pass

    def test_supplied_lyrics_mismatch_is_reported_without_fabricating_times(self):
        segments=[{"text":"hello","start_seconds":0,"end_seconds":.5,"words":[{"text":"hello","start_seconds":0,"end_seconds":.5}]}]
        same,meta=apply_supplied_lyrics(segments,"namaste")
        self.assertEqual(meta["status"],"lyrics_mismatch")
        self.assertEqual(same[0]["words"][0]["text"],"hello")

    @ample_memory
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

    @ample_memory
    def test_pipeline_rejects_timestamp_beyond_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"source.wav"; source.write_bytes(b"audio")
            payload={"audio_path":str(source),"attempt_dir":str(Path(tmp)/"attempt"),"request_id":"flow","target_duration_seconds":30,"start_seconds":90,"end_seconds":110}
            with patch.object(pipeline,"probe",return_value={"duration_seconds":100}):
                with self.assertRaisesRegex(ValueError,"exceeds the audio duration"):
                    pipeline.process_job(payload,lambda *_:None)

    def test_renderer_writes_unicode_ass_and_uses_ffmpeg(self):
        from app.services.video_generation.devanagari_font import find_devanagari_font, DevanagariFontError
        try:
            find_devanagari_font("नमस्ते")
        except DevanagariFontError:
            self.skipTest("A Devanagari font is required")
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"out.mp4"
            karaoke={"duration_seconds":1.0,"source_start_seconds":42.5,"segments":[{"text":"नमस्ते","display_text":"namaste","start_seconds":0.1,"end_seconds":.8,"words":[{"text":"नमस्ते","display_text":"namaste","start_seconds":.1,"end_seconds":.8}]}]}
            def fake_run(cmd,**kwargs):
                Path(cmd[-1]).write_bytes(b"fake")
            with patch.object(renderer.subprocess,"run",side_effect=fake_run) as mocked:
                renderer.render("song.wav",karaoke,out,720,1280,30)
            ass = out.with_suffix(".ass").read_text(encoding="utf-8")
            self.assertIn("namaste", ass)
            self.assertIn("नमस्ते", ass)
            self.assertIn(r"\c&H00FFDC00&", ass)
            self.assertEqual(ass.count("Dialogue:"), 6)
            for style in ("Original", "Romanized"):
                self.assertIn(f"0:00:00.00,0:00:00.10,{style}", ass)
                self.assertIn(f"0:00:00.80,0:00:01.00,{style}", ass)
            self.assertIn("0:00:00.10,0:00:00.80,Original", ass)
            self.assertIn("0:00:00.10,0:00:00.80,Romanized", ass)
            self.assertIn("&H00FFDC00", ass)
            self.assertIn("&H00FFFFFF", ass)
            self.assertFalse(out.with_suffix(".background.jpg").exists())
            self.assertTrue(out.exists())
            self.assertEqual(mocked.call_args.kwargs["cwd"],Path(tmp))
            self.assertIn("shaping=complex", mocked.call_args.args[0][mocked.call_args.args[0].index("-vf") + 1])

    def test_renderer_uses_exact_word_intervals_and_preserves_pauses(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pause.mp4"
            karaoke = {"duration_seconds": 1, "segments": [{
                "text": "I love", "display_text": "I love", "start_seconds": .1, "end_seconds": .8,
                "words": [
                    {"text": "I", "display_text": "I", "start_seconds": .1, "end_seconds": .2},
                    {"text": "love", "display_text": "love", "start_seconds": .5, "end_seconds": .8},
                ],
            }]}
            with patch.object(renderer.subprocess, "run", side_effect=lambda cmd, **_: Path(cmd[-1]).write_bytes(b"fake")):
                renderer.render("tone.wav", karaoke, output, 360, 640, 24)
            events = [line for line in output.with_suffix(".ass").read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue: 1,")]
            self.assertEqual(len(events), 2)
            self.assertIn("Dialogue: 1,0:00:00.10,0:00:00.20", events[0])
            self.assertIn("Dialogue: 1,0:00:00.50,0:00:00.80", events[1])

    @unittest.skipUnless(__import__("shutil").which("ffmpeg") and __import__("shutil").which("ffprobe"), "FFmpeg tools are required")
    def test_real_ffmpeg_render_has_valid_portrait_video_and_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "tone.wav"
            out = Path(tmp) / "reel.mp4"
            import subprocess
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                "sine=frequency=440:duration=1.2", "-c:a", "pcm_s16le", str(audio),
            ], check=True, capture_output=True)
            karaoke = {"duration_seconds": 1.2, "source_start_seconds": 0,
                       "segments": [{"text": "hello world", "display_text": "hello world",
                                     "start_seconds": .1, "end_seconds": 1.0,
                                     "words": [{"text": "hello", "display_text": "hello", "start_seconds": .1, "end_seconds": .45},
                                               {"text": "world", "display_text": "world", "start_seconds": .5, "end_seconds": 1.0}]}]}
            renderer.render(audio, karaoke, out, 360, 640, 24)
            metadata = pipeline.probe_video(out)
            self.assertEqual((metadata["width"], metadata["height"]), (360, 640))
            self.assertTrue(metadata["has_audio"])
            self.assertLessEqual(abs(metadata["duration_seconds"] - 1.2), .25)


if __name__=="__main__": unittest.main()
