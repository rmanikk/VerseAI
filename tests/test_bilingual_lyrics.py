import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.core.config import settings
from app.services.lyrics.romanizer import romanize_text, romanize_word, romanize_segments
from app.services.synchronization import ctc_aligner
from app.services.video_generation import devanagari_font, renderer


class RomanizationTests(unittest.TestCase):
    def test_exact_language_examples_and_spacing(self):
        self.assertEqual(romanize_text("म तिमीलाई माया गर्छु", "ne"), "ma timilai maya garxu")
        self.assertEqual(romanize_text("मैं तुम्हें चाहता हूँ", "hi"), "main tumhen chahta hoon")
        self.assertEqual(romanize_text("I love you", "en"), "I love you")
        self.assertEqual(romanize_text("I  love तिमी!\nमाया।", "ne"), "I  love timi!\nmaya।")
        self.assertEqual(romanize_text("Café, I love you!", "en"), "Café, I love you!")

    def test_word_mapping_preserves_source_and_marks_heuristics(self):
        source = [{"text": "म तिमीलाई माया गर्छु", "words": [{"text": t} for t in "म तिमीलाई माया गर्छु".split()]}]
        result = romanize_segments(source, "ne")
        self.assertEqual(source[0]["text"], "म तिमीलाई माया गर्छु")
        self.assertNotIn("romanized_text", source[0]["words"][0])
        self.assertEqual([w["romanized_text"] for w in result[0]["words"]], ["ma", "timilai", "maya", "garxu"])
        self.assertEqual([w["text"] for w in result[0]["words"]], "म तिमीलाई माया गर्छु".split())
        self.assertFalse(any(w["romanization_uncertain"] for w in result[0]["words"]))
        self.assertTrue(romanize_word("अपरिचित", "ne")["romanization_uncertain"])
        self.assertEqual(romanize_word("English!", "en", "english!")["romanized_text"], "English!")
        self.assertFalse(romanize_word("English!", "en")["romanization_uncertain"])

    def test_ctc_targets_include_vowel_signs_virama_and_nukta(self):
        text = "तिमीलाई चाहन्छु ज़रा"
        vocab = {c: i + 1 for i, c in enumerate(set(text))}
        chars, _, words, _, _ = ctc_aligner._make_target(text, vocab)
        self.assertEqual("".join(chars), text)
        self.assertEqual(words, text.split())
        self.assertIn("ि", chars)
        self.assertIn("्", chars)

    def test_ctc_returns_one_timing_for_each_original_and_romanized_word(self):
        text = "म तिमीलाई माया गर्छु"
        chars = set(text)
        vocab = {"<s>": 0}
        for char in sorted(chars):
            vocab[char] = len(vocab)
        target, _, _, _, _ = ctc_aligner._make_target(text, vocab)
        path = [0]
        for char in target:
            path.extend([vocab[char], 0])
        logits = np.full((1, len(path), len(vocab)), -10, dtype=np.float32)
        for frame, token in enumerate(path):
            logits[0, frame, token] = 10
        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="x")], run=lambda *_: [logits])
        with patch.object(ctc_aligner, "_load_vocab", return_value=vocab), \
             patch.object(ctc_aligner, "_iter_audio_chunks", return_value=[(np.zeros((1, 16000), dtype=np.float32), 0, None, 1.0)]), \
             patch.object(ctc_aligner, "_load_session", return_value=session):
            segments, meta = ctc_aligner.align_audio_reference("unused", text, language="ne", offset_seconds=42.5)
        words = segments[0]["words"]
        self.assertEqual(meta["status"], "aligned_unverified")
        self.assertEqual([w["text"] for w in words], text.split())
        self.assertEqual([w["romanized_text"] for w in words], ["ma", "timilai", "maya", "garxu"])
        self.assertTrue(all(w["matched"] and w["end_seconds"] > w["start_seconds"] for w in words))
        for word in words:
            self.assertAlmostEqual(word["original_start_seconds"], 42.5 + word["start_seconds"])
            self.assertNotIn("romanized_start_seconds", word)


class BilingualRenderingTests(unittest.TestCase):
    def setUp(self):
        try:
            self.font = devanagari_font.find_devanagari_font("म तिमीलाई माया गर्छु मैं तुम्हें चाहता हूँ")
        except devanagari_font.DevanagariFontError:
            self.skipTest("A suitable Devanagari font is unavailable")
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.segment = {"text": "म तिमीलाई माया गर्छु", "display_text": "ma timilai maya garxu", "words": [
            {"text": "म", "romanized_text": "ma", "start_seconds": .1, "end_seconds": .3, "matched": True},
            {"text": "तिमीलाई", "romanized_text": "timilai", "start_seconds": .4, "end_seconds": .7, "matched": True},
            {"text": "माया", "romanized_text": "maya", "start_seconds": None, "end_seconds": None, "matched": False},
            {"text": "गर्छु", "romanized_text": "garxu", "start_seconds": .9, "end_seconds": 1.1, "matched": True}]}

    def tearDown(self):
        if hasattr(self, "tmp"):
            self.tmp.cleanup()

    def test_both_lines_highlight_same_intervals_and_skip_unmatched(self):
        rows = renderer._bilingual_rows(self.segment, 1.2, 720, 1280, self.font)
        pairs = [(re.search(r"Dialogue: 0,([^,]+),([^,]+),([^,]+)", row).groups(), row) for row in rows]
        self.assertEqual(len(pairs), 10)
        for (original, roman) in zip(pairs[::2], pairs[1::2]):
            self.assertEqual(original[0][:2], roman[0][:2])
            self.assertEqual((original[0][2], roman[0][2]), ("Original", "Romanized"))
        second = [row for key, row in pairs if key[0] == "0:00:00.40" and key[1] == "0:00:00.70"]
        self.assertEqual(len(second), 2)
        self.assertIn(r"{\c&H00FFDC00&}तिमीलाई", second[0])
        self.assertIn(r"{\c&H00FFDC00&}timilai", second[1])
        for _, row in pairs:
            self.assertNotIn(r"{\c&H00FFDC00&}माया", row)
            self.assertNotIn(r"{\c&H00FFDC00&}maya", row)

    def test_english_is_one_line_and_escaping_is_preserved(self):
        segment = {"text": "I love you!", "display_text": "I love you!", "words": [
            {"text": "I", "start_seconds": .1, "end_seconds": .2},
            {"text": "love", "start_seconds": .3, "end_seconds": .5},
            {"text": "you!", "start_seconds": .6, "end_seconds": .8}]}
        with patch.object(renderer.subprocess, "run", side_effect=lambda cmd, **_: Path(cmd[-1]).write_bytes(b"video")):
            renderer.render("audio.wav", {"duration_seconds": 1, "segments": [segment]}, self.root / "out.mp4", 360, 640, 24)
        ass = (self.root / "out.ass").read_text(encoding="utf-8")
        self.assertNotIn("Romanized", ass)
        self.assertIn("I love you!", ass)
        self.assertEqual(renderer._safe_ass(r"{a}\b"), r"\{a\}\\b")

    def test_mixed_script_punctuation_and_spacing_survive_both_lines(self):
        segment = {"text": "I  love तिमी!", "words": [
            {"text": "I", "romanized_text": "I", "start_seconds": .1, "end_seconds": .2},
            {"text": "love", "romanized_text": "love", "start_seconds": .3, "end_seconds": .4},
            {"text": "तिमी!", "romanized_text": "timi!", "start_seconds": .5, "end_seconds": .8}]}
        rows = renderer._bilingual_rows(segment, 1, 360, 640, self.font)
        final = rows[-2:]
        contents = [re.sub(r"\{[^}]*\}", "", row.split(",", 9)[-1]) for row in final]
        self.assertEqual(contents, ["I  love तिमी!", "I  love timi!"])
        self.assertIn(r"{\c&H00FFDC00&}तिमी!", final[0])
        self.assertIn(r"{\c&H00FFDC00&}timi!", final[1])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_real_ffmpeg_renders_both_scripts_with_complex_shaping(self):
        audio, video = self.root / "tone.wav", self.root / "reel.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=1.2", str(audio)], check=True)
        with patch.object(devanagari_font, "settings", replace(settings, devanagari_font_path=self.font["path"])):
            result = renderer.render(audio, {"duration_seconds": 1.2, "segments": [self.segment]}, video, 360, 640, 24)
        self.assertTrue(result["typography"]["bilingual"])
        self.assertGreater(video.stat().st_size, 0)
        ass = video.with_suffix(".ass").read_text(encoding="utf-8")
        self.assertIn("तिमीलाई", ass)
        self.assertIn("timilai", ass)
        self.assertTrue((self.root / "subtitle_fonts").is_dir())
        shaping = subprocess.run(["ffmpeg", "-hide_banner", "-v", "info", "-f", "lavfi", "-i",
            "color=black:s=360x640:r=24", "-vf", "ass=reel.ass:fontsdir=subtitle_fonts:shaping=complex",
            "-frames:v", "1", "-f", "null", "-"], cwd=self.root, capture_output=True, text=True, check=True)
        self.assertIn("harfbuzz", shaping.stderr.lower())
        self.assertNotIn("failed to find any fallback", shaping.stderr.lower())


class FontFailureTests(unittest.TestCase):
    def test_missing_configured_font_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(devanagari_font, "settings",
                replace(settings, devanagari_font_path=Path(tmp) / "missing.ttf")):
            with self.assertRaisesRegex(devanagari_font.DevanagariFontError, "VERSEAI_DEVANAGARI_FONT_PATH"):
                devanagari_font.find_devanagari_font("नमस्ते")


if __name__ == "__main__":
    unittest.main()
