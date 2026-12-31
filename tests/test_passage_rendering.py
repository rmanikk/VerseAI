import re
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from app.services.lyrics.romanizer import romanize_text
from app.services.pipeline import _slice_aligned_segments
from app.services.song_selection.selector import select_section
from app.services.video_generation import renderer
from app.services.video_generation.devanagari_font import find_devanagari_font, DevanagariFontError


def word(text, start, end):
    return dict(text=text, start_seconds=start, end_seconds=end)


class PassageTests(unittest.TestCase):
    def test_long_line_and_short_boundary_words(self):
        line = dict(word("I see it", 2, 65), words=[
            word("I", 1.9, 2), word("see", 2, 65), word("it", 65, 65.06),
            dict(word("unknown", 66, 67), matched=False)])
        clip = select_section([line], [], 70, 30)[0]
        self.assertEqual((clip["start_seconds"], clip["end_seconds"]), (1.55, 65.51))
        self.assertEqual(clip["duration_seconds"], 63.96)
        words = _slice_aligned_segments([line], 1.55, 65.51, 0)[0]["words"]
        self.assertEqual(words[0]["start_seconds"], .35)
        self.assertEqual(words[2]["end_seconds"], 63.51)
        self.assertIsNone(words[3]["start_seconds"])

    def test_repeated_lines_bound_padding(self):
        lines = [word("again", a, b) for a, b in [(0, 1), (1.1, 15), (15.1, 16)]]
        clip = select_section(lines, [], 16, 14)[0]
        self.assertEqual((clip["start_seconds"], clip["end_seconds"]), (0, 16))

    def test_selection_window_seam(self):
        lines = [dict(word("again", a, b), words=[word("again", a, b)])
                 for a, b in [(17, 29.99), (30.1, 34)]]
        clip = select_section(lines, [], 40, 13)[0]
        self.assertEqual((clip["start_seconds"], clip["end_seconds"]), (16.65, 34.45))

    def test_overlapping_lines_expand_and_penalize_overlap(self):
        lines = [word("one", 1, 4), word("two", 3, 16), word("three", 15, 19)]
        clip = select_section(lines, [], 20, 13)[0]
        self.assertEqual((clip["start_seconds"], clip["end_seconds"]), (.65, 19.45))
        self.assertLess(clip["metadata"]["continuity"], clip["metadata"]["vocal_coverage"])


class RenderingTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_decoded_bilingual_frames_cover_intro_gap_and_tail(self):
        source = "तुमसे मिलकर अच्छा लगा! तुमसे मिलकर अच्छा लगा!"
        try:
            find_devanagari_font(source)
        except DevanagariFontError as exc:
            self.skipTest(str(exc))
        segments = []
        for start, text in ((.25, source), (3.5, "अच्छा लगा!")):
            words = [word(token, start+i*.2, start+(i+1)*.2)
                     for i, token in enumerate(text.split())]
            segments.append(dict(text=text, words=words))
        with TemporaryDirectory() as tmp:
            wav, out = Path(tmp)/"test.wav", Path(tmp)/"test.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "sine=duration=5", str(wav)], check=True)
            renderer.render(wav, dict(duration_seconds=5, language="hi", segments=segments),
                            out, 360, 640, 24)
            data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out),
                                            "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        frames = np.frombuffer(data, np.uint8).reshape(120, 640, 360, 3)
        for frame in frames:
            ink = np.flatnonzero(frame.max(axis=(1, 2)) > 65)
            self.assertEqual(np.count_nonzero(np.diff(ink) > 3), 1)
        cyan = frames[..., 2].astype(np.int16) - frames[..., 0]
        peaks = cyan.reshape(120, 2, -1).max(axis=2)
        self.assertTrue((peaks[8] > 50).all())
        self.assertTrue((peaks[0] < 35).all())
        self.assertTrue((peaks[[60, 110]] > 45).all())
        self.assertTrue((peaks[-1] < peaks[110]).all())

    def test_short_gap_keeps_both_rows_neutral_without_retiming(self):
        segments = [dict(text=t, words=[word(t, a, b)]) for t, a, b in
                    [("म", .2, .4), ("तिमी", .6, .9)]]
        items = renderer._display_segments(dict(language={"detected": "ne"}, segments=segments))
        self.assertEqual(items[0]["_display_end"], .6)
        self.assertEqual(items[0]["words"][0]["end_seconds"], .4)
        self.assertNotIn("_display_end", segments[0])
        self.assertEqual(items[0]["language"], "ne")

    def test_neutral_intro_and_held_words_in_pauses_and_outro(self):
        segments = [dict(text=t, words=[word(t, a, b)]) for t, a, b in
                    [("I", .1, .16), ("stay", 1.48, 3), ("here", 6, 7)]]
        with TemporaryDirectory() as tmp, patch.object(renderer.subprocess, "run"):
            out = Path(tmp) / "out.mp4"
            renderer.render("a.wav", dict(duration_seconds=12, segments=segments), out, 360, 640, 24)
            rows = out.with_suffix(".ass").read_text().split("Dialogue: ")[1:]
        self.assertEqual(len(rows), 8)
        self.assertIn("0:00:00.00,0:00:00.10", rows[0])
        self.assertIn("0:00:00.16,0:00:01.48", rows[2])
        self.assertIn("0:00:01.48,0:00:03.00", rows[3])
        self.assertIn("0:00:03.00,0:00:05.20", rows[4])
        self.assertIn("0:00:05.20,0:00:06.00", rows[5])
        self.assertNotIn(r"\kf", rows[5])
        self.assertIn("stay", rows[4])
        self.assertIn("0:00:07.00,0:00:12.00", rows[7])
        self.assertIn("here", rows[7])
        for row in (rows[0], rows[2], rows[4], rows[7]):
            self.assertNotIn(r"\kf", row)
        self.assertIn(r"\kf6}I", rows[1])
        self.assertIn(r"\kf152}stay", rows[3])
        self.assertIn(r"\t(0,240,\c&H00FFE89C&)", rows[4])
        self.assertIn(r"\t(2000,2200,\c&H00FFFADB&)", rows[4])

    def test_highlight_contrast_scales_with_available_time(self):
        for ms in (20, 60, 120, 200, 400, 700, 1500):
            tag = renderer._highlight(0, ms / 1000)
            self.assertIn(r"\2c&H00FFFFFF&", tag)
            self.assertIn(rf"\kf{ms//10}", tag)
            self.assertNotIn(r"\t(", tag)
            red = int(re.search(r"\\c&H00FF[0-9A-F]{2}([0-9A-F]{2})&", tag)[1], 16)
            self.assertEqual(red, 156 - round(156 * min(1, ms / 200)))

    def test_overlapping_words_do_not_restart_or_reactivate(self):
        words = [word("one", 0, .8), word("two", .3, .7), word("three", .9, 1)]
        cues = renderer._cue_words(words)
        intervals = list(renderer._intervals({}, [(i, w["start_seconds"], w["end_seconds"])
                                                 for i, w in enumerate(cues)]))
        self.assertEqual(intervals, [(0, .3, 0), (.3, .7, 1), (.7, .9, None), (.9, 1, 2)])
        self.assertEqual(words[0]["end_seconds"], .8)

    def test_romanization(self):
        self.assertEqual(romanize_text("तुमसे मिलकर अच्छा लगा!", "hi"), "tumse milkar achha laga!")
        self.assertEqual(romanize_text("तिमीसँग बिताएका पलहरू", "ne"), "timisanga bitaeka palharu")

    def test_shared_wrap_and_cues(self):
        source = "तुमसे मिलकर अच्छा लगा! तुमसे मिलकर अच्छा लगा!"
        try:
            font = find_devanagari_font(source)
        except DevanagariFontError as exc:
            self.skipTest(str(exc))
        segment = dict(text=source, language="hi", words=[
            word(t, i, i+1) for i, t in enumerate(source.split())])
        for width in (360, 720, 1080):
            rows = renderer._bilingual_rows(segment, 8, width, width*16//9, font)
            self.assertEqual(len(rows), 16)
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a.split(",")[1:3], b.split(",")[1:3])
                self.assertNotIn(r"\N", a+b)
                self.assertEqual(re.findall(r"\\fs[\d.]+", a), re.findall(r"\\fs[\d.]+", b))
                self.assertEqual(re.findall(r"\\t\([^)]+\)", a), re.findall(r"\\t\([^)]+\)", b))
                self.assertEqual(a.count(r"\kf100}"), 1)
                self.assertEqual(b.count(r"\kf100}"), 1)
                def plain(row):
                    return re.sub(r"\{[^}]*\}", "", row.split(",", 9)[9]).replace(r"\N", " ")
                self.assertEqual(plain(a), source)
                self.assertEqual(plain(b), romanize_text(source, "hi"))
