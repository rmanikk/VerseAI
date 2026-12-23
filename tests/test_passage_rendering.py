import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
        self.assertEqual((clip["start_seconds"], clip["end_seconds"]), (1, 15.1))

    def test_selection_window_seam(self):
        lines = [dict(word("again", a, b), words=[word("again", a, b)])
                 for a, b in [(17, 29.99), (30.1, 34)]]
        clip = select_section(lines, [], 40, 13)[0]
        self.assertEqual((clip["start_seconds"], clip["end_seconds"]), (16.65, 34.45))

    def test_overlapping_lines_expand_without_rescoring(self):
        lines = [word("one", 1, 4), word("two", 3, 16), word("three", 15, 19)]
        clip = select_section(lines, [], 20, 13)[0]
        self.assertEqual((clip["start_seconds"], clip["end_seconds"]), (.65, 19.45))
        self.assertEqual(clip["score"], round(.48 + .15 * 13/40 + .10 * 3/8, 4))


class RenderingTests(unittest.TestCase):
    def test_short_gap_keeps_both_rows_neutral_without_retiming(self):
        segments = [dict(text=t, words=[word(t, a, b)]) for t, a, b in
                    [("म", .2, .4), ("तिमी", .6, .9)]]
        items = renderer._display_segments(dict(language={"detected": "ne"}, segments=segments))
        self.assertEqual(items[0]["_display_end"], .6)
        self.assertEqual(items[0]["words"][0]["end_seconds"], .4)
        self.assertNotIn("_display_end", segments[0])
        self.assertEqual(items[0]["language"], "ne")

    def test_neutral_pause_then_instrumental(self):
        segments = [dict(text=t, words=[word(t, a, b)]) for t, a, b in
                    [("I", .1, .16), ("stay", 1.48, 3), ("here", 6, 7)]]
        with TemporaryDirectory() as tmp, patch.object(renderer.subprocess, "run"):
            out = Path(tmp) / "out.mp4"
            renderer.render("a.wav", dict(duration_seconds=7, segments=segments), out, 360, 640, 24)
            rows = out.with_suffix(".ass").read_text().split("Dialogue: ")[1:]
        self.assertEqual(len(rows), 4)
        self.assertIn("0:00:00.16,0:00:01.48", rows[1])
        self.assertNotIn(r"\t(", rows[1])
        self.assertIn("0:00:01.48,0:00:03.00", rows[2])
        self.assertIn("0:00:06.00", rows[3])
        self.assertIn(r"\t(0,22,", rows[0])
        self.assertIn(r"\t(1340,1520,", rows[2])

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
            rows = renderer._bilingual_rows(segment, 8, width, width*16//9, font, smooth=True)
            self.assertEqual(len(rows), 16)
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a.split(",")[1:3], b.split(",")[1:3])
                self.assertEqual(a.count(r"\N"), b.count(r"\N"))
                self.assertNotIn(r"\fs", a+b)
                self.assertEqual(a.count(r"\t("), 2)
                self.assertEqual(b.count(r"\t("), 2)
                def plain(row):
                    return re.sub(r"\{[^}]*\}", "", row.split(",", 9)[9]).replace(r"\N", " ")
                self.assertEqual(plain(a), source)
                self.assertEqual(plain(b), romanize_text(source, "hi"))
