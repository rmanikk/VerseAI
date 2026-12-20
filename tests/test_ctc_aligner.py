import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.services.synchronization import ctc_aligner
from app.services.synchronization.ctc_aligner import (
    AlignmentModelIncompatible,
    AlignmentModelUnavailable,
    _ctc_viterbi,
    _display_lines,
    _make_target,
    align_audio_reference,
)


class CTCAlignerTests(unittest.TestCase):
    def test_viterbi_aligns_two_different_characters(self):
        logits = np.full((5, 4), -8.0, dtype=np.float32)
        for frame, token in enumerate([0, 1, 0, 2, 0]):
            logits[frame, token] = 8.0

        path, emissions, token_columns = _ctc_viterbi(
            logits, [1, 2], blank_id=0
        )

        self.assertEqual(path[1], 1)
        self.assertEqual(path[3], 3)
        self.assertEqual(emissions.shape, (5, 3))
        self.assertIn(1, token_columns)
        self.assertIn(2, token_columns)

    def test_repeated_characters_require_a_separating_blank(self):
        logits = np.full((3, 3), -8.0, dtype=np.float32)
        for frame, token in enumerate([1, 0, 1]):
            logits[frame, token] = 8.0

        path, _, _ = _ctc_viterbi(logits, [1, 1], blank_id=0)

        self.assertEqual(path[0], 1)
        self.assertEqual(path[1], 2)
        self.assertEqual(path[2], 3)

    def test_repeated_characters_reject_too_few_frames(self):
        logits = np.zeros((2, 3), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "too short"):
            _ctc_viterbi(logits, [1, 1], blank_id=0)

    def test_rejects_token_outside_vocabulary(self):
        logits = np.zeros((3, 3), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "outside the model vocabulary"):
            _ctc_viterbi(logits, [3], blank_id=0)

    def test_source_scripts_are_encoded_for_english_hindi_nepali_and_mixed_text(self):
        examples = ["I love you", "तुमसे मुझे प्यार है", "म तिमीलाई माया गर्छु", "I love तिमीलाई"]
        all_chars = set(" ".join(examples).casefold())
        vocab = {"<s>": 0, " ": 4}
        next_id = 1
        for char in sorted(all_chars - {" "}):
            if char not in vocab:
                while next_id == 4:
                    next_id += 1
                vocab[char] = next_id
                next_id += 1
        for text in examples:
            chars, _, words, lines, _ = _make_target(text, vocab)
            self.assertTrue(chars)
            self.assertEqual(lines, [text])
            self.assertGreaterEqual(len(words), 2)

    def test_hindi_and_nepali_romanization_is_word_correspondent(self):
        from app.services.lyrics.romanizer import romanize_text
        self.assertEqual(romanize_text("तुमसे मुझे प्यार है", "hi").split(), ["tumse", "mujhe", "pyaar", "hai"])
        self.assertEqual(romanize_text("म तिमीलाई माया गर्छु", "ne").split(), ["ma", "timilai", "maya", "garxu"])
        self.assertEqual(romanize_text("I love तिमीलाई!", "ne").split(), ["I", "love", "timilai!"])

    def test_display_correction_cannot_reorder_or_replace_source_words(self):
        with self.assertRaisesRegex(ValueError, "preserve each source word"):
            _display_lines(["माया गर्छु"], "garxu maya", "ne")
        with self.assertRaisesRegex(ValueError, "Latin/Roman"):
            _display_lines(["तुमसे मुझे"], "तुमसे मुझे", "hi")

    def test_repeated_words_receive_ordered_distinct_ctc_spans(self):
        vocab = {"<s>": 0, "h": 1, "a": 2, " ": 4}
        chars, positions, words, _, _ = _make_target("ha ha", vocab)
        ids = [vocab[char] for char in chars]
        target_path = [0, ids[0], 0, ids[1], 0, ids[2], 0, ids[3], 0, ids[4], 0]
        logits = np.full((len(target_path), 5), -8.0, dtype=np.float32)
        for frame, token in enumerate(target_path):
            logits[frame, token] = 8.0
        path, _, _ = _ctc_viterbi(logits, ids)
        first = min(np.flatnonzero(path == 2 * positions[0][0] + 1))
        second = min(np.flatnonzero(path == 2 * positions[1][0] + 1))
        self.assertEqual(words, ["ha", "ha"])
        self.assertLess(first, second)

    def test_missing_model_and_tokenizer_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            absent = Path(tmp) / "missing.onnx"
            with patch.object(ctc_aligner, "MODEL_PATH", absent):
                with self.assertRaises(AlignmentModelUnavailable):
                    ctc_aligner._load_session()
            with patch.object(ctc_aligner, "TOKENS_PATH", absent):
                with self.assertRaises(AlignmentModelUnavailable):
                    ctc_aligner._load_vocab()

    def test_loads_only_the_expected_omnilingual_character_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            tokens = Path(tmp) / "tokens.txt"
            rows = ["<s> 0"]
            for token_id in range(1, 10288):
                if token_id == 4:
                    rows.append(" 4")
                else:
                    rows.append(f"token_{token_id} {token_id}")
            tokens.write_text("\n".join(rows), encoding="utf-8")
            with patch.object(ctc_aligner, "TOKENS_PATH", tokens), patch.object(ctc_aligner, "_VOCAB", None):
                vocab = ctc_aligner._load_vocab()
            self.assertEqual(len(vocab), 10288)
            self.assertEqual(vocab[" "], 4)

    def test_unsupported_script_is_reported_before_inference(self):
        with self.assertRaisesRegex(AlignmentModelIncompatible, "does not support supplied character"):
            _make_target("অসমীয়া", {"<s>": 0, " ": 4, "a": 1})

    def test_ctc_posterior_rejects_a_forced_but_acoustically_absent_word(self):
        vocab = {"<s>": 0, "a": 1, "x": 2, "y": 3, " ": 4}
        logits = np.full((1, 4, 5), -8.0, dtype=np.float32)
        logits[:, :, 0] = 8.0

        class FakeSession:
            def get_inputs(self):
                return [SimpleNamespace(name="x")]
            def run(self, *_args):
                return [logits]

        with (
            patch.object(ctc_aligner, "_load_vocab", return_value=vocab),
            patch.object(ctc_aligner, "_iter_audio_chunks", return_value=[(np.zeros((1, 16000), dtype=np.float32), 0, None, 1.0)]),
            patch.object(ctc_aligner, "_load_session", return_value=FakeSession()),
        ):
            segments, result = align_audio_reference("unused.wav", "a", language="en")
        self.assertEqual(result["status"], "low_confidence")
        self.assertFalse(segments[0]["words"][0]["timestamp_assigned"])
        self.assertIsNone(segments[0]["words"][0]["start_seconds"])

    def test_ctc_alignment_preserves_source_word_and_romanized_display_word(self):
        vocab = {"<s>": 0, "i": 1, "x": 2, "y": 3, " ": 4, "म": 5}
        target_path = [0, 5, 0, 4, 0, 1, 0]
        logits = np.full((1, len(target_path), len(vocab)), -8.0, dtype=np.float32)
        for frame, token in enumerate(target_path):
            logits[0, frame, token] = 8.0

        class FakeSession:
            def get_inputs(self):
                return [SimpleNamespace(name="x")]
            def run(self, *_args):
                return [logits]

        with (
            patch.object(ctc_aligner, "_load_vocab", return_value=vocab),
            patch.object(ctc_aligner, "_iter_audio_chunks", return_value=[(np.zeros((1, 16000), dtype=np.float32), 0, None, 1.0)]),
            patch.object(ctc_aligner, "_load_session", return_value=FakeSession()),
        ):
            segments, result = align_audio_reference(
                "unused.wav", "म I", offset_seconds=42.5, language="ne", display_text="ma I"
            )
        self.assertEqual(result["status"], "aligned_unverified")
        first = segments[0]["words"][0]
        self.assertEqual((first["text"], first["original_text"], first["display_text"]), ("म", "म", "ma"))
        self.assertAlmostEqual(first["original_start_seconds"], 42.52)

    def test_model_output_vocabulary_mismatch_fails_explicitly(self):
        vocab = {"<s>": 0, "a": 1, "x": 2, "y": 3, " ": 4}
        logits = np.zeros((1, 4, 6), dtype=np.float32)

        class FakeSession:
            def get_inputs(self):
                return [SimpleNamespace(name="x")]
            def run(self, *_args):
                return [logits]

        with (
            patch.object(ctc_aligner, "_load_vocab", return_value=vocab),
            patch.object(ctc_aligner, "_iter_audio_chunks", return_value=[(np.zeros((1, 16000), dtype=np.float32), 0, None, 1.0)]),
            patch.object(ctc_aligner, "_load_session", return_value=FakeSession()),
        ):
            with self.assertRaisesRegex(AlignmentModelIncompatible, "output must have shape"):
                align_audio_reference("unused.wav", "a", language="en")


if __name__ == "__main__":
    unittest.main()
