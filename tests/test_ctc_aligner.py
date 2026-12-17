import unittest

import numpy as np

from app.services.synchronization.ctc_aligner import _ctc_viterbi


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


if __name__ == "__main__":
    unittest.main()
