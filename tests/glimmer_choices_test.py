"""Check the Glimmer choice metric without the benchmark data, checkpoint or GPU."""
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from glimmer_choices import predict, select, summary


class Choices(unittest.TestCase):
    questions = [dict(n=3, correct=1), dict(n=4, correct=1), dict(n=5, correct=4),
                 dict(n=4, correct=0)]
    candidate = [[1, 2, 1, 9, 10], [1, 1, 0, 0, 2], [0, 1, 2, 3, 4], [0, 2, 0, 1, 0]]

    def test_labels(self):
        # A tie goes to the earliest valid label. Extra labels do not compete.
        choices, ties = predict(self.questions, self.candidate)
        self.assertEqual(choices, [1, 0, 4, 1])
        self.assertEqual(ties, [False, True, False, False])
        ref = [[2, 1, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 1], [0, 1, 2, 0, 0]]
        result = summary(self.questions, self.candidate, ref)
        self.assertEqual((result["questions"], result["correct"], result["ties"]), (4, 2, 1))
        # The last choice changes but stays wrong.
        self.assertEqual((result["same"], result["gained"], result["lost"]), (1, 1, 1))
        self.assertNotIn("same", summary(self.questions, self.candidate))

    def test_invalid(self):
        for bad in ([], self.candidate[1:], self.candidate * 2, [[1, 2, 3]] * 4,
                    [[math.inf] * 5] * 4, [[0, True, 0, 0, 1]] * 4):
            with self.assertRaises(ValueError):
                summary(self.questions, bad)

    def test_bf16(self):
        row = bytearray(202048 * 2)
        labels = [202047, 0, 17, 18, 19]
        values = [-1.875, .125, 0, 1.25, 120]
        for i, x in zip(labels, values, strict=True):
            row[2 * i:2 * i + 2] = struct.pack("<f", x)[2:]
        self.assertEqual(select(bytes(row), labels), values)
        with self.assertRaises(ValueError):
            select(row[:-1], labels)


if __name__ == "__main__":
    unittest.main()
