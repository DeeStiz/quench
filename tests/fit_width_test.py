"""Verify conditional slot fitting and full-block width replay."""

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fit_width import choose, fit  # noqa: E402


class WidthFitTest(unittest.TestCase):
    def test_only_reached_slots_have_labels(self):
        conf = [0.5] * 7
        rows = [(conf, keep) for keep in (0, 2, 6, 7)]
        _, report = fit(rows, rows)
        self.assertEqual(report["train_slots"], 1 + 3 + 7 + 7)
        self.assertEqual(report["calibration_slots"], 18)
        # Both keep=6 and keep=7 reach slot seven. Only keep=6 misses it.
        expected = -(15 * math.log(0.475) + 3 * math.log(0.525)) / 18
        self.assertAlmostEqual(report["baseline_loss"], expected)

    def test_calibration_can_restore_the_prior(self):
        conf = [0.5] * 7
        train = [(conf, 7)] * 16
        raw, positive = fit(train, [(conf, 7)])
        other, negative = fit(train, [(conf, 0)])
        self.assertEqual(raw, other)
        self.assertEqual(len(raw), 8)
        self.assertEqual(positive["scale"], 1)
        self.assertLess(positive["raw_loss"], positive["baseline_loss"])
        self.assertEqual(negative["scale"], 0)
        self.assertEqual(negative["calibrated_loss"], negative["baseline_loss"])
        json.dumps([raw, positive, negative], allow_nan=False)

    def test_replay_prices_each_width_and_reencoding(self):
        prior = [0] * 8
        costs = [1 + 0.082 * i for i in range(6)]
        self.assertEqual(choose([1] * 7, 3, prior, costs, 0.02), 8)
        self.assertEqual(choose([1] * 7, 3, prior, costs, 5), 3)
        self.assertEqual(choose([0] + [1] * 6, 8, prior, [1] * 6, 0), 3)
        self.assertEqual(choose([1] * 7, 8, [-20] + [0] * 7, costs, 0), 3)
        for width in range(3, 9):
            prices = [1 if i == width else 10 for i in range(3, 9)]
            self.assertEqual(choose([0.9] * 7, 6, prior, prices, 0), width)

    def test_native_decisions(self):
        rng = random.Random(174)
        # Binary fractions keep Python and the native float inputs identical.
        blocks = [(pre, [rng.randrange(257) / 256 for _ in range(7)])
                  for pre in range(3, 9) for _ in range(100)]
        train = [(conf, rng.randrange(8)) for _, conf in blocks[:100]]
        weights, _ = fit(train, [(conf, 2) for _, conf in blocks[100:150]])
        costs, penalty = [1, 1.09, 1.18, 1.31, 1.45, 1.52], 0.023
        expected = [choose(conf, pre, weights, costs, penalty) for pre, conf in blocks]
        with tempfile.TemporaryDirectory() as work:
            model = Path(work) / "policy"
            model.write_text("width-v1 " + " ".join(map(repr, [*weights, *costs, penalty])))
            text = "".join(" ".join(map(str, [pre, *conf])) + "\n" for pre, conf in blocks)
            output = subprocess.check_output(["build/width_router_test", model], text=True, input=text)
        self.assertEqual(list(map(int, output.splitlines())), expected)

    def test_bad_samples_and_prices(self):
        ok = [([1] * 7, 7)]
        for rows in ([], [([1] * 6, 2)], [([1] * 7, 8)], [([1] * 7, False)],
                     [([1] * 6 + [math.nan], 0)], [([1.1] * 7, 1)]):
            with self.assertRaises(ValueError):
                fit(rows, ok)
            with self.assertRaises(ValueError):
                fit(ok, rows)
        for i, value in enumerate(([0] * 8, 9, [math.inf] * 8, [0] * 6, -1)):
            args = [[1] * 7, 8, [0] * 8, [1] * 6, 0]
            args[i] = value
            with self.assertRaises(ValueError):
                choose(*args)


if __name__ == "__main__":
    unittest.main()
