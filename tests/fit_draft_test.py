"""Check the offline draft fit and the exported native decision boundary."""

import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fit_draft import control, examples, fit  # noqa: E402


def probe(signal, faster=True, exact=True):
    # Different feature units, collinear columns and six constant signals.
    x = [12 + signal, signal * 0.003, 0, 0, 0, 0, 0, 1]
    # DFlash2 costs 10 ms/ID. MTP including the switch costs 5 or 20 ms/ID.
    return x, 2, 0.020, 3 if faster else 1, 0.0146 if faster else 0.0196, exact


def score(weights, row):
    return weights[0] + sum(w * x for w, x in zip(weights[1:], row[0], strict=True))


class DraftFitTest(unittest.TestCase):
    def test_examples_match_offsets_and_pool_widths(self):
        trace = [(i, "m", min(3, 8 - i), 1, i != 2, 0.001 * i) for i in range(1, 8)]
        lines = ["example 2 3 2 0.010" + " 1" * 8, "example 4 3 1 0.006" + " 0" * 8]
        rows = examples(lines, trace)
        self.assertEqual(rows, [([1] * 8, 2, 0.008, 1, 0.003, False),
                                ([0] * 8, 1, 0.008, 1, 0.003, True)])
        for invalid in (lines[::-1], lines * 2, [lines[0] + " 0"],
                        [lines[1].replace("0.006", "nan")]):
            with self.assertRaises(ValueError):
                examples(invalid, trace)

    def test_dense_single_row_prices(self):
        trace = [(i, "s", 1, 1, i != 4, 0.001 * i) for i in range(1, 6)]
        lines = ["example 2 3 2 0.010" + " 1" * 8, "example 4 2 1 0.006" + " 0" * 8]
        rows = examples(lines, trace, single=True)
        self.assertEqual(rows, [([1] * 8, 2, 0.010, 1, 0.003, True),
                                ([0] * 8, 1, 0.006, 1, 0.003, False)])
        for index, value in ((0, 3), (1, "m"), (2, 2), (3, 2), (5, math.nan)):
            first = list(trace[0])
            first[index] = value
            with self.assertRaises(ValueError):
                examples(lines, [first, *trace[1:]], single=True)

    def test_single_row_has_no_mtp_charge(self):
        # A 0.2 ms win is small enough that charging for MTP would veto it.
        row = ([0] * 8, 1, 0.010, 1, 0.0098, True)
        _, mtp = fit([row], [row])
        self.assertTrue(mtp["fallback"])
        self.assertEqual(mtp["switch_seconds"], 0.0004)
        weights, report = fit([row], [row], single=True)
        self.assertEqual(report["switch_seconds"], 0)
        self.assertAlmostEqual(report["estimated_seconds_saved"], 0.0002)
        result = control(weights, [[row]], single=True)
        self.assertAlmostEqual(result["saving_s"], 0.0002)
        self.assertAlmostEqual(result["random_mean_s"], 0.0002)
        _, rejected = fit([row], [(*row[:-1], False)], single=True)
        self.assertTrue(rejected["fallback"])
        with self.assertRaises(ValueError):
            fit([probe(0)], [row], single=True)

    def test_matched_control(self):
        weights = [-12, 1] + [0] * 7
        # Only one of two first-prompt probes switches. The second prompt
        # never contributes its many slow probes to the random baseline.
        groups = [[probe(1), probe(-1, False)], [probe(0, False)] * 10]
        result = control(weights, groups)
        self.assertEqual(result, control(weights, groups))
        self.assertEqual((result["rows"], result["selected"], result["wins"]), (12, 1, 1))
        self.assertAlmostEqual(result["saving_s"], 0.015)
        self.assertAlmostEqual(result["random_mean_s"], 0.0025, delta=0.002)
        self.assertAlmostEqual(result["random_p_ge"], 0.5, delta=0.08)
        self.assertEqual(result["draws"], 1000)

    def test_control_ties_and_divergence(self):
        groups = [[probe(1, exact=False)], [probe(-1)]]
        for bias in (0, 1):
            result = control([bias] + [0] * 8, groups)
            self.assertEqual(result["selected"], 2 * bias)
            self.assertEqual(result["inexact"], bias)
            self.assertEqual(result["wins"], bias)
            self.assertAlmostEqual(result["saving_s"], 0)
            self.assertEqual(result["random_p_ge"], 1)

    def test_learn_and_export(self):
        train = [probe(1), probe(-1, False)] * 8
        calibration = [probe(0.8), probe(-0.8, False)]
        weights, report = fit(train, calibration)
        self.assertEqual(len(weights), 9)
        self.assertGreater(score(weights, calibration[0]), 0)
        self.assertLess(score(weights, calibration[1]), 0)
        self.assertEqual((report["selected"], report["wins"]), (1, 1))
        self.assertAlmostEqual(report["estimated_seconds_saved"], 0.015)
        self.assertGreater(report["threshold"], 0.5)
        self.assertLess(report["log_loss"], math.log(2))
        json.dumps([weights, report], allow_nan=False)

    def test_constant_signals_use_aggregate_gain(self):
        # Relative targets +0.5 and -0.5 cancel in the ridge initializer.
        # The priced objective favors the 15 ms win over the 10 ms loss.
        weights, report = fit([probe(0), probe(0, False)], [probe(0), probe(0, False)])
        self.assertEqual(report["optimizer_steps"], 80)
        self.assertGreater(report["raw_weights"][0], weights[0])
        self.assertEqual(report["raw_weights"][1:], weights[1:])
        self.assertGreater(score(weights, probe(0)), 0)
        self.assertEqual((report["selected"], report["wins"]), (2, 1))
        self.assertAlmostEqual(report["estimated_seconds_saved"], 0.005)

    def test_reject_switches(self):
        good = probe(0)
        divergent = probe(0, exact=False)
        # MTP wins by 0.2 ms before charging the 0.4 ms switch.
        marginal = (good[0], 1, 0.010, 1, 0.0098, True)
        for train, calibration in (([good], [marginal]), ([marginal], [good]),
                                   ([divergent], [good]), ([good], [good, divergent]),
                                   ([good], [good, probe(0, False), probe(0, False)])):
            with self.subTest(train=train, calibration=calibration):
                weights, report = fit(train, calibration)
                self.assertEqual(weights, [-1.0] + [0.0] * 8)
                self.assertTrue(report["fallback"])
                self.assertIsNone(report["threshold"])
                self.assertEqual(report["selected"], 0)
                self.assertEqual(report["estimated_seconds_saved"], 0)

    def test_calibration_does_not_change_fit(self):
        train = [probe(1), probe(-1, False)] * 8
        _, positive = fit(train, [probe(0.8)])
        _, rejected = fit(train, [probe(0.8, False)])
        self.assertFalse(positive["fallback"])
        self.assertTrue(rejected["fallback"])
        self.assertEqual(positive["raw_weights"], rejected["raw_weights"])

    def test_invalid_data(self):
        good = [probe(0)]
        for index, value in ((0, [0] * 7), (0, [math.nan] * 8), (1, 0),
                             (2, math.inf), (3, -1), (4, math.nan), (5, 1)):
            row = list(good[0])
            row[index] = value
            for groups in (([row], good), (good, [row])):
                with self.subTest(index=index), self.assertRaises(ValueError):
                    fit(*groups)
        with self.assertRaises(ValueError):
            fit(good, [])
        with self.assertRaises(ValueError):
            fit([], good)


if __name__ == "__main__":
    unittest.main()
