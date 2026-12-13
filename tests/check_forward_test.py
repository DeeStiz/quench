"""Full Qwen4 trace coverage and greedy-history checks without a model."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_forward  # noqa: E402
from native_trace import trace_inputs  # noqa: E402


def save_step(path, rows, *, winner=7, residual=0):
    fields = {f"layer_{i}": np.zeros((1, rows, 8192), np.uint16) for i in range(40)}
    fields["mixed"] = np.zeros((1, rows, 2048), np.uint16)
    fields["logits"] = np.zeros((1, 248320), np.uint16)
    fields["logits"][0, winner] = 0x3F80
    fields["layer_39"][0, 0, -1] = residual
    np.savez(path, **fields)


class TraceInputTest(unittest.TestCase):
    report = dict(input_ids=[1, 2], generated_ids=[3, 4, 5], chunk=2)

    def test_replay_follows_the_feed(self):
        self.assertEqual(trace_inputs(self.report, 1), ([1, 2], [3, 4, 5]))
        for forced in ([7, 8], [7, 8, 9]):
            self.assertEqual(trace_inputs(self.report | dict(forced_ids=forced), 8),
                             ([1, 2], [7, 8, 5]))

    def test_last_output_does_not_take_a_position(self):
        ref = dict(input_ids=[1] * 131200, generated_ids=[2], forced_ids=[], chunk=1)
        self.assertEqual(trace_inputs(ref, 2048)[1], [2])
        with self.assertRaises(ValueError):
            trace_inputs(ref | dict(generated_ids=[2, 3], forced_ids=[4]), 2048)

    def test_invalid_trace_inputs(self):
        for field, values in (("forced_ids", [4]), ("input_ids", [248320]),
                              ("generated_ids", [7, -1]), ("forced_ids", [1, 248320])):
            with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                trace_inputs(self.report | {field: values}, 1)
        for chunk in (0, 2049):
            with self.assertRaises(ValueError):
                trace_inputs(self.report, chunk)


class CheckForwardTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ref, self.native = Path(temp.name) / "ref", Path(temp.name) / "native"
        self.report = dict(input_ids=[1, 2, 3], chunk=2, generated_ids=[7, 7])
        for root in (self.ref, self.native):
            root.mkdir()
            for step, rows in enumerate((2, 1, 1)):
                save_step(root / f"step-{step}.npz", rows, winner=3 if not step else 7)

    def compare(self, reference=None, **changes):
        (self.ref / "reference.json").write_text(json.dumps(reference or self.report))
        path = self.native / "report.json"
        path.write_text(json.dumps(self.report | changes))
        return check_forward.compare(self.ref, self.native, path)

    def test_complete_prompt_and_decode(self):
        result = self.compare(prefill_rows=[2, 1], forced_ids=[7, 8])
        self.assertTrue(result["passed"])
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["values"], 4 * (40 * 8192 + 2048) + 3 * 248320)
        save_step(self.native / "step-2.npz", 1, residual=0x3F80)
        result = self.compare()
        self.assertFalse(result["passed"])
        self.assertEqual(result["outside"], 1)

    def test_missing_tokens(self):
        for changes in (dict(input_ids=[]), dict(generated_ids=[])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.compare(self.report | changes, **changes)
        for changes in (dict(generated_ids=[7]), dict(generated_ids=[7, 7, 7])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.compare(**changes)

    def test_same_step_count_different_history(self):
        for changes in (dict(prefill_rows=[1, 2]), dict(forced_ids=[3]), dict(forced_ids=[])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.compare(**changes)

    def test_identically_wrong_reports(self):
        changes = dict(generated_ids=[3, 7])
        with self.assertRaisesRegex(ValueError, "greedy"):
            self.compare(self.report | changes, **changes)

    def test_identically_incomplete_or_nonfinite_layers(self):
        for root in (self.ref, self.native):
            save_step(root / "step-0.npz", 1)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.compare()
        for root in (self.ref, self.native):
            save_step(root / "step-0.npz", 2, residual=0x7FC0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
