"""tools/check_accuracy.py passes rounding noise and fails larger errors."""
from contextlib import redirect_stderr
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_accuracy  # noqa: E402

PROMPT, CHUNK, TOKENS, VOCAB, WIDTH = list(range(6)), 4, 5, 64, 32


def bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def write_run(folder, logits, layers, ids, chunk=CHUNK, forced=None):
    """One run: a two-step prompt, then one-row steps for generated IDs 1..TOKENS-1."""
    folder.mkdir()
    prefill = -(-len(PROMPT) // chunk)
    for position in range(TOKENS):
        rows = 1 if position else len(PROMPT) - (prefill - 1) * chunk
        fields = {name: bf16(np.broadcast_to(layers[position], (1, rows, WIDTH)))
                  for name in check_accuracy.LAYERS}
        fields["logits"] = bf16(logits[position][None])
        np.savez(folder / f"step-{prefill - 1 + position}.npz", **fields)
    report = dict(input_ids=PROMPT, chunk=chunk, generated_ids=ids)
    if forced:
        report["forced_ids"] = forced
    (folder / "report.json").write_text(json.dumps(report))


class CheckAccuracyTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        rng = np.random.default_rng(3)
        self.logits = rng.standard_normal((TOKENS, VOCAB)) * 3
        self.logits[:, 7] += 12  # a clear greedy winner at every position
        self.layers = rng.standard_normal((TOKENS, WIDTH))
        self.ids = [7] * TOKENS
        write_run(self.root / "ref", self.logits, self.layers, self.ids)
        # The noise run: another chunk size, perturbed at the size of BF16 rounding.
        write_run(self.root / "noise", self.logits + rng.standard_normal(self.logits.shape) * 0.1,
                  self.layers * (1 + rng.standard_normal(self.layers.shape) * 0.02), self.ids, chunk=3)

    def tearDown(self):
        self.dir.cleanup()

    def judge(self, logits, layers, ids=None, forced=None):
        write_run(self.root / "cand", logits, layers, ids or self.ids, forced=forced)
        result = check_accuracy.compare(self.root / "ref", self.root / "cand")
        noise = check_accuracy.compare(self.root / "ref", self.root / "noise")
        return result, check_accuracy.judge(result, noise, 2.0)

    def test_noise_level_error_passes(self):
        rng = np.random.default_rng(4)
        result, failures = self.judge(self.logits + rng.standard_normal(self.logits.shape) * 0.03,
                                      self.layers * (1 + rng.standard_normal(self.layers.shape) * 0.01))
        self.assertEqual(failures, [])
        self.assertEqual(result["positions"], TOKENS)
        self.assertIsNotNone(result["max_layer_error"])

    def test_larger_logit_error_fails(self):
        logits = self.logits.copy()
        logits[2, 7] += 3  # perturb the winner without changing the reported pick
        _, failures = self.judge(logits, self.layers)
        self.assertTrue(any(f.startswith("max_kl") or f.startswith("max_logit_diff") for f in failures))

    def test_larger_layer_error_fails(self):
        layers = self.layers.copy()
        layers[3] = -layers[3]  # one decode step's state is wrong
        _, failures = self.judge(self.logits, layers)
        self.assertTrue(any(f.startswith("max_layer_error") for f in failures))

    def test_clear_greedy_disagreement_fails(self):
        logits = self.logits.copy()
        logits[2, 9] = logits[2, 7] + 1  # the candidate prefers another token by a wide margin
        write_run(self.root / "cand", logits, self.layers, [7, 7, 9, 7, 7])
        result = check_accuracy.compare(self.root / "ref", self.root / "cand")
        self.assertEqual(result["first_divergence"], 2)
        self.assertEqual(result["positions"], 3)  # positions after a divergence are not comparable
        with self.assertRaisesRegex(ValueError, "incomplete comparison"):
            check_accuracy.judge(result, {}, 2.0)

    def test_forced_history_keeps_later_positions(self):
        logits = self.logits.copy()
        logits[2, 9] = logits[2, 7] + 1
        result, failures = self.judge(logits, self.layers, ids=[7, 7, 9, 7, 7], forced=self.ids[:-1])
        self.assertEqual(result["first_divergence"], 2)
        self.assertEqual(result["positions"], TOKENS)  # fed the reference's IDs throughout
        self.assertEqual([f["position"] for f in result["greedy_flips"]], [2])
        self.assertTrue(any("greedy token differs" in f for f in failures))

    def test_noise_is_the_largest_over_several_runs(self):
        runs = [dict(max_kl=1e-3, mean_kl=1e-4, max_logit_diff=2.0, max_layer_error=None),
                dict(max_kl=5e-2, mean_kl=2e-4, max_logit_diff=1.0, max_layer_error=0.3)]
        for run in runs:
            run.update(positions=TOKENS, generated=[TOKENS, TOKENS])
        self.assertEqual(check_accuracy.noise_envelope(runs),
                         dict(max_kl=5e-2, mean_kl=2e-4, max_logit_diff=2.0, max_layer_error=0.3))

    def test_disagreement_on_a_near_tie_passes(self):
        logits, ref = self.logits.copy(), self.logits.copy()
        ref[2, 9] = ref[2, 7] - 0.125
        logits[2, 9] = logits[2, 7] + 0.125
        (self.root / "ref").rename(self.root / "old")
        write_run(self.root / "ref", ref, self.layers, self.ids)
        result, failures = self.judge(logits, self.layers, ids=[7, 7, 9, 7, 7], forced=self.ids[:-1])
        self.assertEqual([f["position"] for f in result["greedy_flips"]], [2])
        self.assertEqual(failures, [])

    def test_verdict_requires_complete_coverage(self):
        write_run(self.root / "short", self.logits, self.layers, self.ids[:1])
        write_run(self.root / "other", self.logits, self.layers, self.ids, forced=[7, 8, 7, 7])
        for name, shared in (("short", 1), ("other", 2)):
            with self.subTest(name=name):
                # A partial comparison is still useful for diagnostics.
                args = self.root / "ref", self.root / name
                self.assertEqual(check_accuracy.compare(*args)["positions"], shared)
                with self.assertRaisesRegex(ValueError, "incomplete comparison"):
                    check_accuracy.noise_envelope([check_accuracy.compare(*args)])

    def test_invalid_candidate_and_floor_cannot_pass_cli(self):
        write_run(self.root / "short", self.logits, self.layers, self.ids[:1])
        for candidate, floor in (("short", "noise"), ("ref", "short")):
            args = ["check_accuracy.py", str(self.root / "ref"), str(self.root / candidate),
                    "--floor", str(self.root / floor)]
            with patch.object(sys, "argv", args), redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as exit_status:
                    check_accuracy.main()
                self.assertNotEqual(exit_status.exception.code, 0)
                self.assertIn("incomplete comparison", errors.getvalue())

    def test_nonfinite_layer_cannot_hide_inside_maximum(self):
        layers = self.layers.copy()
        layers[2, 0] = np.nan
        write_run(self.root / "bad", self.logits, layers, self.ids)
        for left, right in (("ref", "bad"), ("bad", "ref")):
            with self.assertRaisesRegex(ValueError, "invalid layer_0 at decode position 2"):
                check_accuracy.compare(self.root / left, self.root / right)

    def test_invalid_decode_shape_does_not_skip_layer_checks(self):
        path = self.root / "noise" / "step-2.npz"
        with np.load(path) as trace:
            fields = dict(trace)
        fields["layer_0"] = np.repeat(fields["layer_0"], 2, axis=1)
        np.savez(path, **fields)
        with self.assertRaisesRegex(ValueError, "invalid layer_0 at decode position 1"):
            check_accuracy.compare(self.root / "ref", self.root / "noise")

    def test_reported_id_must_be_a_greedy_winner(self):
        with self.assertRaisesRegex(ValueError, "reported greedy ID"):
            self.judge(self.logits, self.layers, [7, 7, 7, 7, 3])

    def test_actual_prefill_boundaries_locate_logits(self):
        folder = self.root / "reserved"
        write_run(folder, self.logits, self.layers, self.ids, chunk=2)
        report = folder / "report.json"
        doc = json.loads(report.read_bytes())
        doc.update(chunk=3, prefill_rows=[3, 2, 1])
        report.write_text(json.dumps(doc))
        self.assertFalse((folder / "step-1.npz").exists())  # final prefill logits are at step 2
        result = check_accuracy.compare(self.root / "ref", folder)
        self.assertEqual(result["positions"], TOKENS)
        self.assertEqual(result["max_kl"], 0)
        doc["prefill_rows"] = [3, 1]
        report.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "invalid prefill"):
            check_accuracy.compare(self.root / "ref", folder)

    def test_exact_tie_accepts_either_reported_winner(self):
        logits = self.logits.copy()
        logits[-1, 9] = logits[-1, 7]
        write_run(self.root / "tied", logits, self.layers, self.ids)
        write_run(self.root / "other", logits, self.layers, self.ids[:-1] + [9])
        result = check_accuracy.compare(self.root / "tied", self.root / "other")
        self.assertEqual(result["greedy_flips"], [dict(position=4, margin=0)])
        self.assertEqual(check_accuracy.judge(result, result, 2), [])

    def test_invalid_logits_and_forced_schedule(self):
        path = self.root / "noise" / "step-2.npz"
        with np.load(path) as trace:
            fields = dict(trace)
        fields["logits"] = fields["logits"].reshape(2, -1)
        np.savez(path, **fields)
        with self.assertRaisesRegex(ValueError, "invalid logits"):
            check_accuracy.compare(self.root / "ref", self.root / "noise")
        write_run(self.root / "short", self.logits, self.layers, self.ids, forced=[7])
        with self.assertRaisesRegex(ValueError, "forced IDs"):
            check_accuracy.compare(self.root / "ref", self.root / "short")

    def test_invalid_slack_cannot_suppress_failures(self):
        for slack in (float("nan"), float("inf"), -1):
            with self.assertRaisesRegex(ValueError, "slack"):
                check_accuracy.judge({}, {}, slack)


if __name__ == "__main__":
    unittest.main()
