"""tools/check_accuracy.py passes rounding noise and fails larger errors."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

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
        rng = np.random.default_rng(5)
        _, failures = self.judge(self.logits + rng.standard_normal(self.logits.shape) * 1.0, self.layers)
        self.assertTrue(any(f.startswith("max_kl") or f.startswith("max_logit_diff") for f in failures))

    def test_larger_layer_error_fails(self):
        layers = self.layers.copy()
        layers[3] = -layers[3]  # one decode step's state is wrong
        _, failures = self.judge(self.logits, layers)
        self.assertTrue(any(f.startswith("max_layer_error") for f in failures))

    def test_clear_greedy_disagreement_fails(self):
        logits = self.logits.copy()
        logits[2, 9] = logits[2, 7] + 1  # the candidate prefers another token by a wide margin
        result, failures = self.judge(logits, self.layers, ids=[7, 7, 9, 7, 7])
        self.assertEqual(result["first_divergence"], 2)
        self.assertEqual(result["positions"], 3)  # positions after a divergence are not comparable
        self.assertTrue(any("greedy token differs" in f for f in failures))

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
        self.assertEqual(check_accuracy.noise_envelope(runs),
                         dict(max_kl=5e-2, mean_kl=2e-4, max_logit_diff=2.0, max_layer_error=0.3))

    def test_disagreement_on_a_near_tie_passes(self):
        logits, ref = self.logits.copy(), self.logits.copy()
        ref[2, 9] = ref[2, 7] - 0.125
        logits[2, 9] = logits[2, 7] + 0.125
        (self.root / "ref").rename(self.root / "old")
        write_run(self.root / "ref", ref, self.layers, self.ids)
        result, failures = self.judge(logits, self.layers, ids=[7, 7, 9, 7, 7])
        self.assertEqual([f["position"] for f in result["greedy_flips"]], [2])
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
