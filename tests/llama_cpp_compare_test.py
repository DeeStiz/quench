"""Model-free checks for llama.cpp's fixed-ID completion response."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from llama_cpp_compare import checked_result


class LlamaCompareTest(unittest.TestCase):
    def setUp(self):
        self.timings = dict(cache_n=0, prompt_n=512, predicted_n=4, prompt_ms=180,
                            predicted_ms=15.0, predicted_per_token_ms=5.0)
        self.reply = dict(tokens=[0, 1, 0, 5], tokens_evaluated=512, tokens_predicted=4,
                          timings=self.timings)

    def test_fixed_ids_and_decode_intervals(self):
        for count in (4, 3):
            self.timings["predicted_n"] = count
            self.assertEqual(checked_result(self.reply, 512, 4),
                             dict(generated_ids=[0, 1, 0, 5], prompt_s=0.18, decode_wall_s=0.015))

    def test_wrong_tokens_or_counts(self):
        for change in (dict(tokens=None), dict(tokens=[1, 2, 3]), dict(tokens=[True, 2, 3, 4]),
                       dict(tokens=[1, -1, 3, 4]), dict(tokens_evaluated=511),
                       dict(tokens_predicted=3), dict(truncated=True), dict(timings=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                checked_result(self.reply | change, 512, 4)

    def test_cached_partial_or_invalid_timing(self):
        without_rate = {k: v for k, v in self.timings.items() if k != "predicted_per_token_ms"}
        with self.assertRaises(ValueError):
            checked_result(self.reply | dict(timings=without_rate), 512, 4)
        for change in (dict(cache_n=1), dict(prompt_n=511), dict(predicted_n=2),
                       dict(predicted_per_token_ms=15 / 4), dict(prompt_ms=0),
                       dict(predicted_ms=float("inf")), dict(prompt_ms=float("nan")),
                       dict(predicted_ms=-1), dict(prompt_ms=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                checked_result(self.reply | dict(timings=self.timings | change), 512, 4)


if __name__ == "__main__":
    unittest.main()
