"""Check tools/logit_score.py on a small made-up replay."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import logit_score  # noqa: E402

START, MESSAGE, EOM, EOT = 100, 101, 102, 103
SPECIAL = {START: "<|start|>", MESSAGE: "<|message|>", EOM: "<|eom|>", EOT: "<|eot|>"}
WORDS = {1: "assistant", 2: " to=", 3: "self", 4: "user", 5: "functions.read", 6: "x"}


class LabelTest(unittest.TestCase):
    def test_parts_of_a_reply(self):
        decode = lambda ids: "".join(WORDS[i] for i in ids)  # noqa: E731
        # A turn continues an assistant header, so the first part has no start token.
        ids = [2, 3, MESSAGE, 6, 6, EOM, START, 1, 2, 5, MESSAGE, 6, EOM, START, 1, 2, 4, MESSAGE, 6, 6, 6, EOT]
        self.assertEqual(logit_score.labels(ids, SPECIAL, decode),
                         ["header"] * 3 + ["reasoning"] * 2 + ["header"] * 6 + ["tool"] + ["header"] * 6 +
                         ["answer"] * 3 + ["header"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
class ScoreTest(unittest.TestCase):
    def replay(self, folder, name, logits, ids, draws):
        import numpy as np
        dump = folder / f"{name}.bf16"
        (np.array(logits, np.float32).view(np.uint32) >> 16).astype(np.uint16).tofile(dump)
        head = dict(turn=0, count=8, sha256="a", output_sha256="b", sampling=dict(seed=1))
        turn = dict(turn=0, out=ids, reused=0, steps=[[d, 0, 0, 0.0] for d in draws], dump=str(dump))
        path = folder / f"{name}.jsonl"
        path.write_text(json.dumps(head) + "\n" + json.dumps(dict(open_s=1)) + "\n" + json.dumps(turn) + "\n")
        return path

    def test_totals(self):
        # Two outcomes with BF16-exact logits, so every value has a closed form.
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            a = self.replay(folder, "a", [[0, 0], [2, 0]], [0, 1], [0, 1])
            b = self.replay(folder, "b", [[0, 1], [2, 0]], [0, 1], [1, 1])
            run = subprocess.run([sys.executable, ROOT / "tools/logit_score.py", a, b],
                                 text=True, capture_output=True, check=True)
            got = json.loads(run.stdout)["all"]
            half, low, high = math.log(2), math.log1p(math.exp(1)), math.log1p(math.exp(2))
            self.assertAlmostEqual(got["perplexity"][0], math.exp((half + high) / 2), 5)
            self.assertAlmostEqual(got["perplexity"][1], math.exp((low + high) / 2), 5)
            self.assertAlmostEqual(got["delta"], (low - half) / 2, 5)
            kl = -half + (low + low - 1) / 2
            self.assertAlmostEqual(got["kl"][0], kl / 2, 5)
            self.assertAlmostEqual(got["kl"][3], kl, 5)
            self.assertEqual((got["ids"], got["top"], got["draws"]), (2, 1, 1))
            # A run over other IDs is refused.
            c = self.replay(folder, "c", [[0, 0], [2, 0]], [0, 1], [0, 1])
            c.write_text(c.read_text().replace('"output_sha256": "b"', '"output_sha256": "c"'))
            bad = subprocess.run([sys.executable, ROOT / "tools/logit_score.py", a, c],
                                 text=True, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("did not follow", bad.stderr)


if __name__ == "__main__":
    unittest.main()
