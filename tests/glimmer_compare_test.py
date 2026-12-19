"""Exercise recorded-path checks without the model or a recorded prompt."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "glimmer_compare.py"


def trace():
    header = dict(turn=0, count=8, length=3, sha256="a" * 64,
                  output_sha256=hashlib.sha256(b"[1, 2, 3]").hexdigest(),
                  sampling=dict(seed=19, temperature=1, top_p=0.95, top_k=64))
    row = dict(turn=0, generated=3, out=[1, 2, 3], reused=0,
               steps=[[8, 0, 0, 1], [2, 1, 0, 1.4], [3, 1, 1, 1.5]],
               accepted=1, proposed=1, elapsed_s=1.6, first_id_s=1, decode_s=0.5,
               peak_bytes=256, thermal=[0, 1], before=[1, 80], after=[1, 81])
    return [header, dict(header, turn=1, count=12), {"open_s": 3}, row,
            dict(copy.deepcopy(row), turn=1, reused=10, elapsed_s=2.6, decode_s=1.5,
                 before=[1, 81], after=[1, 81])]


class CompareTest(unittest.TestCase):
    def compare(self, *runs):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, run in enumerate(runs):
                path = Path(d) / f"run{i}.jsonl"
                path.write_text("".join(json.dumps(row) + "\n" for row in run))
                paths.append(path)
            return subprocess.run([sys.executable, TOOL, *paths], text=True, capture_output=True)

    def test_different_draft_counts_match(self):
        plain = trace()
        for row in plain[3:]:
            row.update(accepted=0, proposed=0)
            for step in row["steps"]:
                step[1:3] = [0, 0]
        result = self.compare(plain, trace())
        self.assertEqual(result.returncode, 0, result.stderr)
        a, b = json.loads(result.stdout)
        self.assertEqual(a["accepted"], 0)
        self.assertEqual(b["accepted"], 2)
        self.assertEqual(b["new_prompt_ids"], 10)
        self.assertEqual(b["sum_first_id_s"], 2)
        self.assertEqual(b["decode_ids_s"], 2)
        self.assertAlmostEqual(b["elapsed_s"], 4.2)
        self.assertEqual(b["swapouts"], 1)

    def test_one_id_has_no_decode_rate(self):
        run = trace()
        for h, r in zip(run[:2], run[3:], strict=True):
            h.update(length=1, output_sha256=hashlib.sha256(b"[1]").hexdigest())
            r.update(out=[1], generated=1, steps=r["steps"][:1], decode_s=0, accepted=0, proposed=0)
        result = self.compare(run, run)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(json.loads(result.stdout)[0]["decode_ids_s"])

    def test_draw_before_replacement_is_required(self):
        run = trace()
        run[-1]["steps"][-1][0] = 123456
        result = self.compare(trace(), trace(), run)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("different target draw at turn 1, position 2", result.stderr)
        self.assertNotIn("123456", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_reject_unmatched_or_incomplete_inputs(self):
        for change in (
            lambda r: r[1].update(sha256="b" * 64),
            lambda r: r[0]["sampling"].update(seed=1),
            lambda r: r[-1].update(reused=9),
            lambda r: r[-1].update(out=[1, 2, 4]),
            lambda r: r[-1]["steps"].pop(),
            lambda r: r[0].pop("output_sha256"),
            lambda r: r[-1].update(turn=0),
            lambda r: r[-1].update(decode_s=float("nan")),
            lambda r: r[-1].update(accepted=2),
            lambda r: r.pop(),
            lambda r: r.insert(0, {"private": "hidden"}),
        ):
            with self.subTest(change=change):
                bad = trace()
                change(bad)
                result = self.compare(trace(), bad)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("hidden", result.stderr)


if __name__ == "__main__":
    unittest.main()
