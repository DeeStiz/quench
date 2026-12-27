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
        self.assertEqual(a["blocks"], 4)
        self.assertEqual(b["blocks"], 2)
        self.assertEqual(a["ids_per_block"], 1)
        self.assertEqual(b["ids_per_block"], 2)
        self.assertEqual(b["ms_per_block"], 1000)
        self.assertEqual(a["by_width"]["1"]["blocks"], 4)
        self.assertEqual(b["by_width"]["2"]["blocks"], 2)

    def test_one_id_has_no_decode_rate(self):
        run = trace()
        for h, r in zip(run[:2], run[3:], strict=True):
            h.update(length=1, output_sha256=hashlib.sha256(b"[1]").hexdigest())
            r.update(out=[1], generated=1, steps=r["steps"][:1], decode_s=0, accepted=0, proposed=0)
        result = self.compare(run, run)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)[0]
        for k in ("decode_ids_s", "ids_per_block", "ms_per_block"):
            self.assertIsNone(row[k])
        self.assertEqual(row["blocks"], 0)
        self.assertEqual(row["by_width"], {})

    def test_mix_of_rejected_and_accepted_blocks(self):
        run = trace()
        ids = [1, 2, 3, 4, 5, 6]
        run[0].update(length=len(ids), output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        # Reject the first guess of a three-row block, accept the only
        # guess in the next block, then decode two IDs one at a time.
        run[3].update(generated=len(ids), out=ids, accepted=1, proposed=3,
                      steps=[[1, 0, 0, 1], [2, 2, 0, 1.1], [3, 3, 0, 1.2],
                             [4, 3, 1, 1.25], [5, 3, 1, 1.4], [6, 3, 1, 1.5]])
        result = self.compare(run, run)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)[0]
        self.assertEqual(row["blocks"], 5)
        self.assertEqual(row["ids_per_block"], 7 / 5)
        self.assertEqual(row["ms_per_block"], 400)
        width = row["by_width"]
        self.assertEqual(set(width), {"1", "2", "3"})
        self.assertEqual([width[k]["blocks"] for k in ("1", "2", "3")], [2, 2, 1])
        self.assertEqual([width[k]["accepted"] for k in ("1", "2", "3")], [0, 2, 0])
        self.assertAlmostEqual(width["2"]["interval_s"], 0.65)

        # An unused draft from the three-row block cannot be accepted later.
        run[3]["steps"][4][2] = run[3]["steps"][5][2] = run[3]["accepted"] = 2
        result = self.compare(run, run)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("position 4", result.stderr)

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
