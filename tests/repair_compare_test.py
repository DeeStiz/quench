"""Model-free checks for the offline paired repair comparison."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import repair_compare as compare


class RepairComparison(unittest.TestCase):
    def setUp(self):
        (ROOT / "build").mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=ROOT / "build")
        self.addCleanup(temp.cleanup)
        self.paths = [Path(temp.name) / name for name in ("A1", "B1", "A2", "B2")]
        self.runs = []
        for i, seconds in enumerate((8, 9, 12, 12)):
            rows = [dict(case=name, split=task.split, passed=True, error=None,
                         tokens=10+i, wall_s=seconds/4) for name, task in compare.TASKS.items()]
            self.runs.append(dict(suite="a"*64, rows=rows, engine="quench",
                                  settings=dict(model="model", temperature=0, max_tokens=384)))

    def cli(self, status, *flags, runs=None, paths=None):
        for path, report in zip(self.paths, runs or self.runs):
            path.write_text(json.dumps(report))
        output, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            result = compare.main([*flags, *map(str, paths or self.paths)])
        self.assertEqual(result, status, output.getvalue() + error.getvalue())
        if status == 2:
            self.assertTrue(error.getvalue())
            self.assertFalse(output.getvalue())
            return
        return json.loads(output.getvalue())

    def test_wall_limit_uses_both_pairs_and_counts_misses(self):
        for run in self.runs:
            run["rows"][0]["passed"] = False
        report = self.cli(0)  # 21 versus 20 seconds, exactly 5%.
        self.assertEqual(report["A"]["successes"], 6)
        self.assertEqual(report["A"]["seconds_per_success"], 20 / 6)
        self.assertEqual(report["A"]["output_tokens"], 88)
        self.assertEqual(report["B"]["output_tokens"], 96)
        self.runs[1]["rows"][1]["wall_s"] += .01
        self.assertTrue(self.cli(1)["wall_regression"])
        self.runs[1]["rows"][0]["passed"] = True
        self.assertFalse(self.cli(0)["wall_regression"])

    def test_gains_never_mask_a_lost_task(self):
        self.runs[0]["rows"][0]["passed"] = False
        self.runs[3]["rows"][0]["passed"] = False
        report = self.cli(1)
        self.assertEqual(report["pairs"], [dict(pair=1, new=["cartons"], lost=[]),
                                           dict(pair=2, new=[], lost=["cartons"])])
        self.assertFalse(report["wall_regression"])
        for run in self.runs:
            for row in run["rows"]:
                row["passed"] = False
        self.assertIsNone(self.cli(0)["B"]["seconds_per_success"])

    def test_reference_is_descriptive_only(self):
        for run in self.runs:
            run["prefix_sha256"] = "b"*64
        for run in self.runs[1::2]:
            run["settings"]["model"] = "competitor-alias"
            run["rows"][0]["passed"] = False
        self.cli(2)
        report = self.cli(0, "--reference")
        self.assertNotIn("regression", report)
        self.assertNotIn("wall_regression", report)
        self.assertEqual(report["pairs"][1]["lost"], ["cartons"])
        self.runs[3]["settings"]["model"] = "changed"
        self.cli(2, "--reference")
        for run in self.runs[1::2]:
            run["settings"].update(model="other", max_tokens=512)
        self.cli(2, "--reference")

    def test_incomparable_or_malformed_runs(self):
        for change in (dict(suite="c"*64), dict(suite="bad"), dict(prefix_sha256="d"*64),
                       dict(prefix_sha256=None), dict(rows=self.runs[0]["rows"][:3])):
            bad = copy.deepcopy(self.runs)
            bad[-1].update(change)
            self.cli(2, "--reference", runs=bad)
        for change in (dict(case="overlap"), dict(split="heldout"), dict(error="timeout"),
                       dict(wall_s=float("inf")), dict(wall_s=float("nan")), dict(wall_s=0),
                       dict(passed=1), dict(tokens=None), dict(tokens=-1), dict(tokens=False)):
            with self.subTest(change=change):
                bad = copy.deepcopy(self.runs)
                bad[1]["rows"][0].update(change)
                self.cli(2, runs=bad)

    def test_reused_run_and_renamed_copy(self):
        self.cli(2, paths=self.paths[:2] * 2)
        self.runs[2] = dict(self.runs[0], engine="relabeled")
        self.cli(2, "--reference")


if __name__ == "__main__":
    unittest.main()
