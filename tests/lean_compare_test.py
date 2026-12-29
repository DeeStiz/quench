"""Synthetic paired Lean grades, no server or Lean installation."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import lean_compare as lc


def rows(seconds, order=1):
    plan = hashlib.sha256(json.dumps(list(map(str, range(40)))).encode()).hexdigest()
    return {str(i): dict(id=str(i), source=f"File{i}.lean#L1-L2", task_sha256=str(i),
                         category="easy", passed=True, first_pass=True, status="pass",
                         request_s=seconds, checker_s=0.25, completion_tokens=3,
                         attempts=[dict(output_ids=[1, 2, 3], prompt_hash="abc",
                                        usage=dict(completion_tokens=3), engine=dict(chunk=2048),
                                        generation_id=str(order), started_ns=order*1000+i,
                                        ended_ns=order*1000+i+1)], attempt_limit=1,
                         active=dict(context_length=8192, quench=dict(architecture="qwen4", kv_cache="bf16")),
                         plan_sha256=plan, task_count=40, model="model", settings={"seed": 9}) for i in range(40)}


class CompareTest(unittest.TestCase):
    def test_holdout(self):
        a, b = rows(2), rows(1, 2)
        self.assertEqual(lc.compare([(a, b)])["overall"]["choice"], "baseline")
        out = lc.compare([(a, b), (rows(2, 4), rows(1, 3))], exact=True)
        self.assertEqual(out["by_category"]["easy"]["choice"], "candidate")
        for repeat in [(a, b), (rows(2, 3), rows(1, 4))]:
            self.assertEqual(lc.compare([(a, b), repeat])["overall"]["choice"], "baseline")
        key = next(k for k, v in a.items() if not lc.calibration_source(v))
        self.assertFalse(lc.calibration_source(dict(a[key], source=f"File{key}.lean#L99")))
        b[key].update(first_pass=False, passed=False, status="fail")
        report = lc.compare([(a, b), (rows(2, 4), rows(1, 3))])
        self.assertEqual(report["runs"][0]["lost"], [key])
        self.assertEqual(report["overall"]["choice"], "baseline")
        self.assertAlmostEqual(report["runs"][0]["candidate"]["seconds_per_success"], 50/39)

    def test_split_generation(self):
        a, b = rows(2), rows(1, 2)
        b["1"]["attempts"][0]["generation_id"] = "resumed"
        report = lc.compare([(a, b), (rows(2, 4), rows(1, 3))])
        self.assertEqual(report["overall"]["choice"], "baseline")
        self.assertIn("split generation", report["overall"]["reason"])

    def test_effective_draft_cap(self):
        a, b = rows(2), rows(1, 2)
        for run, cap in ((a, 8), (b, 16)):
            for row in run.values():
                row["attempts"][0]["engine"].update(draft="dflash2", draft_rows=0)
                row["active"]["quench"]["dflash_max_rows"] = cap
        with self.assertRaises(ValueError):
            lc.compare([(a, b)])
        lc.compare([(a, b)], ["dflash_max_rows"])

    def test_reasoning_defaults(self):
        a, b = rows(2), rows(1, 2)
        for run, effort in ((a, "high"), (b, "low")):
            for row in run.values():
                row["active"]["quench"]["thinking"] = dict(default=effort)
        with self.assertRaises(ValueError):
            lc.compare([(a, b)])
        lc.compare([(a, b)], ["default_effort"])
        for row in b.values():
            row["active"]["quench"]["reasoning_budget"] = 32
        with self.assertRaises(ValueError):
            lc.compare([(a, b)], ["default_effort"])
        out = lc.compare([(a, b)], ["default_effort", "default_budget"])
        self.assertEqual([(s["default_effort"], s["default_budget"]) for s in out["settings"]],
                         [("high", None), ("low", 32)])

    def test_parity(self):
        a, b = rows(2), rows(1, 2)
        b["1"]["attempts"][0]["output_ids"].pop()
        del b["3"]["attempts"][0]["output_ids"]
        b["2"]["attempts"][0]["prompt_hash"] = "changed"
        out = lc.compare([(a, b), (rows(2, 4), rows(1, 3))], exact=True)
        self.assertEqual(out["runs"][0]["changed_ids"], ["2"])
        self.assertEqual(out["runs"][0]["missing_ids"], ["1", "3"])
        self.assertEqual(out["overall"]["choice"], "baseline")

    def test_inputs(self):
        a = rows(2)
        b = copy.deepcopy(a)
        for row in b.values():
            row["attempts"][0]["engine"]["chunk"] = 512
        with self.assertRaises(ValueError):
            lc.compare([(a, b)])
        lc.compare([(a, b)], ["chunk"])
        with self.assertRaises(ValueError):
            lc.compare([(a, b)], ["chunk", "kv_cache"])
        b["2"]["task_sha256"] = "bad"
        with self.assertRaises(ValueError):
            lc.compare([(a, b)], ["chunk"])
        del b["2"]
        with self.assertRaises(ValueError):
            lc.compare([(a, b)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run"
            for item in [dict(a["0"], status="ungraded"), dict(a["0"], status="error"),
                         dict(a["0"], request_s=-1), dict(a["0"], attempt_limit=2,
                                                          first_pass=False)]:
                path.write_text(json.dumps(dict(item, task_count=1)))
                with self.assertRaises(ValueError):
                    lc.load(path)
            text = "\n".join(map(json.dumps, a.values()))
            path.write_text(text)
            self.assertEqual(lc.load(path), a)
            for bad in [text+"\n"+text, text.splitlines()[0], ""]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    lc.load(path)


if __name__ == "__main__":
    unittest.main()
