"""Offline pooled grading and provenance checks, with a simulated Lean checker."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import lean_bench as bench
import lean_grade


class LeanGrade(unittest.TestCase):
    def setUp(self):
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=build)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.tasks = self.base / "tasks.json"
        self.cases = [dict(id=k, category="easy", prompt=k, full_name=k, prefix="theorem")
                      for k in ("a", "b", "c", "d")]
        self.tasks.write_text(json.dumps(self.cases))
        fake = patch.object(bench.lean_check, "check_many", side_effect=self.check)
        self.checker = fake.start()
        self.addCleanup(fake.stop)

    def check(self, tasks, candidates, **kwargs):
        return [dict(error=False, passed=c == "rfl", elapsed_s=2., diagnostic=c)
                for c in candidates]

    def raw(self, name, retry=False):
        raw = self.base / name / "raw.jsonl"
        raw.parent.mkdir()
        plan = bench.digest([t["id"] for t in self.cases])
        with raw.open("x") as f:
            for task in self.cases:
                key = task["id"]
                a = dict(candidate="rfl", finish_reason="stop", status="ungraded", checker_s=None,
                         usage=dict(prompt_tokens=15, completion_tokens=2), generation_id=name,
                         footprint_bytes=None, request_s=3. if retry else 1.)
                attempts = [a]
                if retry:
                    if key == "a":
                        attempts.insert(0, dict(a, status="fail", diagnostic="old", checker_s=5.,
                                                candidate="bad", generation_id="earlier"))
                    elif key == "b":
                        a["finish_reason"] = "length"
                        attempts.insert(0, dict(a, status="fail", diagnostic="old", checker_s=0.))
                    elif key == "c":
                        a.update(candidate="bad")
                        attempts.insert(0, dict(a, status="fail", diagnostic="old", checker_s=1.))
                    else:
                        a.update(status="pass", diagnostic="already passed", checker_s=4.)
                row = dict(id=key, category="easy", source=None, plan_sha256=plan, task_count=4,
                           task_sha256=bench.digest([bench.SYSTEM, task]), settings={}, model=name,
                           active=dict(id=name), attempts=attempts, attempt_limit=2 if retry else 1)
                print(json.dumps(bench.finish(row)), file=f)
        return raw

    def cli(self, *args, code=0):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            actual = lean_grade.main([str(self.tasks), *map(str, args)])
            self.assertEqual(actual, code, err.getvalue())

    def test_pool(self):
        left, right = self.raw("left"), self.raw("right", retry=True)
        self.cli(left, right, "--output-name", "checked.jsonl", "--lean", "bin/lean",
                 "--lean-path", "libs", "--check-timeout", "42")
        self.checker.assert_called_once()
        call = self.checker.call_args
        self.assertEqual([t["id"] for t in call.args[0]], ["a", "b", "c", "d", "c"])
        self.assertEqual(call.kwargs, dict(lean="bin/lean", lean_path="libs", timeout=42.))
        x, y = [[json.loads(line) for line in p.with_name("checked.jsonl").read_text().splitlines()]
                for p in (left, right)]
        self.assertEqual(x[0]["attempts"][0]["checker_copies"], 2)
        self.assertEqual(x[0]["checker_s"], 1.)
        self.assertEqual(y[0]["checker_s"], 6.)
        self.assertEqual(y[0]["request_s"], 6.)
        self.assertEqual(y[0]["attempts"][0]["diagnostic"], "old")
        self.assertEqual(y[0]["attempts"][-1]["generation_id"], "right")
        self.assertEqual([r["passed"] for r in y], [True, False, False, True])
        self.assertEqual(y[1]["attempts"][-1]["checker_copies"], 1)
        self.assertEqual(y[3]["checker_s"], 4.)
        self.assertNotIn("checker_copies", y[3]["attempts"][0])

    def test_reject_aliases_and_errors_before_writing(self):
        left, right = self.raw("left"), self.raw("right")
        out = left.with_name("pooled.jsonl")
        self.cli(left, self.base / "missing", code=3)
        self.cli(left, "--output-name", "../outside", code=3)
        self.cli(left, "--output-name", left.name, code=3)
        alias = self.base / "alias"
        alias.symlink_to(left)
        self.cli(left, alias, code=3)
        same = left.with_name("second.jsonl")
        same.write_bytes(right.read_bytes())
        self.cli(left, same, code=3)
        right.with_name("pooled.jsonl").write_text("keep")
        self.cli(left, right, code=3)
        self.assertEqual(right.with_name("pooled.jsonl").read_text(), "keep")
        self.checker.assert_not_called()
        self.checker.side_effect = None
        self.checker.return_value = [dict(error=True, passed=False, diagnostic="offline", elapsed_s=1.)] * 4
        self.cli(left, code=3)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
