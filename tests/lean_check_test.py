"""Offline checker contract. QUENCH_TEST_LEAN opts into native sandbox checks."""

import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import lean_check as checker


TASK = {"prefix": "theorem q_test : True := by\n", "full_name": "q_test"}


class ProofChecker(unittest.TestCase):
    def test_normalize(self):
        for text in ["by trivial", "  trivial ", "by\n  trivial", "```lean4\ntrivial\n```"]:
            self.assertEqual(checker._tactics(text), "  trivial")
        self.assertEqual(checker._tactics("constructor\n· trivial\n· exact h'"),
                         "  constructor\n  · trivial\n  · exact h'")

    def test_reject(self):
        proofs = ["\n", "sorry", "all_goals admit", "exact sorryAx _ false", "run_tac skip",
                  "native_decide", "decide +native", 'exact "quoted"', "set_option maxHeartbeats 0",
                  "trivial\x00", "x" * 17000]
        with patch.object(checker, "_verify") as verify:
            checks = checker.check_many([TASK] * len(proofs), proofs)
        verify.assert_not_called()
        self.assertTrue(all(not c["passed"] and not c["error"] and c["diagnostic"] for c in checks))
        with self.assertRaises(ValueError):
            checker.check_many([TASK], [])

    @patch.object(checker, "_command", return_value=["sandbox"])
    @patch.object(checker.subprocess, "run")
    def test_batch(self, run, cmd):
        run.return_value = SimpleNamespace(returncode=0, stdout=b'QCHECK[0,null]\nQCHECK[2,"wrong type"]\n')
        with patch.dict(os.environ, {"TEST_PRIVATE": "not for Lean"}):
            rows = checker.check_many([TASK] * 3, ["by trivial", "sorry", "exact True"], lean_path="")
        self.assertEqual([c["passed"] for c in rows], [True, False, False])
        self.assertEqual(rows[-1]["diagnostic"], "wrong type")
        self.assertFalse(any(c["error"] for c in rows))
        run.assert_called_once()
        self.assertNotIn("TEST_PRIVATE", run.call_args.kwargs["env"])
        self.assertIn(b"quenchAnswer", run.call_args.kwargs["input"])
        self.assertNotIn(b"sorry", run.call_args.kwargs["input"])

    @patch.object(checker, "_command", return_value=["sandbox"])
    @patch.object(checker.subprocess, "run")
    def test_checker_errors(self, run, cmd):
        for rc, output in [(1, b"QCHECK[0,null]"), (0, b""), (0, b"QCHECK[0,null]\nQCHECK[0,null]"),
                           (0, b"QCHECK[2,null]"), (0, b"QCHECK[0,false]"), (0, b"QCHECK{")]:
            run.return_value = SimpleNamespace(returncode=rc, stdout=output)
            row, = checker.check_many([TASK], ["trivial"], lean_path="")
            self.assertTrue(row["error"])
            self.assertFalse(row["passed"])
        for exc in [FileNotFoundError("no sandbox"), subprocess.TimeoutExpired("Lean", 5)]:
            run.side_effect = exc
            row, = checker.check_many([TASK], ["trivial"], lean_path="")
            self.assertTrue(row["error"])

    def test_reference_controls(self):
        task = dict(TASK, id="repair-01", category="repair", reference="trivial", broken="skip")
        good = dict(passed=True, error=False, diagnostic="", elapsed_s=0.1)
        bad = dict(good, passed=False, diagnostic="unsolved goals")
        for rows, expected in [([good, bad], 0), ([bad, bad], 1), ([good, good], 1),
                               ([good, dict(bad, error=True)], 3)]:
            with patch.object(sys, "argv", ["check", "tasks.json"]), \
                    patch.object(Path, "read_text", return_value=json.dumps([task])), \
                    patch.object(checker, "check_many", return_value=rows) as check, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(checker.main(), expected)
                self.assertEqual(check.call_args.args[1], ["trivial", "skip"])

    @unittest.skipUnless(os.environ.get("QUENCH_TEST_LEAN"), "native Lean 4.34.1 not selected")
    def test_real_lean(self):
        # The trusted prelude must see neither our environment nor this checkout.
        prelude = ("run_cmd do\n"
                   "  if (← IO.getEnv \"QUENCH_TEST_LEAN\").isSome then throwError \"inherited env\"\n"
                   f"  if (← System.FilePath.pathExists {checker._quote(str(Path(__file__).resolve()))}) "
                   "then throwError \"checkout exposed\"\n")
        isolated = dict(TASK, prefix=prelude + TASK["prefix"])
        answers = ["trivial", "exact True.intro", "exact False", "trivial\n#eval 42",
                   "trivial\nend", "skip", "exact q_test", "exact helper"]
        hidden = dict(TASK, prefix="axiom helper : True\n" + TASK["prefix"])
        rows = checker.check_many([isolated] + [TASK] * (len(answers) - 2) + [hidden], answers,
                                  lean=os.environ["QUENCH_TEST_LEAN"], lean_path="")
        self.assertFalse(any(r["error"] for r in rows), rows)
        self.assertEqual([r["passed"] for r in rows], [True, True] + [False] * 6, rows)
        self.assertIn("forbidden axiom", rows[-1]["diagnostic"])


if __name__ == "__main__":
    unittest.main()
