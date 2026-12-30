"""Exercise plan selection, isolation and private profile storage without Metal or a server."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import calibrate_coding as coding


def trial(index, seconds, passed=4):
    return dict(index=index, wall_s=seconds, successes=passed, valid=True, peak_bytes=900 + index,
                output_tokens=120 + index)


class Calibration(unittest.TestCase):
    def setUp(self):
        (ROOT / "build").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "build")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.profile = self.root / "private/coding.json"
        self.model = str(self.root / "model's folder")
        self.draft = str(self.root / "assistant")
        self.report = self.root / "report.json"
        self.suite = coding.repair.suite_id()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, QUENCH_CODING_PROFILES=str(self.profile)))

    def planner(self, cmd, **kwargs):
        self.assertEqual(cmd[:8], ["build/quench", "optimize", self.model, "--workload", "coding",
                                  "--capacity", "8192", "--calibration-plan"])
        draft = cmd[cmd.index("--dflash") + 1] if "--dflash" in cmd else ""
        rows = int(cmd[cmd.index("--dflash-max-rows") + 1]) if "--dflash-max-rows" in cmd else 0
        plan = dict(model=self.model, capacity=8192, draft=draft, rows=rows, suite=self.suite,
                    reasoning=cmd[cmd.index("--reasoning-budget") + 1], opaque="native-fingerprint")
        return json.dumps(dict(plan=plan, argv=["quench-server", self.model, *cmd[8:]]))

    def cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return coding.main([self.model, *args])

    @patch.object(coding, "isolated")
    @patch.object(coding, "measure")
    def test_plans_and_paired_measurements(self, measure, isolated):
        with patch.object(coding.subprocess, "check_output", side_effect=self.planner):
            self.assertEqual(self.cli("--dry-run", "--dflash", self.draft, "--report", str(self.report)), 0)
            self.assertEqual(len(json.loads(self.report.read_text())["plans"]), 4)
            self.assertFalse(self.profile.exists())
            measure.assert_not_called()
            isolated.assert_not_called()
            timings = [10, 11, 8, 6, 6, 8, 11, 10]
            measure.side_effect = [dict(valid=True, wall_s=s, successes=4, peak_bytes=100+s,
                                        output_tokens=200+s) for s in timings]
            with patch.object(coding.time, "sleep") as wait:
                self.assertEqual(self.cli("--dflash", self.draft, "--dflash-max-rows", "4", "--cooldown", "5"), 0)
                self.assertEqual([c.args[0] for c in wait.call_args_list], [5] * 7)
        arms = [call.args[0]["plan"] for call in measure.call_args_list]
        self.assertEqual(arms[:4], arms[4:][::-1])
        self.assertEqual([(a["draft"], a["reasoning"]) for a in arms[:4]],
                         [(d, r) for d in ["", self.draft] for r in ["unlimited", "auto"]])
        self.assertEqual(arms[3]["rows"], 4)
        self.assertEqual(self.profile.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(self.profile.read_text()), dict(version=1, profiles=[
            dict(plan=arms[3], trials=2, successes=8, seconds_per_success=1.5,
                 peak_bytes=106, output_tokens=412)]))
        self.assertGreaterEqual(isolated.call_count, 9)

    def test_fixed_assistant_still_compares_both_reasoning_modes(self):
        with patch.object(coding.subprocess, "check_output", side_effect=self.planner):
            self.assertEqual(self.cli("--dry-run", "--dflash", self.draft, "--require-draft",
                                      "--report", str(self.report)), 0)
        plans = [item["plan"] for item in json.loads(self.report.read_text())["plans"]]
        self.assertEqual([(p["draft"], p["reasoning"]) for p in plans],
                         [(self.draft, "unlimited"), (self.draft, "auto")])

    def test_native_profile_pins_the_grader(self):
        header = (ROOT / "src/coding_profile.h").read_text()
        self.assertIn(f'#define QD_REPAIR_SUITE "{coding.repair.suite_id()}"', header)

    def test_quality_before_speed_and_both_directions(self):
        items = [{"plan": "native"}, {"plan": "short"}]
        def winner(b, s):
            result = coding.choose(items, [b[0], s[0], s[1], b[1]])
            return result and result["plan"]
        base = [trial(0, 100), trial(0, 100)]
        faster = [trial(1, 80), trial(1, 97)]
        self.assertEqual(winner(base, faster), "short")
        self.assertEqual(winner(base, [trial(1, 80), trial(1, 98)]), "native")
        self.assertEqual(winner(base, [trial(1, 8, 3), trial(1, 9)]), "native")
        self.assertEqual(winner(base, [trial(1, 8), dict(trial(1, 9), valid=False)]), "native")
        miss = [trial(0, 1, 3), trial(0, 1)]
        self.assertEqual(winner(miss, faster), "short")
        self.assertIsNone(winner(miss, [trial(1, 7), trial(1, 8, 3)]))
        with self.assertRaises(RuntimeError):
            winner([dict(base[0], valid=False), base[1]], faster)

    def test_retest_and_scope_limit(self):
        def entry(i):
            return dict(plan=dict(model=self.model, capacity=i))
        existing = [entry(i) for i in range(128)]
        existing[100]["plan"]["model"] = "other"
        self.profile.parent.mkdir()
        self.profile.write_text(json.dumps(dict(version=1, profiles=existing)))
        coding.save(self.profile, entry(128)["plan"], entry(128))
        data = json.loads(self.profile.read_text())
        self.assertEqual(data["profiles"], existing[1:] + [entry(128)])
        coding.save(self.profile, entry(128)["plan"], None)
        self.assertEqual(json.loads(self.profile.read_text())["profiles"], existing[1:])
        with patch.object(os, "replace", side_effect=OSError("disk")), self.assertRaises(OSError):
            coding.save(self.profile, entry(2)["plan"], None)
        self.assertEqual(list(self.profile.parent.iterdir()), [self.profile])
        self.assertEqual(json.loads(self.profile.read_text())["profiles"], existing[1:])

    @patch.object(coding, "isolated")
    @patch.object(coding, "measure", return_value=dict(valid=True, wall_s=100, successes=4))
    def test_changed_plans_never_publish(self, measure, guard):
        def changed(cmd, **kwargs):
            item = json.loads(self.planner(cmd))
            if measure.called:
                item["plan"]["opaque"] = "changed"
            return json.dumps(item)
        with patch.object(coding.subprocess, "check_output", side_effect=changed):
            self.assertEqual(self.cli(), 2)
            self.assertEqual(measure.call_count, 4)
            self.assertFalse(self.profile.exists())
            self.suite = "obsolete"
            self.assertEqual(self.cli("--dry-run"), 2)

    def test_idle_mac_never_bypasses_router(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(coding.bench, "isolated") as guard, \
                patch.object(coding.shutil, "which", return_value=None) as which, \
                patch.object(Path, "exists", return_value=False), patch.object(coding.subprocess, "run") as check:
            check.return_value.returncode = 1
            coding.isolated(True)
            guard.assert_not_called()
            for code in (0, 2):
                check.return_value.returncode = code
                with self.assertRaises(RuntimeError):
                    coding.isolated(True)
            coding.isolated(False)
            with patch.dict(os.environ, QUENCH_SLOT="exclusive"):
                coding.isolated(True)
            which.return_value = "quench-build"
            coding.isolated(True)
            self.assertEqual(guard.call_count, 3)

    @patch.object(coding, "MemoryProbe")
    @patch.object(coding, "http_send")
    @patch.object(coding, "active_model")
    @patch.object(coding.subprocess, "Popen")
    @patch.object(coding.repair, "run_task")
    def test_measured_server(self, task, launch, active, post, probe):
        item = dict(plan=dict(capacity=8192, draft="", rows=0), argv=["quench-server", self.model])
        meta = dict(capabilities=["tools"], draft_mode="copy", thinking={"default": "low"},
                    kv_cache="bf16", prefill="bf16")
        active.return_value = dict(id="from-catalog", context_length=8192, quench=meta)
        launch.return_value.poll.return_value = None
        meter = probe.return_value.__enter__.return_value
        meter.report.return_value = dict(normal_pressure=True, memory_window_valid=True, host_swapout_delta=0)
        meter.peak = 512
        post.return_value.return_value = b'{"choices":[{}]}'
        task.side_effect = lambda name, options, send: dict(case=name, error=None, wall_s=1., passed=True,
                                                           turns=["private"], tokens=9)
        with patch.object(coding.bench, "thermal", side_effect=[0, 0, 0, 1, 0, 0]):
            measured = coding.measure(item, time.monotonic()+60)
            self.assertTrue(measured["valid"])
            self.assertEqual([r["case"] for r in measured["cases"]], list(coding.repair.TASKS))
            self.assertNotIn("private", json.dumps(measured))
            self.assertEqual(task.call_args.args[1], dict(model="from-catalog", temperature=0, max_tokens=384))
            self.assertEqual(launch.call_args.args[0][:-1], item["argv"] + ["--port"])
            self.assertFalse(coding.measure(item, time.monotonic()+60)["valid"])
            meter.report.return_value["host_swapout_delta"] = 1
            self.assertFalse(coding.measure(item, time.monotonic()+60)["valid"])
        self.assertEqual(launch.return_value.terminate.call_count, 3)


if __name__ == "__main__":
    unittest.main()
