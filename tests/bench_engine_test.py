"""Model-free checks for paired fixed-token timing and output comparisons."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_engine as bench


def result(engine, rate=100, ids=(7, 8), **updates):
    row = dict(generated_ids=list(ids), mtp_depth=0, decode_tokens_s=rate, first_id_s=0.05,
               thermal=[0, 0], peak_process_bytes=2**30, normal_pressure=True,
               host_swapout_delta=0, memory_window_valid=True, footprint_limit_bytes=28 << 30)
    if engine == "quench":
        row.update(prompt_ids=4, prefill_chunks=2, chunk=4)
    else:
        row.update(input_ids=[1, 2, 3, 4], prefill_rows=[3, 1], chunk=2048)
    return row | updates


class BenchTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name)
        prompt = path / "prompt.ids"
        prompt.write_text("[1, 2, 3, 4]")
        self.dest = path / "out"
        self.argv = ["bench_engine", "model", str(self.dest), "--prompt", str(prompt),
                     "--mode", "plain", "--tokens", "2", "--pairs", "1",
                     "--omlx-python", "opy", "--omlx-pythonpath", "wheel"]

    def run_case(self, answers, *args):
        with (patch.object(sys, "argv", self.argv + list(args)), contextlib.redirect_stdout(io.StringIO()),
              patch.object(bench, "run", side_effect=answers) as run):
            bench.main()
        self.commands = [call.args[0] for call in run.call_args_list]
        return json.loads((self.dest / "summary.json").read_text())[0]

    def test_reserve_last_and_check_each_pair(self):
        q, o = result("quench"), result("omlx")
        row = self.run_case([q, o, o | {"generated_ids": [7, 9]}, q], "--pairs", "2")
        self.assertEqual([Path(cmd[0]).name for cmd in self.commands],
                         ["quench-generate", "opy", "opy", "quench-generate"])
        for cmd in self.commands:
            self.assertIn("--ids-stdin", cmd)
            self.assertNotIn("--ids", cmd)
        for cmd in self.commands[::3]:
            self.assertIn("--omlx-prefill-schedule", cmd)
            self.assertIn("--no-autotune", cmd)
            self.assertEqual(cmd[cmd.index("--kv-cache") + 1], "bf16")
            self.assertEqual(cmd[cmd.index("--mtp") + 1], "0")
        self.assertEqual(row["prefill_rows"], [3, 1])
        self.assertEqual(row["first_differences"], [None, 1])
        self.assertEqual(row["first_difference"], 1)
        self.assertEqual(row["omlx"]["distinct_outputs"], 2)

    def test_discard_both_timings_for_a_bad_window(self):
        row = self.run_case([result("quench", 160), result("omlx", 95),
                             result("omlx", 120, thermal=[0, 1]), result("quench", 400),
                             result("quench", 410, host_swapout_delta=1), result("omlx", 130)], "--pairs", "3")
        self.assertEqual(row["pair_eligible"], [True, False, False])
        self.assertEqual(row["quench"]["eligible"], [True, True, False])
        self.assertEqual(row["quench"]["decode_tokens_s"], 160)
        self.assertEqual(row["omlx"]["decode_tokens_s"], 95)
        self.assertEqual(row["quench"]["runs"], [160, 400, 410])

    def test_invalid_memory_has_no_median(self):
        row = self.run_case([result("quench", memory_window_valid=False), result("omlx")])
        for engine in ("quench", "omlx"):
            self.assertIsNone(row[engine]["decode_tokens_s"])
            self.assertIsNone(row[engine]["first_id_s"])

    def test_each_process_needs_valid_footprint_evidence_under_its_own_ceiling(self):
        for limit, peak, ok in ((64 << 30, 32 << 30, True), (8 << 30, (8 << 30) + 1, False),
                                (None, 1, False), (float("inf"), 1, False), (1, True, False)):
            with self.subTest(limit=limit, peak=peak):
                row = result("omlx", footprint_limit_bytes=limit, peak_process_bytes=peak)
                bench.validate("omlx", row, [1, 2, 3, 4], [3, 1], 0, 2048, 2)
                self.assertEqual(row["eligible"], ok)

    def test_one_token_is_latency_only(self):
        row = self.run_case([result("quench", None, [7])], "--engines", "quench", "--tokens", "1")
        self.assertEqual(row["quench"]["first_id_s"], 0.05)
        self.assertIsNone(row["quench"]["decode_tokens_s"])
        self.assertEqual(row["quench"]["runs"], [None])

    def test_reject_different_schedule(self):
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.run_case([result("quench", prefill_chunks=1), result("omlx")])

    def test_reject_incomplete_output(self):
        with self.assertRaisesRegex(ValueError, "output"):
            self.run_case([result("quench"), result("omlx", ids=[7])])

    def test_sample_native_pressure_between_endpoints(self):
        log = self.dest.with_suffix(".log")
        child = MagicMock()

        def launch(*args, **kwargs):
            self.assertEqual(json.load(kwargs['stdin']), [248001] * 90000)
            print(json.dumps(result("quench")), file=kwargs["stdout"])
            return child

        with (patch.object(bench, "wait_for_idle_memory"),
              patch.object(bench, "limit_bytes", return_value=16 << 30),
              patch.object(bench, "host_state", side_effect=[(1, 7), (2, 7), (1, 8)]),
              patch.object(bench.subprocess, "Popen", side_effect=launch)):
            process = child.__enter__.return_value
            process.wait.side_effect = [subprocess.TimeoutExpired("quench", 0.5), 0]
            process.returncode = 0
            row = bench.run(["quench-generate"], log, [248001] * 90000, native=True)
        self.assertEqual(row["footprint_limit_bytes"], 16 << 30)
        self.assertFalse(row["normal_pressure"])
        self.assertEqual(row["host_swapout_delta"], 1)


if __name__ == "__main__":
    unittest.main()
