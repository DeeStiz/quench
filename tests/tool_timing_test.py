"""Check the stream boundary and acceptance conditions on the 64K timing client."""

import hashlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import measure_tool
import memory_probe


def sse(*events):
    return io.BytesIO(
        b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        + b"data: [DONE]\n\n"
    )


def fragment(**function):
    return {
        "choices": [{"delta": {"tool_calls": [{"index": 0, "function": function}]}}]
    }


class MemoryLimitTest(unittest.TestCase):
    def stats(self, anon=1, compressed=0, purgeable=0):
        return (f"Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                f"Anonymous pages: {anon << 16}.\n"
                f"Pages occupied by compressor: {compressed << 16}.\n"
                f"Pages purgeable: {purgeable << 16}.\n"
                "Swapouts: 12.\n")

    def limit(self, gib, stats, footprint=0):
        with patch("memory_probe.subprocess.check_output", side_effect=[str(gib << 30), stats]):
            return memory_probe.limit_bytes(footprint)

    def test_footprint_limit_tracks_ram_and_preserves_the_48_gib_guard(self):
        self.assertEqual(self.limit(48, self.stats()), 28 << 30)
        for gib in (8, 16, 32, 64, 128):
            with self.subTest(gib=gib):
                self.assertEqual(self.limit(gib, self.stats()), (gib << 30) * 7 // 12)

    def test_account_for_other_apps_but_do_not_count_the_server_twice(self):
        stats = self.stats(anon=22, compressed=4, purgeable=1)
        self.assertEqual(self.limit(48, stats), 17 << 30)
        self.assertEqual(self.limit(48, stats, 4 << 30), 21 << 30)
        self.assertEqual(self.limit(48, stats, 22 << 30), 28 << 30)
        self.assertEqual(self.limit(128, self.stats(66)), 46 << 30)

    def test_unavailable_or_invalid_measurements_fail_closed(self):
        for gib, stats in ((0, self.stats()), (48, ""), (48, self.stats(42)),
                           (48, self.stats(purgeable=2)), (48, self.stats().replace("Anonymous", "Missing")),
                           (48, self.stats().replace("16384", "0"))):
            with self.subTest(gib=gib, stats=stats), self.assertRaises(RuntimeError):
                self.limit(gib, stats)
        with patch("memory_probe.subprocess.check_output", side_effect=[self.stats(), "1"]):
            self.assertEqual(memory_probe.host_state(), (1, 12))
        with patch("memory_probe.subprocess.check_output", return_value=self.stats().replace("12.", "-1.")):
            with self.assertRaisesRegex(RuntimeError, "Swapouts"):
                memory_probe.host_state()


class MemoryProbeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("memory_probe.limit_bytes", return_value=28 << 30))

    def test_enforce_the_measured_limit_for_the_entire_window(self):
        with (patch.dict(os.environ, QUENCH_ALLOW_PRESSURE="0"),
              patch("memory_probe.host_state", return_value=(1, 10)),
              patch("memory_probe.limit_bytes", return_value=60 << 30) as limit):
            with memory_probe.MemoryProbe(lambda: 60 << 30) as probe:
                pass
            limit.assert_called_once_with(60 << 30)
            self.assertEqual(probe.report()["footprint_limit_bytes"], 60 << 30)
            with self.assertRaisesRegex(RuntimeError, "footprint="):
                with memory_probe.MemoryProbe(lambda: (60 << 30) + 1):
                    self.fail("over-limit sample was accepted")

    def test_pressure_at_first_read_invalidates_the_window(self):
        with (patch.dict(os.environ, QUENCH_ALLOW_PRESSURE="0"),
              patch("memory_probe.host_state", side_effect=[(2, 10), (1, 10)]),
              self.assertRaisesRegex(RuntimeError, "pressure=2")):
            with memory_probe.MemoryProbe(lambda: 1024):
                self.fail("pressure at the start of the window was ignored")

    def test_background_error_invalidates_successful_endpoints(self):
        import threading
        from memory_probe import MemoryProbe

        for allow in ("0", "1"):
            with (self.subTest(allow=allow), patch.dict(os.environ, QUENCH_ALLOW_PRESSURE=allow),
                  patch("memory_probe.host_state", return_value=(1, 10))):
                attempted = threading.Event()

                def footprint():
                    if threading.current_thread() is not threading.main_thread():
                        attempted.set()
                        raise AssertionError("bad sample")
                    return 1024

                with self.assertRaisesRegex(RuntimeError, "invalid measurement window: bad sample"):
                    with MemoryProbe(footprint):
                        self.assertTrue(attempted.wait(5))

    def test_pressure_override_only_allows_valid_samples(self):
        from memory_probe import MemoryProbe

        with (patch.dict(os.environ, QUENCH_ALLOW_PRESSURE="1"),
              patch("memory_probe.host_state", return_value=(1, 10)),
              patch("sys.stderr", new_callable=io.StringIO) as log):
            with MemoryProbe(lambda: 1024) as probe:
                probe.initial = 9
            self.assertIn("swapout delta=1", log.getvalue())
            for value in (0, True, None, float("inf"), float("nan")):
                with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "invalid footprint"):
                    with MemoryProbe(lambda: 1024) as probe:
                        probe.footprint = lambda: value

    def test_allowed_pressure_keeps_sampling_and_marks_results(self):
        from memory_probe import MemoryProbe

        with (patch.dict(os.environ, QUENCH_ALLOW_PRESSURE="1"),
              patch("memory_probe.host_state", side_effect=[(2, 11), (1, 14)]),
              patch("sys.stderr", new_callable=io.StringIO) as log):
            probe = MemoryProbe(iter([1024, 4096]).__next__)
            probe.initial = 10
            with patch.object(probe.stop, "wait", side_effect=[False, False, True]):
                probe.watch()
            probe.check()
            self.assertEqual((probe.count, probe.peak), (2, 4096))
            self.assertEqual(probe.report(), dict(footprint_limit_bytes=28 << 30, normal_pressure=False,
                                                  host_swapout_delta=4,
                                                  memory_window_valid=False))
            self.assertEqual(log.getvalue().count("(allowed)"), 1)

    def test_allowed_pressure_does_not_hide_later_probe_failure(self):
        from memory_probe import MemoryProbe

        with (patch.dict(os.environ, QUENCH_ALLOW_PRESSURE="1"),
              patch("memory_probe.host_state", return_value=(2, 10)),
              patch("sys.stderr", new_callable=io.StringIO)):
            probe = MemoryProbe(iter([1024, 0]).__next__)
            probe.initial = 10
            with patch.object(probe.stop, "wait", side_effect=[False, False, True]):
                probe.watch()
            with self.assertRaisesRegex(RuntimeError, "invalid footprint"):
                probe.check()

    def test_gate_history_skips_invalid_memory_windows(self):
        from benchmark_history import gate_series

        pair = dict(reference_s=1, native_s=2, outputs={}, routing={})
        case = dict(pairs=[pair])
        report = dict(cases={"sample": case}, parity_passed=True,
                      full_fixture_coverage=True, reference_commit="ref",
                      metallib_sha256="lib")
        self.assertEqual(len(list(gate_series(json.dumps(report), {}))), 2)
        case["memory_window_valid"] = False
        self.assertEqual(list(gate_series(json.dumps(report), {})), [])
        case["memory_window_valid"] = True
        report["run_memory"] = dict(memory_window_valid=False)
        self.assertEqual(list(gate_series(json.dumps(report), {})), [])


class TimingTest(unittest.TestCase):
    def test_fixed_tokens_keep_trial_accuracy_and_engine_identity(self):
        from benchmark_history import fixed_token_series

        pairs = [dict(first=.4, rate=50, peak=200, matches=True),
                 dict(first=.5, rate=45, peak=210, matches=False)]
        trials = dict(workload_sha256="workload", arms={"quench-base": pairs, "omlx-mtp": pairs})
        payload = json.dumps(dict(reference_commit="pinned", metallib_sha256="lib", cases={"short": trials}))
        series = {key: (values, good, provenance) for key, values, good, provenance
                  in fixed_token_series(payload, {"git_commit": "native"})}
        self.assertEqual(len(series), 6)
        self.assertEqual(series["fixed_token_generation", "quench-base", "short", "decode_rate", "tokens/s"],
                         ([50, 45], [True, False], ("native", "workload", "lib")))
        self.assertEqual(series["fixed_token_generation", "omlx-mtp", "short", "first_id", "s"],
                         ([.4, .5], [True, False], ("pinned", "workload", "")))

    def test_history_names_only_commits_in_this_history(self):
        from benchmark_history import public_revisions

        def row(backend, revision):
            return ["utc", "run", "full_gate", backend, "case", "metric", "ms", 1, 2.0,
                    True, revision, "workload", "lib", "report"]

        table = [row("native", "old"), row("quench-mtp", "new"), row("native", ""),
                 row("reference", "elsewhere"), row("omlx-mtp", "old")]
        public = public_revisions([list(r) for r in table], {"new"}, {"old": "new"})
        self.assertEqual([r[10] for r in public], ["new", "new", "", "elsewhere", "old"])
        self.assertEqual([r[:10] + r[11:] for r in public], [r[:10] + r[11:] for r in table])
        for renamed in ({}, {"old": "0" * 40}):
            with self.assertRaisesRegex(SystemExit, "history: old. .*--commit-map"):
                public_revisions([row("native", "old")], {"new"}, renamed)

    def measure(self, *events):
        body = {"stream": True}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with (
            patch.object(measure_tool, "REQUEST_SHA256", digest),
            patch.object(measure_tool, "urlopen", return_value=sse(*events)),
            patch.object(
                measure_tool.time, "monotonic", side_effect=[1.0, 2.0, 4.0, 9.0]
            ),
        ):
            return measure_tool.measure(1, "local-test", body)

    def test_first_delta_and_completed_tool(self):
        result = self.measure(
            fragment(name="lookup_"),
            fragment(name="inventory", arguments='{"station":"Cedar"}'),
            {
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 65536},
            },
        )
        self.assertEqual(result["ttft_s"], 1.0)
        self.assertEqual(result["wall_s"], 8.0)

    def test_wrong_station_or_length_does_not_count(self):
        for station, rows in (("Elm", 65536), ("Cedar", 65535)):
            with (
                self.subTest(station=station, rows=rows),
                self.assertRaises(ValueError),
            ):
                self.measure(
                    fragment(
                        name="lookup_inventory",
                        arguments=json.dumps({"station": station}),
                    ),
                    {
                        "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": rows},
                    },
                )

    def test_request_fingerprint_checked_before_network(self):
        with (
            patch.object(measure_tool, "urlopen") as opened,
            self.assertRaises(ValueError),
        ):
            measure_tool.measure(1, "local-test", {})
        opened.assert_not_called()

    def test_archive_keeps_success_and_interrupted_server_runs(self):
        from contextlib import redirect_stdout
        from tempfile import TemporaryDirectory

        import benchmark_history

        with TemporaryDirectory() as folder:
            root = Path(folder)
            request = root / "request.json"
            request.write_text("{}")
            key = root / "key"
            key.write_text("test")
            archive = root / "runs"
            args = [
                "measure_tool",
                str(request),
                "--port",
                "1",
                "--key-file",
                str(key),
                "--archive",
                str(archive),
                "--backend",
                "native",
                "--revision",
                "test-revision",
                "--checkpoint",
                "test-model",
            ]

            def record(cached):
                return {
                    "input_sha256": measure_tool.REQUEST_SHA256,
                    "ttft_s": 2.0,
                    "call": {
                        "name": "lookup_inventory",
                        "arguments": '{"station":"Cedar"}',
                    },
                    "usage": {"prompt_tokens_details": {"cached_tokens": cached}},
                }

            with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()):
                with patch.object(
                    measure_tool, "measure", side_effect=[record(0), record(4)]
                ):
                    measure_tool.main()
                with (
                    patch.object(
                        measure_tool,
                        "measure",
                        side_effect=[record(0), ValueError("interrupted")],
                    ),
                    self.assertRaises(ValueError),
                ):
                    measure_tool.main()
            folders = list(archive.iterdir())
            self.assertEqual(len(folders), 2)
            states = {
                json.loads((path / "outcome.json").read_bytes())["status"]: path
                for path in folders
            }
            self.assertEqual(
                len((states["incomplete"] / "client.jsonl").read_text().splitlines()), 1
            )
            data = list(benchmark_history.rows(archive, True))
            self.assertEqual(len(data), 2)
            for row in data:
                self.assertIn("test-revision", row)
                self.assertEqual(row[2:4], ["server", "native"])



class TimelineTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("memory_probe.limit_bytes", return_value=28 << 30))

    def test_retries_complete_pair_in_original_order_after_thermal_change(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import bench_prefill_chunks as bench

        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), pairs=2, thermal_retries=1, widths=[2048, 4096])
            outcomes = [{"eligible": value} for value in (False, True, True, True, True, True)]
            with patch.object(bench, "run_arm", side_effect=outcomes):
                bench.run_pairs(args, lambda: 0)
            rows = [json.loads(line) for line in (args.output / "pairs.jsonl").read_text().splitlines()]
        self.assertEqual([row["eligible"] for row in rows], [False, True, True])
        self.assertEqual([a["folder"] for a in rows[1]["arms"]],
                         ["pair-1-retry-1-2048", "pair-1-retry-1-4096"])
        self.assertEqual([a["folder"] for a in rows[2]["arms"]], ["pair-2-4096", "pair-2-2048"])

    def test_dynamic_chunk_limits_preserve_ordinary_client_measurement(self):
        from contextlib import nullcontext, redirect_stdout
        from tempfile import TemporaryDirectory
        import bench_prefill_chunks as bench

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "schedule.json").write_text(json.dumps([2048] * 32))
            (folder / "schedule.scheduler.jsonl").write_text(
                '{"configured_before_alignment":4096,"initialized":4096}\n'
            )
            with (
                patch("memory_probe.host_state", return_value=(1, 10)),
                patch.object(bench, "measure", return_value={
                    "ttft_s": 13.1, "usage": {"prompt_tokens_details": {"cached_tokens": 0}}
                }),
                patch.object(bench.subprocess, "check_output", return_value="AC Power\n"),
                redirect_stdout(io.StringIO()),
            ):
                row = bench.measure_arm(folder, 1, "key", {}, 4096, lambda: 0,
                                        lambda: 1024, nullcontext())
                self.assertEqual(row["max_observed_chunk"], 2048)
                self.assertTrue(row["eligible"])
                with (patch.dict(os.environ, QUENCH_ALLOW_PRESSURE="1"),
                      patch("sys.stderr", new_callable=io.StringIO)):
                    oversized = bench.measure_arm(folder, 1, "key", {}, 4096, lambda: 0,
                                                  lambda: 29 * 2**30, nullcontext())
                    self.assertFalse(oversized["eligible"])
                    self.assertFalse(oversized["memory_window_valid"])
                with self.assertRaisesRegex(ValueError, "capture has no 4096-row chunk"):
                    bench.measure_arm(folder, 1, "key", {}, 4096, lambda: 0,
                                      lambda: 1024, nullcontext(), capture=True)

    def test_rejected_memory_window_retains_client_and_reason(self):
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        import bench_prefill_chunks as bench

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (
                patch("memory_probe.host_state", side_effect=[(1, 100), (1, 100), (1, 101)]),
                patch.object(bench, "measure", return_value={"ttft_s": 14.25}),
                patch.object(bench.subprocess, "check_output", return_value="AC Power\n"),
                self.assertRaisesRegex(RuntimeError, "swapout delta=1"),
            ):
                bench.measure_arm(folder, 1, "test", {}, 2048, lambda: 0,
                                  lambda: 1024, nullcontext())
            receipt = json.loads((folder / "rejected.json").read_bytes())
            self.assertEqual(receipt["ttft_s"], 14.25)
            self.assertEqual(receipt["host_swapout_delta"], 1)
            self.assertIn("swapout delta=1", receipt["error"])
            self.assertFalse((folder / "result.json").exists())

    def test_nested_ple_spans_and_overlapping_gpu_buffers(self):
        import tempfile
        import request_timeline

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "gpu.csv").write_text("90,120\n110,140\n180,230\n")
            (folder / "ple.jsonl").write_text(
                '["_gather_owned",115,160]\n["_assemble",120,150]\n'
            )
            report = request_timeline.command_summary(
                folder, {"request_started_unix_ns": 100, "ttft_s": 100e-9}
            )
        self.assertEqual(report["gpu_window_s"], 60e-9)
        self.assertEqual(report["ple_host_s"], 45e-9)
        self.assertEqual(report["ple_overlapping_gpu_window_s"], 25e-9)
        self.assertEqual(report["ple_outside_gpu_window_s"], 20e-9)
        self.assertEqual(report["neither_ple_nor_gpu_window_s"], 20e-9)


if __name__ == "__main__":
    unittest.main()
