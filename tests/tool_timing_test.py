"""Check the stream boundary and acceptance conditions on the 64K timing client."""

import hashlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import measure_tool


def sse(*events):
    return io.BytesIO(
        b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        + b"data: [DONE]\n\n"
    )


def fragment(**function):
    return {
        "choices": [{"delta": {"tool_calls": [{"index": 0, "function": function}]}}]
    }


class TimingTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
