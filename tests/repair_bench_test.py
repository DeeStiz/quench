"""Test the real grader through scripted OpenAI responses, without a model."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import repair_bench as bench

READ = ("read_file", {"path": "src/packing.py"})
EDIT = ("replace_line", dict(path="src/packing.py", old="    return items // capacity",
                             new="    return (items + capacity - 1) // capacity"))
TEST = ("run_tests", {})


def run(*steps, prefix=()):
    requests = []
    expected = [*prefix, dict(role="user", content=f"{bench.TASKS['cartons'].prompt}\n{bench.INSTRUCTIONS}")]

    def send(data):
        body = json.loads(data)
        assert "reasoning_effort" not in body and body["tools"] == bench.TOOLS
        assert body["messages"][:len(expected)] == expected
        assert len(body["messages"]) == len(expected) + 2 * len(requests)
        step = steps[len(requests)]
        requests.append(body)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            message, finish = dict(content=step), "stop"
        else:
            name, args = step
            fn = dict(name=name, arguments=args if isinstance(args, str) else json.dumps(args))
            message = dict(tool_calls=[dict(id=str(len(requests)), type="function", function=fn)])
            finish = "tool_calls"
        return json.dumps(dict(choices=[dict(message=dict(message, role="assistant"),
                                            finish_reason=finish)],
                               usage=dict(prompt_tokens=40, completion_tokens=10)))

    return bench.run_task("cartons", {}, send, prefix=prefix)


class Grading(unittest.TestCase):
    def test_pass(self):
        result = run(READ, EDIT, TEST, "FIXED")
        self.assertTrue(result["passed"], result)
        self.assertTrue(result["first_check_passed"])
        self.assertEqual(result["tokens"], 40)
        self.assertEqual(result["valid_calls"], 3)
        self.assertIsNone(result["cached_tokens"])

    def test_no_credit(self):
        for steps in [("FIXED",), (READ, EDIT, "FIXED"), (EDIT, TEST, "FIXED"),
                      (("read_file", '{"path":"a","path":"b"}'),), (READ, TEST, "FIXED")]:
            result = run(*steps)
            self.assertIsNone(result["error"])
            self.assertFalse(result["passed"])

    def test_retry_and_miss(self):
        retry = run(READ, TEST, EDIT, TEST, "FIXED")
        self.assertTrue(retry["passed"])
        self.assertFalse(retry["first_check_passed"])
        miss = run("FIXED")
        report = bench.summary([retry, miss])
        self.assertEqual(report["seconds_per_success"], retry["wall_s"] + miss["wall_s"])
        self.assertIsNone(bench.summary([retry, run(OSError("offline"))])["seconds_per_success"])
        self.assertIsNone(bench.summary([miss])["seconds_per_success"])


class Streaming(unittest.TestCase):
    def event(self, finish=None, **delta):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        return b"data: " + json.dumps(dict(choices=[choice])).encode()

    def test_fragmented_call_timing_includes_reasoning_but_ignores_role(self):
        lines = [b": comment", self.event(role="assistant"), self.event(reasoning_content="look"),
                 self.event(tool_calls=[dict(index=0, id="a", type="function",
                                             function=dict(name="read_", arguments='{"path":'))]),
                 self.event(tool_calls=[dict(index=0, function=dict(name="file", arguments='"src/packing.py"}'))]),
                 self.event("tool_calls"), b'data: {"choices":[],"usage":{"completion_tokens":12}}',
                 b"data: [DONE]"]
        with patch.object(bench.time, "monotonic", side_effect=range(1, 7)):
            reply, first, visible = bench.streamed(lines, 0)
        self.assertEqual((first, visible), (2, 3))
        self.assertEqual(reply["usage"]["completion_tokens"], 12)
        choice = reply["choices"][0]
        self.assertEqual(bench.tool_call(choice["message"], choice["finish_reason"]), ("a", *READ))
        self.assertEqual(choice["message"]["reasoning_content"], "look")

    def test_incomplete_or_ambiguous_stream_is_infrastructure_failure(self):
        end, done = self.event("stop"), b"data: [DONE]"
        for lines in ([end], [done], [self.event(content="FIXED"), done],
                      [end, end, done], [b'data: {"error":"bad"}', done],
                      [self.event(tool_calls=[dict(index=1)]), end, done]):
            with self.assertRaises(ValueError):
                bench.streamed(lines, 0)
        self.assertNotEqual(bench.suite_id(True), bench.suite_id())


class History(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        self.src.mkdir()
        self.names = ("server_queue.c", "scratch_pool.c", "chat_budget.c")
        for name in self.names:
            (self.src / name).write_bytes(f"/* {name} */\r\n".encode())

    def test_completed_review_is_shared_by_every_turn_including_retries(self):
        prefix = bench.history(self.root)
        self.assertEqual(len(prefix), 8)
        self.assertEqual((prefix[0]["role"], prefix[-1]["role"]), ("user", "assistant"))
        for i, name in enumerate(self.names):
            key = f"call_previous_{i}"
            fn = dict(name="read_file", arguments=json.dumps(dict(path=f"src/{name}")))
            call = dict(id=key, type="function", function=fn)
            self.assertEqual(prefix[2*i+1], dict(role="assistant", content=None, tool_calls=[call]))
            self.assertEqual(prefix[2*i+2], dict(role="tool", tool_call_id=key, content=f"/* {name} */\n"))
        self.assertTrue(run(READ, TEST, EDIT, TEST, "FIXED", prefix=prefix)["passed"])
        self.assertFalse(run(EDIT, TEST, "FIXED", prefix=prefix)["passed"])
        self.assertEqual(len(prefix), 8)

    def test_cli_records_the_sent_prefix_only_when_requested(self):
        short, long = self.root / "short.json", self.root / "long.json"
        reply = dict(choices=[dict(message=dict(role="assistant", content="FIXED"), finish_reason="stop")])

        def send(request, **kwargs):
            self.assertEqual(request.full_url, "http://127.0.0.1:18296/v1/chat/completions")
            return io.BytesIO(json.dumps(reply).encode())

        with (patch.object(bench.os, "umask"), contextlib.redirect_stdout(io.StringIO()),
              patch.object(bench, "urlopen", side_effect=send) as plain,
              patch.object(bench, "build_opener") as opener):
            local = opener.return_value.open
            local.side_effect = send
            args = ["--port", "18296"]
            self.assertEqual(bench.main(["test", str(short), *args]), 1)
            opener.assert_not_called()
            self.assertEqual(bench.main(["test", str(long), *args, "--history", str(self.root)]), 1)
        proxy, redirect = opener.call_args.args
        self.assertEqual(proxy.proxies, {})
        self.assertIsNone(redirect.redirect_request(None, None, 307, "", {}, "http://example.org"))
        self.assertEqual((plain.call_count, local.call_count), (len(bench.TASKS), len(bench.TASKS)))
        prefix = bench.history(self.root)
        for a, b in zip(plain.call_args_list, local.call_args_list, strict=True):
            original = json.loads(a.args[0].data)
            self.assertEqual(len(original["messages"]), 1)
            self.assertEqual(json.loads(b.args[0].data), dict(original, messages=prefix + original["messages"]))
        self.assertNotIn("prefix_sha256", json.loads(short.read_text()))
        self.assertEqual(json.loads(long.read_text())["prefix_sha256"],
                         hashlib.sha256(json.dumps(prefix).encode()).hexdigest())
        self.assertNotIn("server_queue.c", long.read_text())

    def test_rejects_unsafe_source_files_before_sending(self):
        path = self.src / self.names[0]
        for data in (b"", b"x" * (bench.MAX_SOURCE_BYTES + 1), b"\xff", b"a\0b"):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                bench.history(self.root)
        path.unlink()
        path.symlink_to(self.src / self.names[1])
        output = self.root / "result.json"
        with (contextlib.redirect_stderr(io.StringIO()), patch.object(bench, "build_opener") as opener,
              self.assertRaises(SystemExit) as error):
            bench.main(["test", str(output), "--port", "18296", "--history", str(self.root)])
        self.assertEqual(error.exception.code, 2)
        opener.assert_not_called()
        self.assertFalse(output.exists())
        path.unlink()
        path.write_text("ok")
        other = self.root / "other"
        other.mkdir()
        (other / "src").symlink_to(self.src, target_is_directory=True)
        with self.assertRaises(OSError):
            bench.history(other)


if __name__ == "__main__":
    unittest.main()
