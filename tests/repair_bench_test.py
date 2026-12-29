"""Test the real grader through scripted OpenAI responses, without a model."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import repair_bench as bench

READ = ("read_file", {"path": "src/packing.py"})
EDIT = ("replace_line", dict(path="src/packing.py", old="    return items // capacity",
                             new="    return (items + capacity - 1) // capacity"))
TEST = ("run_tests", {})


def run(*steps):
    requests = []

    def send(data):
        body = json.loads(data)
        assert "reasoning_effort" not in body and body["tools"] == bench.TOOLS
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

    return bench.run_task("cartons", {}, send)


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


if __name__ == "__main__":
    unittest.main()
