"""Grade multi-turn file repairs on an isolated OpenAI-compatible server.

Tools modify disposable fixtures only. No generated code or commands are run.
The report contains replies and tool calls. Keep it private.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_tasks import parse_json
from repair_tasks import Project, TASKS, TOOLS
from reasoning_bench import Fail, process_sample

INSTRUCTIONS = (
    "Fix the project with the available tools. Read a file before editing it. "
    "Both old and new must begin with four spaces followed by return and a space. "
    "Use one tool call per response. Run the tests after editing. If a call or test "
    "fails, inspect the result and repair it. Once tests pass, reply with exactly FIXED."
)
MAX_TURNS = 12


def suite_id():
    h = hashlib.sha256()
    for name in ("repair_bench.py", "repair_tasks.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def count(turns, *path):
    total = 0
    for turn in turns:
        value = turn["response"].get("usage")
        for field in path:
            value = value.get(field) if isinstance(value, dict) else None
        if type(value) is not int or value < 0:
            return None
        total += value
    return total if turns else None


def tool_call(message, finish):
    calls = message.get("tool_calls")
    if finish != "tool_calls" or not isinstance(calls, list) or len(calls) != 1:
        raise Fail("expected one tool call")
    call = calls[0]
    if (not isinstance(call, dict) or call.get("type") != "function" or
            not isinstance(call.get("id"), str) or not call["id"]):
        raise Fail("invalid tool call")
    fn = call.get("function")
    if (not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or
            not isinstance(fn.get("arguments"), str)):
        raise Fail("invalid function")
    try:
        args = parse_json(fn["arguments"])
    except (ValueError, RecursionError):
        raise Fail("invalid arguments") from None
    if not isinstance(args, dict):
        raise Fail("expected named arguments")
    return call["id"], fn["name"], args


def run_task(name, settings, send, pid=None):
    task = TASKS[name]
    messages = [dict(role="user", content=f"{task.prompt}\n{INSTRUCTIONS}")]
    turns, seen = [], set()
    first_tool = first_test = error = None
    attempts = valid = checks = 0
    before = process_sample(pid) if pid else None
    with tempfile.TemporaryDirectory() as tmp:
        project = Project(task, Path(tmp))
        start = time.monotonic()
        reason = "turn limit"
        try:
            for _ in range(MAX_TURNS):
                data = json.dumps(dict(settings, messages=messages, tools=TOOLS)).encode()
                then = time.monotonic()
                reply = json.loads(send(data))
                if not isinstance(reply, dict):
                    raise ValueError("expected a chat completion")
                turns.append(dict(seconds=time.monotonic() - then, response=reply))
                choice = reply["choices"][0]
                message, finish = choice["message"], choice["finish_reason"]
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    raise ValueError("missing assistant message")
                if not message.get("tool_calls"):
                    if finish != "stop" or str(message.get("content") or "").strip() != "FIXED":
                        raise Fail("missing final confirmation")
                    if not project.checked:
                        raise Fail("no passing tests on final edit")
                    if not project.passed():
                        raise Fail("independent checks failed")
                    reason = "ok"
                    break
                attempts += 1
                call_id, tool, args = tool_call(message, finish)
                if call_id in seen:
                    raise Fail("repeated call ID")
                seen.add(call_id)
                ok, result = project.call(tool, args)
                if ok:
                    valid += 1
                    if first_tool is None:
                        first_tool = time.monotonic() - start
                    if tool == "run_tests":
                        checks += 1
                        if first_test is None:
                            first_test = project.checked and project.passed()
                turns[-1].update(tool_ok=ok, result=result)
                messages.extend([message, dict(role="tool", tool_call_id=call_id, content=result)])
        except Fail as exc:
            reason = str(exc)
        except (OSError, KeyError, ValueError, TypeError, IndexError, RecursionError) as exc:
            reason = "infrastructure"
            error = str(exc)
        elapsed = time.monotonic() - start
    footprint = None
    if before:
        after = process_sample(pid)
        if before[1] != after[1]:
            raise RuntimeError("server PID changed")
        footprint = max(before[0], after[0])
    return dict(case=name, split=task.split, passed=reason == "ok", reason=reason, error=error,
                wall_s=elapsed, first_valid_tool_s=first_tool, calls=attempts, valid_calls=valid,
                checks=checks, first_check_passed=first_test, footprint_bytes=footprint,
                tokens=count(turns, "completion_tokens"), prompt_tokens=count(turns, "prompt_tokens"),
                cached_tokens=count(turns, "prompt_tokens_details", "cached_tokens"),
                reasoning_tokens=count(turns, "completion_tokens_details", "reasoning_tokens"),
                turns=turns)


def summary(rows):
    successes = sum(r["passed"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    errors = sum(r["error"] is not None for r in rows)
    return dict(tasks=len(rows), successes=successes, errors=errors, wall_s=wall,
                seconds_per_success=wall / successes if not errors and successes else None,
                first_checks_passed=sum(r["first_check_passed"] is True for r in rows),
                peak_endpoint_bytes=max((r["footprint_bytes"] for r in rows
                                         if r["footprint_bytes"] is not None), default=None))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--engine", default="quench", help="label the server implementation")
    p.add_argument("--effort", default="default", choices=["default", "none", "low", "medium", "high", "xhigh"])
    p.add_argument("--limit", type=int, default=512, help="maximum tokens per request")
    p.add_argument("--server-pid", type=int, help="sample the isolated server footprint on macOS")
    args = p.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.limit < 1 or (args.server_pid is not None and args.server_pid < 1):
        p.error("expected valid port, positive limit and positive PID")
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def send(data):
        with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=120) as response:
            return response.read()

    settings = dict(model=args.model, temperature=0, max_tokens=args.limit)
    if args.effort != "default":
        settings["reasoning_effort"] = args.effort
    os.umask(0o077)
    with args.output.open("x") as f:
        rows = [run_task(name, settings, send, args.server_pid) for name in TASKS]
        report = dict(suite=suite_id(), engine=args.engine, settings=settings, rows=rows,
                      summary=summary(rows))
        json.dump(report, f, allow_nan=False)
    print(json.dumps(report["summary"]))
    return 2 if report["summary"]["errors"] else int(not all(r["passed"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
