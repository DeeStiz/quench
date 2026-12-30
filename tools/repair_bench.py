"""Grade multi-turn file repairs on an isolated OpenAI-compatible server.

Tools modify disposable fixtures only. No generated code or commands are run.
The report contains replies and tool calls. Keep it private.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_tasks import parse_json
from repair_tasks import EXTENDED_TASKS, Project, TASKS, TOOLS
from reasoning_bench import Fail, process_sample

INSTRUCTIONS = (
    "Fix the project with the available tools. Read a file before editing it. "
    "Both old and new must begin with four spaces followed by return and a space. "
    "Use one tool call per response. Run the tests after editing. If a call or test "
    "fails, inspect the result and repair it. Once tests pass, reply with exactly FIXED."
)
MAX_TURNS = 12
HISTORY_FILES = ("server_queue.c", "scratch_pool.c", "chat_budget.c")
MAX_SOURCE_BYTES = 64 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def history(root):
    """Snapshot a completed review once. The grader never accesses the checkout."""
    result = [dict(role="user", content="Read the queue, scratch allocator and reasoning budget "
                   "sources in the companion service. Summarize responsibilities only. "
                   "We'll then switch to the Python project in a different checkout.")]
    src = os.open(root / "src", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for n, name in enumerate(HISTORY_FILES):
            path = f"src/{name}"
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src)
            with os.fdopen(fd, "rb") as f:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_SOURCE_BYTES:
                    raise ValueError(f"expected a regular file of 1 to {MAX_SOURCE_BYTES} bytes: {path}")
                data = f.read(MAX_SOURCE_BYTES + 1)
            if len(data) != info.st_size or b"\0" in data:
                raise ValueError(f"changed size or binary contents: {path}")
            contents = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            key = f"call_previous_{n}"
            fn = dict(name="read_file", arguments=json.dumps(dict(path=path)))
            result.extend([dict(role="assistant", content=None,
                                tool_calls=[dict(id=key, type="function", function=fn)]),
                           dict(role="tool", tool_call_id=key, content=contents)])
    finally:
        os.close(src)
    result.append(dict(role="assistant", content="The queue schedules waiting requests, the "
                       "scratch pool reuses temporary buffers, and the budget module decides "
                       "how much reasoning a request may use. No files were changed."))
    return result


def suite_id(extended=False):
    h = hashlib.sha256()
    for name in ("repair_bench.py", "repair_tasks.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    if extended:
        h.update(b"extended")
    return h.hexdigest()


def streamed(response, start):
    """Time client-observed output, excluding role, heartbeat and usage events."""
    first = visible = finish = usage = None
    msg, calls = dict(role="assistant", content=None), {}
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        elapsed = time.monotonic() - start
        event = json.loads(data)
        if not isinstance(event, dict) or event.get("error"):
            raise ValueError("invalid stream or server error")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            if not isinstance(choice, dict) or choice.get("index", 0) != 0 or finish is not None:
                raise ValueError("unexpected stream choice")
            delta = choice.get("delta", {})
            if not isinstance(delta, dict) or delta.get("role", "assistant") != "assistant":
                raise ValueError("unexpected stream delta")
            for key in ("content", "reasoning_content", "reasoning"):
                if delta.get(key):
                    msg[key] = (msg.get(key) or "") + delta[key]
                    if first is None:
                        first = elapsed
                    if key == "content" and visible is None:
                        visible = elapsed
            for part in delta.get("tool_calls") or []:
                index = part["index"]
                if type(index) is not int or not 0 <= index <= len(calls):
                    raise ValueError("invalid tool index")
                call = calls.setdefault(index, dict(function=dict(name="", arguments="")))
                for key in ("id", "type"):
                    if part.get(key):
                        if call.setdefault(key, part[key]) != part[key]:
                            raise ValueError("tool identity changed")
                fn = part.get("function") or {}
                if not isinstance(fn, dict):
                    raise ValueError("invalid tool fragment")
                for key in ("name", "arguments"):
                    if fn.get(key):
                        call["function"][key] += fn[key]
                        if first is None:
                            first = elapsed
                        if visible is None:
                            visible = elapsed
            finish = choice.get("finish_reason")
    else:
        raise ValueError("stream missing [DONE]")
    if not isinstance(finish, str) or not finish:
        raise ValueError("stream missing finish reason")
    if calls:
        msg["tool_calls"] = list(calls.values())
    return dict(choices=[dict(message=msg, finish_reason=finish)], usage=usage), first, visible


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


def run_task(name, settings, send, pid=None, *, prefix=()):
    task = EXTENDED_TASKS[name]
    messages = [*prefix, dict(role="user", content=f"{task.prompt}\n{INSTRUCTIONS}")]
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
                raw = send(data)
                if isinstance(raw, tuple):
                    reply, first, visible = raw
                else:
                    reply, first, visible = json.loads(raw), None, None
                if not isinstance(reply, dict):
                    raise ValueError("expected a chat completion")
                turns.append(dict(seconds=time.monotonic() - then, response=reply,
                                  first_token_s=first, first_visible_s=visible))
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
    turns = [turn for row in rows for turn in row["turns"]]
    return dict(tasks=len(rows), successes=successes, errors=errors, wall_s=wall,
                output_tokens=count(turns, "completion_tokens"),
                prompt_tokens=count(turns, "prompt_tokens"),
                cached_tokens=count(turns, "prompt_tokens_details", "cached_tokens"),
                **latencies(turns),
                seconds_per_success=wall / successes if not errors and successes else None,
                first_checks_passed=sum(r["first_check_passed"] is True for r in rows),
                peak_endpoint_bytes=max((r["footprint_bytes"] for r in rows
                                         if r["footprint_bytes"] is not None), default=None))


def latencies(turns):
    result = dict(turns=len(turns))
    for key in ("first_token_s", "first_visible_s"):
        times = [t[key] for t in turns if t.get(key) is not None]
        result[key + "_samples"] = len(times)
        result["mean_" + key] = sum(times) / len(times) if times else None
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--engine", default="quench", help="label the server implementation")
    p.add_argument("--extended", action="store_true", help="grade all 25 cases instead of the four calibration cases")
    p.add_argument("--stream", action="store_true", help="time streamed reasoning, content and tool deltas")
    p.add_argument("--effort", default="default", choices=["default", "none", "low", "medium", "high", "xhigh"])
    p.add_argument("--limit", type=int, default=512, help="maximum tokens per request")
    p.add_argument("--server-pid", type=int, help="sample the isolated server footprint on macOS")
    p.add_argument("--history", type=Path, metavar="DIR",
                   help="prepend a review of src/{server_queue,scratch_pool,chat_budget}.c from a Quench checkout")
    args = p.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.limit < 1 or (args.server_pid is not None and args.server_pid < 1):
        p.error("expected valid port, positive limit and positive PID")
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    prefix, post = (), urlopen
    if args.history is not None:
        try:
            prefix = history(args.history)
        except (OSError, ValueError) as exc:
            p.error(f"--history: {exc}")
        # Never forward checkout contents to a proxy or a redirect target.
        post = build_opener(ProxyHandler({}), NoRedirect()).open

    def send(data):
        start = time.monotonic()
        with post(Request(url, data, {"Content-Type": "application/json"}), timeout=120) as response:
            return streamed(response, start) if args.stream else response.read()

    settings = dict(model=args.model, temperature=0, max_tokens=args.limit)
    if args.stream:
        settings.update(stream=True, stream_options=dict(include_usage=True))
    if args.effort != "default":
        settings["reasoning_effort"] = args.effort
    os.umask(0o077)
    with args.output.open("x") as f:
        tasks = EXTENDED_TASKS if args.extended else TASKS
        rows = [run_task(name, settings, send, args.server_pid, prefix=prefix) for name in tasks]
        report = dict(suite=suite_id(args.extended), extended=args.extended,
                      engine=args.engine, settings=settings, rows=rows,
                      summary=summary(rows))
        if prefix:
            report["prefix_sha256"] = hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
        json.dump(report, f, allow_nan=False)
    print(json.dumps(report["summary"]))
    return 2 if report["summary"]["errors"] else int(not all(r["passed"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
