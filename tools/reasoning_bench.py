"""Score bounded tasks on an isolated, already loaded Quench server.

Record the full requests, replies and token usage locally. Never run generated
code or tools. Tool responses are fixed fixtures, not a tool executor.

Suites: mixed, code and all are the original ten tasks (all = mixed + code,
also called legacy), unchanged so earlier scores stay comparable. extended is
the generated suite in tools/eval_tasks.py and full runs all ten plus extended.
agent runs ordered project tasks separately, with scripted tool results.
Compare two runs with tools/reasoning_compare.py. See docs/evaluation.md.
"""
import argparse
from collections import defaultdict
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_tasks  # noqa: E402

# The top-k each family's server uses by default (src/provider_policy.c).
TOP_K = {"qwen4": 20, "qwen3_5": 20, "gemma4": 64, "muse_glimmer": 64}

CASES = {
    "patch": (
        "A C binary search returns the first i with a[i] >= key, or n. "
        "It starts with size_t lo=0, hi=n; while(lo<hi){size_t mid=lo+(hi-lo)/2; "
        "if(a[mid]<key) lo=mid; else hi=mid;} return lo; "
        "Fix the infinite loop by replacing only the assignment lo=mid; "
        "Return only the complete corrected assignment, without Markdown.",
        "lo=mid+1;",
    ),
    "trace": (
        "For the following Python code give the printed result only, as a JSON array.\n"
        "def f(x, memo={}):\n"
        "    if x < 2: return x\n"
        "    if x not in memo: memo[x] = f(x-1) + f(x-2) + len(memo)\n"
        "    return memo[x]\n"
        "print([f(5), f(3), f(7), len(f.__defaults__[0])])",
        [12, 3, 39, 6],
    ),
    "schedule": (
        "Two identical workers, no preemption. A takes 7 minutes, B takes 4, "
        "C takes 6 after A, D takes 5 after B, E takes 3 after B, F takes 2 "
        "after both D and C. All six must finish. Return the minimum makespan "
        "in minutes as a bare integer.",
        15,
    ),
    "modular": (
        "How many positive integers less than 10000 leave remainder 2 modulo 7, "
        "remainder 3 modulo 11, and are not divisible by 5? "
        "Return only the integer.",
        sum(n % 7 == 2 and n % 11 == 3 and n % 5 != 0 for n in range(1, 10000)),
    ),
}
CODE = {
    "cache": (
        "An empty 3-entry LRU cache receives keys 7,4,7,9,4,5,7,5,9,3,7,9. "
        "Hits refresh recency. Return a JSON array [misses, least recent key, "
        "middle key, most recent key] after the last access, numbers only.",
        [8, 3, 7, 9],
    ),
    "intervals": (
        "For half-open intervals [1,4), [3,8), [4,7), [8,12), [9,11), [9,10), [11,13), "
        "[12,14), return a JSON array of three integers giving peak concurrency, "
        "the first time at peak, and the total duration with concurrency at least two.",
        [3, 9, 8],
    ),
    "overflow": (
        "For uint64_t n and nonzero uint64_t d, which expression computes ceil(n/d) "
        "without overflow for every input? 1: (n+d-1)/d  2: 1+(n-1)/d  "
        "3: n/d+(n%d!=0)  4: n/d+n%d. Return only the option number.",
        3,
    ),
    "stable": (
        "Given (priority, timestamp, id) tuples (3,2,8),(1,3,2),(3,2,1),(2,1,5),"
        "(1,1,9),(3,1,7), stable sort by descending priority then ascending timestamp. "
        "Return a JSON array containing only the ordered ids.",
        [7, 8, 1, 5, 9, 2],
    ),
    "ring": (
        "A 16-slot circular queue uses unsigned 8-bit wrapping read and write counters "
        "and can hold all 16 slots. Start at read=249, write=254. Enqueue 8 items, "
        "dequeue 11 items, enqueue 9 items, all successful. Return a JSON array "
        "[final read counter, final write counter, items queued, next write slot].",
        [4, 15, 11, 15],
    ),
}
TOOL = {"type": "function", "function": {
    "name": "inventory", "description": "Look up stock counts at one depot.",
    "parameters": {"type": "object", "properties": {"depot": {"type": "string"}},
                   "required": ["depot"]}}}


def matches(name, content, expected):
    if name == "patch":
        return "".join(content.split()) in (expected, "lo=1+mid;")
    try:
        actual = json.loads(content)
    except ValueError:
        return False
    return json.dumps(actual) == json.dumps(expected)


def http_send(base, timeout=240):
    """POST one encoded chat request and return the raw reply bytes."""
    def send(data):
        req = Request(base + "/chat/completions", data=data,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as response:
            return response.read()
    return send


def trial(base, model, name, seed, effort, temperature, limit, strict_format, send=None, top_k=20):
    """One original task. The request bytes are pinned by tests/reasoning_bench_test.py."""
    send = send or http_send(base)
    if name == "tool":
        prompt = ("Call inventory once for depot Willow. Then report available units "
                  "(on hand minus reserved minus damaged) as a bare integer.")
        expected = 173
    else:
        prompt, expected = (CODE if name in CODE else CASES)[name]
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=temperature, top_p=0.95, top_k=top_k, presence_penalty=0,
                seed=seed, reasoning_effort=effort, max_tokens=limit)
    if effort == "default":
        del body["reasoning_effort"]
    if strict_format:
        body["messages"].insert(0, dict(role="system", content=(
            "A program parses your final answer. Follow the requested output format exactly. "
            "No Markdown, labels or explanations. Use the requested tool if needed.")))
    if name == "tool":
        body["tools"] = [TOOL]
    turns = []
    passed = False
    reason = "no reply"
    for turn in range(2 if name == "tool" else 1):
        data = json.dumps(body).encode()
        start = time.monotonic()
        raw = send(data)
        elapsed = time.monotonic() - start
        reply = json.loads(raw)
        choice = reply["choices"][0]
        message = choice["message"]
        turns.append(dict(request=json.loads(data), response=reply, seconds=elapsed))
        if name != "tool" or turn:
            content = message.get("content") or ""
            passed = (choice["finish_reason"] == "stop" and not message.get("tool_calls")
                      and matches(name, content, expected))
            reason = ("ok" if passed else f"finish_reason {choice['finish_reason']}"
                      if choice["finish_reason"] != "stop" else "unexpected tool call"
                      if message.get("tool_calls") else
                      f"wrong value or format: {eval_tasks.short(content.strip())}")
            break
        calls = message.get("tool_calls") or []
        if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
            reason = f"expected one inventory call, got {len(calls)} ({choice['finish_reason']})"
            break
        call = calls[0]
        try:
            args = json.loads(call["function"]["arguments"])
        except (ValueError, TypeError):
            reason = "tool arguments are not JSON"
            break
        if call["function"]["name"] != "inventory" or args != {"depot": "Willow"}:
            reason = f"wrong call {call['function']['name']}({call['function']['arguments']})"
            break
        body["messages"].extend([message, dict(role="tool", tool_call_id=call["id"],
                                             content='{"on_hand":238,"reserved":52,"damaged":13}')])
    usage = [t["response"]["usage"] for t in turns]
    return dict(case=name, seed=seed, passed=passed, seconds=sum(t["seconds"] for t in turns),
                tokens=sum(u["completion_tokens"] for u in usage),
                reasoning=sum(u["completion_tokens_details"]["reasoning_tokens"] for u in usage),
                turns=turns, reason=reason)


STRICT = ("A program parses your final answer. Follow the requested output format exactly. "
          "No Markdown, labels or explanations. Use the requested tool if needed.")
LEGACY = [*CASES, "tool", *CODE]
SUITES = {"mixed": [*CASES, "tool"], "code": list(CODE), "all": LEGACY, "legacy": LEGACY}


def legacy_fingerprint(name):
    spec = ("tool", 173, TOOL) if name == "tool" else (CODE if name in CODE else CASES)[name]
    return hashlib.sha256(json.dumps([name, spec], sort_keys=True).encode()).hexdigest()


class Fail(Exception):
    pass


def usage_sums(turns):
    usage = [t["response"].get("usage") or {} for t in turns]
    return dict(tokens=sum(u.get("completion_tokens", 0) for u in usage),
                reasoning=sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                              for u in usage),
                prompt_tokens=sum(u.get("prompt_tokens", 0) for u in usage),
                cached_tokens=sum((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                                  for u in usage))


def run_task(task, send, model, seed, effort, temperature, limit, strict_format, top_k=20):
    """Run one eval_tasks.Task through send(bytes) -> bytes and grade every turn."""
    limit = max(limit, task.min_limit)
    messages = [dict(role="system", content=STRICT)] if strict_format else []
    turns, reason, error = [], "ok", None
    ordered = task.category == "agent"
    attempted = correct = 0
    started = time.monotonic()
    try:
        for index, turn in enumerate(task.turns):
            where = f"turn {index + 1}: " if len(task.turns) > 1 else ""
            messages.extend(dict(m) for m in turn.history)
            messages.append(dict(role="user", content=turn.user))
            remaining = list(turn.calls)
            for _ in range(len(turn.calls) + 1):
                body = dict(model=model, messages=messages, temperature=temperature, top_p=0.95,
                            top_k=top_k, presence_penalty=0, seed=seed, reasoning_effort=effort,
                            max_tokens=limit)
                if effort == "default":
                    del body["reasoning_effort"]
                if task.tools:
                    body["tools"] = task.tools
                for key, value in turn.request.items():
                    if value is None:
                        body.pop(key, None)
                    else:
                        body[key] = value
                data = json.dumps(body).encode()
                start = time.monotonic()
                raw = send(data)
                elapsed = time.monotonic() - start
                reply = json.loads(raw)
                turns.append(dict(turn=index, request=json.loads(data), response=reply,
                                  seconds=elapsed))
                choice = reply["choices"][0]
                message = dict(choice["message"], role="assistant")
                finish = choice.get("finish_reason")
                calls = message.get("tool_calls") or []
                if calls:
                    if ordered and (not isinstance(calls, list) or
                                    not all(isinstance(c, dict) and isinstance(c.get("function"), dict)
                                            for c in calls)):
                        raise Fail(f"{where}malformed tool calls")
                    attempted += len(calls)
                    if ordered and len(calls) != 1:
                        raise Fail(f"{where}expected one tool call at a time")
                    if ordered and (calls[0].get("type") != "function" or
                                    not isinstance(calls[0].get("id"), str) or not calls[0]["id"]):
                        raise Fail(f"{where}expected a function call with an ID")
                    names = ", ".join(str((c.get("function") or {}).get("name")) for c in calls)
                    if task.no_tool_calls or not remaining:
                        raise Fail(f"{where}unexpected tool call {names}")
                    if finish != "tool_calls":
                        raise Fail(f"{where}tool call with finish_reason {finish}")
                    replies = []
                    for call in calls:
                        fn = call.get("function") or {}
                        try:
                            args = eval_tasks.parse_json(fn.get("arguments") or "{}")
                        except (ValueError, TypeError):
                            raise Fail(f"{where}{fn.get('name')} arguments are not JSON: "
                                       f"{eval_tasks.short(fn.get('arguments'))}") from None
                        allowed = remaining[:1] if ordered else remaining
                        same = [e for e in allowed if e.name == fn.get("name")]
                        hit = next((e for e in same if eval_tasks.same(e.args, args) is None), None)
                        if hit is None:
                            why = eval_tasks.same(same[0].args, args) if same else "not expected now"
                            raise Fail(f"{where}wrong call {fn.get('name')}: {why}")
                        remaining.remove(hit)
                        correct += 1
                        replies.append(dict(role="tool", tool_call_id=call.get("id"),
                                            content=hit.result))
                    messages.extend([message, *replies])
                    continue
                if remaining:
                    raise Fail(f"{where}answered before calling {remaining[0].name}")
                if finish != turn.finish:
                    raise Fail(f"{where}finish_reason {finish}, expected {turn.finish}")
                if turn.usage:
                    ok, why = turn.usage(reply.get("usage") or {})
                    if not ok:
                        raise Fail(where + why)
                ok, why = turn.grader.check(message.get("content") or "")
                if not ok:
                    raise Fail(where + why)
                messages.append(message)
                break
            else:
                raise Fail(f"{where}more tool rounds than expected")
    except Fail as e:
        reason = str(e)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        error = f"{type(e).__name__}: {e}"
        reason = "error: " + error
    row = dict(case=task.name, category=task.category, seed=seed, effort=effort,
               passed=reason == "ok", reason=reason, seconds=sum(t["seconds"] for t in turns),
               **usage_sums(turns), fingerprint=task.fingerprint(), turns=turns)
    if error:
        row["error"] = error
    if ordered:
        row.update(wall_s=time.monotonic() - started, tool_attempts=attempted, tool_correct=correct,
                   tool_required=sum(len(turn.calls) for turn in task.turns))
    return row


def run_legacy(base, model, name, args, send):
    try:
        row = trial(base, model, name, args.seed, args.effort, args.temperature, args.limit,
                    args.strict_format, send=send, top_k=args.top_k)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        row = dict(case=name, seed=args.seed, passed=False, seconds=0, turns=[],
                   reason=f"error: {type(e).__name__}: {e}", error=f"{type(e).__name__}: {e}")
    sums = usage_sums(row["turns"]) if row["turns"] else {}
    return dict(row, category="legacy", effort=args.effort, fingerprint=legacy_fingerprint(name),
                **{k: v for k, v in sums.items() if k not in row})


def summarize(rows):
    cats = defaultdict(lambda: dict(passed=0, total=0, errors=0, seconds=0.0, tokens=0))
    for row in rows:
        for key in (row.get("category", "legacy"), "all"):
            c = cats[key]
            c["total"] += 1
            c["passed"] += bool(row["passed"])
            c["errors"] += "error" in row
            c["seconds"] += row.get("seconds", 0)
            c["tokens"] += row.get("tokens", 0)
    return dict(cats)


def process_sample(pid):
    # Darwin rusage_info_v6 (sys/resource.h): phys_footprint, proc_start_abstime, energy_nj.
    data = (ctypes.c_uint64 * 64)()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if lib.proc_pid_rusage(pid, 6, ctypes.byref(data)):
        raise OSError(ctypes.get_errno(), f"cannot measure server PID {pid}")
    return data[9], data[10], data[42]


def agent_summary(rows):
    successes = sum(row["passed"] for row in rows)
    wall = sum(row["wall_s"] for row in rows)
    required = sum(row["tool_required"] for row in rows)
    attempts = sum(row["tool_attempts"] for row in rows)
    correct = sum(row["tool_correct"] for row in rows)
    prompts = sum(row["prompt_tokens"] for row in rows)
    cached = sum(row["cached_tokens"] for row in rows)
    usage = [t["response"].get("usage") or {} for row in rows for t in row["turns"]]
    cache_known = all("prompt_tokens" in u and "cached_tokens" in (u.get("prompt_tokens_details") or {})
                      for u in usage)
    complete = not any("error" in row for row in rows)
    energies = [row.get("energy_j") for row in rows]
    energy = sum(energies) if all(e is not None for e in energies) else None
    return dict(successes=successes, tasks=len(rows), success_rate=successes / len(rows), wall_s=wall,
                seconds_per_success=wall / successes if complete and successes else None,
                tool_correct=correct, tool_attempts=attempts, tool_required=required,
                tool_precision=correct / attempts if attempts else None,
                tool_recall=correct / required if required else None,
                cached_fraction=cached / prompts if cache_known and prompts else None,
                max_endpoint_footprint_bytes=max((r["footprint_bytes"] for r in rows
                                                  if "footprint_bytes" in r), default=None),
                energy_j=energy, joules_per_success=energy / successes
                if complete and successes and energy is not None else None)


def plan(args):
    names = SUITES.get(args.suite, LEGACY if args.suite == "full" else [])
    tasks = []
    if args.suite in ("extended", "full"):
        tasks = eval_tasks.build_tasks(args.gen_seed, args.haystack_tokens)
    elif args.suite == "agent":
        tasks = eval_tasks.agent_tasks(args.gen_seed)
    if args.only:
        keep = args.only.split(",")
        names = [n for n in names if n in keep]
        tasks = [t for t in tasks if t.name in keep]
    return names, tasks


def list_plan(names, tasks, args):
    total_chars = total_limit = 0
    for name in names:
        prompt = name if name == "tool" else (CODE if name in CODE else CASES)[name][0]
        requests = 2 if name == "tool" else 1
        total_chars += len(prompt)
        total_limit += requests * args.limit
        print(f"{name:20} legacy          {len(prompt):7} chars {requests} requests")
    for t in tasks:
        chars = sum(len(x.user) + sum(len(m["content"]) for m in x.history) for x in t.turns)
        chars += len(json.dumps(t.tools)) if t.tools else 0
        requests = sum(len(x.calls) + 1 for x in t.turns)
        limit = sum((len(x.calls) + 1) * x.request.get("max_tokens", max(args.limit, t.min_limit))
                    for x in t.turns)
        total_chars += chars
        total_limit += limit
        print(f"{t.name:20} {t.category:15} {chars:7} chars {requests} requests")
    print(f"{len(names) + len(tasks)} tasks, {total_chars} new prompt characters "
          f"(about {total_chars // 4} tokens before templates), at most {total_limit} output IDs")


def main(argv=None, send=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("output", type=Path, nargs="?", help="JSONL rows, written as each task ends")
    p.add_argument("--port", type=int)
    p.add_argument("--suite", choices=["mixed", "code", "all", "legacy", "extended", "full", "agent"],
                   default="mixed")
    p.add_argument("--server-pid", type=int, help="sample this macOS server's footprint and energy (agent suite)")
    p.add_argument("--seed", type=int, default=117, help="sampling seed sent to the server")
    p.add_argument("--effort", choices=["default", "none", "low", "medium", "high", "xhigh"],
                   default="xhigh", help="send xhigh unless specified, use 'default' for the server profile "
                   "except where the task requires its own settings")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--strict-format", action="store_true",
                   help="add a system instruction specifying machine-readable output")
    p.add_argument("--gen-seed", type=int, default=eval_tasks.GEN_SEED,
                   help="prompt generation seed for the extended tasks")
    p.add_argument("--haystack-tokens", type=int, default=eval_tasks.DEFAULT_HAYSTACK,
                   help="approximate size of each long-context haystack (4 characters a token)")
    p.add_argument("--only", help="comma-separated task names")
    p.add_argument("--results", type=Path,
                   help="summary and full rows as one JSON file (default OUTPUT.results.json)")
    p.add_argument("--timeout", type=float, default=240, help="seconds per HTTP request")
    p.add_argument("--list", action="store_true", help="print the task plan without a server")
    args = p.parse_args(argv)
    names, tasks = plan(args)
    if args.suite == "agent" and not tasks:
        p.error("no agent tasks selected")
    if args.server_pid is not None and (sys.platform != "darwin" or args.suite != "agent"
                                        or not 0 < args.server_pid < 2**31):
        p.error("--server-pid needs a positive PID and --suite agent on macOS")
    if args.list:
        list_plan(names, tasks, args)
        return 0
    if args.output is None or args.port is None:
        p.error("OUTPUT and --port are required unless --list is given")
    base = f"http://127.0.0.1:{args.port}/v1"
    if send is None:
        with urlopen(base + "/models", timeout=15) as f:
            # The CPU voice lanes report active alongside the one resident LLM.
            active, = [m for m in json.load(f)["data"]
                       if m["quench"]["active"] and m["quench"].get("lane", "llm") == "llm"]
        if active["id"] != args.model or active["quench"]["architecture"] not in TOP_K:
            p.error(f"select the requested checkpoint before timing ({', '.join(TOP_K)})")
        send = http_send(base, args.timeout)
    else:
        active = dict(id=args.model, quench=dict(active=True, architecture="test"))
    args.top_k = TOP_K.get(active["quench"]["architecture"], 20)
    legacy_only = args.suite in SUITES
    rows = []
    started = time.time()
    with args.output.open("x") as out:
        for name in names:
            if legacy_only:  # the original behaviour: errors propagate
                row = dict(trial(base, args.model, name, args.seed, args.effort,
                                 args.temperature, args.limit, args.strict_format, send=send,
                                 top_k=args.top_k),
                           category="legacy", effort=args.effort,
                           fingerprint=legacy_fingerprint(name))
            else:
                row = run_legacy(base, args.model, name, args, send)
            rows.append(row)
            print(json.dumps(dict(active=active, **row)), file=out, flush=True)
            print(name, row["passed"], round(row["seconds"], 3), row.get("tokens"),
                  row.get("reasoning"), row["reason"], flush=True)
        for task in tasks:
            if args.server_pid:
                memory, identity, energy = process_sample(args.server_pid)
            row = run_task(task, send, args.model, args.seed, args.effort, args.temperature,
                           args.limit, args.strict_format, top_k=args.top_k)
            if args.server_pid:
                after, current, end = process_sample(args.server_pid)
                if identity != current or end < energy:
                    raise RuntimeError("server changed or energy counter reset during task")
                row.update(footprint_bytes=max(memory, after),
                           energy_j=(end - energy) / 1e9 if end else None)
            rows.append(row)
            print(json.dumps(dict(active=active, **row)), file=out, flush=True)
            print(task.name, row["passed"], round(row["seconds"], 3), row["tokens"],
                  row["reasoning"], row["reason"], flush=True)
    summary = summarize(rows)
    for cat, c in sorted(summary.items()):
        print(f"{cat:16} {c['passed']:3}/{c['total']:<3} errors {c['errors']} "
              f"{c['seconds']:9.2f} s {c['tokens']:8} output IDs", flush=True)
    results = args.results or args.output.with_suffix(".results.json")
    extra = {}
    version = eval_tasks.SUITE_VERSION
    if args.suite == "agent":
        version = eval_tasks.AGENT_VERSION
        extra["agent"] = agent_summary(rows)
        print("agent metrics:", json.dumps(extra["agent"]))
    with results.open("x") as f:
        json.dump(dict(suite_version=version, suite=args.suite,
                       gen_seed=args.gen_seed, haystack_tokens=args.haystack_tokens,
                       model=args.model, active=active, effort=args.effort, seed=args.seed,
                       temperature=args.temperature, limit=args.limit,
                       strict_format=args.strict_format, started=started, finished=time.time(),
                       categories=summary, rows=rows, **extra), f, indent=1, default=str)
    if legacy_only:
        return int(not all(r["passed"] for r in rows))
    if any("error" in r for r in rows):
        return 3
    return int(not all(r["passed"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
