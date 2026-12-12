"""Score bounded Qwen4 tasks on an isolated, already loaded Quench server.

Record the full requests, replies and token usage locally. Never run generated
code or tools. The inventory response is a fixed fixture, not a tool executor.
"""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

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


def trial(base, model, name, seed, effort, temperature, limit, strict_format):
    if name == "tool":
        prompt = ("Call inventory once for depot Willow. Then report available units "
                  "(on hand minus reserved minus damaged) as a bare integer.")
        expected = 173
    else:
        prompt, expected = (CODE if name in CODE else CASES)[name]
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=temperature, top_p=0.95, top_k=20, presence_penalty=0,
                seed=seed, reasoning_effort=effort, max_tokens=limit)
    if strict_format:
        body["messages"].insert(0, dict(role="system", content=(
            "A program parses your final answer. Follow the requested output format exactly. "
            "No Markdown, labels or explanations. Use the requested tool if needed.")))
    if name == "tool":
        body["tools"] = [TOOL]
    turns = []
    passed = False
    for turn in range(2 if name == "tool" else 1):
        req = Request(base + "/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(req, timeout=240) as response:
            raw = response.read()
        elapsed = time.monotonic() - start
        reply = json.loads(raw)
        choice = reply["choices"][0]
        message = choice["message"]
        turns.append(dict(request=json.loads(req.data), response=reply, seconds=elapsed))
        if name != "tool" or turn:
            passed = (choice["finish_reason"] == "stop" and not message.get("tool_calls")
                      and matches(name, message.get("content") or "", expected))
            break
        calls = message.get("tool_calls") or []
        if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
            break
        call = calls[0]
        try:
            args = json.loads(call["function"]["arguments"])
        except (ValueError, TypeError):
            break
        if call["function"]["name"] != "inventory" or args != {"depot": "Willow"}:
            break
        body["messages"].extend([message, dict(role="tool", tool_call_id=call["id"],
                                             content='{"on_hand":238,"reserved":52,"damaged":13}')])
    usage = [t["response"]["usage"] for t in turns]
    return dict(case=name, seed=seed, passed=passed, seconds=sum(t["seconds"] for t in turns),
                tokens=sum(u["completion_tokens"] for u in usage),
                reasoning=sum(u["completion_tokens_details"]["reasoning_tokens"] for u in usage),
                turns=turns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--suite", choices=["mixed", "code", "all"], default="mixed")
    p.add_argument("--seed", type=int, default=117)
    p.add_argument("--effort", choices=["low", "high", "xhigh"], default="xhigh")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--strict-format", action="store_true",
                   help="add a system instruction specifying machine-readable output")
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    with urlopen(base + "/models", timeout=15) as f:
        active, = [m for m in json.load(f)["data"] if m["quench"]["active"]]
    if active["id"] != args.model or active["quench"]["architecture"] != "qwen4":
        p.error("select the requested Qwen4 checkpoint before timing")
    names = [] if args.suite == "code" else [*CASES, "tool"]
    if args.suite != "mixed":
        names.extend(CODE)
    ok = True
    with args.output.open("x") as out:
        for name in names:
            row = trial(base, args.model, name, args.seed, args.effort, args.temperature,
                        args.limit, args.strict_format)
            print(json.dumps(dict(active=active, **row)), file=out, flush=True)
            print(name, row["passed"], round(row["seconds"], 3), row["tokens"], row["reasoning"],
                  flush=True)
            ok &= row["passed"]
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
