"""Run Lean tactic tasks on an isolated, preloaded Quench server.

live runs one batch, checks it, and optionally retries misses with diagnostics.
For separate GPU and CPU phases run generate, grade, retry, grade in that order.
Each stage writes a new JSONL. Grade and retry take --input from the last stage.
Only grade is offline. A proof miss is data. Infrastructure errors exit 3.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from urllib.request import urlopen
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean_check
from reasoning_bench import TOP_K, http_send, process_sample

SYSTEM = ("Complete the Lean 4 proof. Output only the missing tactics, without a leading "
          "'by', Markdown, explanations, new declarations, sorry or admit.")
# The server emits this line after sending its non-streamed completion.
DRAFTS = re.compile(r"prompt (\d+) \(reused (\d+), .*?\) first token ([\d.]+) s, "
                    r"(\d+) tokens .*?drafts (\d+)/(\d+) \(copied (\d+)/(\d+) in (\d+) blocks\)")
OPTIONS = {"temperature", "top_k", "top_p", "presence_penalty", "max_tokens", "seed",
           "reasoning_effort", "reasoning_budget"}
ENGINE_FIELDS = {"name", "fingerprint", "capacity", "chunk", "short_chunk", "narrow_below",
                 "kv_cache", "prefill", "draft", "draft_depth", "draft_vocab", "draft_rows",
                 "copy_gram"}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def index(entries):
    out = {}
    for entry in entries:
        key = entry["id"]
        if not isinstance(key, str) or not key or key in out:
            raise ValueError(f"bad or duplicate task ID {key!r}")
        out[key] = entry
    if not out:
        raise ValueError("empty task selection")
    return out


def same_active(a, b):
    # The catalog also contains host memory estimates, which can change on restart.
    return (all(a.get(k) == b.get(k) for k in ("id", "context_length", "max_model_len"))
            and all(a["quench"].get(k) == b["quench"].get(k) for k in (
                "architecture", "kv_cache", "prefill", "draft_mode", "dflash_max_rows",
                "thinking", "reasoning_budget")))


def read_tasks(args):
    tasks = index(json.loads(args.tasks.read_text()))
    saved = {}
    if args.mode in ("grade", "retry"):
        if not args.input or args.ids:
            raise ValueError("grade and retry require --input and inherit its task selection")
        with args.input.open() as f:
            saved = index(json.loads(line) for line in f)
        tasks = {key: tasks[key] for key in saved}
    elif args.input:
        raise ValueError("--input is only for grade and retry")
    elif args.ids:
        tasks = index(tasks[key] for key in args.ids.split(","))
    plan = digest(list(tasks))
    recorded_engine = None
    for key, task in tasks.items():
        if not all(isinstance(task[k], str) and task[k]
                   for k in ("category", "prefix", "prompt", "full_name")):
            raise ValueError(f"bad task {key}")
        if saved:
            row = saved[key]
            if row["task_count"] != len(tasks) or row["plan_sha256"] != plan:
                raise ValueError("incomplete or reordered input batch")
            first = next(iter(saved.values()))
            if (any(row[k] != first[k] for k in ("model", "settings", "attempt_limit"))
                    or row["active"] != first["active"] and not same_active(row["active"], first["active"])):
                raise ValueError("mixed runs in input")
            if (row["task_sha256"] != digest([SYSTEM, task]) or row["category"] != task["category"]
                    or row["source"] != task.get("source")):
                raise ValueError(f"{key}: task changed since generation")
            statuses = [a["status"] for a in row["attempts"]]
            allowed = {("retry", 1): (["pass"], ["fail"]),
                       ("grade", 1): (["ungraded"],),
                       ("grade", 2): (["pass"], ["fail", "ungraded"])}
            if (statuses not in allowed.get((args.mode, row["attempt_limit"]), ())
                    or statuses[-1] != row["status"]):
                raise ValueError(f"{key}: invalid {args.mode} input status {statuses}")
            if set(row["settings"]) - OPTIONS or row["model"] != row["active"]["id"]:
                raise ValueError(f"{key}: invalid recorded settings or model")
            for a in row["attempts"]:
                if "output_ids" in a or "engine" in a:
                    check_ids(a["output_ids"], a["usage"])
                if "engine" in a:
                    if recorded_engine is not None and a["engine"] != recorded_engine:
                        raise ValueError(f"{key}: different recorded engine")
                    recorded_engine = a["engine"]
    return tasks, saved


def active_model(base, model):
    with urlopen(base + "/models", timeout=15) as f:
        active, = [m for m in json.load(f)["data"] if m["quench"]["active"]
                   and m["quench"].get("lane", "llm") == "llm"]
    if active["id"] != model or active["quench"]["architecture"] not in TOP_K:
        raise ValueError("expected the requested Qwen4, Qwen3.5/3.8, Glimmer or Gemma 4 checkpoint")
    return active


def check_effort(info, effort):
    # Quench otherwise silently rounds unsupported efforts to a nearby level.
    thinking = info.get("thinking", {})
    if effort is not None and (effort not in thinking.get("efforts", [])
                               or effort == "none" and not thinking.get("can_disable")):
        raise ValueError(f"unsupported effort {effort} for {info['architecture']}")


def settings(args, active):
    info = active["quench"]
    arch = info["architecture"]
    check_effort(info, args.effort)
    s = dict(temperature=args.temperature, top_k=TOP_K[arch], top_p=0.95,
             presence_penalty=0, seed=args.seed, max_tokens=args.max_tokens)
    if args.effort:
        s["reasoning_effort"] = args.effort
    if args.reasoning_budget is not None:
        if arch != "qwen4" or not 0 < args.reasoning_budget < args.max_tokens:
            raise ValueError("--reasoning-budget needs Qwen4 and a value below --max-tokens")
        s["reasoning_budget"] = args.reasoning_budget
    return s


def messages(task, attempts):
    msgs = [dict(role="system", content=SYSTEM), dict(role="user", content=task["prompt"])]
    if attempts:
        previous = attempts[0]
        msgs.extend([dict(role="assistant", content=previous["candidate"] or "(no tactic returned)"),
                     dict(role="user", content="The proof failed. Return corrected tactics only.\n"
                          + previous["diagnostic"][:2048])])
    return msgs


def trace_files(args):
    files = list(args.record_dir.glob("quench-*.jsonl")) if args.record_dir else []
    if args.server_log:
        files.append(args.server_log)
    return files


def check_ids(ids, usage):
    # The server records every delivered ID, including any stop token.
    if (not isinstance(ids, list) or len(ids) != usage["completion_tokens"]
            or not all(type(i) is int and i >= 0 for i in ids)):
        raise ValueError("bad or incomplete output IDs in recording")


def previous_engine(path, end):
    # The first measured request may reuse an already loaded model. Scan
    # that file's preceding lines just once if it has no new model header.
    engine = None
    with path.open("rb") as f:
        while f.tell() < end:
            line = f.readline()
            if not line:
                raise ValueError("truncated server recording")
            engine = json.loads(line).get("model", engine)
    return engine


def read_traces(args, offsets, body, attempt, engines):
    """Collect only this isolated server's new lines. Don't time the file I/O."""
    pending = set()
    if args.record_dir:
        pending.add("record")
    if args.server_log:
        pending.add("log")
    deadline = time.monotonic() + 1
    usage = attempt["usage"]
    while pending:
        for path in trace_files(args):
            kind = "log" if path == args.server_log else "record"
            if kind not in pending:
                continue
            with path.open("rb") as f:
                f.seek(offsets.get(path, 0))
                lines = f.read().splitlines(keepends=True)
            for line in lines:
                if not line.endswith(b"\n"):
                    continue
                if kind == "record":
                    entry = json.loads(line)
                    if "model" in entry:
                        engines[path] = entry["model"]
                    turn = entry.get("turn")
                    if turn is None:
                        continue
                    if (turn["request"] != body or turn["finish"] != attempt["finish_reason"]
                            or turn["prompt_tokens"] != usage["prompt_tokens"]):
                        raise ValueError("unrelated turn in recording")
                    if path not in engines:
                        engines[path] = previous_engine(path, offsets.get(path, 0))
                    engine = engines[path]
                    if (not isinstance(engine, dict) or not ENGINE_FIELDS <= engine.keys()
                            or engine["name"] != body["model"]):
                        raise ValueError("missing or mismatched recording model header")
                    check_ids(turn["output"], usage)
                    attempt.update(output_ids=turn["output"], prompt_hash=turn["prompt_hash"],
                                   engine=engine)
                else:
                    m = DRAFTS.search(line.decode(errors="replace"))
                    if not m:
                        continue
                    n, reused, first, out, accepted, proposed, copied, copies, blocks = m.groups()
                    if int(n) != usage["prompt_tokens"] or int(out) != usage["completion_tokens"]:
                        raise ValueError("unrelated request in server log")
                    attempt.update(first_token_s=float(first), draft_accepted=int(accepted),
                                   draft_proposed=int(proposed), copied_accepted=int(copied),
                                   copied_proposed=int(copies), copy_blocks=int(blocks))
                pending.remove(kind)
                break
        if pending:
            if time.monotonic() > deadline:
                raise ValueError(f"missing server trace {sorted(pending)}")
            time.sleep(.005)


def counts(usage):
    counts = dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                  reasoning_tokens=usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
                  cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"))
    for key, value in counts.items():
        if value is None and key in ("reasoning_tokens", "cached_tokens"):
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid {key}")
    if ((counts["cached_tokens"] or 0) > counts["prompt_tokens"]
            or (counts["reasoning_tokens"] or 0) > counts["completion_tokens"]):
        raise ValueError("inconsistent usage counters")
    return counts


def generate(args, send, task, row, generation_id, engines):
    body = dict(row["settings"], model=row["model"], messages=messages(task, row["attempts"]))
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
    offsets = {p: p.stat().st_size for p in trace_files(args)}
    before = process_sample(args.server_pid) if args.server_pid else None
    start = time.monotonic()
    started_ns = time.time_ns()
    raw = send(encoded)
    ended_ns = time.time_ns()
    seconds = time.monotonic() - start
    after = process_sample(args.server_pid) if args.server_pid else None
    reply = json.loads(raw)
    choice, = reply["choices"]
    content = choice["message"]["content"]
    if (reply["model"] != row["model"] or not isinstance(content, (str, type(None)))
            or choice["finish_reason"] not in ("length", "stop", "tool_calls")):
        raise ValueError("malformed reply or different model")
    attempt = dict(candidate=content or "", finish_reason=choice["finish_reason"],
                   generation_id=generation_id, started_ns=started_ns, ended_ns=ended_ns,
                   request_sha256=digest(body), usage=reply["usage"], request_s=seconds,
                   checker_s=None, diagnostic=None, status="ungraded", footprint_bytes=None)
    counts(reply["usage"])
    if before:
        if before[1] != after[1]:
            raise ValueError("server restarted during request")
        attempt.update(footprint_bytes=max(before[0], after[0]), energy_j=(after[2] - before[2]) / 1e9)
    read_traces(args, offsets, body, attempt, engines)
    if row["attempts"] and "engine" in row["attempts"][0]:
        if row["attempts"][0]["engine"] != attempt.get("engine"):
            raise ValueError("retry requires the original recorded engine settings")
    row["attempts"].append(attempt)


def grade(args, tasks, rows):
    pending = []
    for row in rows:
        a = row["attempts"][-1]
        if a["status"] != "ungraded":
            continue
        if a["finish_reason"] != "stop" or not a["candidate"].strip():
            reason = "No tactics returned" if not a["candidate"].strip() else "Incomplete proof"
            a.update(status="fail", diagnostic=f"{reason} (finish={a['finish_reason']})", checker_s=0.)
        else:
            pending.append((tasks[row["id"]], a))
    if pending:
        results = lean_check.check_many([t for t, _ in pending],
                                        [a["candidate"] for _, a in pending],
                                        lean=args.lean, lean_path=args.lean_path,
                                        timeout=args.check_timeout)
        for (_, a), r in zip(pending, results, strict=True):
            status = "error" if r["error"] else "pass" if r["passed"] else "fail"
            a.update(status=status, diagnostic=r["diagnostic"], checker_s=r["elapsed_s"])


def finish(row):
    attempts = row["attempts"]
    status = attempts[-1]["status"]
    verdict = {"pass": True, "fail": False, "ungraded": None, "error": None}
    row.update(status=status, passed=verdict[status], first_pass=verdict[attempts[0]["status"]])
    if status == "error":
        row["error"] = attempts[-1]["diagnostic"]
    usage = [counts(a["usage"]) for a in attempts]
    for key in usage[0]:
        row[key] = sum(u[key] for u in usage) if all(u[key] is not None for u in usage) else None
    row["request_s"] = sum(a["request_s"] for a in attempts)
    timed = all(a["checker_s"] is not None for a in attempts)
    row["checker_s"] = sum(a["checker_s"] for a in attempts) if timed else None
    row["elapsed_s"] = row["request_s"] + row["checker_s"] if timed else None
    # Maximum endpoint physical footprint, not the true server peak.
    row["peak_bytes"] = max((a["footprint_bytes"] for a in attempts
                             if a["footprint_bytes"] is not None), default=None)
    return row


def resume_prefix(path, tasks, rows):
    """Verify the plan and saved attempts before opening a new output."""
    with path.open() as f:
        prefix = list(index(json.loads(line) for line in f).values())
    if len(prefix) >= len(rows):
        raise ValueError("--resume requires a nonempty, incomplete prefix")
    engine = None
    for expected, old in zip(rows, prefix):
        key = expected["id"]
        history = expected["attempts"]
        if not same_active(old["active"], expected["active"]):
            raise ValueError(f"{key}: different active configuration")
        attempts = old["attempts"]
        if history and history[0]["status"] == "pass":
            # Retry carries first-pass successes through without another request.
            if attempts != history:
                raise ValueError(f"{key}: changed first-pass result")
        elif (len(attempts) != len(history) + 1 or attempts[:-1] != history
              or attempts[-1]["status"] != "ungraded" or attempts[-1]["checker_s"] is not None
              or attempts[-1]["diagnostic"] is not None):
            raise ValueError(f"{key}: unexpected resumed attempt history")
        for i, a in enumerate(attempts):
            body = dict(expected["settings"], model=expected["model"],
                        messages=messages(tasks[key], attempts[:i]))
            if (a["request_sha256"] != digest(body) or not a["prompt_hash"]
                    or a["finish_reason"] not in ("stop", "length", "tool_calls")
                    or not isinstance(a["candidate"], str) or not a["output_ids"]
                    or not 0 < a["started_ns"] <= a["ended_ns"] or not a["request_s"] > 0):
                raise ValueError(f"{key}: incomplete or mismatched recorded attempt")
            uuid.UUID(a["generation_id"])
            check_ids(a["output_ids"], a["usage"])
            if (not ENGINE_FIELDS <= a["engine"].keys() or a["engine"]["name"] != expected["model"]
                    or engine is not None and a["engine"] != engine):
                raise ValueError(f"{key}: missing or inconsistent recorded engine")
            engine = a["engine"]
        # Recompute totals and require every other field, including task and
        # plan fingerprints, to match the requested row in this position.
        reconstructed = finish(dict(expected, active=old["active"], attempts=attempts))
        if digest(old) != digest(reconstructed):
            raise ValueError(f"{key}: resumed row differs from requested run")
    rows[:len(prefix)] = prefix
    return len(prefix), engine


def run(args):
    if args.resume and (args.mode not in ("generate", "retry") or not args.record_dir):
        raise ValueError("--resume requires generate or retry and --record-dir")
    tasks, saved = read_tasks(args)
    if args.mode != "grade":
        generation_id = str(uuid.uuid4())
        engines = {}
        batch_engine = None
        if not args.model:
            raise ValueError("--model required for live, generate and retry")
        base = f"http://127.0.0.1:{args.port}/v1"
        active = active_model(base, args.model)
        send = http_send(base, args.timeout)
        opts = settings(args, active)
        for row in saved.values():
            check_effort(active["quench"], row["settings"].get("reasoning_effort"))
            if "engine" in row["attempts"][0] and not args.record_dir:
                raise ValueError("retry requires --record-dir to verify the recorded engine")
            if row["model"] != args.model or not same_active(row["active"], active):
                raise ValueError("retry requires the original model and server configuration")
    plan = digest(list(tasks))
    rows = list(saved.values()) if saved else [
        dict(id=k, category=t["category"], source=t.get("source"), task_sha256=digest([SYSTEM, t]),
             plan_sha256=plan, task_count=len(tasks),
             model=args.model, attempt_limit=args.attempts if args.mode == "live" else 1,
             settings=opts, active=active, attempts=[]) for k, t in tasks.items()]
    if args.mode == "retry":
        for row in rows:
            row["attempt_limit"] = 2
    completed = 0
    if args.resume:
        completed, batch_engine = resume_prefix(args.resume, tasks, rows)
    with args.output.open("x") as out:
        for row in rows[:completed]:
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
        for _ in range(args.attempts if args.mode == "live" else 1):
            if args.mode != "grade":
                for row in rows[completed:]:
                    if not row["attempts"] or row["attempts"][-1]["status"] == "fail":
                        generate(args, send, tasks[row["id"]], row, generation_id, engines)
                        engine = row["attempts"][-1].get("engine")
                        if batch_engine is not None and batch_engine != engine:
                            raise ValueError("engine changed during batch")
                        batch_engine = engine
                    if args.mode in ("generate", "retry"):
                        print(json.dumps(finish(row), allow_nan=False), file=out, flush=True)
            if args.mode in ("grade", "live"):
                grade(args, tasks, rows)
                if any(r["attempts"][-1]["status"] == "error" for r in rows):
                    break
        if args.mode in ("grade", "live"):
            for row in rows:
                print(json.dumps(finish(row), allow_nan=False), file=out)
    return rows


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", type=Path, help="trusted local output of lean_corpus.py")
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=["live", "generate", "grade", "retry"], default="live")
    p.add_argument("--input", type=Path, help="previous JSONL, includes settings used by retry")
    p.add_argument("--resume", type=Path, help="copy a verified recorded prefix and generate the suffix")
    p.add_argument("--ids", help="comma-separated task IDs in request order")
    p.add_argument("--attempts", type=int, choices=[1, 2], default=2, help="live only")
    p.add_argument("--model", "--model-name")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--seed", type=int, default=117)
    p.add_argument("--temperature", type=float, default=0.)
    p.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh"])
    p.add_argument("--reasoning-budget", type=int, help="Qwen4 only")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--timeout", type=float, default=90., help="seconds per HTTP request")
    p.add_argument("--lean", default="lean")
    p.add_argument("--lean-path", help="LEAN_PATH for the checker")
    p.add_argument("--check-timeout", type=float, default=90., help="seconds per checker batch")
    p.add_argument("--server-pid", type=int, help="macOS physical footprint before and after requests")
    p.add_argument("--record-dir", type=Path, help="same dedicated directory as server --record")
    p.add_argument("--server-log", type=Path, help="isolated server log for draft counts")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.server_pid is not None and (sys.platform != "darwin" or not 0 < args.server_pid < 2**31):
            raise ValueError("--server-pid requires macOS and a positive PID")
        if (not 0 < args.port <= 65535 or not 0 < args.max_tokens <= 1048576
                or not 0 <= args.seed < 2**63 or not 0 <= args.temperature <= 2
                or any(not math.isfinite(x) or x <= 0 for x in (args.timeout, args.check_timeout))):
            raise ValueError("invalid port, token budget, seed, temperature or timeout")
        rows = run(args)
        for status in ("pass", "fail", "ungraded", "error"):
            n = sum(r["status"] == status for r in rows)
            if n:
                print(f"{status} {n}/{len(rows)}")
        return 3 if any(r["status"] == "error" for r in rows) else 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as e:
        print(f"Lean evaluation failed: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
