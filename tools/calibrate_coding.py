"""Compare native coding plans on four graded repairs, offline from normal inference.

Use --dry-run first. Reserve an exclusive quench-build benchmark window for
measurement. On Macs without the router, stop other GPU work and use --idle-mac.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))  # Also find the bundled modules under python -I.
import memory_probe as bench
from memory_probe import MemoryProbe
from reasoning_bench import http_send, process_sample
import repair_bench as repair


def remaining(deadline, cap):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("coding calibration deadline")
    return min(cap, left)


def isolated(idle_mac):
    if (not idle_mac or shutil.which("quench-build") or
            (Path.home() / ".local/bin/quench-build").exists() or
            "QUENCH_SLOT" in os.environ or "BUILD_ROUTER_PID" in os.environ):
        bench.isolated()
    elif subprocess.run(["pgrep", "-x", "quench-server"], stdout=subprocess.DEVNULL).returncode != 1:
        raise RuntimeError("cannot confirm that quench-server stopped")


def plans(args, deadline):
    """The CLI owns model lookup, memory planning, fingerprints and server flags."""
    result = []
    suite = repair.suite_id()
    drafts = [] if args.require_draft else [""]
    if args.dflash:
        drafts.append(str(args.dflash.resolve()))
    for draft in drafts:
        for reasoning in ("unlimited", "auto"):
            cmd = [args.quench, "optimize", args.model, "--workload", "coding",
                   "--capacity", str(args.capacity), "--calibration-plan", "--reasoning-budget", reasoning]
            rows = (args.dflash_max_rows or 0) if draft else 0
            if draft:
                cmd += ["--dflash", draft]
            if rows:
                cmd += ["--dflash-max-rows", str(rows)]
            item = json.loads(subprocess.check_output(cmd, timeout=remaining(deadline, 30)))
            plan, argv = item["plan"], item["argv"]
            expected = dict(capacity=args.capacity, reasoning=reasoning, draft=draft, rows=rows, suite=suite)
            if (not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(a, str) for a in argv)
                    or "--port" in argv or not Path(plan["model"]).is_absolute()
                    or str(Path(argv[1]).resolve()) != plan["model"]
                    or any(plan.get(k) != v for k, v in expected.items())
                    or result and plan["model"] != result[0]["plan"]["model"]):
                raise ValueError("native calibration plan does not match model, settings or repair suite")
            result.append(item)
    return result


def active_model(url, server, deadline):
    limit = min(time.monotonic() + 60, deadline)
    while server.poll() is None:
        try:
            with urlopen(url + "/models", timeout=remaining(limit, 3)) as f:
                catalog = json.load(f)["data"]
        except OSError:
            time.sleep(remaining(limit, .2))
            continue
        model, = [m for m in catalog if m["quench"]["active"] and m["quench"].get("lane", "llm") == "llm"]
        return model
    raise RuntimeError(f"quench-server exited with status {server.returncode}")


def measure(item, deadline):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"

    def send(data):
        return http_send(url, timeout=remaining(deadline, 120))(data)

    server = subprocess.Popen([*item["argv"], "--port", str(port)], stdout=subprocess.DEVNULL)
    try:
        model = active_model(url, server, deadline)
        plan, meta = item["plan"], model["quench"]
        if (model["context_length"] != plan["capacity"] or "tools" not in meta["capabilities"]
                or meta.get("kv_cache") != "bf16" or meta.get("prefill") != "bf16"
                or bool(plan["draft"]) != ("dflash_max_rows" in meta)
                or plan["rows"] and meta.get("dflash_max_rows") != plan["rows"]):
            raise ValueError("active model does not match the requested coding plan or lacks tools")
        # An explicit effort would cancel the very profile we are measuring.
        settings = dict(model=model["id"], temperature=0, max_tokens=384)
        primer = dict(settings, messages=[dict(role="user", content="Say ok.")], max_tokens=8)
        if not json.loads(send(json.dumps(primer).encode()))["choices"]:
            raise ValueError("empty warmup response")
        cool_until = min(deadline, time.monotonic() + 120)
        before = bench.thermal()
        while before == 1 and time.monotonic() < cool_until:
            time.sleep(min(2, max(0, cool_until - time.monotonic())))
            before = bench.thermal()
        if before:
            return dict(valid=False, thermal=[before], reason="not nominal after cooldown")
        rows = []
        with MemoryProbe(lambda: process_sample(server.pid)[0]) as probe:
            for name in repair.TASKS:
                row = repair.run_task(name, settings, send)
                if row["error"]:
                    raise RuntimeError(f"{name}: {row['error']}")
                row.pop("turns")
                rows.append(row)
                probe.check()
        after = bench.thermal()
        memory = probe.report()
        valid = (after == 0 and memory["memory_window_valid"] and memory["normal_pressure"]
                 and memory["host_swapout_delta"] == 0 and all(r["tokens"] for r in rows))
        if server.poll() is not None:
            raise RuntimeError("server exited during calibration")
        return dict(valid=valid, thermal=[before, after], peak_bytes=probe.peak, **memory,
                    effective_effort=meta.get("thinking", {}).get("default"),
                    draft_mode=meta.get("draft_mode"), cases=rows,
                    successes=sum(r["passed"] for r in rows), wall_s=sum(r["wall_s"] for r in rows),
                    output_tokens=sum(r["tokens"] or 0 for r in rows))
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def choose(items, trials):
    """The first plan is native. Only compare speed when it passed every repair."""
    pairs = [[t for t in trials if t["index"] == i] for i in range(len(items))]
    valid = [len(pair) == 2 and all(t["valid"] and math.isfinite(t["wall_s"]) and t["wall_s"] > 0
                                  for t in pair) for pair in pairs]
    if not valid[0]:
        raise RuntimeError("missing valid native baseline")
    passed = [valid[i] and all(t["successes"] == 4 for t in pair) for i, pair in enumerate(pairs)]
    choices = []
    for i, pair in enumerate(pairs):
        if not passed[i]:
            continue
        if i and passed[0] and any(t["wall_s"] > .97 * base["wall_s"]
                                   for t, base in zip(pair, pairs[0])):
            continue
        choices.append(dict(plan=items[i]["plan"], trials=2, successes=8,
                            seconds_per_success=sum(t["wall_s"] for t in pair) / 8,
                            peak_bytes=max(t["peak_bytes"] for t in pair),
                            output_tokens=sum(t["output_tokens"] for t in pair)))
    if not choices and not all(valid):
        raise RuntimeError("insufficient valid trials")
    return min(choices, key=lambda c: c["seconds_per_success"], default=None)


def save(path, plan, choice):
    """Replace a tested scope atomically, dropping stale recommendations on a failed retest."""
    try:
        previous = json.loads(path.read_text())
    except FileNotFoundError:
        if choice is None:
            return
        previous = dict(version=1, profiles=[])
    if previous["version"] != 1 or not isinstance(previous["profiles"], list):
        raise ValueError("unknown coding profile format")
    keep = [p for p in previous["profiles"] if p["plan"]["model"] != plan["model"]
            or p["plan"]["capacity"] != plan["capacity"]]
    if choice:
        keep.append(choice)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(dict(version=1, profiles=keep[-128:]), tmp, allow_nan=False)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--capacity", type=int, default=8192)
    bundled = TOOLS.parent / "quench"
    p.add_argument("--quench", default=str(bundled) if bundled.is_file() else "build/quench")
    p.add_argument("--dflash", type=Path)
    p.add_argument("--dflash-max-rows", type=int)
    p.add_argument("--require-draft", action="store_true",
                   help="keep the supplied assistant fixed and compare only reasoning settings")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--idle-mac", action="store_true", help="no build router installed and no other GPU work")
    p.add_argument("--seconds", type=int, default=500)
    p.add_argument("--cooldown", type=int, default=0,
                   help="minimum idle seconds between fresh launches, included in the deadline")
    p.add_argument("--report", type=Path)
    args = p.parse_args(argv)
    if args.capacity < 4096 or not 1 <= args.seconds <= 570:
        p.error("need at least 4096 positions and 1 to 570 seconds")
    if not 0 <= args.cooldown < args.seconds:
        p.error("cooldown must be nonnegative and shorter than the deadline")
    if args.require_draft and not args.dflash:
        p.error("--require-draft needs --dflash")
    if args.dflash_max_rows is not None and (not args.dflash or args.dflash_max_rows < 2):
        p.error("--dflash-max-rows needs --dflash and at least two rows")
    path = Path(os.getenv("QUENCH_CODING_PROFILES") or Path.home() / ".quench/coding.json")
    if args.report and (not args.report.parent.is_dir() or args.report.exists()
                        or args.report.resolve() == path.resolve()):
        p.error("choose a new report path distinct from the profile")
    deadline = time.monotonic() + args.seconds
    report = dict(trials=[], dry_run=args.dry_run, cooldown=args.cooldown)
    output = None
    try:
        if args.report:
            output = open(args.report, "x", opener=lambda f, flags: os.open(f, flags, 0o600))
        items = report["plans"] = plans(args, deadline)
        if args.dry_run:
            print(json.dumps(items, indent=2))
            return 0
        order = list(range(len(items)))
        for i in order + order[::-1]:
            if report["trials"] and args.cooldown:
                if remaining(deadline, args.cooldown) < args.cooldown:
                    raise TimeoutError("insufficient time for cooldown")
                time.sleep(args.cooldown)
            isolated(args.idle_mac)
            remaining(deadline, 1)
            trial = dict(index=i, **measure(items[i], deadline))
            report["trials"].append(trial)
            print(json.dumps({k: v for k, v in trial.items() if k != "cases"}), flush=True)
            isolated(args.idle_mac)
        if plans(args, deadline) != items:
            raise ValueError("plans changed during calibration")
        choice = report["choice"] = choose(items, report["trials"])
        save(path, items[0]["plan"], choice)
        print(json.dumps(dict(profile=str(path), choice=choice)))
        return 0 if choice else 1
    except (KeyError, IndexError, ValueError, TypeError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
        print(f"coding calibration: {exc}", file=sys.stderr)
        return 2
    finally:
        if output:
            with output:
                json.dump(report, output, allow_nan=False)


if __name__ == "__main__":
    sys.exit(main())
