"""Grade several offline Lean runs together, sharing only identical proof checks.

Pass one raw JSONL per run directory. Checker seconds are amortized across
all copies of a task and answer. Generation time and prior attempts are intact.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

import lean_bench as bench


def pool(args):
    if not math.isfinite(args.check_timeout) or args.check_timeout <= 0:
        raise ValueError("expected a positive checker timeout")
    name = args.output_name
    if not name or name != Path(name).name or name == "..":
        raise ValueError("--output-name must be a filename")
    tasks, runs, inputs = {}, {}, set()
    groups = defaultdict(list)
    for raw in args.raw:
        stat = raw.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in inputs or not raw.is_file():
            raise ValueError(f"duplicate or invalid input {raw}")
        inputs.add(identity)
        out = raw.parent.resolve() / name
        if out in runs or os.path.lexists(out):
            raise ValueError(f"output already exists or is shared: {out}")
        selected, saved = bench.read_tasks(argparse.Namespace(
            tasks=args.tasks, mode="grade", input=raw, ids=None))
        runs[out] = list(saved.values())
        for key, row in saved.items():
            if tasks.setdefault(key, selected[key]) != selected[key]:
                raise ValueError(f"{key}: corpus changed while loading runs")
            a = row["attempts"][-1]
            if a["status"] == "ungraded":
                if (not isinstance(a["candidate"], str)
                        or a["finish_reason"] not in ("stop", "length", "tool_calls")):
                    raise ValueError(f"{key}: invalid recorded answer")
                groups[key, a["candidate"], a["finish_reason"]].append(row)

    bench.grade(args, tasks, [group[0] for group in groups.values()])
    for group in groups.values():
        result = group[0]["attempts"][-1]
        if result["status"] not in ("pass", "fail"):
            raise ValueError(f"{group[0]['id']}: {result['diagnostic']}")
        seconds = result["checker_s"] / len(group)
        for row in group:
            row["attempts"][-1].update(status=result["status"], diagnostic=result["diagnostic"],
                                       checker_s=seconds, checker_copies=len(group))

    # Validate every row before writing the first run. Exclusive creation also
    # protects results written by another process while the checker was running.
    outputs = {}
    for out, rows in runs.items():
        lines = []
        for row in rows:
            bench.finish(row)
            if (row["checker_s"] is None or row["checker_s"] < 0 or row["request_s"] < 0
                    or "error" in row):
                raise ValueError(f"{row['id']}: invalid timing or infrastructure error")
            lines.append(json.dumps(row, allow_nan=False))
        outputs[out] = "\n".join(lines) + "\n"
    for out, text in outputs.items():
        with out.open("x") as f:
            f.write(text)
    print(f"{len(groups)} distinct answers across {sum(map(len, groups.values()))} pending attempts")
    for out, rows in runs.items():
        print(f"{out}  {sum(r['passed'] for r in rows)}/{len(rows)} passed")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", type=Path, help="trusted local output of lean_corpus.py")
    p.add_argument("raw", nargs="+", type=Path, help="generate or retry JSONL files")
    p.add_argument("--output-name", default="pooled.jsonl", help="new filename beside each input")
    p.add_argument("--lean", default="lean")
    p.add_argument("--lean-path", help="LEAN_PATH for the checker")
    p.add_argument("--check-timeout", type=float, default=360., help="seconds per checker batch")
    try:
        pool(p.parse_args(argv))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as e:
        print(f"Lean grading failed: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
