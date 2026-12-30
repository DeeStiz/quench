"""Compare two matched pairs of repair reports. Supply A1 B1 A2 B2 even if B2 ran first.

This checks graded outcomes and recorded wall time. Check host conditions, launch
order, model identity and exact output IDs separately.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repair_tasks import TASKS


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def load(path):
    report = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
    canonical(report)  # Reject NaN and infinities anywhere in the record.
    for field in ("suite", "prefix_sha256"):
        if field == "suite" or field in report:
            if not re.fullmatch("[0-9a-f]{64}", report[field]):
                raise ValueError(f"{path}: invalid {field}")
    settings = report["settings"]
    if (not isinstance(settings["model"], str) or not settings["model"].strip()
            or type(settings["max_tokens"]) is not int or settings["max_tokens"] < 1
            or type(settings["temperature"]) not in (int, float) or settings["temperature"] < 0):
        raise ValueError(f"{path}: invalid request settings")
    rows = report["rows"]
    if not isinstance(rows, list) or [row["case"] for row in rows] != list(TASKS):
        raise ValueError(f"{path}: expected the four repairs in suite order")
    for row in rows:
        if (row["error"] is not None or type(row["passed"]) is not bool
                or row["split"] != TASKS[row["case"]].split
                or type(row["tokens"]) is not int or row["tokens"] < 0
                or type(row["wall_s"]) not in (int, float) or row["wall_s"] <= 0):
            raise ValueError(f"{path}: incomplete or invalid result for {row['case']}")
    return report


def totals(runs):
    rows = [row for run in runs for row in run["rows"]]
    wall = math.fsum(r["wall_s"] for r in rows)
    successes = sum(r["passed"] for r in rows)
    return dict(model=runs[0]["settings"]["model"], tasks=len(rows), successes=successes,
                wall_s=wall, seconds_per_success=wall / successes if successes else None,
                output_tokens=sum(r["tokens"] for r in rows))


def compare(reports, reference=False):
    if len({canonical(r["rows"]) for r in reports}) != 4:
        raise ValueError("expected four distinct runs")
    if len({(r["suite"], r.get("prefix_sha256")) for r in reports}) != 1:
        raise ValueError("different suite or history")
    a, b = reports[::2], reports[1::2]
    for side in (a, b):
        if canonical(side[0]["settings"]) != canonical(side[1]["settings"]):
            raise ValueError("request settings changed between repeats")
    def settings(run):
        return {k: v for k, v in run["settings"].items() if not (reference and k == "model")}
    if canonical(settings(a[0])) != canonical(settings(b[0])):
        raise ValueError("different request settings")

    pairs = []
    for i, (before, after) in enumerate(zip(a, b), 1):
        changes = dict(pair=i, new=[], lost=[])
        for x, y in zip(before["rows"], after["rows"]):
            if x["passed"] != y["passed"]:
                changes["new" if y["passed"] else "lost"].append(x["case"])
        pairs.append(changes)
    result = dict(A=totals(a), B=totals(b), pairs=pairs, reference=reference,
                  suite=a[0]["suite"], prefix_sha256=a[0].get("prefix_sha256"))
    if not reference:
        unchanged = not any(pair["new"] or pair["lost"] for pair in pairs)
        result["wall_regression"] = unchanged and result["B"]["wall_s"] > 1.05 * result["A"]["wall_s"]
        result["regression"] = result["wall_regression"] or any(pair["lost"] for pair in pairs)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs=4, type=Path, metavar="REPORT", help="A1 B1 A2 B2")
    p.add_argument("--reference", action="store_true",
                   help="allow model aliases to differ across sides and report without a verdict")
    args = p.parse_args(argv)
    try:
        result = compare([load(path) for path in args.reports], args.reference)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        print(f"repair comparison: {exc}", file=sys.stderr)
        return 2
    return int(result.get("regression", False))


if __name__ == "__main__":
    sys.exit(main())
