"""Compare two matched pairs of repair reports. Supply A1 B1 A2 B2 even if B2 ran first.

This checks graded outcomes and recorded wall time. Supply --recordings to
also check prompt hashes and output IDs. Check the host and launch order separately.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repair_bench import EXTENDED_TASKS, TASKS, latencies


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
    if type(report.get("extended", False)) is not bool:
        raise ValueError(f"{path}: invalid suite selection")
    tasks = EXTENDED_TASKS if report.get("extended") else TASKS
    if not isinstance(rows, list) or [row["case"] for row in rows] != list(tasks):
        raise ValueError(f"{path}: expected {len(tasks)} repairs in suite order")
    for row in rows:
        if (row["error"] is not None or type(row["passed"]) is not bool
                or row["split"] != tasks[row["case"]].split
                or type(row["tokens"]) is not int or row["tokens"] < 0
                or type(row["wall_s"]) not in (int, float) or row["wall_s"] <= 0):
            raise ValueError(f"{path}: incomplete or invalid result for {row['case']}")
        for field in ("prompt_tokens", "cached_tokens", "footprint_bytes"):
            value = row.get(field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{path}: invalid {field}")
        if not isinstance(row.get("turns", []), list):
            raise ValueError(f"{path}: invalid turns")
        for turn in row.get("turns", []):
            if not isinstance(turn, dict):
                raise ValueError(f"{path}: invalid turn")
            for key in ("first_token_s", "first_visible_s"):
                value = turn.get(key)
                if value is not None and (type(value) not in (int, float) or value < 0):
                    raise ValueError(f"{path}: invalid {key}")
    return report


def totals(runs):
    rows = [row for run in runs for row in run["rows"]]
    wall = math.fsum(r["wall_s"] for r in rows)
    successes = sum(r["passed"] for r in rows)

    def complete(field, aggregate):
        values = [r.get(field) for r in rows]
        return aggregate(values) if None not in values else None

    return dict(model=runs[0]["settings"]["model"], tasks=len(rows), successes=successes,
                wall_s=wall, seconds_per_success=wall / successes if successes else None,
                output_tokens=sum(r["tokens"] for r in rows),
                prompt_tokens=complete("prompt_tokens", sum),
                cached_tokens=complete("cached_tokens", sum),
                peak_endpoint_bytes=complete("footprint_bytes", max),
                **latencies([t for r in rows for t in r.get("turns", [])]))


def recorded_turns(path, report):
    """Read one private server recording, keeping only comparison fields."""
    saved = []
    with path.open(encoding="utf-8") as f:
        if json.loads(f.readline(), object_pairs_hook=unique_keys)["quench_recording"] != 1:
            raise ValueError(f"{path}: expected a Quench recording")
        for line in f:
            entry = json.loads(line, object_pairs_hook=unique_keys)
            if "model" in entry and "turn" not in entry:
                continue
            turn = entry["turn"]
            ids = turn["output"]
            if (not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < 2**32 for t in ids)
                    or not re.fullmatch("[0-9a-f]{16}", turn["prompt_hash"])
                    or type(turn["prompt_tokens"]) is not int or turn["prompt_tokens"] < 1
                    or not isinstance(turn["finish"], str)):
                raise ValueError(f"{path}: invalid recorded turn")
            if not saved and "tools" not in turn["request"] and turn["request"].get("max_tokens") == 8:
                # Exactly one optional ungraded warmup before the first repair.
                saved.append(None)
            else:
                saved.append((turn["prompt_tokens"], turn["prompt_hash"], ids, turn["finish"]))
    if saved and saved[0] is None:
        saved.pop(0)
    turns = [t for row in report["rows"] for t in row["turns"]]
    if not turns or len(turns) != len(saved):
        raise ValueError(f"{path}: recorded turn count does not match report")
    for i, (t, (prompt, _, ids, finish)) in enumerate(zip(turns, saved), 1):
        reply = t["response"]
        if (reply["usage"]["prompt_tokens"] != prompt or reply["usage"]["completion_tokens"] != len(ids)
                or reply["choices"][0]["finish_reason"] != finish):
            raise ValueError(f"{path}: token counts or finish do not match report at turn {i}")
    return saved


def check_recordings(paths, reports, result):
    for i in (0, 2):
        before = recorded_turns(paths[i], reports[i])
        after = recorded_turns(paths[i + 1], reports[i + 1])
        mismatch = next((j for j, (x, y) in enumerate(zip(before, after), 1) if x != y), None)
        if mismatch is None and len(before) != len(after):
            mismatch = min(len(before), len(after)) + 1
        result["pairs"][i // 2].update(recorded_turns=[len(before), len(after)],
                                      first_mismatch=mismatch)
        if mismatch is not None:
            result["regression"] = True


def compare(reports, reference=False):
    if len({canonical(r["rows"]) for r in reports}) != 4:
        raise ValueError("expected four distinct runs")
    if len({(r["suite"], r.get("extended", False), r.get("prefix_sha256")) for r in reports}) != 1:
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
    p.add_argument("--recordings", nargs=4, type=Path, metavar="FILE",
                   help="require matching Quench prompt hashes, finish reasons and output IDs (A1 B1 A2 B2)")
    args = p.parse_args(argv)
    try:
        reports = [load(path) for path in args.reports]
        result = compare(reports, args.reference)
        if args.recordings:
            if args.reference:
                raise ValueError("--recordings requires two Quench builds")
            check_recordings(args.recordings, reports, result)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, IndexError, KeyError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        print(f"repair comparison: {exc}", file=sys.stderr)
        return 2
    return int(result.get("regression", False))


if __name__ == "__main__":
    sys.exit(main())
