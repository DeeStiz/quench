"""Pair Lean benchmark results and qualify a candidate on separate source files."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from reasoning_compare import mcnemar_exact


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        if key in rows or not key or not row["task_sha256"]:
            raise ValueError(f"{path}: missing identity or duplicate task {key}")
        if (row["status"] not in ("pass", "fail")
                or row["passed"] is not (row["status"] == "pass")
                or type(row["first_pass"]) is not bool):
            raise ValueError(f"{path}: {key} needs a valid grade")
        if row["attempt_limit"] not in (1, 2) or len(row["attempts"]) != (
                1 if row["first_pass"] else row["attempt_limit"]):
            raise ValueError(f"{path}: {key} incomplete attempts")
        for field in ("request_s", "checker_s", "completion_tokens"):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"{path}: invalid {field} for {key}")
        if not row["request_s"]:
            raise ValueError(f"{path}: missing generation time for {key}")
        rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no tasks")
    plan = hashlib.sha256(json.dumps(list(rows)).encode()).hexdigest()
    if any(r["task_count"] != len(rows) or r["plan_sha256"] != plan for r in rows.values()):
        raise ValueError(f"{path}: incomplete task set")
    return rows


def summarize(rows):
    passed = sum(r["passed"] for r in rows)
    request = sum(r["request_s"] for r in rows)
    checker = sum(r["checker_s"] for r in rows)
    tokens = sum(r["completion_tokens"] for r in rows)
    return dict(tasks=len(rows), passed=passed, first_pass=sum(r["first_pass"] for r in rows),
                request_s=request, checker_s=checker, completion_tokens=tokens,
                tokens_per_success=tokens / passed if passed else None,
                seconds_per_success=(request + checker) / passed if passed else None)


def output_ids(row):
    output = []
    for attempt in row["attempts"]:
        ids = attempt.get("output_ids")
        if (not isinstance(ids, list) or not ids or len(ids) != attempt["usage"]["completion_tokens"]
                or any(type(i) is not int or i < 0 for i in ids) or not attempt.get("prompt_hash")):
            return None
        output.append((attempt["prompt_hash"], ids))
    return output


def paired(pairs):
    a, b = zip(*pairs)
    lost = [x["id"] for x, y in pairs if x["passed"] and not y["passed"]]
    gained = [x["id"] for x, y in pairs if y["passed"] and not x["passed"]]
    changed, missing = [], []
    for x, y in pairs:
        left, right = output_ids(x), output_ids(y)
        if left is None or right is None:
            missing.append(x["id"])
        elif left != right:
            changed.append(x["id"])
    return dict(baseline=summarize(a), candidate=summarize(b), lost=lost, gained=gained,
                mcnemar_p=mcnemar_exact(len(lost), len(gained)),
                changed_ids=changed, missing_ids=missing)


def calibration_source(row):
    # Keep all problems from one file on one side, across all categories.
    return int(hashlib.sha256(("lean-eval-1:" + row["source"].split("#", 1)[0]).encode()).hexdigest(), 16) % 3 != 0


def qualify(runs, exact):
    """A local experiment recommendation only. Never modify a serving default."""
    reports = []
    for pairs in runs:
        splits = {}
        for name, train in (("calibration", True), ("holdout", False)):
            group = [(x, y) for x, y in pairs if calibration_source(x) == train]
            if not group:
                return dict(choice="baseline", reason="missing source split")
            stats = paired(group)
            base, candidate = stats["baseline"], stats["candidate"]
            if (len(group) < 3 or not base["passed"] or stats["lost"]
                    or candidate["first_pass"] < base["first_pass"]
                    or exact and (stats["changed_ids"] or stats["missing_ids"])):
                return dict(choice="baseline", reason=f"{name} lacks coverage or loses quality")
            # Amortize all failed generations too. Lean checking is reported separately.
            ratio = (candidate["request_s"] / candidate["passed"]) / (base["request_s"] / base["passed"])
            splits[name] = dict(tasks=len(group), request_seconds_per_success_ratio=ratio)
            if ratio > 0.95:
                return dict(choice="baseline", reason=f"{name} below 5% savings")
        reports.append(splits)
    if len(runs) < 2:
        return dict(choice="baseline", reason="requires a reversed-order repeat", evidence=reports)
    return dict(choice="candidate", evidence=reports)


def configuration(row):
    catalog = row["active"]["quench"]
    engine = row["attempts"][0].get("engine")
    if any(attempt.get("engine") != engine for attempt in row["attempts"]):
        raise ValueError("effective settings changed during retry")
    if engine is None:
        engine = dict(kv_cache=catalog.get("kv_cache"), prefill=catalog.get("prefill"),
                      draft=catalog.get("draft_mode"), draft_rows=catalog.get("dflash_max_rows"))
    return {**row["settings"], "model": row["model"], "architecture": catalog["architecture"],
            "context_length": row["active"]["context_length"],
            "max_model_len": row["active"].get("max_model_len"),
            "dflash_max_rows": catalog.get("dflash_max_rows"),
            **{k: v for k, v in engine.items() if k != "name"},
            "default_effort": catalog.get("thinking", {}).get("default"),
            "default_budget": catalog.get("reasoning_budget")}


def independent(runs):
    """Check actual launch order, including across regraded copies of the same raw data."""
    seen = set()
    end = 0
    for index, pair in enumerate(runs):
        for side in (reversed(pair) if index % 2 else pair):
            attempts = [a for row in side.values() for a in row["attempts"]]
            keys = {a.get("generation_id") for a in attempts}
            if not all(keys) or any(not a.get("engine") for a in attempts):
                return "missing generation or engine record"
            for turn in range(2):
                ids = {row["attempts"][turn]["generation_id"] for row in side.values()
                       if len(row["attempts"]) > turn}
                if len(ids) > 1:
                    return "split generation within a round"
            if seen.intersection(keys):
                return "reused generation"
            seen.update(keys)
            if any(not (end < a["started_ns"] <= a["ended_ns"]) for a in attempts):
                return "expected nonoverlapping runs in alternating order"
            end = max(a["ended_ns"] for a in attempts)
    return None


def compare(runs, vary=(), exact=False):
    first = runs[0]
    matched = []
    for left, right in runs:
        if list(left) != list(right) or list(left) != list(first[0]):
            raise ValueError("task sets or order differ")
        for side in left, right:
            control = configuration(next(iter(side.values())))
            if any(configuration(row) != control for row in side.values()):
                raise ValueError("mixed configurations in one file")
        pairs = []
        for key, a in left.items():
            b = right[key]
            for i, row in enumerate((a, b)):
                for field in ("category", "source", "task_sha256", "attempt_limit"):
                    if not row[field] or row[field] != first[0][key][field]:
                        raise ValueError(f"{key}: unmatched {field}")
                if configuration(row) != configuration(first[i][key]):
                    raise ValueError(f"{key}: changed settings across repeats")
            x, y = configuration(a), configuration(b)
            mismatch = {k for k in x.keys() | y.keys() if (k in x, x.get(k)) != (k in y, y.get(k))}
            if mismatch != set(vary):
                raise ValueError(f"{key}: settings changed {sorted(mismatch)}, declared {sorted(vary)}")
            pairs.append((a, b))
        matched.append(pairs)
    reports = [paired(pairs) for pairs in matched]
    reason = independent(runs)

    def recommend(groups):
        return dict(choice="baseline", reason=reason) if reason else qualify(groups, exact)

    categories = sorted({x["category"] for x in first[0].values()})
    result = dict(runs=reports, exact_required=exact, varied=sorted(vary),
                  settings=[configuration(next(iter(side.values()))) for side in first],
                  overall=recommend(matched), by_category={})
    for category in categories:
        subset = [[(x, y) for x, y in pairs if x["category"] == category] for pairs in matched]
        result["by_category"][category] = recommend(subset)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--repeat", nargs=2, action="append", default=[], type=Path,
                        metavar=("BASE", "CANDIDATE"), help="independent runs, launched in reverse order")
    parser.add_argument("--vary", action="append", default=[],
                        help="one required change in request, engine or server defaults (default_effort, default_budget)")
    parser.add_argument("--exact", action="store_true", help="require matching prompt hashes and complete output token IDs")
    args = parser.parse_args(argv)
    try:
        paths = [(args.baseline, args.candidate), *args.repeat]
        if len({p.resolve() for pair in paths for p in pair}) != 2 * len(paths):
            raise ValueError("each run requires a distinct file")
        report = compare([(load(a), load(b)) for a, b in paths], args.vary, args.exact)
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(args.exact and any(r["changed_ids"] or r["missing_ids"] for r in report["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
