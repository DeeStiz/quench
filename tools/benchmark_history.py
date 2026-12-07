"""Export a local project archive to CSV. Full gates, exploratory stages and server runs retain their workload labels."""

import argparse
import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import median

FIELDS = (
    "utc",
    "run",
    "measurement",
    "backend",
    "case",
    "metric",
    "unit",
    "trials",
    "median",
    "min",
    "max",
    "correct",
    "reference_commit",
    "native_metallib",
    "report_sha256",
)


def format_row(
    utc, run_id, sha, kind, arm, case, metric, unit, values, correct, ref, lib=""
):
    return dict(
        zip(
            FIELDS,
            (
                utc,
                run_id,
                kind,
                arm,
                case,
                metric,
                unit,
                len(values),
                median(values),
                min(values),
                max(values),
                correct,
                ref,
                lib,
                sha,
            ),
            strict=True,
        )
    )


def rows(root):
    for p in sorted([*root.rglob("timings.json"), *root.rglob("results.json")]):
        report = json.loads(p.read_bytes())
        run = p.parent
        is_server = (
            p.name == "timings.json"
            and isinstance(report, list)
            and report
            and all("warm" in x and "cold" in x for x in report)
        )
        if not is_server and (
            not isinstance(report, dict)
            or "cases" not in report
            or "parity_passed" not in report
        ):
            continue
        run_id = str(run.relative_to(root))
        started_path = run / "run.json"
        if started_path.exists():
            utc = json.loads(started_path.read_bytes())["started_utc"]
        else:
            try:
                utc = (
                    datetime.strptime(run.name[:16], "%Y%m%dT%H%M%SZ")
                    .replace(tzinfo=UTC)
                    .isoformat()
                )
            except ValueError:
                utc = datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat()
        sha = hashlib.sha256(p.read_bytes()).hexdigest()

        row = partial(format_row, utc, run_id, sha)

        if is_server:
            identity_path = run / "identity.json"
            ref = (
                json.loads(identity_path.read_bytes())["reference_commit"]
                if identity_path.exists()
                else ""
            )
            for case in ("cold", "warm"):
                entries = [pair[case] for pair in report]
                valid = all(e["tool_ok"] and e["error"] is None for e in entries)
                for metric, unit, values in [
                    ("first_tool_delta", "s", [e["ttft_s"] for e in entries]),
                    (
                        "generation_rate",
                        "tokens/s",
                        [e["usage"]["generation_tokens_per_second"] for e in entries],
                    ),
                    (
                        "prompt_rate",
                        "tokens/s",
                        [e["usage"]["prompt_tokens_per_second"] for e in entries],
                    ),
                ]:
                    yield row("server", "omlx", case, metric, unit, values, valid, ref)
            continue
        for case, data in sorted(report["cases"].items()):
            pairs = data["pairs"]
            passed = all(
                not f["outside"] for pair in pairs for f in pair["outputs"].values()
            ) and all(
                not pair["routing"].get("outside_exact_cutoff_tie", 0) for pair in pairs
            )
            for arm in ("native", "reference"):
                times = [pair[arm + "_s"] * 1000 for pair in pairs]
                yield row(
                    "full_gate"
                    if report["full_fixture_coverage"]
                    else "stage_experiment",
                    arm,
                    case,
                    "dispatch_and_completion",
                    "ms",
                    times,
                    passed if arm == "native" else True,
                    report["reference_commit"],
                    report["metallib_sha256"] if arm == "native" else "",
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    a = p.parse_args()
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(
        sorted(
            rows(a.archive),
            key=lambda r: (r["utc"], r["run"], r["case"], r["backend"], r["metric"]),
        )
    )


if __name__ == "__main__":
    main()
