"""Export paired stage measurements and actual server speed from a benchmark archive."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from statistics import median

from measure_tool import REQUEST_SHA256

IDENTITY = ["utc", "run", "measurement", "backend", "case", "metric", "unit"]
PROVENANCE = [
    "correct",
    "engine_revision",
    "workload_sha256",
    "native_metallib",
    "report_sha256",
]
BACKEND = IDENTITY.index("backend")
REVISION = PROVENANCE.index("engine_revision") - len(PROVENANCE)


def legacy_revision(folder):
    identity = folder / "identity.json"
    if identity.exists():
        return json.loads(identity.read_bytes())["reference_commit"]
    verification = folder / "verification.json"
    if verification.exists():
        index = json.loads(verification.read_bytes()).get("bundle_index_sha256")
        for other in folder.parent.glob("*/identity.json"):
            inventory = other.parent / "sha256.json"
            if (
                inventory.exists()
                and hashlib.sha256(inventory.read_bytes()).hexdigest() == index
            ):
                return json.loads(other.read_bytes())["reference_commit"]
    return ""


def server_series(p, payload, meta):
    if p.suffix == ".jsonl":
        entries = [json.loads(line) for line in payload.splitlines() if line.strip()]
        if [e.get("mode") for e in entries] != ["cold", "warm"]:
            return
        report = [{e["mode"]: e for e in entries}]
    else:
        report = json.loads(payload)
    if (
        not isinstance(report, list)
        or not report
        or not all("cold" in x and "warm" in x for x in report)
    ):
        return
    revision = meta.get("engine_revision") or legacy_revision(p.parent)
    for case in ("cold", "warm"):
        entries = [pair[case] for pair in report]
        if any(e.get("input_sha256") != REQUEST_SHA256 for e in entries):
            continue
        good = []
        for entry in entries:
            if "tool_ok" in entry:
                correct = entry["tool_ok"] and entry["error"] is None
            else:
                call = entry["call"]
                correct = call["name"] == "lookup_inventory" and json.loads(
                    call["arguments"]
                ) == {"station": "Cedar"}
            good.append(correct)
        metrics = [("first_tool_delta", "s", [e["ttft_s"] for e in entries])]
        for metric, field in [
            ("generation_rate", "generation_tokens_per_second"),
            ("prompt_rate", "prompt_tokens_per_second"),
        ]:
            if all(e["usage"].get(field) is not None for e in entries):
                metrics.append(
                    (metric, "tokens/s", [e["usage"][field] for e in entries])
                )
        for metric, unit, values in metrics:
            yield (
                ("server", meta.get("backend", "omlx"), case, metric, unit),
                values,
                good,
                (revision, REQUEST_SHA256, ""),
            )


def gate_series(payload, meta):
    report = json.loads(payload)
    if (
        not isinstance(report, dict)
        or "cases" not in report
        or "parity_passed" not in report
    ):
        return
    # Preserve older archives that predate memory validity fields.
    if report.get("run_memory", {}).get("memory_window_valid") is False:
        return
    kind = "full_gate" if report["full_fixture_coverage"] else "stage_experiment"
    inventory = meta.get("bundle_inventory_sha256", "")
    for case, data in sorted(report["cases"].items()):
        if data.get("memory_window_valid") is False:
            continue
        pairs = data["pairs"]
        correct = [
            all(not f["outside"] for f in pair["outputs"].values())
            and not pair["routing"].get("outside_exact_cutoff_tie", 0)
            for pair in pairs
        ]
        for arm in ("reference", "native"):
            revision = (
                report["reference_commit"]
                if arm == "reference"
                else meta.get("git_commit", "")
            )
            lib = report["metallib_sha256"] if arm == "native" else ""
            times = [pair[arm + "_s"] * 1000 for pair in pairs]
            yield (
                (kind, arm, case, "dispatch_and_completion", "ms"),
                times,
                (correct if arm == "native" else [True] * len(times)),
                (revision, inventory, lib),
            )

        for field, metric in (
            ("native_gpu_s", "gpu_execution_interval"),
            ("native_submitter_cpu_s", "submitter_cpu_time"),
        ):
            if all(field in pair for pair in pairs):
                yield (
                    (kind, "native", case, metric, "ms"),
                    [pair[field] * 1000 for pair in pairs],
                    correct,
                    (meta.get("git_commit", ""), inventory, report["metallib_sha256"]),
                )


def fixed_token_series(payload, meta):
    report = json.loads(payload)
    for case, data in report["cases"].items():
        for arm, pairs in data["arms"].items():
            native = arm.startswith("quench-")
            revision = meta.get("git_commit", "") if native else report["reference_commit"]
            lib = report["metallib_sha256"] if native else ""
            metrics = (("decode_rate", "tokens/s", "rate"), ("first_id", "s", "first"),
                       ("peak_process_footprint", "bytes", "peak"))
            for metric, unit, key in metrics:
                yield (
                    ("fixed_token_generation", arm, case, metric, unit),
                    [p[key] for p in pairs], [p["matches"] for p in pairs],
                    (revision, data["workload_sha256"], lib),
                )


def rows(root, samples):
    files = chain.from_iterable(
        root.rglob(n)
        for n in ("timings.json", "results.json", "client.jsonl", "timings.jsonl", "fixed-tokens.json")
    )
    for p in sorted(files):
        run = p.parent
        metadata = run / "run.json"
        meta = json.loads(metadata.read_bytes()) if metadata.exists() else {}
        utc = (
            meta.get("started_utc")
            or datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat()
        )
        payload = p.read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        if p.name == "fixed-tokens.json":
            series = fixed_token_series(payload, meta)
        elif p.name == "results.json":
            series = gate_series(payload, meta)
        else:
            series = server_series(p, payload, meta)
        for identity, values, correct, provenance in series:
            fields = [utc, str(run.relative_to(root)), *identity]
            if samples:
                for trial, (v, ok) in enumerate(
                    zip(values, correct, strict=True), start=1
                ):
                    yield [*fields, trial, v, ok, *provenance, sha]
            else:
                yield [
                    *fields,
                    len(values),
                    median(values),
                    min(values),
                    max(values),
                    all(correct),
                    *provenance,
                    sha,
                ]


def public_revisions(table, commits, renamed):
    """Replace renamed Quench commits, and refuse any that this history lacks."""
    missing = set()
    for row in table:
        revision = row[REVISION]
        if not revision or not row[BACKEND].startswith(("native", "quench")):
            continue
        row[REVISION] = renamed.get(revision, revision)
        if row[REVISION] not in commits:
            missing.add(revision)
    if missing:
        raise SystemExit(
            "These Quench commits are not in this checkout's history: "
            + ", ".join(sorted(missing))
            + ". If history was rewritten, pass --commit-map."
        )
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--samples", action="store_true", help="export each measured trial")
    p.add_argument(
        "--commit-map",
        type=Path,
        help="old and new commit on each line, for runs recorded before a history rewrite",
    )
    a = p.parse_args()
    renamed = {}
    if a.commit_map:
        renamed = dict(line.split() for line in a.commit_map.read_text().splitlines())
    history = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-list", "HEAD"], text=True
    )
    table = public_revisions(
        sorted(rows(a.archive, a.samples)), set(history.split()), renamed
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    measures = ["trial", "value"] if a.samples else ["trials", "median", "min", "max"]
    writer.writerow([*IDENTITY, *measures, *PROVENANCE])
    writer.writerows(table)


if __name__ == "__main__":
    main()
