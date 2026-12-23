"""Export matched Quench runs as CSV. Pass --summary for four-round medians."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def observations(path):
    lines = path.read_text().splitlines()
    meta = json.loads(lines[0])
    if any(meta["attention_diffs"]):
        raise ValueError(f"{path}: attention mismatch")
    groups = {}
    for line in lines[1:]:
        entry = json.loads(line)
        if "shapes" in entry:
            continue
        result = entry["result"]
        model, task = entry["model"], entry["workload"]
        key = model, task, entry["variant"]
        inputs = meta["inputs"][model]
        prompt = inputs["prompts"][{"code": 0, "mixed": 0, "copy": 1, "long": 2}[task]]
        ids = result["generated_ids"]
        if not entry["match"] or len(prompt) != result["prompt_ids"]:
            raise ValueError(f"{path}: mismatch {key}")

        def swapouts(when):
            return int(entry[when]["vm_stat"].split("Swapouts:")[1].split(".")[0].strip())

        groups.setdefault(key, []).append(dict(
            trial=path.stem, model=model, task=task, variant=entry["variant"],
            prompt=len(prompt), tokens=len(ids), round=entry["round"],
            first=result["first_id_s"], decode=result["decode_wall_s"],
            total=result["first_id_s"] + result["decode_wall_s"],
            rate=result["decode_tokens_s"], gpu=result["decode_gpu_s"],
            proposed=result["mtp"]["proposed"], accepted=result["mtp"]["accepted"],
            peak=result["peak_process_bytes"], metal=result["metal_allocated_bytes"],
            setup=result["load_and_setup_s"], elapsed=entry["elapsed"],
            thermal=max(result["thermal"]), swapouts=swapouts("after")-swapouts("before"),
            checkpoint=digest(inputs["identity"]), prompt_hash=digest(prompt), ids=digest(ids)))
    for (model, task, variant), runs in groups.items():
        base = groups[model, task, "base"]
        if sorted(r["round"] for r in runs) != list(range(4)):
            raise ValueError(f"{path}: missing or duplicate rounds for {model} {task} {variant}")
        if any(r["ids"] != base[0]["ids"] for r in runs):
            raise ValueError(f"{path}: ID mismatch for {model} {task} {variant}")
        yield runs, base


def summary(runs, base):
    row = {k: runs[0][k] for k in ("trial", "model", "task", "variant", "prompt", "tokens")}
    for k in ("first", "decode", "total", "rate", "gpu", "proposed", "accepted"):
        row[k] = round(median(r[k] for r in runs), 6)
    row["min_rate"] = min(r["rate"] for r in runs)
    row["max_rate"] = max(r["rate"] for r in runs)
    row["total_wins"] = sum(r["total"] < b["total"] for r, b in zip(runs, base, strict=True))
    row["max_thermal"] = max(r["thermal"] for r in runs)
    row["swapouts"] = sum(r["swapouts"] for r in runs)
    return row


if __name__ == "__main__":
    compact = sys.argv[1:2] == ["--summary"]
    rows = []
    for path in map(Path, sys.argv[2:] if compact else sys.argv[1:]):
        for runs, base in observations(path):
            rows.extend([summary(runs, base)] if compact else runs)
    if not rows:
        raise SystemExit("usage: shared_results.py [--summary] TRIAL.jsonl ...")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
