"""Compare a Nano GGUF's native drafts and SSD reads with resident plain decoding.

Use --dry-run first. The actual check needs an exclusive GPU window.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def trial(model, ids, depth, gib, capacity):
    # Always replay the same prompt rows. Reusing a previous split prefill on
    # only one side can change the final BF16 scores even with matching IDs.
    sampling = dict(temperature=0.65, top_k=16, top_p=0.94, seed=413)
    greedy = dict(ids=ids, max_tokens=24, splits=[9, 40, 82])
    sampled = dict(ids=ids, max_tokens=12, sampling=sampling)
    requests = [
        dict(open=dict(model=str(model), capacity=capacity, chunk=64, mtp=depth,
                       expert_gib=gib, metallib=str(ROOT / "build/stages.metallib"))),
        dict(**greedy, logits=True, measure=True),
        dict(**sampled, logits=True, measure=True),
        dict(**sampled, splits=greedy["splits"], logits=True, measure=True),
        dict(**sampled, preempt_at=3),
        dict(ids=ids[:15], max_tokens=4),
        dict(ids=[], max_tokens=12, resume_turn=True, logits=True),
        dict(close=True),
    ]
    result = subprocess.run([ROOT / "build/stream_cli"], check=True, text=True,
                            input="".join(json.dumps(r) + "\n" for r in requests),
                            stdout=subprocess.PIPE)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(rows) == len(requests) and rows[0]["opened"] and rows[-1]["closed"]
    assert not any("error" in row for row in rows), [r.get("error") for r in rows]
    assert rows[4].get("paused") and rows[4]["out"] + rows[6]["out"] == rows[2]["out"]
    assert rows[6]["logits"] == rows[2]["logits"]
    assert all(r["reused"] == 0 for r in rows[1:4])
    assert [r["chunks"] for r in rows[1:4]] == [4, 2, 4]
    if depth:
        assert 0 < rows[1]["accepted"] <= rows[1]["proposed"]
    if gib:
        assert all(rows[1]["experts"][stage][1] > 0 for stage in ("prompt", "reply"))
    print("depth", depth, "expert GiB", gib or "all", "paused after", len(rows[4]["out"]),
          "scores", *(hashlib.sha256(bytes.fromhex(r["logits"])).hexdigest()[:12]
                      for r in rows[1:4]), flush=True)
    return [(r["out"], r["logits"]) for r in rows[1:4]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--capacity", type=int, default=2048,
                        help="use 65536 to exercise growing target caches with MTP and SSD")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    with (ROOT / "benchmarks/nemochonk-gguf-2026-12-25.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["case"] == "fish" and r["engine"] == "quench")
    ids = [int(i) for i in row["prompt_ids"].split()]
    assert len(ids) == 83
    assert (ROOT / "build/stream_cli").is_file() and (ROOT / "build/stages.metallib").is_file()
    for opts in ([], ["--mtp", "3", "--expert-memory", "8"]):
        subprocess.run([ROOT / "build/quench", "check", args.model, "--capacity", str(args.capacity),
                        "--chunk", "64", *opts], check=True, stdout=subprocess.DEVNULL)
    if args.dry_run:
        print("Nano GGUF stream inputs and plans ready")
        return
    if os.environ.get("QUENCH_SLOT") != "exclusive" or not os.environ.get("BUILD_ROUTER_PID"):
        raise SystemExit("use quench-build gpu with an exclusive slot")
    plain = trial(args.model, ids, 0, 0, args.capacity)
    for depth, gib in ((1, 0), (2, 0), (0, 8), (3, 8)):
        assert trial(args.model, ids, depth, gib, args.capacity) == plain, (depth, gib)
    print("Nano GGUF plain, MTP, SSD and pause paths match")


if __name__ == "__main__":
    main()
