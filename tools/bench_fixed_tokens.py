"""Compare fixed-token requests in fresh processes on one pinned Mac."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from statistics import median
from memory_probe import wait_for_idle_memory
from pin_check import PIN, digest
from prompt_chunks import prompt_chunks

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
CASES = {"japan": ([279, 6511, 314, 6124], 4), "coffee": ([34, 2492, 933, 220], 1)}


class IneligibleRun(Exception):
    pass


def run_arm(arm, case, folder, args):
    ids, width = CASES[case]
    prefix = [sys.executable, "-u"]
    if arm.startswith("omlx-"):
        command = [*prefix, TOOLS / "mtp_reference.py", args.model, args.bundle,
                   "--mtp", str(args.depth if arm == "omlx-mtp" else 0)]
    else:
        command = [*prefix, ROOT / "tests" / "reference" / "reference_generate.py", args.model, "--omlx-prefill-schedule"]
        if arm == "quench-mtp":
            command.extend(["--mtp", str(args.depth)])
    command.extend(["--ids", *map(str, ids), "--chunk", str(width), "--tokens", str(args.tokens)])
    filename = folder / (arm + ".log")
    with filename.open("x") as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        diagnostic = filename.read_text()
        if any(reason in diagnostic for reason in
               ("invalid measurement window", "host memory did not settle", "RuntimeError: pressure=")):
            raise IneligibleRun(f"memory exclusion in {filename}")
        raise RuntimeError(f"arm exited with status {proc.returncode}, see {filename}")
    row = json.loads(filename.read_text().splitlines()[-1])
    (folder / (arm + ".json")).write_text(json.dumps(row, indent=2) + "\n")
    if row["thermal"] != [0, 0] or row["swapout_delta"] != 0:
        raise IneligibleRun(f"thermal or swap exclusion in {filename}")
    if row["input_ids"] != ids or row["chunk"] != width or len(row["generated_ids"]) != args.tokens:
        raise ValueError(f"incomplete request in {filename}")
    if row["prefill_rows"] != [len(t) for t in prompt_chunks(ids, width, reserve_last=True)]:
        raise ValueError(f"prompt call widths differ from the pinned schedule in {filename}")
    if arm.startswith("omlx-") and row["mtp_observed"] != (arm == "omlx-mtp"):
        raise ValueError(f"unexpected pinned MTP activation in {filename}")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--retries", type=int, default=2, help="repeat an entire pair after thermal or memory exclusion")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--depth", type=int, choices=range(1, 8), default=3)
    a = p.parse_args()
    if a.tokens < 2 or a.pairs < 1 or a.retries < 0:
        p.error("expected at least two output tokens and one pair")
    a.output.mkdir(parents=True, exist_ok=False)
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    if "AC Power" not in power:
        p.error("AC power is required for this comparison")
    arms = ["omlx-base", "quench-base", "omlx-mtp", "quench-mtp"]
    summary = {}
    ledger = dict(reference_commit=PIN, metallib_sha256=digest(TOOLS.parent / "build/stages.metallib"),
                  bundle_sha256=digest(a.bundle / "sha256.json"), cases={})
    for case, (ids, width) in CASES.items():
        rows = {arm: [] for arm in arms}
        workload = dict(input_ids=ids, chunk=width, tokens=a.tokens,
                        prefill_rows=[len(t) for t in prompt_chunks(ids, width, reserve_last=True)],
                        mtp_depth=a.depth, bundle_sha256=ledger["bundle_sha256"])
        workload_sha = hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()
        ledger["cases"][case] = dict(workload=workload, workload_sha256=workload_sha, arms=rows)
        for trial in range(a.pairs):
            order = arms if trial % 2 == 0 else list(reversed(arms))
            for attempt in range(a.retries + 1):
                folder = a.output / f"{case}-{trial+1}-attempt-{attempt+1}"
                folder.mkdir()
                try:
                    try:
                        wait_for_idle_memory()
                    except RuntimeError as error:
                        raise IneligibleRun(str(error)) from error
                    run = {arm: run_arm(arm, case, folder, a) for arm in order}
                    break
                except IneligibleRun as error:
                    (folder / "exclusion.txt").write_text(str(error) + "\n")
                    if attempt == a.retries:
                        raise
            print(f"{case} pair {trial+1} completed", flush=True)
            for arm in arms:
                agrees = run[arm]["generated_ids"] == run["omlx-base"]["generated_ids"]
                rows[arm].append(dict(receipt=f"{folder.name}/{arm}.json",
                                      rate=run[arm]["decode_tokens_s"], matches=agrees,
                                      peak=run[arm]["peak_process_bytes"],
                                      first=run[arm]["first_id_s"]))
        summary[case] = {arm: dict(median_tokens_s=median(p["rate"] for p in pairs),
                                   all_greedy_ids_match=all(p["matches"] for p in pairs),
                                   max_process_bytes=max(p["peak"] for p in pairs),
                                   median_first_id_s=median(p["first"] for p in pairs))
                         for arm, pairs in rows.items()}
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (a.output / "fixed-tokens.json").write_text(json.dumps(ledger, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if all(x["all_greedy_ids_match"] for data in summary.values() for x in data.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
