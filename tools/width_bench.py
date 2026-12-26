"""Train a greedy verification-width selector and time unforced Qwen4 decodes."""
import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

from adapter_bench import digest
from block_oracle import STOCK
from competitive_bench import isolated
from fit_width import choose, fit
from learned_bench import TRAIN, CALIBRATE, CONTROL
from router_bench import CASES, TOKENS, generate, prepare

EXE = Path("build/quench-width-router")
PRIOR = ([0.0] * 8, [1 + 0.082 * i for i in range(6)], 0.020)


def inputs(args):
    texts = TRAIN | CALIBRATE | CONTROL | CASES
    args.cases = list(texts)
    info = prepare(args, texts, router=EXE)
    if len(set(map(tuple, info["prompts"].values()))) != sum(map(len, (TRAIN, CALIBRATE, CONTROL, CASES))):
        raise ValueError("overlapping prompt groups")
    for source in (Path(__file__), Path(__file__).with_name("fit_width.py")):
        info["files"][source.name] = digest(source)
    if args.weights:
        version, *fields = args.weights.read_text().split()
        values = list(map(float, fields))
        if (version != "width-v1" or len(values) != 15 or not all(map(math.isfinite, values))
                or max(map(abs, values[:8])) > 100 or not 0 < min(values[8:14])
                or values[14] < 0 or max(values[8:]) >= 1e6):
            raise ValueError("invalid width model")
        info["policies"] = {"frozen": (values[:8], values[8:14], values[14])}
    return info


def run(args, arm, prompt, deadline, path=None):
    env = {}
    if path is not None:
        env = {"QUENCH_WIDTH_MODE": "frozen", "QUENCH_WIDTH_WEIGHTS": str(path)}
    elif arm in ("cost", "full"):
        env["QUENCH_WIDTH_MODE"] = arm
    elif arm != "stock":
        raise ValueError("missing width policy")
    record, stderr = generate(args, arm, prompt, deadline, EXE if env else STOCK, env)
    if not env:
        return record
    lines = [line for line in stderr.splitlines() if line.startswith("width ")]
    if len(lines) != 1:
        raise ValueError("expected one width summary")
    counts = dict(item.split("=") for item in lines[0].split()[1:])
    counts = {k: int(v) for k, v in counts.items()}
    n = counts["blocks"]
    mtp = record["result"]["mtp"]
    if (not 0 <= n <= mtp["verification_blocks"] - mtp["copy_blocks"]
            or sum(counts[f"w{i}"] for i in range(3, 9)) != n
            or not 0 <= counts["changed"] <= n or not 0 <= counts["reencoded"] <= n):
        raise ValueError("inconsistent width counters")
    record["width"] = counts
    passes = []
    end = 1
    for line in stderr.splitlines():
        if not line.startswith("width_pass "):
            continue
        _, offset, pre, width, keep, elapsed, *conf = line.split()
        at, pre, width, keep = map(int, (offset, pre, width, keep))
        elapsed = float(elapsed)
        conf = list(map(float, conf))
        if (not end <= at <= TOKENS - 8 or not 3 <= pre <= 8 or not 3 <= width <= 8
                or not 0 <= keep < width or not 0 < elapsed < math.inf
                or len(conf) != 7 or not all(0 <= p <= 1 for p in conf)
                or (arm == "full" and width != 8)):
            raise ValueError("invalid verification trace")
        end = at + keep + 1
        passes.append((at, pre, width, keep, elapsed, conf))
    if len(passes) != (n if path is None else 0):
        raise ValueError("unexpected number of traced steps")
    if path is None:
        record["passes"] = passes
    return record


def prices(passes):
    # Price a retained width first, then the incremental cost of changing it.
    costs, gaps, sizes = [], [], []
    for w in range(3, 9):
        same = [t for _, pre, width, _, t, _ in passes if w == width == pre]
        changed = [t for _, pre, width, _, t, _ in passes if w == width != pre]
        if min(len(same), len(changed)) < 5:
            raise ValueError("insufficient clean width samples")
        costs.append(median(same))
        gaps.append(median(changed) - costs[-1])
        sizes.append([len(same), len(changed)])
    return costs, max(0.0, median(gaps)), sizes


def estimate(groups, policy, costs, penalty):
    # Each policy inherits its own previous width, but the opportunities
    # stay on the eight-row trajectory. This is an offline diagnostic only.
    ids, seconds, changed = 0, 0.0, 0
    for group in groups:
        pre = 8
        for conf, keep in group:
            width = choose(conf, pre, *policy)
            changed += width != choose(conf, pre, *PRIOR)
            ids += min(keep + 1, width)
            seconds += costs[width - 3] + (width != pre) * penalty
            pre = width
    if not ids:
        raise ValueError("no clean control blocks")
    return dict(ids=ids, seconds=seconds, changed=changed)


def train(args, prompts, deadline, save):
    labels, timings = {}, []
    for i, name in enumerate(TRAIN | CALIBRATE):
        modes = ("cost", "full") if i % 2 else ("full", "cost")
        for mode in (modes if name in TRAIN else ("full",)):
            record = run(args, mode, prompts[name], deadline)
            save(probe=name, **record)
            print(name, mode, record["width"]["blocks"], "clean", record["clean"], flush=True)
            if record["clean"]:
                if mode == "cost":
                    timings.extend(record["passes"])
                else:
                    labels[name] = [(conf, keep) for _, _, _, keep, _, conf in record["passes"]]

    def group(names):
        return [row for name in names for row in labels.get(name, [])]

    raw, report = fit(group(TRAIN), group(CALIBRATE))
    costs, penalty, sizes = prices(timings)
    # If calibration wants no correction, still measure the raw fit as
    # a diagnostic and distinguish that outcome in the saved report.
    weights = [v * (report["scale"] or 1.0) for v in raw]
    policies = {"price": (PRIOR[0], costs, penalty), "fit": (weights, *PRIOR[1:]),
                "both": (weights, costs, penalty)}
    save(fit=report, cost_samples=sizes, policies=policies)
    print("fit", report, "costs", costs, "penalty", penalty, flush=True)
    groups = []
    for name in CONTROL:
        record = run(args, "full", prompts[name], deadline)
        save(probe=name, **record)
        if record["clean"]:
            groups.append([(conf, keep) for _, _, _, keep, _, conf in record["passes"]])
    save(control={arm: estimate(groups, policy, costs, penalty)
                  for arm, policy in {"stock": PRIOR, **policies}.items()})
    return policies


def compare(args, prompts, policies, directory, deadline, save):
    files = {"stock": None}
    for arm, (weights, costs, penalty) in policies.items():
        files[arm] = directory / arm
        files[arm].write_text("width-v1 " + " ".join(map(repr, [*weights, *costs, penalty])) + "\n")
    arms = list(files)
    for index, name in enumerate(CASES):
        start = index % len(arms)
        order = arms[start:] + arms[:start]
        reference = None
        for pair in (1, 2):
            records = {arm: run(args, arm, prompts[name], deadline, files[arm]) for arm in order}
            stock = records["stock"]["result"]["generated_ids"]
            if reference is not None and stock != reference:
                raise ValueError("unstable stock output")
            reference = stock
            for arm, record in records.items():
                ids = record["result"]["generated_ids"]
                diff = next((j for j, (x, y) in enumerate(zip(ids, stock, strict=True)) if x != y), None)
                valid = diff is None and record["clean"] and records["stock"]["clean"]
                save(case=name, pair=pair, first_difference=diff, eligible=valid, **record)
                print(name, pair, arm, round(record["result"]["decode_tokens_s"], 1),
                      "changed", record.get("width", {}).get("changed", 0), "diff", diff,
                      "eligible", valid, flush=True)
            order.reverse()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "draft", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--weights", type=Path, help="skip training and compare one frozen width policy")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.policy = "width"
    deadline = time.monotonic() + 540
    if not args.dry_run:
        isolated()
    info = inputs(args)
    if args.dry_run:
        for exe in (STOCK, EXE):
            help_text = subprocess.check_output([exe, "--help"], text=True)
            if not all(flag in help_text for flag in ("--dflash", "--bulk-copy", "--ids-stdin")):
                parser.error("incompatible generator")
        print({name: len(ids) for name, ids in info["prompts"].items()})
        return
    with args.output.open("x") as log, tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        def save(**record):
            print(json.dumps(record, allow_nan=False), file=log, flush=True)

        save(**info)
        policies = info.get("policies") or train(args, info["prompts"], deadline, save)
        compare(args, info["prompts"], policies, Path(work), deadline, save)
        if info != inputs(args):
            raise RuntimeError("inputs changed")
        save(complete=True)


if __name__ == "__main__":
    main()
