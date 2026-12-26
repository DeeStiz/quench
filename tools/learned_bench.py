"""Train a Qwen4 draft policy offline, freeze it, then benchmark fresh decodes."""
import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

from adapter_bench import digest
from block_oracle import PROBE, STOCK
from block_path import blocks
from competitive_bench import isolated
from fit_draft import FEATURES, control, examples, fit
from router_bench import CASES, ROUTER, ROW_ROUTER, TOKENS, launch, prepare, run

TRAIN = {
    "heap": "Implement a binary min heap in Python with tests. Do not import heapq.",
    "river": "Describe a canoe trip down a river in 600 words. Include three difficult decisions.",
    "bridge": "Explain how a suspension bridge carries loads to an audience of high school students.",
    "parse": "Write a C parser for quoted CSV fields. Include a main function with five examples.",
    "dice": "Find the probability of rolling a sum of 12 on four fair dice, using two methods.",
    "search": "Implement a breadth first maze solver in Rust. Include tests and a small maze.",
    "hike": "Write a detailed packing guide for a three-day autumn hike in a rainy forest.",
    "bonds": "Explain covalent and ionic bonds in detail, with everyday examples and a quiz.",
    "paths": "Count the shortest paths on a 7 by 10 grid avoiding (2,3). Explain every step.",
    "dialogue": "Write a 600-word conversation between a potter and a chef about a broken bowl.",
}
CALIBRATE = {
    "ocean": "Write a field guide to tidal pools for a class of curious 12-year-olds.",
    "deque": "Write a resizable deque in C with inline comments and a full test program.",
    "marbles": "A bag has 7 red, 9 green and 4 blue marbles. Derive the odds of each drawn triple.",
    "rain": "Describe the journey of a raindrop from a cloud to the ocean in 500 words.",
}
CONTROL = {
    "stack": "Write a Python calculator using two stacks, with test cases and examples.",
    "trains": "Explain the physics of train brakes to a new conductor in 600 words.",
    "fractions": "Derive two ways to decompose 17/31 into a sum of distinct unit fractions.",
    "play": "Write a one-act play about a gardener discovering a talking pear tree.",
}


def inputs(args):
    prompts = TRAIN | CALIBRATE | CONTROL | CASES
    args.cases = list(prompts)
    prepared = prepare(args, prompts)
    ids = prepared["prompts"]
    if len(set(map(tuple, ids.values()))) != sum(map(len, (TRAIN, CALIBRATE, CONTROL, CASES))):
        raise ValueError("overlapping prompts")
    for source in (PROBE, Path(__file__), Path(__file__).with_name("fit_draft.py")):
        prepared["files"][source.name] = digest(source)
    if args.single:
        prepared["files"][ROW_ROUTER.name] = digest(ROW_ROUTER)
    if args.weights:
        w = list(map(float, args.weights.read_text().split()))
        if len(w) != FEATURES + 1 or not all(map(math.isfinite, w)):
            raise ValueError("expected a bias and eight finite coefficients")
        prepared["policies"] = {"learned": w}
    return prepared


def probe(args, prompt, deadline, path):
    baseline = run(args, "router", prompt, deadline, policy="collect", single=args.single)
    ids = baseline["result"]["generated_ids"]
    mode = "s" if args.single else "m"
    path.write_text(mode + "\n" + "".join(f"{i} a 0\n" for i in ids))
    cmd = [PROBE, args.model, "--ids-stdin", "--tokens", str(TOKENS), "--no-autotune",
           "--chunk", "2048", "--kv-cache", "bf16"]
    if args.single:
        cmd.extend(["--dflash", args.draft, "--copy-drafts", "8", "--copy-limit", "7", "--bulk-copy"])
    else:
        cmd.extend(["--mtp", "2", "--experimental-batch-verify", "--experimental-draft-vocab", "32768"])
    record, stderr = launch("probe", cmd, prompt, deadline, {"QUENCH_TEST_BLOCKS": str(path)})
    data = record["result"]
    if args.single:
        valid = (data["mtp_depth"] == 7 and data["mtp"]["verifier"] == "dflash2"
                 and data["mtp"]["copy_gram"] == 8 and not data["mtp"]["copy_blocks"])
    else:
        valid = (data["mtp_depth"] == 2 and data["draft_vocab_limit"] == 32768
                 and data["mtp"]["verifier"] == "experimental_batch")
    if (not valid or data["generated_ids"] != ids or data["prompt_ids"] != len(prompt)
            or data["chunk"] != min(len(prompt), 2048)
            or data["kv_cache"] != "bf16" or data["prefill"] != "bf16"):
        raise ValueError("probe failed to follow the training trajectory")
    trace = blocks(stderr.splitlines(), TOKENS, True)
    rows = examples(baseline["examples"], trace, single=args.single)
    clean = baseline["clean"] and record["clean"]
    return dict(baseline=baseline, probe=record, trace=trace, rows=rows, clean=clean)


def train(args, prompts, deadline, directory, save):
    def collect(group):
        for name in group:
            result = probe(args, prompts[name], deadline, directory / "reference")
            save(example=name, **result)
            print(name, len(result["rows"]), "clean", result["clean"], flush=True)
            if result["clean"]:
                yield result["rows"]

    training = [row for group in collect(TRAIN) for row in group]
    validation = [row for group in collect(CALIBRATE) for row in group]
    weights, report = fit(training, validation, single=args.single)
    policies = {"learned": weights}
    if args.single or report["fallback"]:
        # Separately test whether the ranking has any value even if no
        # calibrated cutoff was safe. Freeze a top-decile diagnostic here.
        raw = report["raw_weights"]
        scores = sorted(sum(a * b for a, b in zip(raw, [1, *x])) for x, *_ in validation)
        policies["ranked"] = [raw[0] - scores[9 * (len(scores) - 1) // 10], *raw[1:]]
    save(fit=report, policies=policies)
    print("fit", report, flush=True)
    holdout = list(collect(CONTROL))
    if not holdout:
        raise ValueError("no clean control prompts")
    save(control={name: control(w, holdout, single=args.single) for name, w in policies.items()})
    return policies


def compare(args, prompts, deadline, policies, directory, save):
    files = {}
    for name, weights in policies.items():
        path = directory / name
        path.write_text(" ".join(map(repr, weights)) + "\n")
        files[name] = path
    arms = ["stock", "adaptive", *files]
    for i, name in enumerate(CASES):
        order = arms[i % len(arms):] + arms[:i % len(arms)]
        reference = None
        for pair in (1, 2):
            records = {}
            for arm in order:
                record = run(args, "stock" if arm == "stock" else "router", prompts[name], deadline,
                             policy="learned" if arm in files else arm, weights_path=files.get(arm),
                             single=args.single and arm in files)
                record.update(arm=arm, case=name, pair=pair)
                records[arm] = record
            stock = records["stock"]["result"]["generated_ids"]
            if reference is not None and reference != stock:
                raise ValueError("unstable stock output")
            reference = stock
            for arm, record in records.items():
                ids = record["result"]["generated_ids"]
                diff = next((j for j, (a, b) in enumerate(zip(ids, stock, strict=True)) if a != b), None)
                eligible = diff is None and record["clean"] and records["stock"]["clean"]
                save(**record, eligible=eligible, first_difference=diff)
                print(name, pair, arm, round(record["result"]["decode_tokens_s"], 1),
                      "MTP", record["counters"].get("m", 0), "single", record["counters"].get("s", 0),
                      "diff", diff, "eligible", eligible,
                      flush=True)
            order.reverse()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "draft", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--weights", type=Path, help="skip fitting and run a frozen policy")
    parser.add_argument("--single", action="store_true",
                        help="train or replay DFlash2 versus one target row, keeping adaptive MTP as a control")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.policy = "single" if args.single else "learned"
    deadline = time.monotonic() + 540
    if not args.dry_run:
        isolated()
    prepared = inputs(args)
    prompts = prepared["prompts"]
    if args.dry_run:
        executables = [STOCK, ROUTER, PROBE]
        if args.single:
            executables.append(ROW_ROUTER)
        for exe in executables:
            help_text = subprocess.check_output([exe, "--help"], text=True)
            if not all(flag in help_text for flag in ("--dflash", "--bulk-copy", "--ids-stdin")):
                parser.error("incompatible generator")
        print({k: len(p) for k, p in prompts.items()})
        return
    with args.output.open("x") as log, tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        def save(**record):
            print(json.dumps(record, allow_nan=False), file=log, flush=True)

        save(**prepared)
        policies = prepared.get("policies") or train(args, prompts, deadline, Path(work), save)
        compare(args, prompts, deadline, policies, Path(work), save)
        if prepared != inputs(args):
            raise RuntimeError("inputs changed")
        save(complete=True)


if __name__ == "__main__":
    main()
