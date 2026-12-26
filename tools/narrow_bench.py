"""Measure narrow Qwen4 verification schedules with unchanged draft widths."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from adapter_bench import digest
from block_oracle import STOCK
from competitive_bench import isolated
from router_bench import CASES, generate, prepare

EXE = Path("build/quench-narrow")
ARMS = ["stock", "one", "four", "parallel", "both"]


def run(args, prompt, arm, deadline, profile):
    env = {} if arm == "stock" else {"QUENCH_NARROW": arm}
    if profile:
        env["QUENCH_PROFILE_DRAFT"] = "1"
    record, stderr = generate(args, arm, prompt, deadline, STOCK if arm == "stock" else EXE, env)
    selections, passes = {}, {}
    for line in stderr.splitlines():
        if line.startswith("narrow "):
            _, width, *counts = line.split()
            if width not in ("3", "4") or len(counts) != 3 or width in selections:
                raise ValueError("invalid narrow graph counts")
            selections[width] = list(map(int, counts))
        if line.startswith("dflash rows="):
            fields = dict(field.split("=") for field in line.split()[1:])
            passes[fields.pop("rows")] = {k: float(v) for k, v in fields.items()}
    if bool(passes) != profile or (selections and (arm == "stock" or len(selections) != 2)):
        raise ValueError("unexpected graph or profile data")
    for width, (linear, shared, parallel) in selections.items():
        if min(linear, shared, parallel) < 0 or (arm == "parallel" and (linear or shared)):
            raise ValueError("invalid projection count")
        if arm in ("one", "four") and parallel:
            raise ValueError("unexpected parallel projection")
    if profile and arm != "stock":
        for width in ("3", "4"):
            if width in passes:
                actual = selections.get(width, [])
                expected = [arm != "parallel", arm != "parallel", arm in ("parallel", "both")]
                if list(map(bool, actual)) != expected:
                    raise ValueError(f"missing {arm} selections at {width} rows")
    return dict(**record, selections=selections, passes=passes)


def compare(args, prompts, deadline, save):
    reference = {}
    for profile in (False, True):
        for index, (name, prompt) in enumerate(prompts.items()):
            if profile and name not in ("prose", "letter"):
                continue
            offset = index % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            for pair in (1, 2):
                records = {a: run(args, prompt, a, deadline, profile) for a in order}
                stock = records["stock"]
                ids = stock["result"]["generated_ids"]
                if reference.setdefault(name, ids) != ids:
                    raise ValueError("unstable stock output")
                for arm, record in records.items():
                    actual = record["result"]["generated_ids"]
                    diff = next((i for i, (x, y) in enumerate(zip(ids, actual, strict=True)) if x != y), None)
                    clean = record["clean"] and stock["clean"]
                    save(case=name, pair=pair, profile=profile, first_diff=diff,
                         eligible=clean and diff is None and not profile, **record)
                    print(name, pair, arm, "profile" if profile else "free",
                          round(record["result"]["decode_tokens_s"], 1), "diff", diff,
                          "clean", clean, flush=True)
                order.reverse()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "draft", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.cases, args.policy = list(CASES), "narrow"
    deadline = time.monotonic() + 540
    if not args.dry_run:
        isolated()

    def inputs():
        info = prepare(args, CASES, router=EXE)
        info["files"][Path(__file__).name] = digest(Path(__file__))
        return info

    info = inputs()
    if args.dry_run:
        for exe in (STOCK, EXE):
            help_text = subprocess.check_output([exe, "--help"], text=True)
            if not all(flag in help_text for flag in ("--dflash", "--bulk-copy", "--ids-stdin")):
                parser.error("incompatible generator")
        print({k: len(v) for k, v in info["prompts"].items()})
        return
    with args.output.open("x") as out:
        def save(**record):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)

        save(**info)
        compare(args, info["prompts"], deadline, save)
        if info != inputs():
            raise RuntimeError("inputs changed")
        save(complete=True)


if __name__ == "__main__":
    main()
