"""Compare stock DFlash2 with 16-row greedy copy passes and separate replay probes."""
import argparse
import json
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from adapter_bench import digest
from block_oracle import STOCK
from competitive_bench import isolated
from router_bench import CASES, TOKENS, generate, prepare

EXE = Path("build/quench-verify16")
PROMPTS = CASES | {
    "short": CASES["copy"][:1200],
    "edit": "Return the entire listing with value_8 renamed to count_8. Output code only.\n"
            + "".join(f"value_{n} = {n} * 3 + 1\n" for n in range(60)),
}


def run(args, prompt, arm, deadline, reference=None):
    env = {}
    if arm != "stock":
        env["QUENCH_VERIFY16"] = arm
    if reference:
        env["QUENCH_VERIFY16_REFERENCE"] = str(reference)
    record, stderr = generate(args, arm, prompt, deadline, EXE if env else STOCK, env)
    if env:
        lines = [line for line in stderr.splitlines() if line.startswith("verify16 ")]
        if len(lines) != 1:
            raise ValueError("missing verification counters")
        _, calls, emitted, full, layers, seconds = lines[0].split()
        calls, emitted, full, layers = map(int, (calls, emitted, full, layers))
        seconds = float(seconds)
        if (not 0 <= full <= calls <= record["result"]["mtp"]["copy_blocks"]
                or not calls + 15 * full <= emitted <= min(256, 15 * calls + full)
                or not math.isfinite(seconds) or not 0 <= seconds <= record["result"]["decode_wall_s"]
                or (calls and seconds == 0) or (layers > 0) != (arm == "tiles" and calls > 0)):
            raise ValueError(f"inconsistent verification counters {lines[0]}")
        record.update(calls=calls, emitted=emitted, full=full, layers=layers, wide_s=seconds)
    return record


def compare(args, prompts, deadline, path, save):
    for index, (name, prompt) in enumerate(prompts.items()):
        order = ["stock", "grouped", "tiles"]
        offset = index % len(order)
        order = order[offset:] + order[:offset]
        stock = None

        def log(record, pair, replay, clean):
            ids = record["result"]["generated_ids"]
            diff = next((i for i, (x, y) in enumerate(zip(stock, ids, strict=True)) if x != y), None)
            eligible = not replay and clean and record["clean"] and diff is None
            save(case=name, pair=pair, replay=replay, first_diff=diff, eligible=eligible, **record)
            print(name, pair, "replay" if replay else "free", record["arm"],
                  "passes", record.get("calls", 0), "diff", diff, "clean", record["clean"], flush=True)

        for pair in (1, 2):
            records = {arm: run(args, prompt, arm, deadline) for arm in order}
            ids = records["stock"]["result"]["generated_ids"]
            if stock is not None and ids != stock:
                raise ValueError("unstable stock IDs")
            stock = ids
            for record in records.values():
                log(record, pair, False, records["stock"]["clean"])
            order.reverse()

        if name in CASES and name != "copy":
            # Reference IDs are proposals only. Never time this as generation.
            path.write_bytes(struct.pack(f"={TOKENS}I", *stock))
            arms = ["grouped", "tiles"]
            for pair in (1, 2):
                for arm in arms:
                    log(run(args, prompt, arm, deadline, path), pair, True, False)
                arms.reverse()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "draft", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.cases, args.policy = list(PROMPTS), "verify16"
    deadline = time.monotonic() + 540
    if not args.dry_run:
        isolated()

    def inputs():
        info = prepare(args, PROMPTS, router=EXE)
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
    with args.output.open("x") as out, tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        def save(**record):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)

        save(**info)
        compare(args, info["prompts"], deadline, Path(work) / "reference", save)
        if info != inputs():
            raise RuntimeError("inputs changed")
        save(complete=True)


if __name__ == "__main__":
    main()
