"""Time the first token of long prompts with two prompt precisions, in turns.

    quench-build benchmark --consumers-paused -- \\
      python3.15 tools/bench_prefill.py MODEL build/prefill.csv [--lengths 2048 8192] [--rounds 2]

Every row is a fresh quench-generate process on the same IDs, and every other
round reverses the order. A first pair is timed but marked kept=0: it reads the
weights into the file cache. The prompts are this repository's documentation.
Needs build/quench-generate, build/tokenizer_cli and build/stages.metallib.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_probe import host_state  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("model", "prompt_ids", "round", "order", "prefill", "kept", "first_id_s", "prompt_ids_s",
          "load_and_setup_s", "scratch_bytes", "peak_process_bytes", "thermal_before",
          "thermal_after", "pressure_after", "swapout_delta", "prompt_sha256", "first_ids")


def sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def prompt(build, model, count):
    text = "\n".join(p.read_text() for p in sorted((ROOT / "docs").rglob("*.md")))
    # About four bytes to an ID; take twice that.
    line = json.dumps({"text": text[:count * 8], "special": False})
    ids = json.loads(subprocess.run([build / "tokenizer_cli", model], input=line + "\n", text=True,
                                    check=True, capture_output=True).stdout)
    if len(ids) < count:
        raise SystemExit(f"the documentation has {len(ids)} IDs, not {count}")
    return ids[:count]


def schedule(modes, lengths, rounds):
    """(round, order, mode, length, kept) for every process, first pair unkept."""
    rows = [(0, i, m, min(lengths), 0) for i, m in enumerate(modes, 1)]
    for r in range(1, rounds + 1):
        for n in lengths:
            turn = modes if r % 2 else modes[::-1]
            rows += [(r, i, m, n, 1) for i, m in enumerate(turn, 1)]
    return rows


def report(rows, modes):
    """Median seconds to the first ID per length, and how much faster the second mode is."""
    out = []
    for n in sorted({r["prompt_ids"] for r in rows if r["kept"]}):
        s = {m: [r["first_id_s"] for r in rows if r["kept"] and r["prompt_ids"] == n
                 and r["prefill"] == m] for m in modes}
        base, new = (statistics.median(s[m]) for m in modes)
        # Each round is a pair: the spread says whether one order did better.
        pairs = [a / b for a, b in zip(*(s[m] for m in modes), strict=True)]
        out.append(f"{n} IDs: {modes[0]} {base:.3f} s, {modes[1]} {new:.3f} s, "
                   f"{base / new:.2f}x ({min(pairs):.2f} to {max(pairs):.2f})")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--modes", nargs=2, default=["bf16", "int8"], choices=["bf16", "int8"])
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=4)
    a = p.parse_args()
    if a.modes[0] == a.modes[1] or a.rounds < 1 or min(a.lengths) < 1 or not 1 <= a.chunk <= 2048:
        p.error("expected two different modes, a round or more and chunks of up to 2,048")
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("needs an exclusive quench-build benchmark window")
    ids = prompt(a.build, a.model, max(a.lengths))
    rows = []
    with a.output.open("x", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        for r, order, mode, n, kept in schedule(a.modes, a.lengths, a.rounds):
            swaps = host_state()[1]
            run = subprocess.run(
                [a.build / "quench-generate", a.model, "--ids-stdin", "--tokens", str(a.tokens),
                 "--chunk", str(a.chunk), "--prefill", mode],
                input=json.dumps(ids[:n]), text=True, check=True, stdout=subprocess.PIPE).stdout
            got = json.loads(run)
            if got["prefill"] != mode:
                raise SystemExit(f"asked for {mode}, the engine used {got['prefill']}")
            pressure, after = host_state()
            row = dict(model=a.model.name, prompt_ids=n, round=r, order=order, prefill=mode,
                       kept=kept, first_id_s=got["first_id_s"],
                       prompt_ids_s=round(n / got["first_id_s"], 1),
                       load_and_setup_s=got["load_and_setup_s"],
                       scratch_bytes=got["scratch_bytes"],
                       peak_process_bytes=got["peak_process_bytes"],
                       thermal_before=got["thermal"][0], thermal_after=got["thermal"][1],
                       pressure_after=pressure, swapout_delta=after - swaps,
                       prompt_sha256=sha(ids[:n]),
                       first_ids=" ".join(map(str, got["generated_ids"])))
            rows.append(row)
            out.writerow(row)
            f.flush()
            print(r, order, mode, n, f"{got['first_id_s']:.3f} s", got["thermal"],
                  "" if kept else "(not kept)", flush=True)
    print("\n".join(report(rows, a.modes)))


if __name__ == "__main__":
    main()
