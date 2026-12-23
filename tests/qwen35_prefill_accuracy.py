"""Matrix-unit prefill against the row kernels on a real checkpoint (GPU).

    python tests/qwen35_prefill_accuracy.py MODEL [LENGTH ...] [--tokens N]

QUENCH_QWEN35_PREFILL=rows is the reference: its logits do not depend on how a
prompt is chunked, which this test also checks. Its greedy IDs are then forced
through the matrix route, with the prompt whole and in uneven chunks, so every
step compares the same context. Each case must keep

  choice  every step's own greedy ID within GAP logits of the reference's best
          and in its top 5 (the rule of tests/nemotron_h_compare.py);
  KL      KL(reference || matrix) at the prompt end at most KL_LIMIT.

Prompts are this repository's documentation. Run inside the GPU guard.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tokenizers import Tokenizer

GAP, KL_LIMIT = 0.5, 0.02
ROOT = Path(__file__).resolve().parents[1]


def drive(model, switches, commands, capacity):
    first = {"open": dict(model=model, metallib="build/stages.metallib", capacity=capacity,
                          chunk=1024)}
    text = "".join(json.dumps(c) + "\n" for c in [first, *commands])
    out = subprocess.run(["build/qwen35_cli"], input=text, text=True,
                         env=dict(os.environ, **switches), capture_output=True, check=True).stdout
    opened, *runs = map(json.loads, out.splitlines())
    assert opened["opened"] and len(runs) == len(commands), out[:500]
    assert not any("error" in r for r in runs), runs
    return runs


def logits(path, steps):
    u = np.fromfile(f"{path}.logits", np.uint16).reshape(steps, -1)
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("lengths", nargs="*", type=int)
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    lengths, steps = args.lengths or [27, 80, 1500, 3000], args.tokens
    text = "\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))[:60000]
    ids = Tokenizer.from_file(f"{args.model}/tokenizer.json").encode(
        text, add_special_tokens=False).ids
    assert len(ids) >= max(lengths)
    failed = 0
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        def command(name, n, splits=(), force=None):
            return dict(ids=ids[:n], max_tokens=steps, splits=list(splits),
                        dump=f"{tmp}/{name}.{n}", **({"force": force} if force else {}))

        uneven = {n: sorted({1, n // 3, n // 3 + 17, n - 5}) for n in lengths}
        capacity = max(lengths) + steps + 8
        refs = drive(args.model, dict(QUENCH_QWEN35_PREFILL="rows"),
                     [command("ref", n) for n in lengths] +
                     [command("refsplit", n, uneven[n]) for n in lengths[:2]], capacity)
        for i, n in enumerate(lengths[:2]):
            same = (Path(f"{tmp}/ref.{n}.logits").read_bytes() ==
                    Path(f"{tmp}/refsplit.{n}.logits").read_bytes())
            failed += not same
            print(json.dumps({"case": f"rows {n} whole vs split", "bit_identical": same}))
        cases = [(mode, n, i) for i, n in enumerate(lengths) for mode in ("whole", "split")]
        runs = drive(args.model, dict(QUENCH_QWEN35_PREFILL="matrix"), [
            command(mode, n, uneven[n] if mode == "split" else (), refs[i]["out"])
            for mode, n, i in cases], capacity)
        for (mode, n, i), run in zip(cases, runs):
            r, m = logits(f"{tmp}/ref.{n}", steps), logits(f"{tmp}/{mode}.{n}", steps)
            lr, lm = log_softmax(r), log_softmax(m)
            kl = (np.exp(lr) * (lr - lm)).sum(-1)
            ours = np.array(run["out"])
            at = np.arange(steps)
            gap, rank = r.max(-1) - r[at, ours], (r > r[at, ours][:, None]).sum(-1)
            changed = np.flatnonzero(ours != np.array(refs[i]["out"]))
            ok = bool((gap <= GAP).all() and (rank < 5).all() and kl[0] <= KL_LIMIT)
            failed += not ok
            print(json.dumps({"case": f"matrix {n} {mode}", "changed": changed.tolist(),
                              "largest_gap": float(gap.max()), "kl_prompt_end": float(kl[0]),
                              "kl_max": float(kl.max()), "first_id_s": run["first_id_s"],
                              "rows_first_id_s": refs[i]["first_id_s"], "pass": ok}), flush=True)
    print("failed", failed)
    return failed != 0


if __name__ == "__main__":
    raise SystemExit(main())
