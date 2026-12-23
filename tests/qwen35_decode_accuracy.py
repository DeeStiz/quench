"""A family's decode kernels against its row kernels on a real checkpoint (GPU).

    python tests/qwen35_decode_accuracy.py MODEL [LENGTH ...] [--tokens N]
                                           [--family qwen35|gemma4]

QUENCH_QWEN35_DECODE=rows (QUENCH_GEMMA4_DECODE for Gemma 4) is the reference:
decode steps on the kernels of a one-row prefill chunk. Its greedy IDs are
forced through the decode kernels after the same prefill, so every step
compares the same context while each run carries its own states and caches.
Each case must keep

  choice  every step's own greedy ID within GAP logits of the reference's best
          and in its top 5 (the rule of tests/qwen35_prefill_accuracy.py);
  KL      KL(reference || decode), averaged over the steps, at most KL_LIMIT.

Copied drafts verify up to eight rows at once with the same arithmetic, so two
prompts that repeat themselves, a document that starts again and a list of
zeros, must give the same IDs with and without them.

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

from qwen35_prefill_accuracy import GAP, ROOT, drive, log_softmax, logits

KL_LIMIT = 0.005


def generate(model, ids, tokens, *options):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("QUENCH_QWEN35_", "QUENCH_GEMMA4_"))}
    out = subprocess.run(["build/quench-generate", model, "--ids-stdin", "--tokens", str(tokens),
                          "--mtp", "0", *options], input=json.dumps(ids), text=True, env=env,
                         capture_output=True, check=True).stdout
    return json.loads(out.splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("lengths", nargs="*", type=int)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--family", choices=("qwen35", "gemma4"), default="qwen35")
    args = parser.parse_args()
    switch = f"QUENCH_{args.family.upper()}_DECODE"
    lengths, steps = args.lengths or [27, 600, 3000], args.tokens
    text = "\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))[:60000]
    tokenizer = Tokenizer.from_file(f"{args.model}/tokenizer.json")
    bos = [t for t in [tokenizer.token_to_id("<bos>")] if t is not None]
    ids = bos + tokenizer.encode(text, add_special_tokens=False).ids
    assert len(ids) >= max(lengths)
    failed = 0
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        def command(name, n, force=None):
            return dict(ids=ids[:n], max_tokens=steps, dump=f"{tmp}/{name}.{n}",
                        **({"force": force} if force else {}))

        capacity = max(lengths) + steps + 8
        refs = drive(args.model, {switch: "rows"},
                     [command("rows", n) for n in lengths], capacity)
        runs = drive(args.model, {switch: ""},
                     [command("decode", n, r["out"]) for n, r in zip(lengths, refs)], capacity)
        for n, ref, run in zip(lengths, refs, runs):
            r, d = logits(f"{tmp}/rows.{n}", steps), logits(f"{tmp}/decode.{n}", steps)
            lr, ld = log_softmax(r), log_softmax(d)
            kl = (np.exp(lr) * (lr - ld)).sum(-1)
            ours, at = np.array(run["out"]), np.arange(steps)
            gap, rank = r.max(-1) - r[at, ours], (r > r[at, ours][:, None]).sum(-1)
            # The first row comes from the prefill both runs share.
            ok = bool(kl[0] == 0 and (gap <= GAP).all() and (rank < 5).all() and
                      kl[1:].mean() <= KL_LIMIT)
            failed += not ok
            print(json.dumps({"case": f"decode after {n}",
                              "changed": np.flatnonzero(ours != np.array(ref["out"])).tolist(),
                              "largest_gap": float(gap.max()), "kl_mean": float(kl[1:].mean()),
                              "kl_max": float(kl.max()), "pass": ok}), flush=True)
    zeros = bos + tokenizer.encode("static const int zeros[400] = {0" + ", 0" * 60,
                                   add_special_tokens=False).ids
    for name, prompt in (("document again", ids[:600] + ids[:200]), ("zeros", zeros)):
        plain = generate(args.model, prompt, 128)
        copied = generate(args.model, prompt, 128, "--copy-drafts", "8")
        ok = (plain["generated_ids"] == copied["generated_ids"] and
              copied["mtp"]["copy_accepted"] > 0)
        failed += not ok
        print(json.dumps({"case": f"copied drafts, {name}",
                          "accepted": copied["mtp"]["copy_accepted"],
                          "blocks": copied["mtp"]["copy_blocks"], "pass": ok}), flush=True)
    print("failed", failed)
    return failed != 0


if __name__ == "__main__":
    raise SystemExit(main())
