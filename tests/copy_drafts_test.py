"""Drafts copied from repeated context leave greedy output unchanged.

Usage: python tests/copy_drafts_test.py MODEL IDS_FILE [IDS_FILE...] [--tokens N]

For each prompt and MTP depth 1-3, build/quench-generate runs batched verification with and
without --copy-drafts in fresh processes. The generated IDs must match: verification keeps only
what the target picks, whatever drafted it. At least one prompt must use copied drafts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Blocks of any width then pick the IDs of plain decoding.
os.environ["QUENCH_QWEN4_VERIFY"] = "rows"


def generate(model, ids, tokens, depth, extra):
    done = subprocess.run([str(ROOT / "build/quench-generate"), str(model), "--tokens", str(tokens),
                           "--mtp", str(depth), "--experimental-batch-verify", *extra,
                           "--ids", *map(str, ids)], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path, nargs="+")
    p.add_argument("--tokens", type=int, default=64)
    a = p.parse_args()
    used = 0
    for path in a.ids:
        ids = json.loads(path.read_text())
        for depth in (1, 2, 3):
            for gram in (4, 8):
                base = generate(a.model, ids, a.tokens, depth, [])
                copy = generate(a.model, ids, a.tokens, depth, ["--copy-drafts", str(gram)])
                if copy["generated_ids"] != base["generated_ids"]:
                    raise AssertionError(f"{path.name} depth {depth} gram {gram}: copy drafts changed the output")
                m = copy["mtp"]
                if not m["copy_accepted"] <= m["copy_proposed"] <= m["proposed"]:
                    raise AssertionError(f"{path.name} depth {depth} gram {gram}: inconsistent stats {m}")
                used += m["copy_blocks"]
                print(f"{path.name} depth {depth} gram {gram}: same {a.tokens} IDs; copied "
                      f"{m['copy_accepted']}/{m['copy_proposed']} in {m['copy_blocks']} blocks")
    if not used:
        raise AssertionError("no prompt used copied drafts")
    print("copy drafts: output unchanged")


if __name__ == "__main__":
    main()
