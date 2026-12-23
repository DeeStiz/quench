"""Bulk copy blocks return the text ordinary copied drafts return.

Usage: python tests/bulk_copy_test.py MODEL DRAFT PROMPT_IDS [--tokens N]

PROMPT_IDS is a JSON list of rendered chat IDs, at least 2,051, asking for a long
passage of the prompt back, with a few edits to exercise the rejection path. Runs
build/quench-generate with and without --bulk-copy in fresh processes, twice each.
Bulk blocks use the prefill kernels, whose rounding can turn a near tie, so choose
a prompt whose reply is determined. GPU test: run it in an exclusive window.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Blocks of any width then pick the IDs of plain decoding.
os.environ["QUENCH_QWEN4_VERIFY"] = "rows"


def generate(a, extra):
    done = subprocess.run([str(ROOT / "build/quench-generate"), str(a.model), "--ids-stdin", "--tokens",
                           str(a.tokens), "--kv-cache", "bf16", "--dflash", str(a.draft), "--copy-drafts", "8",
                           "--no-autotune", *extra], input=a.ids.read_text(), capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("draft", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--tokens", type=int, default=1000)
    a = p.parse_args()
    runs = [generate(a, extra) for extra in ([], ["--bulk-copy"], ["--bulk-copy"], [])]
    if any(r["generated_ids"] != runs[0]["generated_ids"] for r in runs):
        raise AssertionError("bulk copy blocks changed the output")
    off, on = runs[0]["mtp"], runs[1]["mtp"]
    if on["copy_blocks"] >= off["copy_blocks"]:
        raise AssertionError(f"no bulk block ran: {on['copy_blocks']} copy blocks against {off['copy_blocks']}")
    print(f"bulk copy: same {len(runs[0]['generated_ids'])} IDs; copy blocks {off['copy_blocks']} -> "
          f"{on['copy_blocks']}, rejected drafts {on['copy_proposed'] - on['copy_accepted']}")


if __name__ == "__main__":
    main()
