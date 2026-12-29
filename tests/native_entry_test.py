"""build/quench-generate against tests/reference/reference_generate.py.

Usage: python tests/native_entry_test.py MODEL IDS_FILE [LONG_IDS_FILE] [--expected FILE]

Run the C binary and Python-driven runner as fresh processes for each of
two plans. Compare IDs and MTP stats within each plan. --expected pins the
first configuration's reference IDs. A long prompt adds plain and batched
cases with 8- and 2,048-row chunks. Requests past the native position limit must fail.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = (
    ("--omlx-prefill-schedule --chunk 8 --tokens 64 --mtp 2 --experimental-batch-verify "
     "--experimental-draft-vocab 32768"),
    "--chunk 8 --tokens 32 --mtp 0",
    "--chunk 65 --tokens 16 --mtp 2 --experimental-batch-verify",
    "--chunk 4 --tokens 32 --mtp 3",
    "--omlx-prefill-schedule --chunk 5 --tokens 24 --mtp 1 --experimental-batch-verify",
    "--chunk 3 --tokens 24 --mtp 2 --experimental-batch-verify --no-prewarm --no-overlap",
)
LONG = (
    "--chunk 8 --tokens 8 --mtp 3 --experimental-batch-verify",
    "--chunk 8 --tokens 8 --mtp 0",
    "--chunk 2048 --tokens 8 --mtp 0",
    "--chunk 2048 --tokens 8 --mtp 2 --experimental-batch-verify",
)


def run(command):
    env = os.environ.copy()
    for key in ("QUENCH_KV_CACHE", "QUENCH_PICKED_PARTS", "QUENCH_REFERENCE_PICKED"):
        env.pop(key, None)
    env["QUENCH_QWEN4_VERIFY"] = "rows"  # the reference has no matrix-unit verification
    # reference_generate.py refuses to measure under memory pressure; wait it out.
    for attempt in range(6):
        done = subprocess.run(command, capture_output=True, text=True, env=env)
        if done.returncode == 0 or "pressure=" not in done.stderr:
            break
        time.sleep(30)
    if done.returncode:
        raise AssertionError(f"{command[0]} failed: {done.stderr.strip()[-400:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def compare(a, ids, flags, fast):
    # The CLI defaults to fast kernels. The Python runner defaults to
    # the masked path. Test both pairs independently.
    plan = "fast" if fast else "masked"
    args = [str(a.model), *flags.split(), "--ids", *map(str, ids)]
    binary = str(a.build / "quench-generate")
    reference = str(ROOT / "tests/reference/reference_generate.py")
    c = run([binary, *args, "--no-autotune", "--metallib", str(a.build / "stages.metallib"),
             *([] if fast else ["--masked-attention"])])
    py = run([sys.executable, reference, *args, "--build", str(a.build), *(["--fast-decode"] if fast else [])])
    if c["generated_ids"] != py["generated_ids"]:
        raise AssertionError(f"[{plan} {flags}] IDs differ:\n C {c['generated_ids']}\n Python {py['generated_ids']}")
    if c["mtp"] != py["mtp"]:
        raise AssertionError(f"[{plan} {flags}] MTP stats differ: C {c['mtp']}, Python {py['mtp']}")
    if not py["native_prefill"]:
        raise AssertionError(f"[{plan} {flags}] the Python runner did not prefill in C")
    print(f"[{plan} {flags}] {len(ids)} IDs: {len(c['generated_ids'])} generated IDs and MTP stats identical; "
          f"first ID {c['first_id_s']:.3f} s C, {py['first_id_s']:.3f} s Python")
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("long", type=Path, nargs="?")
    p.add_argument("--expected", type=Path)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    a = p.parse_args()
    ids = json.loads(a.ids.read_text())
    for i, flags in enumerate(CONFIGS):
        c = compare(a, ids, flags, False)
        compare(a, ids, flags, True)
        if i == 0 and a.expected and c["generated_ids"] != json.loads(a.expected.read_text()):
            raise AssertionError("the first configuration did not reproduce the expected IDs")
    if a.long:
        long_ids = json.loads(a.long.read_text())
        for flags in LONG:
            compare(a, long_ids, flags, False)
            compare(a, long_ids, flags, True)
    refused = subprocess.run([str(a.build / "quench-generate"), str(a.model), "--tokens", "1048576",
                              "--ids", *map(str, ids)], capture_output=True, text=True)
    if refused.returncode == 0 or "below position 1048576" not in refused.stderr:
        raise AssertionError(f"a request past position 1,048,576 was not refused: {refused.stderr}")
    print("a request past position 1,048,576 is refused")


if __name__ == "__main__":
    main()
