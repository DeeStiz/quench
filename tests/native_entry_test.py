"""build/quench-generate against tests/reference/reference_generate.py.

Usage: python tests/native_entry_test.py MODEL IDS_FILE [LONG_IDS_FILE] [--expected FILE]

Each configuration runs as two fresh processes with the same flags: the C
binary, and the Python-driven runner, whose C loops the binary replaces. The
generated IDs and MTP stats must match; with --expected, the first
configuration must also reproduce those IDs. A long prompt (up to 65,536 IDs)
adds a depth-3 batched case and a plain one. Requests past the short-context
graph must be refused.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = (
    ("--omlx-prefill-schedule --chunk 8 --tokens 64 --mtp 2 --experimental-batch-verify "
     "--experimental-draft-vocab 32768"),
    "--chunk 8 --tokens 32 --mtp 0",
    "--chunk 4 --tokens 32 --mtp 3",
    "--omlx-prefill-schedule --chunk 5 --tokens 24 --mtp 1 --experimental-batch-verify",
    "--chunk 3 --tokens 24 --mtp 2 --experimental-batch-verify --no-prewarm --no-overlap",
)
LONG = ("--chunk 8 --tokens 8 --mtp 3 --experimental-batch-verify", "--chunk 8 --tokens 8 --mtp 0")


def run(command):
    # reference_generate.py refuses to measure under memory pressure; wait it out.
    for attempt in range(6):
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode == 0 or "pressure=" not in done.stderr:
            break
        time.sleep(30)
    if done.returncode:
        raise AssertionError(f"{command[0]} failed: {done.stderr.strip()[-400:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def compare(a, ids, flags):
    args = [str(a.model), *flags.split(), "--ids", *map(str, ids)]
    c = run([str(a.build / "quench-generate"), *args])
    py = run([sys.executable, str(ROOT / "tests/reference/reference_generate.py"), *args, "--build", str(a.build)])
    if c["generated_ids"] != py["generated_ids"]:
        raise AssertionError(f"[{flags}] IDs differ:\n C {c['generated_ids']}\n Python {py['generated_ids']}")
    if c["mtp"] != py["mtp"]:
        raise AssertionError(f"[{flags}] MTP stats differ: C {c['mtp']}, Python {py['mtp']}")
    if not py["native_prefill"]:
        raise AssertionError(f"[{flags}] the Python runner did not prefill in C")
    print(f"[{flags}] {len(ids)} IDs: {len(c['generated_ids'])} generated IDs and MTP stats identical; "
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
        c = compare(a, ids, flags)
        if i == 0 and a.expected and c["generated_ids"] != json.loads(a.expected.read_text()):
            raise AssertionError("the first configuration did not reproduce the expected IDs")
    if a.long:
        long_ids = json.loads(a.long.read_text())
        for flags in LONG:
            compare(a, long_ids, flags)
    refused = subprocess.run([str(a.build / "quench-generate"), str(a.model), "--tokens", "131200",
                              "--ids", *map(str, ids)], capture_output=True, text=True)
    if refused.returncode == 0 or "below position 131200" not in refused.stderr:
        raise AssertionError(f"a request past position 131,200 was not refused: {refused.stderr}")
    print("a request past position 131,200 is refused")


if __name__ == "__main__":
    main()
