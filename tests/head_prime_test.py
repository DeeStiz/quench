"""Priming the draft head with each prefill chunk in one fold.

Usage: python tests/head_prime_test.py MODEL IDS_FILE [IDS_FILE...] [--tokens N]

With prefill chunks above eight rows, the engine folds each chunk into the draft head at once with
large-row kernels; --prime-parts folds eight rows at a time with the short-row kernels, as
NativeMTP.prime does. The two take different arithmetic paths, so the head's cache differs in its
last bits, and only the drafts can change. For each prompt, chunk size and MTP depth 1-2,
build/quench-generate runs both in fresh processes. The generated IDs must match (verification
keeps only what the target picks), and the accepted drafts may differ by at most a twentieth of
those proposed.
"""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def generate(model, ids, tokens, depth, chunk, extra):
    done = subprocess.run([str(ROOT / "build/quench-generate"), str(model), "--tokens", str(tokens),
                           "--mtp", str(depth), "--chunk", str(chunk), "--experimental-batch-verify",
                           *extra, "--ids", *map(str, ids)], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("ids", type=Path, nargs="+")
    p.add_argument("--tokens", type=int, default=64)
    a = p.parse_args()
    cases = 0
    for path in a.ids:
        text = path.read_text()  # a JSON list or whitespace-separated IDs
        ids = [int(t) for t in text.replace("[", " ").replace("]", " ").replace(",", " ").split()]
        for chunk in (64, 2048):
            if chunk >= len(ids) and chunk != 2048:
                continue
            for depth in (1, 2):
                whole = generate(a.model, ids, a.tokens, depth, chunk, [])
                parts = generate(a.model, ids, a.tokens, depth, chunk, ["--prime-parts"])
                label = f"{path.name} chunk {chunk} depth {depth}"
                if whole["generated_ids"] != parts["generated_ids"]:
                    raise AssertionError(f"{label}: one-fold priming changed the output")
                w, q = whole["mtp"], parts["mtp"]
                if abs(w["accepted"] - q["accepted"]) * 20 > max(w["proposed"], q["proposed"]):
                    raise AssertionError(f"{label}: accepted {w['accepted']}/{w['proposed']} in one fold, "
                                         f"{q['accepted']}/{q['proposed']} in parts")
                cases += 1
                print(f"{label}: same {a.tokens} IDs; accepted {w['accepted']}/{w['proposed']} in one fold, "
                      f"{q['accepted']}/{q['proposed']} in parts; first ID {whole['first_id_s']:.3f} s "
                      f"against {parts['first_id_s']:.3f} s")
    print(f"head priming in one fold: {cases} cases matched")


if __name__ == "__main__":
    main()
