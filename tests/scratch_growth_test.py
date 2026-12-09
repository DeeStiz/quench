"""Graph scratch stays bounded over a long served conversation.

A chat server prefills a different number of new IDs each turn. This runs one
engine through a growing conversation whose turns add between 20 and 1,800
IDs, as an agent session does, and reports the scratch the graphs hold.

    $PY tests/scratch_growth_test.py MODEL build/stream_cli build/stages.metallib [positions] [limit_gib]
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_reuse_test import Engine  # noqa: E402
from tokenizer_test import reference  # noqa: E402


def main() -> int:
    model, cli, metallib = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    positions = int(sys.argv[4]) if len(sys.argv) > 4 else 45000
    limit = float(sys.argv[5]) if len(sys.argv) > 5 else 6.0
    enc = reference(model)
    root = Path(__file__).resolve().parents[1]
    text = "\n".join(p.read_text() for p in sorted(root.glob("src/*.c")))
    source = enc.encode(text, disallowed_special=())
    rng = random.Random(7)
    # A high engine limit, to measure what the graphs would hold.
    e = Engine(cli, model, metallib, 65536, 2048, scratch_limit=40 << 30)
    ids, at, turn, worst = source[:3000], 3000, 0, 0
    while len(ids) < positions:
        r = e.run(ids, 24, True)
        worst = max(worst, r["scratch"])
        turn += 1
        if turn % 5 == 0 or len(ids) + 1800 >= positions:
            print(f"turn {turn:3d} prompt {len(ids):6d} reused {r['reused']:6d} scratch {r['scratch'] / 2**30:.2f} GiB", flush=True)
        add = rng.choice([rng.randint(20, 200), rng.randint(200, 700), rng.randint(700, 1800)])
        if at + add > len(source):
            at = 0
        ids = ids + r["out"] + source[at:at + add]
        at += add
    e.close()
    ok = worst <= limit * 2**30
    print("ok  " if ok else "FAIL", f"{turn} turns to {len(ids)} positions; most scratch {worst / 2**30:.2f} GiB (limit {limit} GiB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
