"""An agent session's interleaving: every return to a conversation is restored.

A main conversation grows toward 40,000 IDs while three subagent-like
conversations start and continue between its turns, as the opencode log
showed. With parking, every turn after a conversation's first must continue
from that conversation's previous state (live or parked) with exactly the
positions it left. Prints copy times and parked memory.

    $PY tests/park_replay_test.py MODEL build/stream_cli build/stages.metallib [main_ids]
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_reuse_test import Engine  # noqa: E402
from tokenizer_test import reference  # noqa: E402


def main() -> int:
    model, cli, metallib = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    target = int(sys.argv[4]) if len(sys.argv) > 4 else 40000
    enc = reference(model)
    root = Path(__file__).resolve().parents[1]
    text = "\n".join(p.read_text() for p in sorted(root.glob("src/*.c")) + sorted(root.glob("docs/*.md")))
    source = enc.encode(text, disallowed_special=())
    rng = random.Random(11)
    e = Engine(cli, model, metallib, 65536, 2048, park=8, park_bytes=8 << 30)
    # Each conversation: its IDs so far and the live length its last turn left.
    starts = {"main": 0, "sub1": 9000, "sub2": 18000, "sub3": 27000}
    sizes = {"main": 6000, "sub1": 3000, "sub2": 5000, "sub3": 2000}
    convs = {name: {"ids": source[s:s + sizes[name]], "live": None, "at": s + sizes[name]} for name, s in starts.items()}
    order = ["main", "sub1", "main", "sub2", "sub1", "main", "sub3", "sub2", "main", "sub1", "sub3"]
    failures, turns, step = 0, 0, 0
    while len(convs["main"]["ids"]) < target:
        name = order[step % len(order)]
        step += 1
        c = convs[name]
        if name != "main" and len(c["ids"]) > 20000:
            continue
        r = e.run(c["ids"], 24, True)
        turns += 1
        if c["live"] is not None:
            ok = r["source"] in (2, 4) and r["reused"] == c["live"]
            failures += not ok
            if not ok or turns % 4 == 0:
                print("ok  " if ok else "FAIL", f"{name:5s} prompt {len(c['ids']):6d} source {r['source']} reused {r['reused']:6d}"
                      f" (want {c['live']}) first_id {r['first_id_s']:.2f} s park {r['park_s']:.3f} s"
                      f" {r['parked']} parked {r['parked_bytes'] / 2**30:.2f} GiB", flush=True)
        c["live"] = len(c["ids"]) + r["generated"] - 1
        add = rng.randint(100, 1500)
        c["ids"] = c["ids"] + r["out"] + source[c["at"]:c["at"] + add]
        c["at"] += add
    e.close()
    # A rewritten history (as after compaction): keep the first 20,000 IDs
    # of main and replace the rest; it must restart from the 16,384 save point.
    e = Engine(cli, model, metallib, 65536, 2048, park=8, park_bytes=8 << 30)
    m = convs["main"]["ids"]
    e.run(m, 8, True)
    e.run(convs["sub1"]["ids"], 8, True)
    rw = e.run(m[:20000] + source[:3000], 24, True)
    ok = rw["source"] == 4 and rw["reused"] == 16384
    failures += not ok
    print("ok  " if ok else "FAIL", f"rewritten history: source {rw['source']} reused {rw['reused']} first_id {rw['first_id_s']:.2f} s park {rw['park_s']:.3f} s")
    e.close()
    print(f"{turns} turns, main at {len(convs['main']['ids'])} IDs; {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
