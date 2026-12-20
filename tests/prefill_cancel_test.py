"""qd_engine_stream: a cancelled prefill leaves the next requests' IDs unchanged.

Works for every chat family with synthetic prompt IDs (no tokenizer). One
engine with reuse runs a conversation, cancels a prompt that extends it at
the first prefill boundary, then continues that conversation along another
branch, repeats the cancelled prompt in full and repeats the first prompt.
A fresh engine without reuse runs the same prompts, its chunks breaking where
the reused state ended. Every output must match ID for ID, the cancelled
request must stop before generation at a reported chunk boundary, and the
live conversation it extended must not be resumed as live.

    quench-build gpu --consumers-paused -- python3.15 tests/prefill_cancel_test.py \\
        MODEL build/stream_cli build/stages.metallib [CHUNK]
"""

import json
import random
import subprocess
import sys


class Engine:
    def __init__(self, cli, model, metallib, chunk):
        self.p = subprocess.Popen([cli], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        r = self.send({"open": {"model": model, "metallib": metallib,
                                "capacity": 16384, "chunk": chunk}})
        assert r["opened"], r

    def send(self, command):
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def run(self, ids, n, reuse, splits=(), **extra):
        r = self.send(dict({"ids": ids, "max_tokens": n, "reuse": reuse,
                            "splits": list(splits)}, **extra))
        assert "error" not in r, r
        return r

    def close(self):
        self.send({"close": True})
        self.p.stdin.close()
        self.p.wait()


def main() -> int:
    model, cli, metallib = sys.argv[1], sys.argv[2], sys.argv[3]
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
    rng = random.Random(20261219)

    def ids(n):
        return [rng.randrange(1000, 30000) for _ in range(n)]

    # Prompt lengths on chunk multiples keep reused and fresh chunk
    # schedules aligned, including adapters that ignore splits.
    B = ids(2 * chunk)
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print("ok  " if ok else "FAIL", name, detail)

    e = Engine(cli, model, metallib, chunk)
    y1 = e.run(B, 16, True)
    live = B + y1["out"][:-1]  # the final ID is not in the cache yet
    A = live + ids(3 * chunk)
    y2 = e.run(A, 16, True, cancel_at=1)
    C = live + ids(2 * chunk)
    y3 = e.run(C, 16, True)
    y4 = e.run(A, 16, True, progress=True)
    y5 = e.run(B, 16, True)
    e.close()

    def splits(r, count):
        return [r["reused"]] if 0 < r["reused"] < count else []

    f = Engine(cli, model, metallib, chunk)
    f1 = f.run(B, 16, False, progress=True)
    f3 = f.run(C, 16, False, splits(y3, len(C)))
    f4 = f.run(A, 16, False, splits(y4, len(A)))
    f.close()

    p = y2["progress"]
    check("cancelled before output", y2["generated"] == 0 and y2["out"] == [],
          f"generated {y2['generated']}")
    check("cancelled at its first boundary", len(p) == 1 and y2["reused"] < p[0] < len(A),
          f"progress {p} reused {y2['reused']} of {len(A)}")
    check("fresh boundaries", f1["progress"] == list(range(chunk, len(B), chunk)),
          f"{f1['progress']}")
    q = y4["progress"]
    check("monotonic boundaries", q == sorted(set(q)) and (not q or q[-1] < len(A)) and
          all(b - a <= chunk for a, b in zip([y4["reused"]] + q, q + [len(A)])),
          f"reused {y4['reused']} progress {q}")
    check("first prompt", y1["out"] == f1["out"])
    check("cancelled live is not resumed", y3["source"] != 2,
          f"source {y3['source']} reused {y3['reused']}")
    check("branch after cancel", y3["out"] == f3["out"],
          f"source {y3['source']} reused {y3['reused']}")
    check("cancelled prompt in full", y4["out"] == f4["out"],
          f"source {y4['source']} reused {y4['reused']}")
    check("first prompt again", y5["out"] == y1["out"],
          f"source {y5['source']} reused {y5['reused']}")
    print(f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
