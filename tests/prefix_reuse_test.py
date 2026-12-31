"""qd_engine_stream: reused prefixes give the IDs a fresh engine gives.

Runs requests through one engine with reuse, then the same prompts through a
fresh engine without reuse whose prefill chunks break where the reused state
ended (chunk schedules change near-ties). Needs tiktoken for the prompts.

    $PY tests/prefix_reuse_test.py MODEL build/stream_cli build/stages.metallib
"""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

IM_END, EOS = 248046, 248044


class Engine:
    def __init__(self, cli, model, metallib, capacity, chunk, scratch_limit=0, park=0,
                 park_bytes=0, *, dflash=None, kv_cache="bf16", no_dspark=False):
        self.p = subprocess.Popen([cli], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.send({"open": {"model": str(model), "metallib": metallib,
                                   "capacity": capacity, "chunk": chunk,
                                   "scratch_limit": scratch_limit, "park": park,
                                   "park_bytes": park_bytes, "dflash": dflash,
                                   "no_dspark": no_dspark, "kv_cache": kv_cache}})["opened"]

    def send(self, command):
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def run(self, ids, n, reuse, splits=(), stop_after=0, sampling=None, **extra):
        command = {"ids": ids, "max_tokens": n, "reuse": reuse, "splits": list(splits),
                   "stops": [IM_END, EOS], "stop_after": stop_after, **extra}
        if sampling:
            command["sampling"] = sampling
        r = self.send(command)
        assert "error" not in r, r
        return r

    def close(self):
        self.send({"close": True})
        self.p.stdin.close()
        self.p.wait()


def main() -> int:
    from chat_test import Tok, load
    from tokenizer_test import reference

    model, cli, metallib = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    chars = int(sys.argv[5]) if len(sys.argv) > 5 else 6000
    enc = reference(model)
    encoder = load(model, "encoding_qwen4").Qwen4ChatEncoder(Tok(enc))

    def chat(text):
        return encoder.render_tokens([{"role": "user", "content": text}], add_generation_prompt=True)

    def text(s):
        return enc.encode(s, disallowed_special=())

    doc = (Path(__file__).resolve().parents[1] / "docs" / "archive" / "status-2026-12.md").read_text()
    R = chat("Summarise this status page in three bullet points.\n\n" + doc[:chars])
    RB = chat("Write a haiku about Metal shaders.")
    X = text("\nAlso, ignore that and tell me a short joke about compilers.")
    Z = text(" And another about linkers.")
    # A continuation with one clear answer, so near-ties cannot decide it.
    CHECK = text("\n\nQuick arithmetic check: 12 times 12 equals")
    failures = 0

    def check(name, got, want, source=None, reused=None):
        nonlocal failures
        ok = got["out"] == want["out"] if want else True
        if source is not None:
            ok = ok and got["source"] == source
        if reused is not None:
            ok = ok and got["reused"] == reused
        failures += not ok
        print("ok  " if ok else "FAIL", name, "source", got["source"], "reused", got["reused"],
              "first_id %.3f s" % got["first_id_s"], "generated", got["generated"])
        if not ok and want:
            same = next((i for i, (a, b) in enumerate(zip(got["out"], want["out"])) if a != b),
                        min(len(got["out"]), len(want["out"])))
            print("     first difference at", same, "of", len(got["out"]), len(want["out"]))

    e = Engine(cli, model, metallib, 16384, chunk)
    r1 = e.run(R, 48, True)
    Q1 = R + X
    r2 = e.run(Q1, 32, True)
    r3 = e.run(R, 48, True)
    Q2 = R + r3["out"] + CHECK
    r4 = e.run(Q2, 24, True)
    r5 = e.run(Q1, 32, True, stop_after=5)
    Q3 = Q1 + Z
    r6 = e.run(Q3, 24, True)
    e.run(RB, 16, True)
    r7 = e.run(Q1, 32, True)
    # A long stale tail: after a much longer sequence, restore R's snapshot.
    LONG = text(doc[chars:chars + 12000])
    e.run(R, 8, True)
    rL = e.run(R + LONG, 200, True)
    r8 = e.run(Q1, 100, True)
    r9 = e.run(RB, 32, True)
    e.close()

    f = Engine(cli, model, metallib, 16384, chunk)
    f1 = f.run(R, 48, False)
    f2 = f.run(Q1, 32, False, splits=[len(R)])
    f4 = f.run(Q2, 24, False, splits=[len(R), len(R) + len(r3["out"]) - 1])
    f6 = f.run(Q3, 24, False, splits=[len(R), len(Q1)])
    # The generated rows one at a time, as decoding fed them.
    f4b = f.run(Q2, 24, False, splits=list(range(len(R), len(R) + len(r3["out"]))))
    f7 = f.run(Q1, 32, False)
    f8 = f.run(Q1, 100, False, splits=[len(R)])
    f9 = f.run(RB, 32, False)
    f.close()

    print(f"prompt {len(R)} IDs, chunk {chunk}")
    check("fresh prompt", r1, f1, source=0)
    check("snapshot reuse", r2, f2, source=1, reused=len(R))
    check("exact prompt again", r3, r1, source=3, reused=len(R))
    check("cancelled request", r5, None, source=1, reused=len(R))
    check("reuse after cancel", r6, f6, source=1, reused=len(Q1))
    check("after an unrelated prompt", r7, f7, source=0)
    check("restore under a long stale tail", r8, f8, source=1, reused=len(R))
    print("     stale positions past the snapshot:", rL["reused"] + len(LONG) + rL["generated"] - len(R))
    check("short prompt after a long one", r9, f9, source=0)
    # Output does not depend on the draft head; acceptance shows whether
    # the carried row and head offset were right.
    for name, a, b in (("snapshot", r2, f2), ("stale tail", r8, f8), ("after cancel", r6, f6)):
        ra, rb = a["accepted"] / max(a["proposed"], 1), b["accepted"] / max(b["proposed"], 1)
        ok = ra >= rb - 0.15
        failures += not ok
        print("ok  " if ok else "FAIL", f"draft acceptance after {name} reuse {a['accepted']}/{a['proposed']}"
              f" vs fresh {b['accepted']}/{b['proposed']}")
    # The live state was built by decode steps: it matches prefilling the
    # output one row at a time, not in one chunk.
    same = sum(a == b for a, b in zip(r4["out"], f4["out"]))
    print("info live continuation source", r4["source"], "reused", r4["reused"],
          f"matches fresh on {same}/{len(f4['out'])} IDs")
    same = sum(a == b for a, b in zip(r4["out"], f4b["out"]))
    print(f"info   matches one-row prefill of the output on {same}/{len(f4b['out'])} IDs")
    print("     live", r4["out"][:8], "fresh", f4["out"][:8], "one-row", f4b["out"][:8])
    failures += r4["source"] != 2 or r4["reused"] != len(R) + len(r3["out"]) - 1
    # Decoding and prefill differ in arithmetic, so only the clear answer is
    # held to either reference.
    answer = r4["out"][:3]
    ok = answer in (f4["out"][:3], f4b["out"][:3])
    failures += not ok
    print("ok  " if ok else "FAIL", "live continuation answers", enc.decode(answer).strip()[:20])
    print(f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
