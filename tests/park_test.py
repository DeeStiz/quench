"""Parked conversations: switching between conversations restores state.

One engine with parking runs conversation A, then an unrelated B (which parks
A), then A's next turn (restored from host memory, parking B), then B's next
turn. Engines without parking run each conversation alone, continuing from
the live state. A restored conversation holds byte-identical state, so the
IDs and the draft statistics must match exactly. Also checks that a byte
budget too small for a conversation parks nothing, and that a one-slot
limit keeps only the newest.

    $PY tests/park_test.py MODEL build/stream_cli build/stages.metallib [chunk] [scale]

scale multiplies the conversation lengths (1: about 1,700-2,300 IDs; 5:
about 10,000, past the 2,052 keys where attention keeps its block bank).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_test import Tok, load  # noqa: E402
from prefix_reuse_test import Engine  # noqa: E402
from tokenizer_test import reference  # noqa: E402

NONE, SNAPSHOT, LIVE, EXACT, PARKED = range(5)


def main() -> int:
    model, cli, metallib = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    scale = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    enc = reference(model)
    encoder = load(model, "encoding_qwen4").Qwen4ChatEncoder(Tok(enc))
    root = Path(__file__).resolve().parents[1]

    def chat(text):
        return encoder.render_tokens([{"role": "user", "content": text}], add_generation_prompt=True)

    def text(s):
        return enc.encode(s, disallowed_special=())

    docs = "\n".join(p.read_text() for p in sorted((root / "docs").glob("*.md")))
    code = "\n".join(p.read_text() for p in sorted((root / "src").glob("*.c")))
    A = chat("Summarise these notes in three bullet points.\n\n" + docs[:6000 * scale])
    B = chat("Explain what this C code does.\n\n" + code[:7000 * scale])
    C = chat("List the options this server takes.\n\n" + (root / "docs" / "server.md").read_text()[:5000])
    MORE = text("\n\nNow give one more detail.")
    print(f"prompts A {len(A)}, B {len(B)}, C {len(C)} IDs, chunk {chunk}")
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print("ok  " if ok else "FAIL", name, detail)

    def same(name, got, want):
        check(name, got["out"] == want["out"] and (got["proposed"], got["accepted"]) == (want["proposed"], want["accepted"]),
              f"source {got['source']} reused {got['reused']} first_id {got['first_id_s']:.3f} s park {got['park_s']:.3f} s;"
              f" drafts {got['accepted']}/{got['proposed']} vs {want['accepted']}/{want['proposed']}")

    # Alone, without parking.
    ref = {}
    # References park too, so their prefills stop at the same save points.
    for name, P in (("A", A), ("B", B)):
        y = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=4 << 30)
        one = y.run(P, 48, True)
        two = y.run(P + one["out"] + MORE, 32, True)
        assert two["source"] == LIVE, two
        ref[name] = (one, two)
        y.close()

    x = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=4 << 30)
    a1 = x.run(A, 48, True)
    same("A alone", a1, ref["A"][0])
    b1 = x.run(B, 48, True)
    same("B after A", b1, ref["B"][0])
    check("B parks A", b1["parked"] == 1, f"{b1['parked']} parked, {b1['parked_bytes'] / 2**20:.0f} MiB, {b1['park_s']:.3f} s")
    a2 = x.run(A + a1["out"] + MORE, 32, True)
    check("A's next turn is restored", a2["source"] == PARKED and a2["reused"] == len(A) + a1["generated"] - 1, f"source {a2['source']} reused {a2['reused']}")
    same("A restored matches A continued alone", a2, ref["A"][1])
    check("restoring A parks B", a2["parked"] == 1, f"{a2['parked']} parked")
    b2 = x.run(B + b1["out"] + MORE, 32, True)
    check("B's next turn is restored", b2["source"] == PARKED and b2["reused"] == len(B) + b1["generated"] - 1, f"source {b2['source']} reused {b2['reused']}")
    same("B restored matches B continued alone", b2, ref["B"][1])
    # A third turn of A, from the state its second turn left (parked by B).
    a3 = x.run(A + a1["out"] + MORE + a2["out"] + MORE, 16, True)
    check("A's third turn continues its second", a3["source"] == PARKED and a3["reused"] == len(A) + len(a1["out"]) + len(MORE) + a2["generated"] - 1,
          f"source {a3['source']} reused {a3['reused']}")
    # A same-budget greedy retry must not park a duplicate live suffix.
    a3x = x.run(A + a1["out"] + MORE + a2["out"] + MORE, 16, True)
    check("exact repeat", a3x["source"] == EXACT and a3x["out"] == a3["out"] and
          a3x["parked_bytes"] == a3["parked_bytes"],
          f"source {a3x['source']}, park {a3x['park_s']:.3f} s, {a3x['parked']} parked {a3x['parked_bytes'] / 2**20:.0f} MiB")
    x.close()

    # A third turn alone, for comparison.
    y = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=4 << 30)
    y.run(A, 48, True)
    y.run(A + a1["out"] + MORE, 32, True)
    r3 = y.run(A + a1["out"] + MORE + a2["out"] + MORE, 16, True)
    y.close()
    same("A third turn matches A alone", a3, r3)

    # A budget below one conversation parks nothing.
    z = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=1 << 20)
    z.run(A, 8, True)
    zb = z.run(B, 8, True)
    check("a 1 MiB budget parks nothing", zb["parked"] == 0, f"{zb['parked']} parked")
    z.close()

    # One slot is enough to alternate two conversations: the one restored
    # does not count against it.
    v = Engine(cli, model, metallib, 65536, chunk, park=1, park_bytes=4 << 30)
    pa, pb = A, B
    for turn in range(3):
        ra = v.run(pa, 16, True)
        rb = v.run(pb, 16, True)
        if turn:
            check(f"one slot, turn {turn + 1}: both restored", ra["source"] == PARKED and rb["source"] == PARKED,
                  f"sources {ra['source']}, {rb['source']}")
        pa, pb = pa + ra["out"] + MORE, pb + rb["out"] + MORE
    v.close()

    # One slot keeps the newest parked conversation.
    w = Engine(cli, model, metallib, 65536, chunk, park=1, park_bytes=4 << 30)
    w1 = w.run(A, 48, True)
    w.run(B, 48, True)
    w.run(C, 8, True)  # parks B, dropping A
    wa = w.run(A + w1["out"] + MORE, 8, True)
    check("one slot: A was dropped", wa["source"] == NONE and wa["parked"] == 1, f"source {wa['source']}, {wa['parked']} parked")
    w.close()

    # Save points: a prompt that shares only the first 9,000 IDs of a long
    # conversation restarts from the 8,192-ID save point, held on the device
    # or parked with the conversation.
    L = chat("Summarise these notes.\n\n" + docs[:60000])
    if len(L) > 12000:
        T = text("\n\nCount from one to forty in words, separated by commas: one, two,")
        X = L[:9000] + T
        f = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=4 << 30)
        fx = f.run(X, 32, True)
        f.close()
        s = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=4 << 30)
        s.run(L, 8, True)
        sx = s.run(X, 32, True)
        check("device save point", sx["source"] == SNAPSHOT and sx["reused"] == 8192,
              f"source {sx['source']} reused {sx['reused']} first_id {sx['first_id_s']:.2f} s")
        same("device save point matches a fresh prompt", sx, fx)
        s.close()
        # Start this check without X in the parked set. An exact retry
        # would otherwise take priority over the partial save point.
        s = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=4 << 30)
        s.run(L, 8, True)
        s.run(B, 8, True)  # parks L with its save points
        px = s.run(X, 32, True)
        check("parked save point", px["source"] == PARKED and px["reused"] == 8192,
              f"source {px['source']} reused {px['reused']} first_id {px['first_id_s']:.2f} s park {px['park_s']:.3f} s")
        same("parked save point matches a fresh prompt", px, fx)
        s.close()
        # Rows after a save point are read ahead. Stop there, so nothing uses them.
        s = Engine(cli, model, metallib, 65536, chunk, park=4, park_bytes=4 << 30)
        stopped = s.run(L, 8, True, cancel_at=8192)
        check("cancelled at a save point", stopped["progress"][-1:] == [8192] and not stopped["out"],
              f"progress {stopped['progress']}")
        same("another prompt after that", s.run(B, 48, True), ref["B"][0])
        s.run(L, 8, True, cancel_at=8192)
        same("a prompt with the same start after that", s.run(X, 32, True), fx)
        s.close()
        print(f"     save point prompts: L {len(L)}, X {len(X)} IDs")

    print(f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
