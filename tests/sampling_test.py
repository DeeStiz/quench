"""Sampling and fork save points in qd_engine_stream.

- Sampling with top_k 1 gives the greedy IDs and draft statistics.
- A seed fixes the output; another seed changes it.
- An exact repeat (reused prompt-end snapshot) samples the same IDs again.
- A large presence penalty keeps output IDs from repeating.
- A prompt that leaves a held conversation midway keeps a save point where
  it leaves; a later prompt sharing that much restarts there, with the IDs
  of a fresh engine whose prefill chunks break at the same places.

    $PY tests/sampling_test.py MODEL build/stream_cli build/stages.metallib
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
    enc = reference(model)
    encoder = load(model, "encoding_qwen4").Qwen4ChatEncoder(Tok(enc))
    root = Path(__file__).resolve().parents[1]

    def chat(text):
        return encoder.render_tokens([{"role": "user", "content": text}], add_generation_prompt=True)

    def text(s):
        return enc.encode(s, disallowed_special=())

    docs = "\n".join(p.read_text() for p in sorted((root / "docs").glob("*.md")))
    short = chat("Write a haiku about Metal shaders.")
    long = chat("Summarise these notes in three bullet points.\n\n" + docs[:12000])
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print("ok  " if ok else "FAIL", name, detail)

    e = Engine(cli, model, metallib, 65536, 2048, park=8, park_bytes=8 << 30)
    for name, prompt in (("short", short), ("long", long)):
        greedy = e.run(prompt, 160, False)
        top1 = e.run(prompt, 160, False, sampling={"temperature": 1.0, "top_k": 1, "seed": 7})
        # The same IDs; the drafts differ at most in the last block, where a
        # two-row verification becomes one row (its first row's logits are
        # not kept).
        check(f"top_k 1 is greedy ({name}, {len(prompt)} IDs)",
              top1["out"] == greedy["out"] and
              0 <= greedy["proposed"] - top1["proposed"] <= 1 and
              0 <= greedy["accepted"] - top1["accepted"] <= 1,
              f"drafts {top1['accepted']}/{top1['proposed']} vs {greedy['accepted']}/{greedy['proposed']}; "
              f"{greedy['generated'] / greedy['decode_s']:.0f} vs {top1['generated'] / top1['decode_s']:.0f} tok/s")
    # Only two output slots remain after the first ID. A one-ID copy
    # would require both logits rows, but the two-row graph keeps only one.
    records = text("".join(f"record {i:04d} value {7*i:05d}\n" for i in range(60)))
    repeated = records + records[:7]
    expected = e.run(repeated, 3, False)
    sampled = e.run(repeated, 3, False, sampling={"temperature": 1, "top_k": 1, "seed": 17})
    check("a sampled copy tail uses fresh target scores",
          expected["proposed"] == 1 and sampled["proposed"] == 0 and
          sampled["out"] == expected["out"], f"greedy {expected['out']} sampled {sampled['out']}")
    s = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 11}
    a = e.run(short, 120, False, sampling=s)
    b = e.run(short, 120, False, sampling=s)
    c = e.run(short, 120, False, sampling=dict(s, seed=12))
    check("a seed fixes the output", a["out"] == b["out"])
    check("another seed changes it", a["out"] != c["out"])
    greedy = e.run(short, 120, False)
    check("sampling differs from greedy", a["out"] != greedy["out"],
          f"drafts {a['accepted']}/{a['proposed']} vs greedy {greedy['accepted']}/{greedy['proposed']}")
    first = e.run(long, 64, True, sampling=s)
    again = e.run(long, 64, True, sampling=s)
    check("an exact repeat samples the same IDs", again["source"] == EXACT and again["out"] == first["out"],
          f"source {again['source']}")
    p = e.run(short, 100, False, sampling={"temperature": 1.0, "top_k": 20, "presence": 100.0, "seed": 5})
    distinct = len(set(p["out"])) / len(p["out"])
    check("a large presence penalty avoids repeats", distinct >= 0.98, f"{distinct:.2f} distinct")
    e.close()

    # Fork save points (greedy, so a fresh engine can be compared).
    base = chat("Summarise these notes in three bullet points.\n\n" + docs[:60000])[:12000]
    fork_at = 10000
    left = base[:fork_at] + text("\n\nWhat is the first heading above?")
    right = base[:fork_at] + text("\n\nHow many sections are there above?")
    e = Engine(cli, model, metallib, 65536, 2048, park=8, park_bytes=8 << 30)
    e.run(base, 8, True)
    r1 = e.run(left, 32, True)
    check("a prompt leaving a held conversation takes a save point there",
          r1["fork"] == fork_at and r1["reused"] == 8192, f"fork {r1['fork']} reused {r1['reused']}")
    r2 = e.run(right, 32, True)
    check("the next prompt sharing that much restarts there", r2["reused"] == fork_at,
          f"source {r2['source']} reused {r2['reused']}")
    e.close()
    fresh = Engine(cli, model, metallib, 65536, 2048)
    want = fresh.run(right, 32, False, splits=[8192, fork_at])
    fresh.close()
    check("it gives a fresh engine's IDs", r2["out"] == want["out"] and
          (r2["proposed"], r2["accepted"]) == (want["proposed"], want["accepted"]))
    print("all passed" if not failures else f"{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
