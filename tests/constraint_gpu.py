"""Checks qd_constraint on a real model, for any family. Needs an exclusive GPU window.

  1. A constraint that refuses nothing leaves greedy and seeded replies alone.
  2. A rule that depends on the IDs before is never broken, with and without
     drafts, and when the reply is paused and resumed.
  3. Drafted greedy replies under the rule are the plain ones. They may part only
     where the two IDs score within TIE, since some families round a block of
     rows differently from single rows.

  quench-build gpu --consumers-paused -- python3.15 tests/constraint_gpu.py \\
      MODEL [--copy-gram 8] [--dflash DIR] [--kv-cache nvfp4] [--check-scores]
"""
import argparse
import os
from pathlib import Path
import struct
import tempfile

# Blocks of any width then pick the IDs of plain decoding.
os.environ["QUENCH_QWEN4_VERIFY"] = os.environ["QUENCH_QWEN35_DECODE"] = "rows"

from turn_state_parity_gpu import make_prompt_ids, run_session

TEXT = ("Repeat these lines exactly, then add four more in the same style.\n"
        + "".join(f"item {i}: colour red, size {i * 3}, shelf A{i}\n" for i in range(1, 9)))
TIE = 0.25
SAMPLING = {"temperature": 0.8, "top_p": 0.95, "top_k": 40, "seed": 11}


def obeys(ids, every):
    last = 0
    for length, i in enumerate(ids):
        if (i + 31 * last + length) % every == 0:
            return False
        last = i
    return True


def score(dump, length, at, token):
    """The BF16 score of token behind output ID `at`, from stream_cli's dump."""
    row = dump.stat().st_size // length
    with dump.open("rb") as f:
        f.seek(at * row + 2 * token)
        return struct.unpack("<f", b"\0\0" + f.read(2))[0]


def check_greedy(dump, ids, every):
    """Check every plain row, including the first and any refused greedy picks."""
    width, extra = divmod(dump.stat().st_size, 2 * len(ids))
    assert width and not extra
    last = 0
    with dump.open("rb") as f:
        for at, chosen in enumerate(ids):
            best, winner = -0x8000, None
            # BF16 is sign-magnitude. Integer comparison ties both zeros
            # and retains the lowest ID, independent of the C sampler.
            for token, bits in enumerate(memoryview(f.read(2 * width)).cast("H")):
                magnitude = bits & 0x7fff
                if magnitude >= 0x7f80:
                    continue
                value = -magnitude if bits & 0x8000 else magnitude
                if value > best and (not every or (token + 31 * last + at) % every):
                    best, winner = value, token
            assert winner == chosen, (every, at, winner, chosen)
            last = chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--copy-gram", type=int, default=0)
    p.add_argument("--dflash", type=Path)
    p.add_argument("--kv-cache", choices=["bf16", "nvfp4"], default="bf16")
    p.add_argument("--check-scores", action="store_true",
                   help="recompute plain greedy choices from each dumped row")
    a = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")
    ids = make_prompt_ids(a.build, a.model, TEXT)
    opened = {"model": str(a.model), "metallib": str(a.build / "stages.metallib"), "capacity": 8192,
              "chunk": a.chunk, "park": 0, "park_bytes": 0, "kv_cache": a.kv_cache}
    base = {"ids": ids, "max_tokens": a.max_tokens, "reuse": False}
    drawn = {**base, "sampling": SAMPLING}
    requests = [base, {**base, "hold": 0}, {**base, "hold": 3}, {**base, "hold": 50},
                drawn, {**drawn, "hold": 0}, {**drawn, "hold": 3}, {**drawn, "hold": 3},
                {**base, "hold": 3, "preempt_at": 40},
                {"ids": ids[:20], "max_tokens": 8, "reuse": False},
                {"ids": [], "max_tokens": a.max_tokens, "reuse": False, "resume_turn": True, "hold": 3}]
    drafts = {}
    if a.copy_gram:
        drafts["copy_gram"] = a.copy_gram
    if a.dflash:
        drafts["dflash"] = str(a.dflash)
    replies, scratch = {}, tempfile.TemporaryDirectory()
    dumps = {i: Path(scratch.name) / str(i) for i in (0, 2, 3)}
    for name, extra in (("plain", {"plain": True}), ("drafted", drafts)):
        asked = [{**q, "dump": str(dumps[i])} if name == "plain" and i in dumps else q
                 for i, q in enumerate(requests)]
        r = run_session(a.build / "stream_cli", {**opened, **extra}, asked)
        out = [x["out"] for x in r]
        assert out[1] == out[0], f"{name}: checking every ID changed the greedy reply"
        assert out[5] == out[4], f"{name}: checking every ID changed the seeded reply"
        for i, every in ((2, 3), (3, 50), (6, 3), (7, 3)):
            assert len(out[i]) == a.max_tokens and obeys(out[i], every), f"{name}: request {i} broke the rule"
            assert r[i]["held"][0] == a.max_tokens, (name, i, r[i]["held"])
        assert r[2]["held"][1] and out[2] != out[0], f"{name}: the rule never applied"
        assert out[6] == out[7], f"{name}: a seeded reply under the rule is not repeatable"
        assert r[8].get("paused"), r[8]
        assert out[8] + out[10] == out[2], f"{name}: pausing changed the reply under the rule"
        replies[name] = out
        print(f"{name}: drafts accepted {r[0]['accepted']}/{r[0]['proposed']}, under the rule "
              f"{r[2]['accepted']}/{r[2]['proposed']} and {r[3]['accepted']}/{r[3]['proposed']}, "
              f"refused {r[2]['held'][1]} and {r[3]['held'][1]} of {a.max_tokens}")
    for i, dump in dumps.items():
        plain, drafted = replies["plain"][i], replies["drafted"][i]
        if a.check_scores:
            check_greedy(dump, plain, requests[i].get("hold", 0))
            print(f"request {i}: verified {len(plain)} plain greedy rows")
        at = next((k for k, (x, y) in enumerate(zip(plain, drafted)) if x != y), None)
        if at is None:
            continue
        gap = score(dump, len(plain), at, plain[at]) - score(dump, len(plain), at, drafted[at])
        print(f"request {i}: drafted parts from plain at ID {at}, {gap:.4f} apart")
        assert 0 <= gap <= TIE, f"drafts changed request {i}"
    print(f"PASS constraint ({a.model.name})")


if __name__ == "__main__":
    main()
