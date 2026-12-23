"""Checks qd_constraint on a real model, for any family. Needs an exclusive GPU window.

  1. A constraint that refuses nothing leaves greedy and seeded replies alone.
  2. A rule that depends on the IDs before is never broken, with and without
     drafts, and when the reply is paused and resumed.
  3. Drafted and plain greedy replies agree under the rule, if they agree without it.

  quench-build gpu --consumers-paused -- python3.15 tests/constraint_gpu.py \\
      MODEL [--copy-gram 8] [--dflash DIR] [--kv-cache nvfp4]
"""
import argparse
import os
from pathlib import Path

# Blocks of any width then pick the IDs of plain decoding.
os.environ["QUENCH_QWEN4_VERIFY"] = os.environ["QUENCH_QWEN35_DECODE"] = "rows"

from turn_state_parity_gpu import make_prompt_ids, run_session

TEXT = ("Repeat these lines exactly, then add four more in the same style.\n"
        + "".join(f"item {i}: colour red, size {i * 3}, shelf A{i}\n" for i in range(1, 9)))
SAMPLING = {"temperature": 0.8, "top_p": 0.95, "top_k": 40, "seed": 11}


def obeys(ids, every):
    last = 0
    for length, i in enumerate(ids):
        if (i + 31 * last + length) % every == 0:
            return False
        last = i
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--copy-gram", type=int, default=0)
    p.add_argument("--dflash", type=Path)
    p.add_argument("--kv-cache", choices=["bf16", "nvfp4"], default="bf16")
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
    replies = {}
    for name, extra in (("plain", {"plain": True}), ("drafted", drafts)):
        r = run_session(a.build / "stream_cli", {**opened, **extra}, requests)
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
              f"{r[2]['accepted']}/{r[2]['proposed']}, refused {r[2]['held'][1]} of {a.max_tokens}")
    for i in (0, 2, 3):
        same = replies["plain"][i] == replies["drafted"][i]
        assert same or replies["plain"][0] != replies["drafted"][0], f"drafts changed request {i}"
        if not same:
            print(f"note: plain and drafted differ on request {i}, as they do without a rule")
    print(f"PASS constraint ({a.model.name})")


if __name__ == "__main__":
    main()
