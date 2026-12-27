"""Compare sampled Glimmer --follow-output runs, including every target draw.

Provide private JSON Lines logs from tools/glimmer_replay.py. Report aggregate
timings in argument order only if all runs followed the same recorded path with
the same prompts, sampling settings, reuse lengths and pre-replacement draws.
"""
import argparse
import hashlib
from itertools import pairwise
import json
import math
from pathlib import Path
import re


class InvalidReplay(ValueError):
    """Only these messages are safe to print for a private trace."""


def check(condition, msg):
    if not condition:
        raise InvalidReplay(msg)


def uint(x):
    return type(x) is int and x >= 0


def seconds(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def validate_turn(i, h, r):
    check(all(uint(row["turn"]) and row["turn"] == i for row in (h, r)),
          f"wrong turn order at turn {i}")
    s = h["sampling"]
    check(isinstance(s, dict) and uint(s.get("seed")) and s["seed"] < 2**63 and
          type(s.get("temperature")) in (int, float) and
          s == dict(temperature=1, top_p=0.95, top_k=64, seed=s["seed"]),
          f"expected sampled replay at turn {i}")
    check(re.fullmatch("[0-9a-f]{64}", h["sha256"]) and "output_sha256" in h,
          f"expected --follow-output at turn {i}")
    n = h["length"]
    check(uint(n) and uint(h["count"]) and h["count"] > 0 and
          uint(r["reused"]) and r["reused"] <= h["count"] and
          isinstance(r["out"], list) and isinstance(r["steps"], list) and
          uint(r["generated"]) and n == r["generated"] == len(r["out"]) == len(r["steps"]) > 0,
          f"invalid lengths at turn {i}")
    check(all(uint(t) and t < 202048 for t in r["out"]) and
          hashlib.sha256(json.dumps(r["out"]).encode()).hexdigest() == h["output_sha256"],
          f"recorded IDs changed at turn {i}")

    proposed = accepted = limit = 0
    prior = 0.0
    for j, (draw, p, a, t) in enumerate(r["steps"]):
        check(uint(draw) and draw < 202048, f"invalid target draw at turn {i}, position {j}")
        check(uint(p) and uint(a) and accepted <= a <= min(j, p, accepted + 1)
              and (j > 0 or p == 0) and proposed <= p <= proposed + n - j - 1
              and (a == accepted or (p == proposed and a <= limit))
              and seconds(t) and t >= prior,
              f"invalid counters or timestamp at turn {i}, position {j}")
        if a == accepted:
            limit = a + p - proposed  # new block, discard any unused guesses
        proposed, accepted, prior = p, a, t
    check(uint(r["proposed"]) and uint(r["accepted"]) and (proposed, accepted) ==
          (r["proposed"], r["accepted"]), f"wrong proposal totals at turn {i}")
    check(all(seconds(r[k]) for k in ("elapsed_s", "first_id_s", "decode_s")) and
          (n == 1) == (r["decode_s"] == 0) and
          r["first_id_s"] + r["decode_s"] <= r["elapsed_s"] + 0.001,
          f"invalid timings at turn {i}")
    check(uint(r["peak_bytes"]) and all(len(r[k]) == 2 and all(map(uint, r[k]))
          for k in ("thermal", "before", "after")), f"invalid host samples at turn {i}")


def read(path):
    with path.open() as f:
        data = [json.loads(line) for line in f]
    n = (len(data) - 1) // 2
    check(n > 0 and len(data) == 2 * n + 1 and all(isinstance(row, dict) for row in data)
          and seconds(data[n].get("open_s")), "expected a complete replay with one model open")
    headers, rows = data[:n], data[n + 1:]
    for i, (h, r) in enumerate(zip(headers, rows, strict=True)):
        validate_turn(i, h, r)
    return headers, rows


def compare(reference, candidate):
    headers, rows = reference
    other, actual = candidate
    check(len(headers) == len(other), "different request counts")
    for i, (h, j, r, a) in enumerate(zip(headers, other, rows, actual, strict=True)):
        check(h == j, f"different prompts, outputs or seeds at turn {i}")
        check(r["reused"] == a["reused"], f"different prefix reuse at turn {i}")
        for k, (x, y) in enumerate(zip(r["steps"], a["steps"], strict=True)):
            check(x[0] == y[0], f"different target draw at turn {i}, position {k}")


def block_summary(rows, decode):
    """A draft hit advances within a block. Every other decode ID starts one."""
    by_width = {}
    for r in rows:
        for (_, p, a, t), (_, q, b, u) in pairwise(r["steps"]):
            if a == b:
                # Includes the pending token. A plain step has no proposals.
                group = by_width.setdefault(q - p + 1, dict(blocks=0, accepted=0, interval_s=0.0))
                group["blocks"] += 1
            else:
                group["accepted"] += 1
            group["interval_s"] += u - t
    blocks = sum(g["blocks"] for g in by_width.values())
    hits = sum(g["accepted"] for g in by_width.values())
    return dict(blocks=blocks, ids_per_block=1 + hits / blocks if blocks else None,
                ms_per_block=1000 * decode / blocks if blocks else None,
                by_width=dict(sorted(by_width.items())))


def summary(replay):
    headers, rows = replay

    def total(key):
        return sum(r[key] for r in rows)

    # Each first ID belongs to prefill. Weight decode rate by total decode time.
    decode = total("decode_s")
    count = total("generated") - len(rows)
    return dict(**block_summary(rows, decode), requests=len(rows), ids=total("generated"),
                new_prompt_ids=sum(h["count"] for h in headers) - total("reused"),
                reused=total("reused"), proposed=total("proposed"), accepted=total("accepted"),
                sum_first_id_s=total("first_id_s"), decode_s=decode,
                decode_ids_s=count / decode if count else None, elapsed_s=total("elapsed_s"),
                peak_bytes=max(r["peak_bytes"] for r in rows),
                max_thermal=max(max(r["thermal"]) for r in rows),
                max_pressure=max(max(r["before"][0], r["after"][0]) for r in rows),
                swapouts=rows[-1]["after"][1] - rows[0]["before"][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        reference = read(args.reference)
        results = [summary(reference)]
        for path in args.candidates:
            candidate = read(path)
            compare(reference, candidate)
            results.append(summary(candidate))
        print(json.dumps(results, indent=2, allow_nan=False))
    except InvalidReplay as error:
        parser.error(str(error))
    except (OSError, TypeError, ValueError, KeyError, IndexError, OverflowError, RecursionError):
        parser.error("unreadable or incomplete replay")


if __name__ == "__main__":
    main()
