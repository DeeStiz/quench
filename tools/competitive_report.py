"""Validate a fixed-token comparison and judge warm timings on complete rounds."""
import math
from statistics import median

from bench_prefill import sha

NATIVE = ("baseline", "candidate")
TIMES = ("first_s", "decode_s", "total_s")


def order_for(round_number, competitor):
    """Alternate native order and exercise all six permutations in six rounds."""
    if type(round_number) is not int or round_number < 1 or competitor not in ("mlx", "llama"):
        raise ValueError("expected a positive round and an mlx or llama competitor")
    b, c = NATIVE
    orders = ((b, c, competitor), (competitor, c, b), (b, competitor, c),
              (c, competitor, b), (competitor, b, c), (c, b, competitor))
    return orders[(round_number - 1) % len(orders)]


def _number(value, name, *, allow_zero=False):
    try:
        if type(value) in (float, int) and math.isfinite(value) and (value > 0 or allow_zero and value == 0):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"invalid {name}")


def _ids(value):
    if not isinstance(value, list) or not value or any(type(i) is not int or not 0 <= i < 2**32 for i in value):
        raise ValueError("expected nonempty token IDs")
    return value


def _nominal(entry, key, normal):
    pair = entry.get(key)
    if not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int or i < 0 for i in pair):
        raise ValueError(f"invalid {key} endpoints")
    return pair == [normal, normal]


def _sample(result, engine, tokens):
    if not isinstance(result, dict) or len(_ids(result.get("generated_ids"))) != tokens:
        raise ValueError(f"{engine} needs exactly {tokens} generated IDs")
    decode = _number(result.get("decode_wall_s"), "decode_wall_s")
    times = dict(decode_s=decode, decode_ids_s=_number((tokens - 1) / decode, "decode rate"))
    if engine == "llama":
        # llama.cpp's prompt timer and Quench's first-token timer have different boundaries.
        times.update(first_s=None, total_s=None, prompt_s=_number(result.get("prompt_s"), "prompt_s"))
    else:
        first = _number(result.get("first_id_s"), "first_id_s")
        times.update(first_s=first, total_s=_number(first + decode, "total time"))
    return times


def _median(values):
    values = [v for v in values if v is not None]
    return _number(median(values), "median") if values else None


def _medians(groups, engine):
    fields = ("first_s", "decode_ids_s", "total_s")
    if engine == "llama":
        fields += ("prompt_s",)
    return {key: _median(g[engine][key] for g in groups) for key in fields}


def _ratios(groups, other):
    return {key: _median(_number(g["candidate"][key] / g[other][key], "time ratio")
                         for g in groups if g[other][key] is not None)
            for key in TIMES}


def report(plan, rows):
    """Compare every output to the first warm baseline, even in excluded rounds.

    Only complete, nominal rounds count for speed. Ratios are paired elapsed
    times (candidate / reference), so values above one are slower.
    """
    if not isinstance(plan, dict):
        raise ValueError("expected a benchmark plan")
    rounds, tokens, competitor = plan.get("rounds"), plan.get("tokens"), plan.get("competitor")
    engines = order_for(1, competitor)
    if type(rounds) is not int or rounds < 3 or type(tokens) is not int or tokens < 2:
        raise ValueError("expected at least three rounds and two output tokens")
    if type(plan.get("require_match")) is not bool:
        raise ValueError("require_match must be boolean")
    limit = _number(plan.get("max_slowdown"), "max_slowdown", allow_zero=True)
    if limit >= 1:
        raise ValueError("max_slowdown must be a fraction in [0, 1)")
    prompt = sha(_ids(plan.get("ids")))
    if plan.get("prompt_sha256") != prompt:
        raise ValueError("wrong prompt digest")
    if not isinstance(rows, (list, tuple)) or len(rows) != 3 * rounds:
        raise ValueError("expected three measurements per round")

    kept, excluded, reference = [], [], None
    prefix = dict.fromkeys(engines, tokens)
    for number in range(1, rounds + 1):
        group, eligible = {}, True
        for order, engine in enumerate(order_for(number, competitor), 1):
            row = rows[(number - 1) * 3 + order - 1]
            if (not isinstance(row, dict) or type(row.get("round")) is not int or row["round"] != number
                    or type(row.get("order")) is not int or row["order"] != order
                    or row.get("engine") != engine or row.get("prompt_sha256") != prompt):
                raise ValueError(f"round {number}, order {order}: expected {engine} on the planned prompt")
            swaps = row.get("swapout_delta")
            if type(swaps) is not int or swaps < 0:
                raise ValueError("invalid swapout_delta")
            # Do not short-circuit validation after an exclusion.
            eligible &= _nominal(row, "thermal", 0)
            eligible &= _nominal(row, "pressure", 1)
            eligible &= swaps == 0
            for phase in (("result", "cold_result") if engine in NATIVE else ("result",)):
                result = row.get(phase)
                times = _sample(result, engine, tokens)
                if engine in NATIVE:
                    eligible &= _nominal(result, "thermal", 0)
                if phase == "result":
                    group[engine] = times
                ids = result["generated_ids"]
                if reference is None:  # Round one starts with the baseline.
                    reference = ids
                mismatch = next((i for i, (x, y) in enumerate(zip(reference, ids)) if x != y), tokens)
                prefix[engine] = min(prefix[engine], mismatch)
        if eligible:
            kept.append(group)
        else:
            excluded.append(number)

    medians = {engine: _medians(kept, engine) for engine in engines}
    paired = _ratios(kept, "baseline")
    reasons = [f"{engine} differs from the first warm baseline at ID index {count}"
               for engine, count in prefix.items() if count != tokens and (engine in NATIVE or plan["require_match"])]
    if len(kept) < 3:
        status = "failed" if reasons else "insufficient"
        reasons.append("fewer than three eligible rounds")
    else:
        for key, ratio in paired.items():
            if ratio > 1 + limit:
                reasons.append(f"{key} candidate/baseline time ratio {ratio:.6g} exceeds {1 + limit:.6g}")
        status = "failed" if reasons else "passed"
    return dict(status=status, reasons=reasons, rounds=rounds, eligible=len(kept), excluded_rounds=excluded,
                common_prefix=prefix, medians=medians, candidate_over_baseline=paired,
                candidate_over_competitor=_ratios(kept, competitor) if min(prefix.values()) == tokens else None)
