"""Reproduce the Quench4 width decisions from the saved Glimmer measurements."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "benchmarks"
WIDTHS = (4, 5, 6, 8)
UNIT = 6656 * 64 // 8  # bytes for one extra bit on the smallest common tile
FIXED = 3_843_691_520 + 2 * 1_391_104  # BF16 vision and text norms
# Identical gate and up widths keep the fused 512-row projection available.
# (Projection names, measured kernel family, other dimension, minimum bits)
GROUPS = (
    (("self_attn.q_proj",), "query", 4096, 4),
    (("self_attn.k_proj",), "kv", 256, 6),
    (("self_attn.v_proj",), "kv", 256, 6),
    (("self_attn.gate_proj",), "query", 4096, 4),
    (("self_attn.o_proj",), "out", 4096, 4),
    (("mlp.gate_proj", "mlp.up_proj"), "gate_up", 19968, 4),
    (("mlp.down_proj",), "down", 19968, 4),
)


def samples(name):
    with (SAMPLES / f"glimmer-{name}-2026-12-27.csv").open() as f:
        yield from csv.DictReader(f)


def times():
    """Isolated projection time in four uses. Omit lookups and non-matrix work."""
    gpu = {(r["role"], int(r["bits"]), int(r["rows"])): float(r["gpu_us"])
           for r in samples("affine-costs") if r["table"] == "f16"}
    rows = {k: 0 for k in (1, 3, 5, 8, 16)}
    buckets = (1, 3, 3, 3, 5, 8, 8, 8, 8, 8, 8, 16, 16, 16, 16, 16)
    for r in samples("cost-trials"):
        if r["target"] == "native" and r["schedule"] == "regular":
            for width, bucket in enumerate(buckets, 1):
                rows[bucket] += int(r[f"rows_{width}"])
    total = sum(rows.values())
    result = {}
    for bits in WIDTHS:
        result["embed", bits] = (0, 0, 0, 0)
        for role in ("query", "kv", "out", "gate_up", "down", "head"):
            def at(n):
                return gpu[role, bits, n]
            draft = sum(at(n) * count / total for n, count in rows.items())
            five = at(5)
            # The assistant also reads the shared output head.
            if role == "head":
                draft += at(16)
                five *= 2
                prefill = at(1)
            else:
                prefill = at(512) / (2 if role == "gate_up" else 1)
            result[role, bits] = (at(1), draft, five, prefill)
    return result


def groups():
    yield ("embed_tokens",), "embed", 202048, 6
    yield ("lm_head",), "head", 202048, 5
    for i in range(52):
        for names, role, n, minimum in GROUPS:
            yield tuple(f"{i}.{name}" for name in names), role, n, minimum


def allocate(limit=int(18.95 * 2**30), price=.04):
    """Multiple-choice knapsack in exact byte units. The error and time are proxies."""
    losses = {}
    for row in samples("sensitivity"):
        base = int(row["base_bits"])
        value = math.sqrt(float(row["channel"]) * float(row["token"]))
        losses[row["matrix"]] = {b: value * .25 ** (b - base) for b in WIDTHS}
    measurements = times()
    budget = FIXED
    baseline = [0.] * 4
    for names, role, n, _ in groups():
        # 4-bit codes plus two 16-bit tables per group of 64.
        budget += len(names) * 6656 * n * 9 // 16
        for i, t in enumerate(measurements[role, 4]):
            baseline[i] += len(names) * t
    room = (limit - budget) // UNIT
    if room < 0:
        raise ValueError("budget below all-four-bit size")
    weight = [price * mix / t for mix, t in zip((.2, .45, .15, .2), baseline, strict=True)]
    best = [0.] + [math.inf] * room
    choices = []
    for names, role, n, minimum in groups():
        size = len(names) * n // 64
        now = [math.inf] * (room + 1)
        take = bytearray(room + 1)
        for b in WIDTHS:
            if b < minimum:
                continue
            cost = sum(t * w for t, w in zip(measurements[role, b], weight, strict=True))
            penalty = sum(losses[name][b] + cost for name in names)
            extra = size * (b - 4)
            for j in range(extra, room + 1):
                value = best[j - extra] + penalty
                if value < now[j]:
                    now[j], take[j] = value, b
        best = now
        choices.append((names, size, take))
    total = min(best)
    if not math.isfinite(total):
        raise ValueError("budget below minimum supported widths")
    left = best.index(total)
    size_bytes = budget + left * UNIT
    out = {}
    for names, size, take in reversed(choices):
        b = take[left]
        out.update(dict.fromkeys(names, b))
        left -= size * (b - 4)
    return size_bytes, out


def check():
    recipe = json.loads((HERE / "glimmer_quench4.json").read_bytes())
    target = {"lm_head": recipe["head"], "embed_tokens": recipe["embedding"]}
    for name, digits in recipe["layer_bits"].items():
        target.update({f"{i}.{name}": int(b) for i, b in enumerate(digits)})
    total, actual = allocate()
    if total != recipe["tensor_bytes"] or actual != target:
        raise ValueError("Glimmer budget or selected layer widths changed")
    print(f"{recipe['short']} matched all {len(actual)} matrices, {total:,} tensor bytes")


if __name__ == "__main__":
    check()
