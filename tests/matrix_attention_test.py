"""Compare builds of the matrix prompt attention of Qwen4, Muse Glimmer, Gemma 4
and Qwen3.5 for correctness and GPU time.

Give it NAME=METALLIB pairs, the current library first. Each kernel runs on the
row counts, past lengths, rings and block picks its callers give it. The result,
read as the gate or merge kernels read it, is compared with softmax attention
computed in FP64 from the same BF16 or NVFP4 inputs. Cache slots, picks and
padding that no row may use hold NaN or name a block of NaN, and the outputs
start full of guard words. Then the libraries are timed in alternating order.
It exits 1 if a library fails to open, writes past its output, is wrong, or has
a larger RMS error than the first one. --kernel picks kernels, all by default.

It needs a Python with MLX (tests/reference imports it) and an exclusive GPU
window, so start it with quench-build gpu --consumers-paused -- COMMAND. --dry-run needs only NumPy: it checks the arguments, sizes and references
without a GPU device, and that common mistakes would be caught.

  python tests/matrix_attention_test.py current=build/stages-mma.metallib a=...
"""

import time
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from matrix_kernels_test import (GUARD, NAN_BF16, from_bf16, gate_probability, open_libraries,
                                 parse_args, report_times, rounded, time_libraries, to_bf16)

ROWS = (32, 33, 63, 64, 65, 128, 130)
SHORT_ROWS = (5, 6, 7, 8)
GLIMMER_ROWS = (1, 5, 15, 16, 17, 25, 33, 64, 65, 130)
WIDE_ROWS = (16, 17, 25, 33, 63, 64, 65, 130)  # Gemma 4 and Qwen3.5; shorter steps have other kernels.
BLOCK = 16  # rows of the assistant's draft, which all see each other
CHUNK = 2048  # the longest prompt step, which sizes the rings
# rising: every key scores more than the last, or less in odd heads, except Qwen4's.
STYLES = ("flat", "peaked", "rising")
RAMP = 7  # the channel of the keys that grows with their index
DENSE_KEYS = 2051  # The engine selects blocks from 2,052 keys.
PAD = 64  # rows after each input and output; no kernel rounds up by more
CHECKED = 130  # Of longer runs, this many rows are compared.
SLACK = 1.01  # RMS over the first library's that rounding alone can cause

# What each kernel reads, and the (new, cached) rows to time with the
# dispatches in one submission. Kernels that share inputs are neighbours.
KERNELS = {
    "attention_dense_staged": "dense",
    "attention_dense_staged_q4": "dense",
    "attention_selected_fast": "selected",
    "attention_selected": "selected",
    "attention_selected_prefetch": "selected",
    "attention_selected_prefetch_values": "selected",
    "attention_selected_fast_q4": "selected",
    "attention_short_split": "split",
    "attention_bf16_value": "value",
    "mg15_prefill_local": "local",
    "mg15_prefill_global": "global",
    "mg15_draft_parts": "draft",
    "gemma_local_prefill": "sliding",
    "gemma_local_prefill_w512": "sliding_512",
    "gemma_global_prefill": "full",
    "q35_attention_prefill": "causal",
}
GLIMMER = ("local", "global", "draft")
GEMMA = ("sliding", "sliding_512", "full")
UNGATED = (*GLIMMER, *GEMMA, "causal")  # The others end in Qwen4's gate.
TIMED = {
    "dense": {(128, 0, "flat"): 8, (512, 0, "flat"): 4, (512, 0, "rising"): 4, (2048, 0, "flat"): 1},
    "selected": {(2048, 2048, "flat"): 1, (2048, 2048, "rising"): 1, (2048, 6144, "flat"): 1},
    "split": {(8, 512, "flat"): 32},
    "value": {(8, 100, "flat"): 64},
    "local": {(CHUNK, 0, "flat"): 1, (CHUNK, 6144, "flat"): 1, (CHUNK, 6144, "rising"): 1},
    "global": {(CHUNK, 0, "flat"): 1, (CHUNK, 6144, "flat"): 1, (CHUNK, 6144, "rising"): 1,
               (CHUNK, 14336, "flat"): 1},
    "draft": {(BLOCK, past, "flat"): 16 for past in (256, 6144)},
    "sliding": {(128, 0, "flat"): 8, (CHUNK, 6144, "flat"): 1, (CHUNK, 6144, "rising"): 1},
    "sliding_512": {(CHUNK, 6144, "flat"): 1},
    "full": {(128, 0, "flat"): 8, (CHUNK, 6144, "flat"): 1, (CHUNK, 6144, "rising"): 1,
             (CHUNK, 14336, "flat"): 1},
    "causal": {(33, 0, "flat"): 16, (128, 0, "flat"): 8, (CHUNK, 6144, "flat"): 1,
               (CHUNK, 6144, "rising"): 1, (CHUNK, 14336, "flat"): 1},
}
WRITE_MISTAKES = ("transposed 8x8 block", "dropped last row", "stale output", "stray write", "wrong first head")
MISTAKES = ("one key too many", "one key too few", "wrong KV head", "late window start",
            "wrong ring slot", "ends[] ignored", *WRITE_MISTAKES)


class Layout(NamedTuple):
    heads: int
    kv_heads: int
    dim: int
    keys: int  # cached positions with test data
    window: int = 0  # keys that a row sees of a ring, or 0 without one
    chunk: int = CHUNK  # the longest step the ring has room for
    first: int = 0  # heads before these, which other dispatches compute


QWEN4 = Layout(16, 2, 256, 8192 + max(ROWS))
LAYOUTS = {"local": Layout(32, 2, 128, 16384, 2048), "global": Layout(32, 2, 128, 16384),
           "draft": Layout(32, 8, 128, 9216, 2048),
           # Gemma 4 12B, whose sliding layers 26B-A4B shares, E4B, and Qwen3.5 27B.
           "sliding": Layout(16, 8, 256, 13312, 1024), "full": Layout(16, 1, 512, 16384),
           "sliding_512": Layout(8, 2, 256, 13312, 512), "causal": Layout(24, 4, 256, 16384)}
# Rows and past of other models that run these kernels, and if they are tight.
OTHERS = {
    # LFM3, Qwen3 0.6B, whose heads do not fill a threadgroup, and LFM3's
    # assistant without a window.
    "local": ((Layout(16, 4, 128, 4800, 256), ((40, 100), (40, 4700)), False),),
    "global": ((Layout(16, 8, 128, 1024), ((16, 0), (40, 500)), False),),
    "draft": ((Layout(16, 4, 128, 1024, 1 << 30), ((BLOCK, 60), (BLOCK, 600)), True),),
    # Gemma 4 31B and E2B with short steps, so with rings of 1,279 and 1,023 slots.
    "sliding": ((Layout(32, 16, 256, 4096, 1024, 256), ((40, 100), (65, 1270), (130, 3000)), False),),
    "sliding_512": ((Layout(8, 1, 256, 4096, 512, 512), ((40, 100), (65, 1000), (130, 3000)), False),),
    # E2B, E4B, 26B-A4B and 31B.
    "full": tuple((Layout(*heads, 512, 2048), ((25, 100), (65, 1500)), False)
                  for heads in ((8, 1), (8, 2), (16, 2), (32, 4))),
    # Qwen3.5 4B and 9B, then 0.8B. GLM-4.7-Flash keeps the keys of the heads at
    # hand, here all 20 and the last 8, and runs these kernels from 192 rows.
    "causal": (*((Layout(*heads, 256, 2048), ((25, 100), (65, 1500)), False) for heads in ((16, 4), (8, 2))),
               (Layout(20, 20, 256, 2048), ((192, 0), (201, 1000)), True),
               (Layout(8, 8, 256, 2048, first=12), ((192, 0), (201, 1000)), True)),
}


class Plan(NamedTuple):
    kind: str
    q4: bool
    rows: int
    past: int
    style: str
    tight: bool = False  # no room after the last key, and for Qwen4 capacity 0 in p[2]
    layout: Layout = QWEN4
    image: bool = False  # Gemma's: some rows are of images

    @property
    def total(self):
        return self.past + self.rows

    @property
    def capacity(self):
        """Cache rows of a KV head: a ring as mg15_sliding_slots and
        src/gemma4.c size it, or with room for a whole block after the last key."""
        if self.layout.window:
            ring = self.layout.window + self.layout.chunk - 1
            return (min(ring, self.total) if self.tight else ring) + BLOCK * (self.kind == "draft")
        return self.total + (0 if self.tight else 8 + self.rows % 5)

    @property
    def window_start(self):
        """The first key each row sees."""
        window = self.layout.window or self.total
        return np.maximum(self.past + np.arange(self.rows) + 1 - window, 0)

    def __str__(self):
        heads, kv_heads, *_, first = self.layout
        heads = "" if self.layout in (QWEN4, *LAYOUTS.values()) else f", {heads}/{kv_heads} heads"
        return (f"{self.rows} rows after {self.past}, {self.style}{heads}"
                + f" from {first}" * (first > 0) + ", images" * self.image)


def is_q4(kernel):
    return kernel.endswith("_q4")


def is_fused(kernel):
    """It writes BF16 rows, for Qwen4 gated. The others write FP32 records (the
    channels, largest score and probability sum) for a gate or merge kernel."""
    return (is_q4(kernel) or kernel in ("attention_selected_fast", "attention_bf16_value")
            or KERNELS[kernel] in UNGATED and KERNELS[kernel] != "draft")


def check_plans(kernel):
    kind, q4 = KERNELS[kernel], is_q4(kernel)
    if kind in UNGATED:
        return ungated_plans(kind)
    if kind == "dense":
        sizes = [(rows, past) for rows in ROWS for past in (0, 5, min(1984, DENSE_KEYS - rows))]
    elif kind == "split":
        sizes = [(rows, past) for rows in SHORT_ROWS for past in (123, 512, 1301, DENSE_KEYS - rows)]
    elif kind == "value":
        sizes = [(rows, past) for rows in SHORT_ROWS for past in (0, 3, 64, 127 - rows)]
    else:
        # The first rows of the first and last sizes have fewer than 512 blocks.
        sizes = [(rows, past) for rows in ROWS for past in (DENSE_KEYS + 1 - rows, 2049, 4098, 8192)]
        sizes.append((2048, 4))
    return [Plan(kind, q4, *size, style, kind == "dense" and size[1] == 5)
            for size in sizes for style in STYLES]


def ungated_plans(kind):
    layout, images = LAYOUTS[kind], (False,)
    if kind == "draft":  # 1, 2, 10 and 16 partitions; its ring has 4,111 slots
        sizes = [(BLOCK, past) for past in (0, 5, 17, 300, 500, 2032, 2048, 4100, 5000, 9000)]
    elif kind == "local":  # The ring of 4,095 slots wraps inside a block of keys.
        sizes = [(rows, past) for rows in GLIMMER_ROWS
                 for past in (0, 5, 2048 - rows, 2048, 4090, 5000, 13000)]
    elif layout.window:  # Gemma's rings also wrap inside a block of keys.
        ring, images = layout.window + layout.chunk - 1, (False, True)
        sizes = [(rows, past) for rows in WIDE_ROWS
                 for past in (0, 5, layout.window - rows, layout.window, ring - 11, 13000)]
    else:
        images = (kind == "full",)  # Full layers get the ends too, and ignore them.
        sizes = [(rows, past) for rows in (GLIMMER_ROWS if kind == "global" else WIDE_ROWS)
                 for past in (0, 5, 1984, 4097, 8192)]
    plans = [Plan(kind, False, *size, style, size[1] == 5, layout, image)
             for size in sizes for style in STYLES for image in images]
    return plans + [Plan(kind, False, *size, style, tight, layout, image)
                    for layout, sizes, tight in OTHERS[kind]
                    for size in sizes for style in STYLES for image in images]


def timed_plans(kernel):
    """Dispatches per submission by plan. No engine path runs the prefetch variants."""
    if "prefetch" in kernel:
        return {}
    kind = KERNELS[kernel]
    layout = LAYOUTS.get(kind, QWEN4)
    return {Plan(kind, is_q4(kernel), *size, layout=layout): count
            for size, count in TIMED[kind].items()}


def split_parts(plan):
    """Partitions and 32-key tiles in each, as qd_db_attention_block sets them.
    A draft's number of tiles varies (key_parts)."""
    if plan.kind == "draft":
        if plan.layout.window > CHUNK:  # LFM3's: powers of two
            return min(16, 2 ** int(np.ceil(np.log2(-(-plan.total // 32))))), None
        return min(16, -(-(min(plan.past + 1, plan.layout.window) + BLOCK - 1) // 32)), None
    if plan.kind != "split":
        return 1, plan.total
    tiles, groups = (plan.total + 31) // 32, (8 * plan.rows + 15) // 16
    target = 320 // (2 * groups)
    per = -(-tiles // target)
    return -(-tiles // per), per


def key_parts(plan):
    """The partition that scores each key. A draft splits the tiles from its
    first key as evenly as whole tiles allow."""
    parts, tiles = split_parts(plan)
    keys = np.arange(plan.total)
    if plan.kind != "draft":
        return keys // (32 * tiles)
    tile = (keys - plan.window_start[0]) // 32
    return np.searchsorted((tile[-1] + 1) * np.arange(1, parts + 1) // parts, tile, side="right")


@lru_cache(maxsize=4)  # Gemma's take up to 550 MB.
def cache_rows(layout, q4):
    """Keys and values as the cache stores them, by KV head, and the same in FP64."""
    rng, dim = np.random.default_rng(34 + q4), layout.dim
    shape, keys = (2, layout.kv_heads, layout.keys, dim), np.arange(layout.keys)
    if not q4:
        values = rng.standard_normal(shape)
        # Twice the keys would double the scores, and their FP32 rounding. Centre them.
        values[0, ..., RAMP] = (keys if layout == QWEN4 else keys - 8192) / 1000
        stored = to_bf16(values)
        return stored, from_bf16(stored).astype(np.float64)
    codes = rng.integers(0, 256, (*shape[:3], dim // 2), dtype=np.uint8)
    scales = rng.uniform(0.2, 0.5, (*shape[:3], dim // 16)).astype(np.float16)
    codes[0, ..., RAMP // 2] |= 0x70  # 6, the largest
    codes[0, ..., RAMP // 2] &= 0x7F
    scales[0, ..., RAMP // 16] = 0.2 + keys / 28000
    table = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = np.concatenate([table, -table])[np.stack([codes & 15, codes >> 4], axis=-1)]
    # nvfp4_decode8_h rounds each product to FP16, and so does every kernel's input.
    decoded = values.reshape(shape).astype(np.float16) * np.repeat(scales, 16, axis=-1)
    return np.concatenate([codes, scales.view(np.uint8)], axis=-1), decoded.astype(np.float64)


class Inputs:
    """One plan's queries, gates and picks, which keys each row sees, and the
    exact attention of the rows to compare."""

    def __init__(self, plan):
        self.plan, rows, total = plan, plan.rows, plan.total
        heads, kv_heads, dim, _, window, *_ = plan.layout
        rng = np.random.default_rng([35, rows, plan.past, plan.q4, plan.style == "flat"])
        self.checked = np.arange(rows)
        if rows > CHECKED:  # both ends, and some between
            ends = CHECKED // 3
            self.checked = np.unique(np.r_[:ends, rows - ends : rows, rng.integers(0, rows, ends)])
        # The last key each row sees; a draft's rows all see the whole block.
        self.last = np.full(rows, total - 1) if plan.kind == "draft" else plan.past + np.arange(rows)
        # Rows of an image see all of it in sliding layers. src/gemma4.c gives
        # their end, here for one image at the first row and one up to the last.
        self.ends = np.zeros(rows, np.uint32)
        if plan.image:
            self.ends[: rows // 4], self.ends[rows // 3 :] = plan.past + rows // 4, total
            if window:
                self.last = np.maximum(self.last, self.ends.astype(int) - 1)
        self.visible = ((np.arange(total) <= self.last[:, None])
                        & (np.arange(total) >= plan.window_start[:, None]))
        self.groups = np.arange(heads) * kv_heads // heads
        self.picks = None
        if plan.kind == "selected":
            self.select(rng)
        _, (keys, _) = cache_rows(plan.layout, plan.q4)
        q = rng.standard_normal((rows, heads, dim)) * (0.1 if plan.style == "flat" else 0.25)
        if plan.style == "peaked":
            q += 12 / np.sqrt(dim) * keys[self.groups, self.targets(rng)]
        elif plan.style == "rising":
            q[..., RAMP] = 50 * np.sqrt(dim)
            if plan.kind in UNGATED:  # The first key of a window counts too.
                q[:, 1::2, RAMP] *= -1
        if plan.kind in GEMMA:  # It does not scale the scores.
            q /= np.sqrt(dim)
        self.q = to_bf16(q)
        self.gates = None
        if plan.kind not in UNGATED:
            self.gates = np.full((rows, heads, 2 * dim), NAN_BF16, np.uint16)
            self.gates[..., dim:] = to_bf16(2 * rng.standard_normal((rows, heads, dim)))
        self.validate()
        _, mass, sums = self.attend()
        self.exact = sums / mass[..., None]

    def select(self, rng):
        """Picks as select_blocks writes them: up to 512 complete blocks in
        order, the rest of the row untouched, here naming a block of NaN."""
        plan = self.plan
        popular = rng.normal(size=plan.total // 4)
        self.picks = np.full((plan.rows, 512), (plan.total + 3) // 4, np.uint32)
        for row, seen in enumerate(self.visible):
            complete = (plan.past + row + 1) // 4
            scores = popular[:complete] + 0.5 * rng.normal(size=complete)
            blocks = np.sort(np.argsort(-scores)[:512])
            self.picks[row, : len(blocks)] = blocks
            whole = np.zeros(complete, bool)
            whole[blocks] = True
            seen[: 4 * complete] = np.repeat(whole, 4)

    def targets(self, rng):
        """The key each query points at: its last one, the next row's, one it
        sees, and one hidden before its last or else the first. In a ring, some
        heads point at a window's first key, the one before it and the one in slot 0."""
        plan, targets = self.plan, np.empty((self.plan.rows, self.plan.layout.heads), int)
        for row, seen in enumerate(self.visible):
            last, shown = self.last[row], np.flatnonzero(seen)
            hidden = np.flatnonzero(~seen[:last])
            targets[row, 0::4] = last
            targets[row, 1::4] = min(last + 1, plan.total - 1)
            targets[row, 2::4] = rng.choice(shown, targets.shape[1] // 4)
            targets[row, 3::4] = rng.choice(hidden, targets.shape[1] // 4) if len(hidden) else 0
            if plan.layout.window:
                targets[row, 2::16] = shown[0]
                targets[row, 3::16] = max(shown[0] - 1, 0)
                targets[row, 6::16] = max(last // plan.capacity * plan.capacity, shown[0])
        return targets

    def validate(self):
        """Keep the plan inside what the callers allow and every pick in the cache."""
        plan = self.plan
        limits = {"dense": (1, DENSE_KEYS), "split": (128, DENSE_KEYS), "value": (1, 127),
                  "selected": (DENSE_KEYS + 1, plan.layout.keys)}
        low, high = limits.get(plan.kind, (1, plan.layout.keys))
        if (not low <= plan.total <= high or not self.visible.any(axis=1).all()
                or plan.total - plan.window_start[0] > plan.capacity
                or self.picks is not None and self.picks.max() * 4 + 3 >= plan.capacity):
            raise ValueError(f"bad plan: {plan}")

    def weights(self, visible, head, keys):
        """Largest score and probabilities relative to it, for the checked rows."""
        scores = from_bf16(self.q[self.checked, head]).astype(np.float64) @ keys.T
        if self.plan.kind not in GEMMA:
            scores /= np.sqrt(self.plan.layout.dim)
        scores[~visible] = -np.inf
        peak = scores.max(axis=1)
        with np.errstate(invalid="ignore"):  # a partition without a visible key
            weights = np.where(visible, np.exp(scores - peak[:, None]), 0)
        if self.plan.kind == "value":  # The kernel gets BF16 probabilities.
            weights = rounded(weights / weights.sum(axis=1, keepdims=True)).astype(np.float64)
        return peak, weights

    def attend(self, visible=None, groups=None, reads=None):
        """Largest score, probability sum and weighted values, [rows, heads, ...].
        reads names the position each key is read from."""
        plan, (heads, kv_heads, dim, *_) = self.plan, self.plan.layout
        visible = (self.visible if visible is None else visible)[self.checked]
        groups = self.groups if groups is None else groups
        shape = len(self.checked), heads
        peaks, mass, sums = np.empty(shape), np.empty(shape), np.empty((*shape, dim))
        for group in range(kv_heads):
            keys, values = cache_rows(plan.layout, plan.q4)[1][
                :, group, slice(plan.total) if reads is None else reads]
            for head in np.flatnonzero(groups == group):
                peaks[:, head], weights = self.weights(visible, head, keys)
                mass[:, head] = 1 if plan.kind == "value" else weights.sum(axis=1)
                sums[:, head] = weights @ values
        return peaks, mass, sums

    def gated(self, attention):
        """The BF16 output of the gate or merge kernels, which alone has the least error."""
        if self.gates is None:
            return rounded(attention)
        gate = from_bf16(self.gates[self.checked, :, self.plan.layout.dim :])
        return rounded(rounded(attention) * gate_probability(gate))

    def error(self, output):
        if self.gates is None:
            return output - self.exact
        gate = from_bf16(self.gates[self.checked, :, self.plan.layout.dim :]).astype(np.float64)
        return output - self.exact / (1 + np.exp(-gate))

    def buffers(self):
        """The kernels' inputs, with NaN wherever no row may look."""
        plan = self.plan
        stored, exact = cache_rows(plan.layout, plan.q4)
        nan = 0xFF if plan.q4 else NAN_BF16  # An FP16 scale of 0xFFFF is NaN too.
        seen = np.flatnonzero(self.visible.any(axis=0))

        def padded(rows, fill):
            return np.concatenate([rows, np.full((PAD, *rows.shape[1:]), fill, rows.dtype)])

        def cached(rows):
            if plan.kind in (*GLIMMER, *GEMMA):  # [slots, KV heads, channels], for a window a ring
                slots = np.full((plan.capacity + PAD, *rows.shape[::2]), nan, rows.dtype)
                slots[seen % plan.capacity] = rows[:, seen].swapaxes(0, 1)
                return slots
            slots = np.full((len(rows) * plan.capacity + PAD, rows.shape[-1]), nan, rows.dtype)
            for group in range(len(rows)):
                slots[group * plan.capacity + seen] = rows[group, seen]
            return slots

        before = np.full((plan.rows, plan.layout.first, plan.layout.dim), NAN_BF16, np.uint16)
        arrays = {"q": padded(np.concatenate([before, self.q], axis=1), NAN_BF16),
                  "keys": cached(stored[0]), "values": cached(stored[1])}
        if self.gates is not None:
            arrays["gates"] = padded(self.gates, NAN_BF16)
        if plan.kind in GEMMA:  # An earlier step leaves its ends after the last row.
            arrays["ends"] = padded(self.ends, plan.total + PAD)
        if self.picks is not None:
            arrays["picks"] = padded(self.picks, self.picks.max())
        if plan.kind == "value":
            probs = np.full((plan.rows, plan.layout.heads, 128), NAN_BF16, np.uint16)
            for head, group in enumerate(self.groups):
                keys = exact[0, group, : plan.total]
                probs[:, head, : plan.total] = to_bf16(self.weights(self.visible, head, keys)[1])
            arrays["probs"] = padded(probs, NAN_BF16)
        return arrays


@lru_cache(maxsize=64)  # the plans of kernels that share inputs
def inputs_of(plan):
    return Inputs(plan)


def output_words(kernel, plan):
    """Its 16-bit output words for one row."""
    heads, _, dim, *_, first = plan.layout
    return (first + heads) * (dim if is_fused(kernel) else split_parts(plan)[0] * (dim + 2) * 2)


def view_output(kernel, plan, words):
    """The output as [rows, heads, partitions, values], without the guard and
    the heads of other dispatches."""
    values, (heads, _, dim, *_, first) = words[: plan.rows * output_words(kernel, plan)], plan.layout
    if is_fused(kernel):
        return values.reshape(plan.rows, first + heads, 1, dim)[:, first:]
    return values.view(np.float32).reshape(plan.rows, heads, -1, dim + 2)


def summary(error):
    """What adds up over plans: maximum, sum of squares, count. NaN stays NaN."""
    return float(np.abs(error).max()), float(np.square(error).sum()), error.size


class Result(NamedTuple):
    output: tuple  # error after the gate, a summary
    sums: tuple | None  # error of the attention that FP32 records hold
    spilled: int  # words changed after the output or in heads before it


def measure(kernel, plan, words):
    inputs, dim = inputs_of(plan), plan.layout.dim
    values = view_output(kernel, plan, words)[inputs.checked]
    before = words[: plan.rows * output_words(kernel, plan)].reshape(plan.rows, -1)[:, : plan.layout.first * dim]
    spilled = int(np.count_nonzero(words[plan.rows * output_words(kernel, plan) :] != GUARD)
                  + np.count_nonzero(before != GUARD))
    if is_fused(kernel):
        return Result(summary(inputs.error(from_bf16(values[:, :, 0]).astype(np.float64))), None, spilled)
    # attention_gate, attention_short_split_gate and mg15_attn_merge, without
    # their FP32 rounding.
    values = values.astype(np.float64)
    with np.errstate(all="ignore"):
        scale = np.exp(values[..., dim] - values[..., dim].max(axis=2, keepdims=True))
        if plan.kind == "draft":  # The merge skips a partition that saw no key.
            values[values[..., dim] == -np.inf] = 0
        attention = np.einsum("rhp,rhpd->rhd", scale, values[..., :dim])
        attention /= np.sum(scale * values[..., dim + 1], axis=2)[..., None]
        return Result(summary(inputs.error(inputs.gated(attention))),
                      summary(attention - inputs.exact), spilled)


def rounding_alone(plan):
    inputs = inputs_of(plan)
    return summary(inputs.error(inputs.gated(inputs.exact)))


def max_rms(summaries):
    largest, squares, count = np.array(summaries).T
    return float(largest.max()), float(np.sqrt(squares.sum() / count.sum()))


def wrong_plans(results, floor):
    """Plans whose output or guard words show a mistake. NaN fails."""
    wrong = []
    for plan, result in results.items():
        (largest, rms), limit = max_rms([result.output]), max_rms([floor[plan]])
        if result.spilled or not (largest <= 4 * limit[0] and rms <= 2 * limit[1]):
            wrong.append(plan)
    return wrong


def report_errors(results, floor):
    """Print maximum and RMS error per library; return what failed."""
    names, failures = list(results), []
    print("Error against FP64 attention, maximum / RMS")
    print(f"{'':20}", *(f"{name[:19]:>19}" for name in [*names, "rounding alone"]))
    for style in STYLES:
        plans = [plan for plan in floor if plan.style == style]
        rows = {"output": {name: max_rms([results[name][p].output for p in plans]) for name in names}}
        rows["output"]["rounding alone"] = max_rms([floor[p] for p in plans])
        if results[names[0]][plans[0]].sums:
            rows["FP32 sums"] = {name: max_rms([results[name][p].sums for p in plans]) for name in names}
        for label, cells in rows.items():
            print(f"{style + ', ' + label:20}", *(f"{m:10.3g} {r:8.3g}" for m, r in cells.values()))
            for name in names[1:]:
                if not cells[name][1] <= SLACK * cells[names[0]][1]:
                    text = f"{name}: larger RMS error than {names[0]}, {style}, {label}"
                    # The output is BF16, so FP32 noise before it is not a failure.
                    if label == "output":
                        failures.append(text)
                    else:
                        print(f"note: {text}")
    for name in names:
        wrong = wrong_plans(results[name], floor)
        failures += [f"{name}: wrong output, {plan}" for plan in wrong[:6]]
        if len(wrong) > 6:
            failures.append(f"{name}: and {len(wrong) - 6} more of {len(floor)}")
        spilled = sum(result.spilled for result in results[name].values())
        if spilled:
            failures.append(f"{name}: wrote {spilled} words outside its output")
    return failures


def wrong_reads(plan, mistake):
    """Which keys the rows see, the KV head of each head and the position each
    key is read from, with one mistake. None if the plan cannot show it."""
    inputs, row = inputs_of(plan), np.arange(plan.rows)
    visible, groups, reads = inputs.visible.copy(), inputs.groups, np.arange(plan.total)
    if mistake == "one key too many":
        row = row[inputs.last + 1 < plan.total]
        visible[row, inputs.last[row] + 1] = True
    elif mistake == "one key too few":
        visible[row, inputs.last] = False
    elif mistake == "wrong KV head":
        groups = (groups + 1) % plan.layout.kv_heads
    elif mistake == "late window start":
        row = row[plan.window_start > 0]
        visible[row, plan.window_start[row]] = False
    elif mistake == "wrong ring slot":  # the one after, for keys past the first lap
        reads[plan.capacity :] += 1
        reads[reads == plan.total] -= plan.capacity
    elif mistake == "ends[] ignored":
        visible &= np.arange(plan.total) <= plan.past + row[:, None]
    changed = (np.any(visible != inputs.visible) or np.any(groups != inputs.groups)
               or np.any(reads != np.arange(plan.total)))
    return (visible, groups, reads) if changed else None


def cpu_words(kernel, plan, visible=None, groups=None, reads=None):
    """The output a kernel with FP64 arithmetic would leave."""
    inputs, dim, parts = inputs_of(plan), plan.layout.dim, key_parts(plan)
    visible = inputs.visible if visible is None else visible
    words = np.full((plan.rows + PAD) * output_words(kernel, plan), GUARD, np.uint16)
    output = view_output(kernel, plan, words)
    with np.errstate(all="ignore"):
        for part in range(output.shape[2]):
            peaks, mass, sums = inputs.attend(visible & (parts == part), groups, reads)
            if is_fused(kernel):
                output[inputs.checked, :, 0] = to_bf16(inputs.gated(sums / mass[..., None]))
            else:
                output[inputs.checked, :, part, :dim] = sums
                output[inputs.checked, :, part, dim] = peaks
                output[inputs.checked, :, part, dim + 1] = mass
    return words


def spoil(kernel, plan, words, mistake):
    """A copy of the right output with a mistake in what was written. None if
    the plan cannot show it."""
    words, first = words.copy(), plan.layout.first
    output = view_output(kernel, plan, words)
    if mistake == "transposed 8x8 block":  # of rows, or of heads for fewer rows
        block = (output[:8, 0] if plan.rows >= 8 else output[0, :8])[..., :8]
        block[...] = block.swapaxes(0, -1).copy()
    elif mistake == "dropped last row":
        output[-1, ..., : plan.layout.dim] = 0
    elif mistake == "stale output":  # one lane's four channels
        output[min(3, plan.rows - 1), 5, :, -8:-4] = np.full(8, GUARD, np.uint16).view(output.dtype)[:4]
    elif mistake == "stray write":
        words[0 if first else plan.rows * output_words(kernel, plan)] = 0
    elif mistake == "wrong first head":  # the one before
        rows = words[: plan.rows * output_words(kernel, plan)].reshape(plan.rows, -1)
        rows[:] = np.roll(rows, -plan.layout.dim, axis=1)
        return words if first else None
    return words


def dry_run(kernel):
    """Check the references and that every mistake shows in every plan it changes."""
    plans, floor, right = check_plans(kernel), {}, {}
    results = {mistake: {} for mistake in MISTAKES}
    for plan in plans:
        floor[plan], words = rounding_alone(plan), cpu_words(kernel, plan)
        right[plan] = measure(kernel, plan, words)
        for mistake in MISTAKES:
            if mistake in WRITE_MISTAKES:
                wrong = spoil(kernel, plan, words, mistake)
            else:
                reads = wrong_reads(plan, mistake)
                wrong = cpu_words(kernel, plan, *reads) if reads else None
            if wrong is not None:
                results[mistake][plan] = measure(kernel, plan, wrong)
    failures = report_errors({"dry run": right}, floor)
    for mistake, wrong in results.items():
        caught = wrong_plans(wrong, floor)
        print(f"{mistake}: caught in {len(caught)} of the {len(wrong)} plans it changes")
        failures += [f"missed {mistake}, {plan}" for plan in wrong if plan not in caught]
    return failures


def put(d, pool, name, array):
    """Copy into the pool's buffer of that name, a larger one if it is too small."""
    handle = pool.get(name)
    if handle is None or d.sizes[handle] < array.nbytes:
        handle = pool[name] = d.alloc(max(array.nbytes, 2 * d.sizes.get(handle, 0)))
    d.view(handle, array.shape, array.dtype)[...] = array
    return handle


def dispatch(kernel, plan, load, out):
    """The callers' dispatch, for Qwen4 src/decode_build_layers.c. load gives a buffer by name."""
    rows, past = plan.rows, plan.past
    params = [past, rows, 0 if plan.tight and plan.kind not in UNGATED else plan.capacity]
    heads, kv_heads, dim, _, window, _, first = plan.layout
    names, grid, width = ["q", "keys", "values"], (heads, -(-rows // 64), 1), 256
    if plan.kind in GLIMMER:
        # src/muse_glimmer_graph.c: a SIMD group for each head that shares a KV head.
        pack = {"local": 2, "global": 4, "draft": 1}[plan.kind]
        if heads // kv_heads % pack:
            pack = 1
        params = [past, rows, plan.capacity, heads, kv_heads, window]
        grid, width = (heads // pack, -(-rows // 16), 1), 32 * pack
        if plan.kind == "draft":
            params.append(split_parts(plan)[0])
            grid = heads, 1, params[-1]
    elif plan.kind in GEMMA:  # src/gemma4.c
        params += [heads, kv_heads]
        grid, width = (heads, -(-rows // 16), 1), dim // 4
        return kernel, [*map(load, names), out, load("ends")], params, grid, width
    elif plan.kind == "causal":  # src/qwen35_ops.c and src/latent_attention.c
        scale = int(np.float32(dim**-0.5).view(np.uint32))
        params += [first + heads, first + kv_heads, dim, scale, first]
    elif plan.kind == "selected":
        names.append("picks")
        grid, width = ((rows, 2, 1) if is_fused(kernel) else (2, rows, 1)), 64
    elif plan.kind == "split":
        parts, tiles = split_parts(plan)
        params += [tiles, parts]
        grid = heads, 1, parts
    elif plan.kind == "value":
        names, params = ["probs", "values"], [rows, plan.total, plan.capacity]
        grid, width = (dim // 32, heads, 1), 32
    if is_fused(kernel) and plan.kind not in UNGATED:
        names.append("gates")
    return kernel, [*map(load, names), out], params, grid, width


def label(plan):
    return f"{plan.past}+{plan.rows}" + ("" if plan.style == "flat" else " " + plan.style)


def check_kernel(kernel, devices, pools):
    """Check every plan on every library. Return what failed and, for the
    libraries that ran, the op ranges to time by size."""
    timed, floor, failures = timed_plans(kernel), {}, []
    results, windows = {name: {} for name in devices}, {name: {} for name in devices}
    for plan in [*check_plans(kernel), *timed]:
        floor[plan] = rounding_alone(plan)
        arrays = inputs_of(plan).buffers()
        guard = np.full((plan.rows + PAD) * output_words(kernel, plan), GUARD, np.uint16)
        for name in list(results):
            d, bind = devices[name]
            bind()
            shared = pools.setdefault(name, {})
            # Timed inputs stay, for each kernel that reads them.
            pool = pools.setdefault((name, plan), {}) if plan in timed else shared
            try:
                out = put(d, shared, "out", guard)
                op = dispatch(kernel, plan, lambda key: put(d, pool, key, arrays[key]), out)
                d.initialize([op])
                results[name][plan] = measure(kernel, plan, d.read(out, guard.shape, np.uint16))
                if plan in timed:
                    begin = d.count()
                    for _ in range(timed[plan]):
                        d.op(*op)
                    windows[name][label(plan)] = begin, d.count()
            except (RuntimeError, MemoryError) as error:  # Still compare the others.
                failures.append(f"{name}: {error}")
                del results[name], windows[name]
    return failures + (report_errors(results, floor) if results else []), windows


def main():
    args, libraries, deadline = parse_args(__doc__, KERNELS, 300)
    start = deadline - args.budget
    kernels = [kernel for kernel in KERNELS if kernel in args.kernel]
    if args.dry_run:
        failures = []
        for kernel in kernels:
            print(f"\n{kernel}")
            failures += [f"{kernel}: {failure}" for failure in dry_run(kernel)]
        plans = {plan for kernel in kernels for plan in timed_plans(kernel)}
        size = sum(a.nbytes for plan in plans for a in inputs_of(plan).buffers().values())
        print(f"\nTimed inputs: at most {size / 2**20:.0f} MiB per library, {len(libraries)} libraries;"
              f" {time.monotonic() - start:.0f} s, most of it on the mistakes, which a GPU run skips")
        print("\n".join(["Dry run failed", *failures] if failures else ["Dry run passed, no GPU used"]))
        return bool(failures)

    devices, failures = open_libraries(args.host, libraries)
    thermal = [d.api.stage_thermal() for d, _ in list(devices.values())[:1]]
    pools, waiting = {}, {}
    for kernel in kernels if devices else []:
        print(f"\n{kernel}")
        found, windows = check_kernel(kernel, devices, pools)
        failures += [f"{kernel}: {failure}" for failure in found]
        if windows and timed_plans(kernel):
            waiting[kernel] = windows
    if waiting:
        print(f"\n{time.monotonic() - start:.0f} s so far. Sizes below are cached + new rows")
    while waiting:
        kernel, windows = next(iter(waiting.items()))
        # An equal share of what is left, so that a slow kernel cannot use it all.
        now = time.monotonic()
        share = now + (deadline - now) / len(waiting)
        prompts = {label(plan): count for plan, count in timed_plans(kernel).items()}
        ready = {name: devices[name] for name in windows}
        print(f"\n{kernel}", end="")
        failures += [f"{kernel}: {failure}" for failure in
                     report_times(time_libraries(ready, windows, prompts, share))]
        del waiting[kernel]
    if devices:
        thermal.append(next(iter(devices.values()))[0].api.stage_thermal())
        print(f"\nThermal state {thermal[0]} at the start, {thermal[1]} at the end;"
              f" {time.monotonic() - start:.0f} s")
    print("\n".join(["Failed", *failures] if failures else ["Passed"]))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
