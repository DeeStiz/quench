"""Compare builds of Qwen4's matrix prompt attention for correctness and GPU time.

Give it NAME=METALLIB pairs, the current library first. Each kernel runs on the
row counts, past lengths and block picks its callers give it. The result, read
as the gate kernels read it, is compared with softmax attention computed in FP64
from the same BF16 or NVFP4 inputs. Cache slots, picks and padding that no row
may use hold NaN or name a block of NaN, and the outputs start full of guard
words. Then the libraries are timed in alternating order. It exits 1 if a
library fails to open, writes past its output, is wrong, or has a larger RMS
error than the first one. --kernel picks kernels, all by default.

It needs an exclusive GPU window and a Python with MLX (tests/reference imports
it). --dry-run needs only NumPy: it checks the arguments, sizes and references
without a GPU device, and that common mistakes would be caught.

  python tests/matrix_attention_test.py current=build/stages-mma.metallib a=...
"""

import time
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from matrix_kernels_test import (GUARD, NAN_BF16, from_bf16, gate_probability, open_libraries,
                                 parse_args, report_times, rounded, time_libraries, to_bf16)

HEADS, DIM, RECORD = 16, 256, 258  # a record: channels, largest score, probability sum
ROWS = (32, 33, 63, 64, 65, 128, 130)
SHORT_ROWS = (5, 6, 7, 8)
STYLES = ("flat", "peaked", "rising")  # rising: every key scores more than the last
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
}
TIMED = {
    "dense": {(128, 0, "flat"): 8, (512, 0, "flat"): 4, (512, 0, "rising"): 4, (2048, 0, "flat"): 1},
    "selected": {(2048, 2048, "flat"): 1, (2048, 2048, "rising"): 1, (2048, 6144, "flat"): 1},
    "split": {(8, 512, "flat"): 32},
    "value": {(8, 100, "flat"): 64},
}
MISTAKES = ("transposed 8x8 block", "dropped last row", "one key too many",
            "one key too few", "wrong KV head", "stale output", "stray write")


class Plan(NamedTuple):
    kind: str
    q4: bool
    rows: int
    past: int
    style: str
    tight: bool = False  # no room after the last key, and capacity 0 in p[2]

    @property
    def total(self):
        return self.past + self.rows

    @property
    def capacity(self):  # with room for a whole block after the last key
        return self.total + (0 if self.tight else 8 + self.rows % 5)

    def __str__(self):
        return f"{self.rows} rows after {self.past}, {self.style}"


def is_q4(kernel):
    return kernel.endswith("_q4")


def is_fused(kernel):
    """It writes gated BF16 rows. The others write FP32 records for a gate kernel."""
    return is_q4(kernel) or kernel in ("attention_selected_fast", "attention_bf16_value")


def check_plans(kernel):
    kind, q4 = KERNELS[kernel], is_q4(kernel)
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


def timed_plans(kernel):
    """Dispatches per submission by plan. No engine path runs the prefetch variants."""
    if "prefetch" in kernel:
        return {}
    kind = KERNELS[kernel]
    return {Plan(kind, is_q4(kernel), *size): count for size, count in TIMED[kind].items()}


def split_parts(plan):
    """Partitions and 32-key tiles in each, as qd_db_attention_block sets them."""
    if plan.kind != "split":
        return 1, plan.total
    tiles, groups = (plan.total + 31) // 32, (8 * plan.rows + 15) // 16
    target = 320 // (2 * groups)
    per = -(-tiles // target)
    return -(-tiles // per), per


@lru_cache
def cache_rows(q4):
    """Keys and values as the cache stores them, and the same in FP64."""
    rng, shape = np.random.default_rng(34 + q4), (2, 2, 8192 + max(ROWS), DIM)
    keys = np.arange(shape[2])
    if not q4:
        values = rng.standard_normal(shape)
        values[0, ..., RAMP] = keys / 1000
        stored = to_bf16(values)
        return stored, from_bf16(stored).astype(np.float64)
    codes = rng.integers(0, 256, (*shape[:3], DIM // 2), dtype=np.uint8)
    scales = rng.uniform(0.2, 0.5, (*shape[:3], DIM // 16)).astype(np.float16)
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
        rng = np.random.default_rng([35, rows, plan.past, plan.q4, plan.style == "flat"])
        self.checked = np.arange(rows)
        if rows > CHECKED:  # both ends, and some between
            ends = CHECKED // 3
            self.checked = np.unique(np.r_[:ends, rows - ends : rows, rng.integers(0, rows, ends)])
        self.visible = np.arange(total) <= plan.past + np.arange(rows)[:, None]
        self.picks = None
        if plan.kind == "selected":
            self.select(rng)
        _, (keys, _) = cache_rows(plan.q4)
        q = rng.standard_normal((rows, HEADS, DIM)) * (0.1 if plan.style == "flat" else 0.25)
        if plan.style == "peaked":
            q += 0.75 * keys[np.arange(HEADS) // 8, self.targets(rng)]
        elif plan.style == "rising":
            q[..., RAMP] = 800
        self.q = to_bf16(q)
        self.gates = np.full((rows, HEADS, 2 * DIM), NAN_BF16, np.uint16)
        self.gates[..., DIM:] = to_bf16(2 * rng.standard_normal((rows, HEADS, DIM)))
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
        sees, and one hidden before its last or else the first."""
        plan, targets = self.plan, np.empty((self.plan.rows, HEADS), int)
        for row, seen in enumerate(self.visible):
            last = plan.past + row
            hidden = np.flatnonzero(~seen[:last])
            targets[row, 0::4] = last
            targets[row, 1::4] = min(last + 1, plan.total - 1)
            targets[row, 2::4] = rng.choice(np.flatnonzero(seen), 4)
            targets[row, 3::4] = rng.choice(hidden, 4) if len(hidden) else 0
        return targets

    def validate(self):
        """Keep the plan inside what the callers allow and every pick in the cache."""
        plan = self.plan
        limits = {"dense": (1, DENSE_KEYS), "split": (128, DENSE_KEYS), "value": (1, 127),
                  "selected": (DENSE_KEYS + 1, cache_rows(plan.q4)[0].shape[2])}
        low, high = limits[plan.kind]
        if (not low <= plan.total <= high or not self.visible.any(axis=1).all()
                or self.picks is not None and self.picks.max() * 4 + 3 >= plan.capacity):
            raise ValueError(f"bad plan: {plan}")

    def weights(self, visible, head, group):
        """Largest score and probabilities relative to it, for the checked rows."""
        keys = cache_rows(self.plan.q4)[1][0, group, : self.plan.total]
        scores = from_bf16(self.q[self.checked, head]).astype(np.float64) @ keys.T / 16
        scores[~visible] = -np.inf
        peak = scores.max(axis=1)
        with np.errstate(invalid="ignore"):  # a partition without a visible key
            weights = np.where(visible, np.exp(scores - peak[:, None]), 0)
        if self.plan.kind == "value":  # The kernel gets BF16 probabilities.
            weights = rounded(weights / weights.sum(axis=1, keepdims=True)).astype(np.float64)
        return peak, weights

    def attend(self, visible=None, groups=(0, 1)):
        """Largest score, probability sum and weighted values, [rows, heads, ...]."""
        visible = (self.visible if visible is None else visible)[self.checked]
        shape = len(self.checked), HEADS
        peaks, mass, sums = np.empty(shape), np.empty(shape), np.empty((*shape, DIM))
        for head in range(HEADS):
            group = groups[head // 8]
            peaks[:, head], weights = self.weights(visible, head, group)
            mass[:, head] = 1 if self.plan.kind == "value" else weights.sum(axis=1)
            sums[:, head] = weights @ cache_rows(self.plan.q4)[1][1, group, : self.plan.total]
        return peaks, mass, sums

    def gated(self, attention):
        """The gate kernels' BF16 output, which alone has the least error."""
        gate = from_bf16(self.gates[self.checked, :, DIM:])
        return rounded(rounded(attention) * gate_probability(gate))

    def error(self, output):
        gate = from_bf16(self.gates[self.checked, :, DIM:]).astype(np.float64)
        return output - self.exact / (1 + np.exp(-gate))

    def buffers(self):
        """The kernels' inputs, with NaN wherever no row may look."""
        plan = self.plan
        stored, _ = cache_rows(plan.q4)
        nan = 0xFF if plan.q4 else NAN_BF16  # An FP16 scale of 0xFFFF is NaN too.
        seen = np.flatnonzero(self.visible.any(axis=0))

        def padded(rows, fill):
            return np.concatenate([rows, np.full((PAD, *rows.shape[1:]), fill, rows.dtype)])

        def cached(rows):
            slots = np.full((2 * plan.capacity + PAD, rows.shape[-1]), nan, rows.dtype)
            for group in (0, 1):
                slots[group * plan.capacity + seen] = rows[group, seen]
            return slots

        arrays = {"q": padded(self.q, NAN_BF16), "gates": padded(self.gates, NAN_BF16),
                  "keys": cached(stored[0]), "values": cached(stored[1])}
        if self.picks is not None:
            arrays["picks"] = padded(self.picks, self.picks.max())
        if plan.kind == "value":
            probs = np.full((plan.rows, HEADS, 128), NAN_BF16, np.uint16)
            for head in range(HEADS):
                probs[:, head, : plan.total] = to_bf16(self.weights(self.visible, head, head // 8)[1])
            arrays["probs"] = padded(probs, NAN_BF16)
        return arrays


@lru_cache(maxsize=64)  # the plans of kernels that share inputs
def inputs_of(plan):
    return Inputs(plan)


def output_words(kernel, plan):
    """Its 16-bit output words for one row."""
    return HEADS * (DIM if is_fused(kernel) else split_parts(plan)[0] * RECORD * 2)


def view_output(kernel, plan, words):
    """The output as [rows, heads, partitions, values], without the guard."""
    values = words[: plan.rows * output_words(kernel, plan)]
    if is_fused(kernel):
        return values.reshape(plan.rows, HEADS, 1, DIM)
    return values.view(np.float32).reshape(plan.rows, HEADS, -1, RECORD)


def summary(error):
    """What adds up over plans: maximum, sum of squares, count. NaN stays NaN."""
    return float(np.abs(error).max()), float(np.square(error).sum()), error.size


class Result(NamedTuple):
    output: tuple  # error after the gate, a summary
    sums: tuple | None  # error of the attention that FP32 records hold
    spilled: int  # words changed after the output


def measure(kernel, plan, words):
    inputs = inputs_of(plan)
    values = view_output(kernel, plan, words)[inputs.checked]
    spilled = int(np.count_nonzero(words[plan.rows * output_words(kernel, plan) :] != GUARD))
    if is_fused(kernel):
        return Result(summary(inputs.error(from_bf16(values[:, :, 0]).astype(np.float64))), None, spilled)
    # attention_gate and attention_short_split_gate, without their FP32 rounding.
    values = values.astype(np.float64)
    with np.errstate(all="ignore"):
        scale = np.exp(values[..., DIM] - values[..., DIM].max(axis=2, keepdims=True))
        attention = np.einsum("rhp,rhpd->rhd", scale, values[..., :DIM])
        attention /= np.sum(scale * values[..., DIM + 1], axis=2)[..., None]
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
            rows["before gate"] = {name: max_rms([results[name][p].sums for p in plans]) for name in names}
        for label, cells in rows.items():
            print(f"{style + ', ' + label:20}", *(f"{m:10.3g} {r:8.3g}" for m, r in cells.values()))
            for name in names[1:]:
                if not cells[name][1] <= SLACK * cells[names[0]][1]:
                    text = f"{name}: larger RMS error than {names[0]}, {style}, {label}"
                    # The gate rounds to BF16, so FP32 noise before it is not a failure.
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


def cpu_words(kernel, plan, mistake=None):
    """The output a kernel with FP64 arithmetic would leave, or a wrong one."""
    inputs, row = inputs_of(plan), np.arange(plan.rows)
    visible, groups = inputs.visible.copy(), (0, 1)
    if mistake == "one key too many":
        visible[row[:-1], plan.past + row[:-1] + 1] = True
    elif mistake == "one key too few":
        visible[row, plan.past + row] = False
    elif mistake == "wrong KV head":
        groups = (1, 0)
    words = np.full((plan.rows + PAD) * output_words(kernel, plan), GUARD, np.uint16)
    output = view_output(kernel, plan, words)
    parts, tiles = split_parts(plan)
    with np.errstate(all="ignore"):
        for part in range(parts):
            keys = np.arange(plan.total) // (32 * tiles) == part
            peaks, mass, sums = inputs.attend(visible & keys, groups)
            if is_fused(kernel):
                output[inputs.checked, :, 0] = to_bf16(inputs.gated(sums / mass[..., None]))
            else:
                output[inputs.checked, :, part] = np.concatenate(
                    [sums, peaks[..., None], mass[..., None]], axis=-1)
    if mistake == "transposed 8x8 block":  # of rows, or of heads for fewer rows
        block = (output[:8, 0] if plan.rows >= 8 else output[0, :8])[..., :8]
        block[...] = block.swapaxes(0, -1).copy()
    elif mistake == "dropped last row":
        output[-1, ..., :DIM] = 0
    elif mistake == "stale output":  # one lane's four channels
        output[3, 5, :, -8:-4] = np.full(8, GUARD, np.uint16).view(output.dtype)[:4]
    elif mistake == "stray write":
        words[plan.rows * output_words(kernel, plan)] = 0
    return words


def dry_run(kernel):
    """Check the references and that every mistake shows in every plan."""
    plans = check_plans(kernel)
    floor = {plan: rounding_alone(plan) for plan in plans}
    results = {plan: measure(kernel, plan, cpu_words(kernel, plan)) for plan in plans}
    failures = report_errors({"dry run": results}, floor)
    for mistake in MISTAKES:
        results = {plan: measure(kernel, plan, cpu_words(kernel, plan, mistake)) for plan in plans}
        caught = wrong_plans(results, floor)
        print(f"{mistake}: caught in {len(caught)} of {len(plans)} plans")
        failures += [f"missed {mistake}, {plan}" for plan in plans if plan not in caught]
    return failures


def put(d, pool, name, array):
    """Copy into the pool's buffer of that name, a larger one if it is too small."""
    handle = pool.get(name)
    if handle is None or d.sizes[handle] < array.nbytes:
        handle = pool[name] = d.alloc(max(array.nbytes, 2 * d.sizes.get(handle, 0)))
    d.view(handle, array.shape, array.dtype)[...] = array
    return handle


def dispatch(kernel, plan, load, out):
    """The callers' dispatch (src/decode_build_layers.c). load gives a buffer by name."""
    rows, past = plan.rows, plan.past
    params = [past, rows, 0 if plan.tight else plan.capacity]
    names, grid, width = ["q", "keys", "values"], (HEADS, -(-rows // 64), 1), 256
    if plan.kind == "selected":
        names.append("picks")
        grid, width = ((rows, 2, 1) if is_fused(kernel) else (2, rows, 1)), 64
    elif plan.kind == "split":
        parts, tiles = split_parts(plan)
        params += [tiles, parts]
        grid = HEADS, 1, parts
    elif plan.kind == "value":
        names, params = ["probs", "values"], [rows, plan.total, plan.capacity]
        grid, width = (DIM // 32, HEADS, 1), 32
    if is_fused(kernel):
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
    args, libraries, deadline = parse_args(__doc__, KERNELS, 200)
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
