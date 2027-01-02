"""Compare builds of the matrix prompt kernels for correctness and GPU time.

Give it NAME=METALLIB pairs, the current library first. For each kernel, at the
sizes Qwen4 and Muse Glimmer run it, it checks each library against exact
products of the FP32 weights, checks that nothing outside the scheduled rows is
written, then times the libraries in alternating order on prompt-sized runs. It
exits 1 if a library fails to open, writes outside its output, is wrong, or has
a larger RMS error than the first one. --kernel picks kernels, all by default.

It needs an exclusive GPU window and a Python with MLX (tests/reference imports
it). --dry-run checks the arguments, sizes and references without a GPU device
and needs only NumPy.

  python tests/matrix_kernels_test.py current=build/stages-mma.metallib a=...
"""

import argparse
import ctypes as ct
import hashlib
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# 8 and 9 are here because the matrix blocks hold eight rows.
# Experts with more than 64 take several runs.
RUN_ROWS = (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 130)
# Qwen4 pads ungrouped rows to 16 or 32. Glimmer passes the real count, at
# least 16, and 1,024 or more for the direct kernels.
DENSE_ROWS = (16, 32, 48, 64, 80, 144)
GLIMMER_ROWS = (16, 17, 23, 31, 33, 40, 57, 64, 65, 144)
DIRECT_ROWS = (1024, 1025, 1033, 1047, 1055)
TILE_ROWS = tuple(range(1, 17))  # checks of drafted tokens
# Prompt rows and the dispatches timed in one submission.
PROMPTS = {64: 8, 128: 4, 512: 2, 2048: 1}
EXPERTS = 256  # Qwen4's


class Shape(NamedTuple):
    kernel: str
    bits: int
    k: int
    n: int
    group: int
    experts: int  # over 1, also check rows grouped by expert; EXPERTS times those
    rows: tuple  # ungrouped rows to check
    prompts: dict
    parts: tuple = (1,)  # K partitions of the ungrouped rows, the timed one first


SHAPES = (
    # Qwen4: routed gate and up, the unfused fallback, routed down,
    # shared down and hyper-connection down.
    Shape("affine_staged_q4_glu_dual32", 4, 2048, 512, 64, EXPERTS, DENSE_ROWS, {16: 8, 32: 4, **PROMPTS}),
    Shape("affine_staged_q4", 4, 2048, 512, 64, EXPERTS, DENSE_ROWS, {16: 4, 32: 4}),
    Shape("affine_staged_q4", 4, 512, 2048, 64, EXPERTS, DENSE_ROWS, {16: 16, 32: 8, **PROMPTS}, (1, 2, 4)),
    # The checkpoint has no routed Q8 matrix, so a few experts do, and the
    # shared one is timed. From 256 rows both run other kernels.
    Shape("affine_staged_q8", 8, 512, 2048, 128, 32, DENSE_ROWS, {32: 8, 128: 4}, (1, 2)),
    Shape("affine_staged_q8", 8, 8192, 256, 64, 1, DENSE_ROWS, {32: 8, 128: 4, 224: 4}, (4,)),
    # Glimmer: down with 1,024 of its 6,656 outputs, gate and up with 1,024
    # of 19,968, and the query projection.
    Shape("mg15_q4_staged", 4, 19968, 1024, 256, 1, GLIMMER_ROWS, {16: 8, 128: 4, 512: 2, 2048: 1}),
    Shape("mg15_q4_swiglu", 4, 6656, 1024, 256, 1, GLIMMER_ROWS, {16: 8, 128: 4, 512: 2}),
    Shape("mg15_direct_q4", 4, 6656, 4096, 256, 1, DIRECT_ROWS, {1024: 1, 2048: 1}),
    Shape("mg15_direct_swiglu", 4, 6656, 1024, 256, 1, DIRECT_ROWS, {1024: 1, 2048: 1}),
    # Its vocabulary for drafted tokens, all of it and a shortlist, ending
    # inside a tile. Its draft's query and key projections, always 16 rows.
    Shape("mg15_tile_q4", 4, 6656, 1044, 256, 1, TILE_ROWS, {6: 8, 16: 8}),
    Shape("mg15_tile_short", 4, 6656, 1044, 256, 1, TILE_ROWS, {6: 8, 16: 8}),
    Shape("mg15_draft_q4", 4, 6656, 4096, 256, 1, (16,), {16: 8}),
    Shape("mg15_draft_q4", 4, 6656, 1024, 256, 1, (16,), {16: 8}),
)
# Output channels, rows and threads of a threadgroup.
GLIMMER_TILES = {
    "mg15_q4_staged": (64, 64, 128), "mg15_q4_swiglu": (32, 64, 128),
    "mg15_direct_q4": (64, 32, 64), "mg15_direct_swiglu": (32, 32, 64),
    "mg15_tile_q4": (32, 16, 32), "mg15_tile_short": (32, 16, 32), "mg15_draft_q4": (32, 16, 32),
}
KERNELS = tuple(dict.fromkeys(shape.kernel for shape in SHAPES))
MODES = {0: "ungrouped", 1: "32-row tiles", 2: "16-row tiles"}
GUARD, GUARD_ROWS, NAN_BF16 = 0xDDDD, 32, 0x7FC0
MIN_ROUNDS, MAX_ROUNDS = 3, 40


def is_glu(shape):
    return "glu" in shape.kernel


def is_glimmer(shape):
    return shape.kernel.startswith("mg15")


def shortlist(shape):
    """The first weight row of every four outputs, in shuffled order."""
    return 4 * np.random.default_rng(34).permutation(shape.n // 4).astype(np.uint32)


def to_bf16(values):
    bits = np.asarray(values, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rounded(values):
    return from_bf16(to_bf16(values))


def gate_probability(x):
    """The BF16 sigmoid of src/bf16_gate.h."""
    lower = rounded(1 / rounded(1 + rounded(np.exp(np.abs(x)))))
    return rounded(np.where(x < 0, lower, 1 - lower))


def make_bank(rng, shape):
    """Packed codes with their scales and offsets; zero is close to a code."""
    tables = shape.experts, shape.n, shape.k // shape.group
    unit = 1 << (shape.bits - 4)  # keeps Q8 weights as large as Q4 ones
    scales = rng.uniform(0.001, 0.01, tables) * rng.choice((-1, 1), tables) / unit
    codes = rng.integers(0, 2**32, (*tables[:2], shape.k * shape.bits // 32), dtype=np.uint32)
    zeros = rng.integers(6, 10, tables) * unit
    if is_glimmer(shape):  # (code + offset) * scale, both FP16
        return codes, scales.astype(np.float16), (-zeros).astype(np.float16)
    return codes, to_bf16(scales), to_bf16(-scales * zeros)  # code * scale + bias


def unpack(shape, bank, expert):
    """One expert's FP32 weights, a row for each output."""
    codes, scales, offsets = (part[expert] for part in bank)
    if "short" in shape.kernel:
        rows = (shortlist(shape)[:, None] + np.arange(4)).ravel()
        codes, scales, offsets = codes[rows], scales[rows], offsets[rows]
    shifts = np.arange(0, 32, shape.bits, dtype=np.uint32)
    codes = (codes[..., None] >> shifts & (1 << shape.bits) - 1).reshape(shape.n, shape.k)
    codes = codes.astype(np.float32)
    if is_glimmer(shape):
        scales, offsets = (np.repeat(a.astype(np.float32), shape.group, axis=1)
                           for a in (scales, offsets))
        return (codes + offsets) * scales
    scales, offsets = (np.repeat(from_bf16(a), shape.group, axis=1) for a in (scales, offsets))
    return codes * scales + offsets


def references(shape, x, banks, keys):
    """For each (expert, K partition, partitions): the output from FP32 weights
    summed in FP64, and the same sums put through the kernel's BF16 rounding,
    the least error it can have. Partial sums stay FP32 in the kernel, but the
    BF16 weights of the older kernels cost them about as much."""
    exact, least = {}, {}
    for expert in {key[0] for key in keys}:
        weights = [unpack(shape, bank, expert) for bank in banks]
        for key in (key for key in keys if key[0] == expert):
            _, part, parts = key
            span = slice(part * shape.k // parts, (part + 1) * shape.k // parts)
            tokens = x[:, span].astype(np.float64)
            sums = [tokens @ w[:, span].T.astype(np.float64) for w in weights]
            if not is_glu(shape):
                exact[key], least[key] = sums[0], rounded(sums[0])
                continue
            g, u = sums
            exact[key] = g / (1 + np.exp(-g)) * u
            g, u = rounded(g), rounded(u)
            if is_glimmer(shape):
                least[key] = rounded(rounded(g / (1 + np.exp(-g))) * u)
            else:
                least[key] = rounded(rounded(g * gate_probability(g)) * u)
    return exact, least


class Plan(NamedTuple):
    mode: int  # p[4]
    owner: np.ndarray
    runs: np.ndarray
    source: np.ndarray
    bound: int  # threadgroup rows dispatched, at least runs[0]
    real: list  # (references key, first output row, token of each real row)
    scheduled: np.ndarray  # output rows the kernel may write
    parts: int = 1

    def name(self):
        return MODES[self.mode] if self.parts == 1 else f"{self.parts} partitions"


def expert_plan(groups, tile, gap=0, bound=None):
    """Lay out (expert, tokens) as expert_offsets*_parallel and expert_row_map
    do. gap leaves that many unscheduled tiles around each expert."""
    owner, source, runs, real = [0] * gap, [np.zeros(gap * tile, np.uint32)], [], []
    for expert, tokens in groups:
        first, tiles = len(owner), -(-len(tokens) // tile)
        real.append(((int(expert), 0, 1), first * tile, tokens))
        for j in range(0, tiles, 64 // tile):
            ntiles = min(64 // tile, tiles - j)
            run_rows = min(ntiles * tile, len(tokens) - j * tile)
            trim8 = (ntiles * tile - run_rows) >> 3
            runs.append((first + j) | (ntiles << 24) | (trim8 << 28))
        owner += [expert] * tiles + [0] * gap
        source.append(np.pad(tokens, (0, (tiles + gap) * tile - len(tokens))))
    source = np.concatenate(source).astype(np.uint32)
    scheduled = np.zeros(len(source), bool)
    for run in runs:
        first = (run & 0xFFFFFF) * tile
        scheduled[first : first + ((run >> 24) & 0xF) * tile] = True
    # Entries past runs[0] name the first tile, a gap, so using one shows.
    bound = bound or len(runs) + 2
    entries = [len(runs), *runs, *[1 << 24] * (bound - len(runs))]
    return Plan(32 // tile, np.array(owner, np.uint32), np.array(entries, np.uint32),
                source, bound, real, scheduled)


def dense_plan(rows, parts=1):
    """Ungrouped rows, with the partial sums of each K partition after the last."""
    identity, unused = np.arange(rows, dtype=np.uint32), np.zeros(1, np.uint32)
    return Plan(0, unused, unused, identity, (rows + 63) // 64,
                [((0, part, parts), part * rows, identity) for part in range(parts)],
                np.ones(rows * parts, bool), parts)


def check_plans(rng, shape):
    """Every run length on its own expert and on the last one."""
    plans, tokens_end = [], max(shape.rows)
    if shape.experts > 1:
        others = rng.choice(shape.experts - 1, len(RUN_ROWS), replace=False)
        groups = []
        for rows, expert in zip(RUN_ROWS, others):
            # Padding rows name token 0, so put the real one next to and far from them.
            tokens = 1 + rng.choice(tokens_end - 1, rows - 1, replace=False)
            groups += [(expert, np.append(tokens, 0)), (shape.experts - 1, np.append(0, tokens))]
        plans = [expert_plan(groups, tile, gap=1) for tile in (32, 16)]
    return plans + [dense_plan(rows, parts) for parts in shape.parts for rows in shape.rows]


def prompt_plan(rng, shape, rows):
    """Eight experts a row, some experts more popular than others, in the tiles
    and with the dispatch bound of moe_large (decode_build_layers.c)."""
    experts = shape.experts
    separate = shape.kernel == "affine_staged_q4" and shape.k == 2048
    tile = 32 if separate and rows < 64 else 16
    scores = rng.normal(size=experts) + rng.gumbel(size=(rows, experts))
    chosen = np.argsort(-scores, axis=1)[:, :8]
    groups = [(e, np.flatnonzero((chosen == e).any(axis=1))) for e in np.unique(chosen)]
    active = min(rows * 8, experts)
    bound = (rows * 8 + active * (tile - 1) + 31) // 32 * 32 // tile
    if tile == 16:
        bound = min(bound, active + (rows * 8 - 1) // 64)
    return expert_plan(groups, tile, bound=bound)


def validate(shape, plan, tokens):
    """Keep every index the kernel will follow inside its buffer."""
    count = int(plan.runs[0]) if plan.mode else 0
    tile = 32 // plan.mode if plan.mode else 16
    runs = plan.runs[1 : count + 1]
    ends = ((runs & 0xFFFFFF) + ((runs >> 24) & 0xF)) * tile
    if (len(plan.source) % 16 and not is_glimmer(shape) or plan.source.max() >= tokens
            or plan.owner.max() >= shape.experts or shape.k % (64 * plan.parts)
            or count > plan.bound or plan.mode and len(plan.runs) != plan.bound + 1
            or count and ends.max() > min(len(plan.source), len(plan.owner) * tile)):
        raise ValueError(f"bad {plan.name()} plan")


def plan_input(shape, x, plan):
    """The kernel's activations. Only the dual GLU gathers rows itself; for the
    others put each run's rows together, with NaN in the padding, whose
    contents the callers leave undefined."""
    if not plan.mode or "dual32" in shape.kernel:
        return x
    packed = np.full((len(plan.source), shape.k), NAN_BF16, np.uint16)
    for _, first, tokens in plan.real:
        packed[first : first + len(tokens)] = x[tokens]
    return packed


def output_shape(shape, plan, guard=0):
    """In 16-bit words: partial sums are FP32."""
    return len(plan.scheduled) + guard, shape.n * (2 if plan.parts > 1 else 1)


def measure_errors(plans, outputs, exact):
    """Errors by (mode, real rows), and how many words changed outside the output."""
    errors, spilled = {}, 0
    for plan, words in zip(plans, outputs):
        outside = np.append(~plan.scheduled, np.ones(GUARD_ROWS, bool))
        spilled += int(np.count_nonzero(words[outside] != GUARD))
        for key, first, tokens in plan.real:
            got = words[first : first + len(tokens)]
            got = got.view(np.float32) if plan.parts > 1 else from_bf16(got)
            errors.setdefault((plan.name(), len(tokens)), []).append(got - exact[key][tokens])
    return {key: np.concatenate(parts) for key, parts in errors.items()}, spilled


def max_rms(errors):
    return float(np.abs(errors).max()), float(np.sqrt(np.mean(errors**2)))


def report_errors(results, floor):
    """Print maximum and RMS error per library; return what failed. The first
    library is the one to match, and floor has the BF16 rounding alone."""
    names, failures = list(results), []
    print("Error against FP32 products, maximum / RMS")
    print(f"{'mode':13} {'rows':>4}", *(f"{name[:19]:>19}" for name in [*names, "rounding alone"]))
    totals = {}
    for key in floor:
        cells = {name: max_rms(errors[key]) for name, (errors, _) in results.items()}
        limit = max_rms(floor[key])
        print(f"{key[0]:13} {key[1]:4}",
              *(f"{m:10.3g} {r:8.3g}" for m, r in [*cells.values(), limit]))
        for name, (largest, rms) in cells.items():
            # Written so that NaN fails.
            if not (largest <= 4 * limit[0] and rms <= 2 * limit[1]):
                failures.append(f"{name}: wrong output, {key[0]}, {key[1]} rows")
    for name, (errors, spilled) in results.items():
        totals[name] = max_rms(np.concatenate(list(errors.values())))
        if spilled:
            failures.append(f"{name}: wrote {spilled} words outside its output")
    totals["rounding alone"] = max_rms(np.concatenate(list(floor.values())))
    print(f"{'all':18}", *(f"{m:10.3g} {r:8.3g}" for m, r in totals.values()))
    for name in names[1:]:
        if not totals[name][1] <= totals[names[0]][1]:
            failures.append(f"{name}: larger RMS error than {names[0]}")
        if totals[name][0] > totals[names[0]][0]:
            print(f"note: {name} has a larger maximum error than {names[0]}")
    return failures


def open_library(host, path):
    """A Device in its own stage context, so that several stay open at once."""
    sys.path.insert(0, str(ROOT / "tests/reference"))
    from native_stages import Device

    api = ct.CDLL(str(host))
    api.stage_ctx_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_size_t]
    api.stage_ctx_create.restype = api.stage_ctx_bind.restype = ct.c_void_p
    api.stage_ctx_bind.argtypes = [ct.c_void_p]
    error = ct.create_string_buffer(512)
    context = api.stage_ctx_create(str(path).encode(), error, len(error))
    if not context:
        raise RuntimeError(error.value.decode())
    api.stage_ctx_bind(context)
    api.stage_close()  # Device opens the library itself.
    device = Device(host, path)
    return device, lambda: api.stage_ctx_bind(context)


def dispatch(d, shape, plan, x, banks, out):
    if is_glimmer(shape):
        m, (gate, *up) = len(plan.source), banks
        extra = [d.upload(shortlist(shape))] if "short" in shape.kernel else sum(up, [])
        columns, rows, width = GLIMMER_TILES[shape.kernel]
        if shape.kernel == "mg15_draft_q4" and shape.n == 4096:  # as draft_linear does
            columns, width = 64, 64
        d.op(shape.kernel, [x, *gate, out, *extra], [shape.k, shape.n, m],
             (-(-shape.n // columns), -(-m // rows), 1), width)
        return
    buffers = [x, *banks[0], out, d.upload(plan.owner), d.upload(plan.runs)]
    if is_glu(shape):
        buffers += [*banks[1], d.upload(plan.source)]
    d.op(shape.kernel, buffers,
         [shape.k, shape.n, len(plan.source), shape.group, plan.mode, plan.parts],
         (shape.n // (32 if is_glu(shape) else 64), plan.bound, plan.parts), 128)


class Case:
    """The inputs, plans and references of one shape, made without a GPU."""

    def __init__(self, shape):
        rng = np.random.default_rng(33)
        self.shape, count = shape, max(shape.rows)
        self.banks = [make_bank(rng, shape) for _ in range(1 + is_glu(shape))]
        self.x = to_bf16(rng.standard_normal((max(count, *shape.prompts), shape.k)))
        self.plans = check_plans(rng, shape)
        self.prompts = {rows: [prompt_plan(rng, shape, rows) if shape.experts == EXPERTS
                               else dense_plan(rows, shape.parts[0]) for _ in range(per)]
                        for rows, per in shape.prompts.items()}
        for plan in self.plans:
            validate(shape, plan, count)
        for rows, layers in self.prompts.items():
            for plan in layers:
                validate(shape, plan, rows)
        keys = {key for plan in self.plans for key, _, _ in plan.real}
        self.exact, least = references(shape, from_bf16(self.x[:count]), self.banks, keys)
        if not all(np.isfinite(a).all() and a.any(axis=1).all() for a in self.exact.values()):
            raise ValueError("bad reference")
        self.ideal = []
        for plan in self.plans:
            words = np.full(output_shape(shape, plan, GUARD_ROWS), GUARD, np.uint16)
            for key, first, tokens in plan.real:
                values = least[key][tokens]
                words[first : first + len(tokens)] = (
                    values.view(np.uint16) if plan.parts > 1 else to_bf16(values))
            self.ideal.append(words)
        self.floor, _ = measure_errors(self.plans, self.ideal, self.exact)

    def title(self):
        s = self.shape
        return f"{s.kernel}, {s.k} inputs, {s.n} outputs"

    def layers(self):
        return [plan for layers in self.prompts.values() for plan in layers]

    def output_bytes(self):
        return max(int(np.prod(output_shape(self.shape, p))) * 2 for p in self.layers())

    def bytes(self):
        """Metal buffers per library, without the small run tables."""
        grouped = [p for p in (*self.plans, *self.layers()) if p.mode and not is_glu(self.shape)]
        return (sum(a.nbytes for a in (self.x, *sum(self.banks, ()), *self.ideal))
                + self.output_bytes() + sum(len(p.source) * self.shape.k * 2 for p in grouped))

    def describe_runs(self):
        print("prompt rows: runs, tiles and their rows, runs of at most 8 rows, real rows of those scheduled")
        for rows, layers in self.prompts.items():
            lengths = np.concatenate([[min(64, len(t) - j) for j in range(0, len(t), 64)]
                                      for plan in layers for _, _, t in plan.real])
            tiles, slots = (sum(len(a) for a in arrays)
                            for arrays in zip(*((plan.owner, plan.source) for plan in layers)))
            print(f"{rows:5}: {len(lengths) / len(layers):.0f}, {tiles / len(layers):.0f} of {slots // tiles}, "
                  f"{np.mean(lengths <= 8):.0%}, {lengths.sum() / slots:.0%}")

    def load(self, d):
        """Encode the checks and prompts; return the outputs and the op ranges."""
        shape, x = self.shape, d.upload(self.x)
        banks = [[d.upload(a) for a in bank] for bank in self.banks]

        def inputs(plan):
            data = plan_input(shape, self.x, plan)
            return x if data is self.x else d.upload(data)

        outputs, begin = [d.upload(np.full_like(a, GUARD)) for a in self.ideal], d.count()
        for plan, out in zip(self.plans, outputs):
            dispatch(d, shape, plan, inputs(plan), banks, out)
        checks, windows = (begin, d.count()), {}
        out = d.alloc(self.output_bytes())
        for rows, layers in self.prompts.items():
            begin = d.count()
            for plan in layers:
                dispatch(d, shape, plan, inputs(plan), banks, out)
            windows[rows] = begin, d.count()
        return outputs, checks, windows

    def check(self, d, outputs, checks):
        d.run_range(*checks)
        words = [d.read(out, a.shape, np.uint16) for out, a in zip(outputs, self.ideal)]
        return measure_errors(self.plans, words, self.exact)


def time_libraries(devices, windows, prompts, deadline):
    """GPU seconds per dispatch, {rows: {name: samples}}. A round times every
    library at every size, so stopping at the deadline leaves equal samples."""
    names = list(devices)
    samples = {rows: {name: [] for name in names} for rows in prompts}
    longest = 0
    for i in range(MAX_ROUNDS + 1):
        start = time.monotonic()
        if start + longest > deadline:
            break
        # Every library takes every place and follows each neighbour.
        order = names[i % len(names) :] + names[: i % len(names)]
        if i // len(names) % 2:
            order.reverse()
        for rows, per_submission in prompts.items():
            for name in order:
                d, bind = devices[name]
                bind()
                d.run_range(*windows[name][rows])
                if i:  # Round 0 warms up.
                    samples[rows][name].append(d.api.stage_gpu_seconds() / per_submission)
        longest = max(longest, time.monotonic() - start)
    return samples


def report_times(samples):
    first = next(iter(samples.values()))
    names = list(first)
    rounds = len(first[names[0]])
    print(f"\nGPU time per dispatch in us, median [quartiles], {rounds} rounds;"
          f" ratio is the median of each round's time over {names[0]}")
    for rows, by_name in samples.items():
        for name, seconds in by_name.items():
            if rounds:
                low, middle, high = np.percentile(np.multiply(seconds, 1e6), (25, 50, 75))
                ratio = np.median(np.divide(seconds, by_name[names[0]]))
                print(f"{rows:5} rows  {name:12} {middle:10.1f} [{low:.1f}, {high:.1f}]  {ratio:.3f}")
    return [] if rounds >= MIN_ROUNDS else [f"budget left only {rounds} timing rounds"]


def parse_libraries(parser, pairs, kernels):
    libraries, hashes = {}, set()
    for pair in pairs:
        name, _, path = pair.partition("=")
        path = Path(path)
        if not name or name in libraries or not path.is_file():
            parser.error(f"{pair}: give a unique NAME=METALLIB that exists")
        data = path.read_bytes()
        missing = [name for name in kernels if name.encode() + b"\0" not in data]
        if data[:4] != b"MTLB" or missing:
            parser.error(f"{pair}: not a Metal library with {', '.join(missing or kernels)}")
        digest = hashlib.sha256(data).hexdigest()
        if digest in hashes:
            parser.error(f"{pair}: the same library was given twice")
        hashes.add(digest)
        libraries[name] = path.resolve()
        print(f"{name}: {path} sha256 {digest[:16]}")
    return libraries


def parse_args(doc, kernels, budget):
    """The options, the libraries by name and when the budget ends."""
    parser = argparse.ArgumentParser(description=doc,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("libraries", nargs="+", metavar="NAME=METALLIB")
    parser.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    parser.add_argument("--kernel", action="append", choices=kernels,
                        help="a kernel to run, repeatable (default: all)")
    parser.add_argument("--budget", type=float, default=budget,
                        help="seconds for the whole run; timing stops when they are used (default %(default)s)")
    parser.add_argument("--dry-run", action="store_true",
                        help="check arguments, sizes and references without a GPU device")
    args = parser.parse_args()
    deadline = time.monotonic() + args.budget
    if not args.budget > 0:
        parser.error("--budget needs a positive number of seconds")
    if not args.host.is_file():
        parser.error(f"{args.host}: build it with make build/stage_device.dylib")
    if not args.dry_run and not find_spec("mlx"):
        parser.error("the GPU run needs a Python with MLX")
    sys.stdout.reconfigure(line_buffering=True)  # Keep the results of a run cut short.
    args.kernel = args.kernel or list(kernels)
    return args, parse_libraries(parser, args.libraries, args.kernel), deadline


def open_libraries(host, libraries):
    """The libraries that open, and a failure for each one that does not."""
    devices, failures = {}, []
    for name, path in libraries.items():
        try:
            devices[name] = open_library(host.resolve(), path)
        except RuntimeError as error:  # Still compare the others.
            failures.append(f"{name}: {error}")
    return devices, failures


def main():
    args, libraries, deadline = parse_args(__doc__, KERNELS, 170)
    cases = [Case(shape) for shape in SHAPES if shape.kernel in args.kernel]
    failures = []

    if args.dry_run:
        for case in cases:
            print(f"\n{case.title()}")
            if case.shape.experts == EXPERTS:
                case.describe_runs()
            errors = measure_errors(case.plans, case.ideal, case.exact)
            failures += report_errors({"dry run": errors}, case.floor)
        size = sum(case.bytes() for case in cases)
        print(f"\nBuffers: {size / 2**20:.0f} MiB per library, {len(libraries)} libraries;"
              f" {time.monotonic() - deadline + args.budget:.0f} s so far, of a budget of {args.budget:.0f}")
        if not find_spec("mlx"):
            print("note: this Python has no MLX, which the GPU run needs")
        print("\n".join(["Dry run failed", *failures] if failures else ["Dry run passed, no GPU used"]))
        return bool(failures)

    devices, failures = open_libraries(args.host, libraries)
    thermal = [d.api.stage_thermal() for d, _ in list(devices.values())[:1]]
    for i, case in enumerate(cases):
        print(f"\n{case.title()}")
        if case.shape.experts == EXPERTS:
            case.describe_runs()
        results, windows, found = {}, {}, []
        for name, (d, bind) in devices.items():
            bind()
            try:
                outputs, checks, windows[name] = case.load(d)
                results[name] = case.check(d, outputs, checks)
            except (RuntimeError, MemoryError) as error:
                found.append(f"{name}: {error}")
        if results:
            found += report_errors(results, case.floor)
            # An equal share of what is left, so that a slow kernel cannot use it all.
            now = time.monotonic()
            share = now + (deadline - now) / (len(cases) - i)
            ready = {name: devices[name] for name in results}
            found += report_times(time_libraries(ready, windows, case.shape.prompts, share))
        failures += [f"{case.title()}: {failure}" for failure in found]
    if devices:
        thermal.append(next(iter(devices.values()))[0].api.stage_thermal())
        print(f"\nThermal state {thermal[0]} at the start, {thermal[1]} at the end")
    print("\n".join(["Failed", *failures] if failures else ["Passed"]))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
