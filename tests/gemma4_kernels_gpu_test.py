"""Check Gemma 4's matrix kernels on the GPU for every mix of 4, 5, 6 and 8 bits.

Usage: python tests/gemma4_kernels_gpu_test.py [--host build/stage_device.dylib]
       [--metallib build/stages.metallib] [--verbose]

Every dispatch comes from src/gemma4_ops.c, as in an engine graph. The test
compares

- each row of a batch of up to 8 rows with the row computed alone, byte for
  byte, for projections, routers and experts. Copied drafts rely on it;
- the fused GeGLU with its three steps, byte for byte where those take the
  staged kernels too, as they do from 17 rows on;
- experts whose codes are below 16, stored at 5, 6 and 8 bits, with the same
  experts at 4 bits, byte for byte;
- every result with the double-precision one, against the error of rounding
  that to BF16.
"""
import argparse
import ctypes as ct
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from affine_kernels_gpu_test import (  # noqa: E402
    BF16, GUARD, Bench, Matrix, Op, activations, from_bf16, relative, rng, to_bf16)

WIDTHS = (4, 5, 6, 8)
PAIRS = [(a, b) for a in WIDTHS for b in WIDTHS]
U = ct.c_uint32


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


class Handles(ct.Structure):
    """q35_matrix"""
    _fields_ = [(f, U) for f in ("weight", "scales", "biases", "bits", "group")]


class Layer(ct.Structure):
    """gemma4_moe_layer"""
    _fields_ = [(f, Handles) for f in ("router_proj", "gate", "up", "down")] + [
        (f, U) for f in ("router_scale", "per_expert_scale", "pre_ff2", "post_ff1", "post_ff2")]


class Graph(ct.Structure):
    """q35_graph"""
    _fields_ = [("ops", ct.POINTER(Op)), ("count", U), ("max", U), ("failed", ct.c_int),
                ("error", ct.c_void_p), ("error_size", ct.c_size_t)]


class GemmaBench(Bench):
    def __init__(self, host, metallib):
        super().__init__(host, metallib)
        api, graph, layer = self.api, ct.POINTER(Graph), ct.POINTER(Layer)
        api.qd_lookup.argtypes, api.qd_lookup.restype = [ct.c_char_p], ct.POINTER(Signature)
        for name, arguments in {
                "gemma4_project": [Handles, U, U, U, U],
                "gemma4_route": [Handles, U, U, U, U],
                "gemma4_embed": [Handles, U, U, U],
                "gemma4_geglu": [Handles, Handles, U, U, U, U, U]}.items():
            getattr(api, name).argtypes = [graph, U, *arguments]
        api.gemma4_expert_rows.argtypes = [graph, layer, *[U] * 9]
        api.gemma4_expert_groups.argtypes = [graph, layer, *[U] * 10]
        assert api.gemma4_ops_register() == 0 and api.gemma4_moe_register() == 0

    def emit(self, call, *args):
        """Run a helper of src/gemma4_ops.c and encode what it emits."""
        ops, error = (Op * 4)(), ct.create_string_buffer(256)
        graph = Graph(ops, 0, 4, 0, ct.addressof(error), 256)
        call(ct.byref(graph), *args)
        assert not graph.failed and graph.count, error.value
        for op in ops[:graph.count]:
            sig = self.api.qd_lookup(op.kernel)
            assert sig and sig.contents.count == op.count, op.kernel
            writes = {i for i in range(op.count) if sig.contents.writes >> i & 1}
            self.dispatch(op.kernel, op.buffers[:op.count], op.params, op.groups, op.width, writes)
        return ops[graph.count - 1].kernel.decode()

    def bind(self, w):
        return Handles(*self.matrix(w), w.format.bits, 64)

    def plain(self, raw):
        """A BF16 matrix."""
        return Handles(self.tensor(raw), 0, 0, 0, 0)

    def clear(self):
        del self.d.graph[:]
        self.api.stage_truncate_ops(0)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def check(report, name, got, exact, limit):
    """Error of BF16 results in units of the error of rounding the exact ones."""
    error = relative(from_bf16(got).astype(np.float64), exact)
    ratio = error / relative(from_bf16(to_bf16(exact)).astype(np.float64), exact)
    report[name] = max(report.get(name, 0), ratio)
    assert ratio < limit, f"{name}: {ratio:.2f} x the BF16 rounding error"


# q35_affine_linear, the kernel of files with one width, rounds each weight to
# BF16 first: a second error as large as the result's own, so about sqrt(2)
# together, and more on the few values of one row.
LIMITS = {"q35_affine_linear": 1.8}


def check_projection(bench, report, bits, n, k, call="gemma4_project"):
    """1 to 200 rows. Up to 8 have the bytes of single rows."""
    if bits:
        w = Matrix(n, k, bits, BF16)
        dense, handles = w.dense(), bench.bind(w)
    else:
        raw = to_bf16(rng.normal(0, 0.02, (n, k)))
        dense, handles = from_bf16(raw).astype(np.float64), bench.plain(raw)
    x = activations(208, k)
    exact = from_bf16(x).astype(np.float64) @ dense.T
    call, out = getattr(bench.api, call), {}
    alone = [bench.output(n) for _ in range(8)]
    for i, y in enumerate(alone):
        bench.emit(call, bench.d.upload(x[i]), handles, y, k, n, 1)
    for m in (*range(1, 9), 9, 15, 16, 17, 64, 200):
        rows = (m + 15) // 16 * 16
        y = bench.output(rows * n)
        out[m] = y, rows, bench.emit(call, bench.d.upload(x[:rows]), handles, y, k, n, m)
    bench.run()
    single = np.concatenate([bench.result(y, 1, n, "one row") for y in alone])
    for m, (y, rows, name) in out.items():
        got = bench.result(y, rows, n, name)[:m]
        if m <= 8 or not bits:
            np.testing.assert_array_equal(got[:8], single[:m], err_msg=f"{name}, {m} rows")
        check(report, name, got, exact[:m], LIMITS.get(name, 2.2 if "staged" in name else 1.1))
    bench.clear()
    return len(out)


def check_embedding(bench, bits):
    w = Matrix(256, 2816, bits, BF16)
    media = 0xffffffff  # keeps its row, which holds image or audio features
    ids = np.array([3, 255, media, 0, 3], np.uint32)
    y = bench.output(ids.size * w.k)
    bench.emit(bench.api.gemma4_embed, bench.d.upload(ids), bench.bind(w), y, w.k, ids.size)
    bench.run()
    got, text = bench.result(y, ids.size, w.k, "embedding"), ids != media
    np.testing.assert_array_equal(got[text], to_bf16(w.dense()[ids[text]].astype(np.float32)))
    assert (got[~text] == GUARD).all(), "embedding wrote over a media row"
    bench.clear()
    return 1


def check_geglu(bench, report, gate_bits, up_bits, n=320, k=704):
    gate, up = Matrix(n, k, gate_bits, BF16), Matrix(n, k, up_bits, BF16)
    x = activations(208, k)
    wide = from_bf16(x).astype(np.float64)
    exact = gelu(wide @ gate.dense().T) * (wide @ up.dense().T)
    g, u, cases = bench.bind(gate), bench.bind(up), []
    for m in (16, 37, 80, 200):
        rows = (m + 15) // 16 * 16
        a, b, fused = (bench.output(rows * n) for _ in range(3))
        h = bench.d.upload(x[:rows])
        source = bench.d.upload(np.arange(rows, dtype=np.uint32))
        name = bench.emit(bench.api.gemma4_geglu, h, g, u, fused, source, k, n, m)
        steps = [bench.emit(bench.api.gemma4_project, h, w, y, k, n, m) for w, y in ((g, a), (u, b))]
        bench.dispatch(b"gemma_geglu", [a, b], [m * n], ((m * n + 255) // 256, 1, 1), 256, {0})
        cases.append((m, rows, fused, a, name, all("staged" in step for step in steps)))
    assert all(same for m, *_, same in cases if m > 16)
    bench.run()
    for m, rows, fused, steps, name, same in cases:
        got, apart = (bench.result(y, rows, n, name)[:m] for y in (fused, steps))
        if same:
            np.testing.assert_array_equal(got, apart, err_msg=f"{name} and its three steps, {m} rows")
        check(report, name, got, exact[:m], 4)
    bench.clear()
    return len(cases)


class Bank:
    """Gate, up and down of a few experts."""

    def __init__(self, widths, experts, hidden, ff, limit=None):
        self.experts, self.hidden, self.ff = experts, hidden, ff
        self.matrices = [Matrix(experts * n, k, bits, BF16, limit=limit)
                         for bits, n, k in zip(widths, (ff, ff, hidden), (hidden, hidden, ff))]

    def like(self, widths):
        other = object.__new__(Bank)
        other.experts, other.hidden, other.ff = self.experts, self.hidden, self.ff
        other.matrices = [m.like(bits, BF16) for m, bits in zip(self.matrices, widths)]
        return other

    def exact(self, x, ids, weights):
        gate, up, down = (m.dense().reshape(self.experts, -1, m.k) for m in self.matrices)
        out = np.zeros((len(x), self.hidden))
        for row, (values, chosen, scale) in enumerate(zip(from_bf16(x).astype(np.float64), ids, weights)):
            for e, s in zip(chosen, scale):
                out[row] += s * (down[e] @ (gelu(gate[e] @ values) * (up[e] @ values)))
        return out

    def layer(self, bench):
        return Layer(Handles(), *(bench.bind(m) for m in self.matrices))


def run_rows(bench, layer, bank, x, ids, weights):
    m, top = ids.shape
    mid, y = bench.output(m * top * bank.ff), bench.output(m * bank.hidden)
    bench.emit(bench.api.gemma4_expert_rows, ct.byref(layer), bench.d.upload(x), bench.d.upload(ids),
               bench.d.upload(weights), mid, y, bank.hidden, bank.ff, top, m)
    return y


def run_groups(bench, layer, bank, x, ids, weights):
    """The grouped path of gemma4_moe_emit for more than 8 rows."""
    (m, top), experts = ids.shape, 128
    slots = m * top
    active = min(slots, experts)
    cap = (active + (slots - active) // 16) * 16  # gemma4_grouped_cap
    bound = active + (slots - active) // 64  # gemma4_grouped_bound
    sizes = {"pos": slots, "owner": cap // 16, "runs": bound + 1, "source": cap}
    at = {k: bench.d.upload(np.zeros(v, np.uint32)) for k, v in sizes.items()}
    chosen = bench.d.upload(ids)
    bench.dispatch(b"gemma4_moe_plan", [chosen, *at.values()], [slots, experts, top], (1, 1, 1), 256,
                   {1, 2, 3, 4})
    mid, packed = bench.d.alloc(cap * bank.ff * 2), bench.d.alloc(cap * bank.hidden * 2)
    bench.emit(bench.api.gemma4_expert_groups, ct.byref(layer), bench.d.upload(x), at["owner"],
               at["runs"], at["source"], mid, packed, bank.hidden, bank.ff, cap, bound)
    y = bench.output(m * bank.hidden)
    bench.dispatch(b"gemma4_moe_combine", [packed, at["pos"], bench.d.upload(weights), y],
                   [bank.hidden, top, m], ((m * bank.hidden + 255) // 256, 1, 1), 256, {3})
    return y


def request(m, top, experts, hidden):
    x = activations(m, hidden)
    ids = np.stack([rng.permutation(experts)[:top] for _ in range(m)]).astype(np.uint32)
    weights = rng.dirichlet(np.ones(top), m).astype(np.float32)
    return x, ids, weights


def check_experts(bench, report, widths, experts=6, hidden=704, ff=192, top=4):
    bank = Bank(widths, experts, hidden, ff)
    layer = bank.layer(bench)
    x, ids, weights = request(70, top, experts, hidden)
    exact = bank.exact(x, ids, weights)
    alone = [run_rows(bench, layer, bank, x[i:i + 1], ids[i:i + 1], weights[i:i + 1]) for i in range(8)]
    rows = {m: run_rows(bench, layer, bank, x[:m], ids[:m], weights[:m]) for m in (2, 5, 8)}
    grouped = {m: run_groups(bench, layer, bank, x[:m], ids[:m], weights[:m]) for m in (9, 70)}
    bench.run()
    single = np.concatenate([bench.result(y, 1, hidden, "one row") for y in alone])
    label = "/".join(map(str, widths))
    for m, y in rows.items():
        got = bench.result(y, m, hidden, "expert rows")
        np.testing.assert_array_equal(got, single[:m], err_msg=f"experts {label}, {m} rows")
        check(report, f"expert rows {label}", got, exact[:m], 6)
    for m, y in grouped.items():
        got = bench.result(y, m, hidden, "expert groups")
        check(report, f"expert groups {label}", got, exact[:m], 6)
    bench.clear()
    return len(rows) + len(grouped)


def check_same_experts(bench, widths):
    """The same codes and tables at 4 bits and at other widths."""
    bank = Bank((4, 4, 4), 4, 704, 192)
    x, ids, weights = request(40, 3, 4, 704)
    results = []
    for each in (bank, bank.like(widths)):
        layer = each.layer(bench)
        results.append([(m, run(bench, layer, each, x[:m], ids[:m], weights[:m]))
                        for run, m in ((run_rows, 8), (run_groups, 40))])
    bench.run()
    for (m, one), (_, two) in zip(*results):
        np.testing.assert_array_equal(bench.result(one, m, 704, "4-bit experts"),
                                      bench.result(two, m, 704, "wider experts"),
                                      err_msg=f"experts at {widths} bits, {m} rows")
    bench.clear()
    return len(results[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    p.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    p.add_argument("--verbose", action="store_true", help="print the largest error of each kernel")
    a = p.parse_args()
    report, cases = {}, 0

    def bench():
        return GemmaBench(a.host, a.metallib)

    def each(run):
        nonlocal cases
        b = bench()
        try:
            cases += run(b)
        finally:
            b.close()

    for bits in WIDTHS:
        # A global value, a local query, an expert-sized and a 31B shape.
        for n, k in ((128, 2816), (256, 3840), (192, 704), (64, 5376)):
            each(lambda b: check_projection(b, report, bits, n, k))
        each(lambda b: check_embedding(b, bits))
    for bits in (0, *WIDTHS):
        each(lambda b: check_projection(b, report, bits, 128, 2816, "gemma4_route"))
    for i, (gate, up) in enumerate(PAIRS):
        each(lambda b: check_geglu(b, report, gate, up))
        each(lambda b: check_experts(b, report, (gate, up, WIDTHS[(i + i // 4) % 4])))
        if (gate, up) != (4, 4):
            each(lambda b: check_same_experts(b, (gate, up, WIDTHS[i % 4])))
    # The 26B file's expert shape, in the widths of a published oQ4e file and
    # in the widest one.
    for widths in ((4, 4, 4), (8, 8, 8), (5, 6, 5)):
        each(lambda b: check_experts(b, report, widths, experts=3, hidden=2816, ff=704, top=2))
    if a.verbose:
        for name, ratio in sorted(report.items()):
            print(f"{name:44} at most {ratio:.2f} x the BF16 rounding error")
    print(f"gemma4 kernels: {cases} cases at 4, 5, 6 and 8 bits")


if __name__ == "__main__":
    main()
