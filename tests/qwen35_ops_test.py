"""Run src/qwen35_ops.metal kernels on MB-sized synthetic buffers and compare them
with the MLX (CPU) references from tests/qwen35_ops_reference.py.

Usage: python tests/qwen35_ops_test.py OPS_DIR build/stage_device.dylib build/stages.metallib

Drives the op helpers in src/qwen35_ops.c through ctypes (numpy only; MLX is not
imported in this GPU process). For BF16 outputs it reports the share of bit-equal
values and the largest distance in BF16 steps (ulp); F32 state is compared by
absolute difference. Each op has a tolerance; the run fails past it.
"""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np

U32 = ct.c_uint32


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", U32 * 15), ("params", U32 * 8),
                ("groups", U32 * 3), ("width", U32), ("count", ct.c_uint8)]


class Graph(ct.Structure):
    _fields_ = [("ops", ct.POINTER(Op)), ("count", U32), ("max", U32), ("failed", ct.c_int),
                ("error", ct.c_char_p), ("error_size", ct.c_size_t)]


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


class Device:
    def __init__(self, dylib, metallib):
        lib = self.lib = ct.CDLL(dylib)
        lib.stage_open.argtypes = [ct.c_char_p]
        lib.stage_buffer.argtypes = [ct.c_size_t]
        lib.stage_data.argtypes = [ct.c_uint]
        lib.stage_data.restype = ct.c_void_p
        lib.stage_op_with_read_mask.argtypes = [ct.c_char_p, ct.POINTER(U32), U32, ct.POINTER(U32),
                                                U32, U32, U32, U32, U32]
        lib.stage_run_range.argtypes = [U32, U32]
        lib.stage_run_range.restype = ct.c_double
        lib.stage_truncate_ops.argtypes = [U32]
        lib.qd_lookup.argtypes = [ct.c_char_p]
        lib.qd_lookup.restype = ct.POINTER(Signature)
        assert lib.q35_ops_register() == 0
        assert lib.stage_open(metallib.encode()) == 0, "cannot open Metal"
        self.ops = (Op * 64)()
        self.error = ct.create_string_buffer(256)
        self.graph = Graph(ct.cast(self.ops, ct.POINTER(Op)), 0, 64, 0,
                           ct.cast(self.error, ct.c_char_p), 256)
        self.sizes = {}

    def buffer(self, data=None, nbytes=None):
        data = None if data is None else np.ascontiguousarray(data)
        size = data.nbytes if data is not None else nbytes
        h = self.lib.stage_buffer(max(size, 16))
        assert h >= 0
        ct.memset(self.lib.stage_data(h), 0, max(size, 16))
        if data is not None:
            ct.memmove(self.lib.stage_data(h), data.ctypes.data, size)
        self.sizes[h] = size
        return h

    def read(self, h, dtype, count=None):
        n = self.sizes[h] // np.dtype(dtype).itemsize if count is None else count
        return np.ctypeslib.as_array(ct.cast(self.lib.stage_data(h), ct.POINTER(
            np.ctypeslib.as_ctypes_type(dtype))), shape=(n,)).copy()

    def run(self, emit):
        self.graph.count = 0
        emit(ct.byref(self.graph))
        assert not self.graph.failed, self.error.value
        for i in range(self.graph.count):
            o = self.ops[i]
            sig = self.lib.qd_lookup(o.kernel)
            assert sig, o.kernel
            mask = ((1 << o.count) - 1) & ~sig.contents.writes
            assert self.lib.stage_op_with_read_mask(o.kernel, o.buffers, o.count, o.params,
                                                    o.groups[0], o.groups[1], o.groups[2],
                                                    o.width, mask) == 0, o.kernel
        seconds = self.lib.stage_run_range(0, self.graph.count)
        self.lib.stage_truncate_ops(0)
        assert seconds >= 0, "Metal dispatch failed"


def f32(x):
    return ct.c_float(x)


def bf16_float(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def ordinal(u):
    u = u.astype(np.int32)
    return np.where(u & 0x8000, -(u & 0x7FFF), u & 0x7FFF)


def compare_bf16(got, expect):
    """Bit-equal share, and the largest difference in BF16 steps (ulp) at each
    reference value's magnitude, floored at 1/64 of the largest reference value
    so values near zero are judged on the output's scale."""
    got, expect = got.reshape(-1), expect.reshape(-1)
    assert got.shape == expect.shape, (got.shape, expect.shape)
    g, e = bf16_float(got), bf16_float(expect)
    top = float(np.abs(e).max())
    scale = np.maximum(np.abs(e), top / 64)
    step = np.exp2(np.floor(np.log2(np.maximum(scale, 1e-30))) - 7)
    ulp = np.abs(g - e) / step
    return {"equal": float((got == expect).mean()), "max_ulp": float(ulp.max()),
            "p999_ulp": float(np.percentile(ulp, 99.9)),
            "max_abs": float(np.abs(g - e).max()), "max_ref": top}


def to_bf16_bits(x):
    """Round float64 values to BF16 (nearest even) bit patterns."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def versus_exact(got, mlx, exact):
    """Scale-relative error of the kernel and of MLX (CPU) against float64."""
    e = np.asarray(exact, dtype=np.float64).reshape(-1)
    top = np.abs(e).max()
    ours = np.abs(bf16_float(got.reshape(-1)).astype(np.float64) - e).max() / top
    theirs = np.abs(bf16_float(mlx.reshape(-1)).astype(np.float64) - e).max() / top
    return {"ours_vs_f64": float(ours), "mlx_cpu_vs_f64": float(theirs)}


def compare_f32(got, expect):
    d = np.abs(got.reshape(-1) - expect.reshape(-1))
    return {"max_abs": float(d.max()), "max_ref": float(np.abs(expect).max()),
            "equal": float((d == 0).mean())}


def main():
    root = Path(sys.argv[1])
    data = np.load(root / "ops.npz")
    cases = json.loads((root / "ops.json").read_text())
    dev = Device(sys.argv[2], sys.argv[3])
    L = dev.lib
    results, failures = [], []

    def check(name, stats, max_ulp=None, max_abs=None, scale=None):
        # max_ulp: BF16 steps at each value's magnitude (0 = bit-equal);
        # scale: largest difference as a fraction of the largest reference
        # value (for ops whose CPU oracle rounds intermediates differently).
        ok = True
        if max_ulp is not None and stats["max_ulp"] > max_ulp:
            ok = False
        if max_abs is not None and stats["max_abs"] > max_abs:
            ok = False
        if scale is not None and stats["max_abs"] > scale * stats["max_ref"]:
            ok = False
        stats = {"case": name, **stats, "pass": ok}
        results.append(stats)
        if not ok:
            failures.append(name)

    for c in cases:
        op, name = c["op"], c["name"]
        A = lambda k: data[c[k]]  # noqa: E731
        if op == "rmsnorm":
            x, w = dev.buffer(A("x")), dev.buffer(A("w"))
            out = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_rmsnorm(g, x, w, out, c["n"], f32(c["eps"]), c["flags"],
                                               c["vectors"], c["heads"], c["in_row"], c["in_head"],
                                               c["out_row"], c["out_head"]))
            check(name, compare_bf16(dev.read(out, np.uint16), A("expect")), max_ulp=0)
        elif op == "add_rmsnorm":
            x, r, w = dev.buffer(A("x")), dev.buffer(A("r")), dev.buffer(A("w"))
            s, n = dev.buffer(nbytes=A("x").nbytes), dev.buffer(nbytes=A("x").nbytes)
            d = dev.buffer(nbytes=256)
            dev.run(lambda g: L.q35_op_add_rmsnorm(g, x, r, 0, w, s, n, d, c["H"], f32(c["eps"]),
                                                   1, c["rows"]))
            check(name + ".sum", compare_bf16(dev.read(s, np.uint16), A("expect_sum")), max_ulp=0)
            check(name, compare_bf16(dev.read(n, np.uint16), A("expect")), max_ulp=0)
        elif op == "rope":
            x = dev.buffer(A("x"))
            dev.run(lambda g: L.q35_op_rope(g, x, c["heads"], c["head_stride"], c["row_stride"],
                                            c["rot"], c["pos0"], f32(c["theta"]), c["rows"]))
            got = dev.read(x, np.uint16)
            xs = bf16_float(A("x")).astype(np.float64).reshape(c["rows"], c["heads"], -1)
            half = c["rot"] // 2
            pos = (c["pos0"] + np.arange(c["rows"], dtype=np.float64))[:, None, None]
            theta = pos * c["theta"] ** (-np.arange(half) / half)
            x1, x2 = xs[..., :half].copy(), xs[..., half:2 * half].copy()
            xs[..., :half] = x1 * np.cos(theta) - x2 * np.sin(theta)
            xs[..., half:2 * half] = x1 * np.sin(theta) + x2 * np.cos(theta)
            check(name, {**compare_bf16(got, A("expect")),
                         **versus_exact(got, A("expect"), xs)}, scale=2 ** -7)
        elif op == "attention":
            q, kc, vc = dev.buffer(A("q")), dev.buffer(A("k_cache")), dev.buffer(A("v_cache"))
            out = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_attention(g, q, kc, vc, out, c["pos0"], c["rows"], c["cap"],
                                                 c["heads"], c["kv_heads"], c["D"],
                                                 f32(c["scale"]), c["kv_len"]))
            got = dev.read(out, np.uint16)
            rows, hq, kvh, D = c["rows"], c["heads"], c["kv_heads"], c["D"]
            qf = bf16_float(A("q")).astype(np.float64).reshape(rows, hq, D)
            kf = bf16_float(A("k_cache")).astype(np.float64).reshape(kvh, c["cap"], D)
            vf = bf16_float(A("v_cache")).astype(np.float64).reshape(kvh, c["cap"], D)
            exact = np.zeros((rows, hq, D))
            for r in range(rows):
                keys = c["kv_len"] or c["pos0"] + r + 1
                for h in range(hq):
                    kv = h // (hq // kvh)
                    sc = kf[kv, :keys] @ qf[r, h] * c["scale"]
                    pr = np.exp(sc - sc.max())
                    exact[r, h] = pr @ vf[kv, :keys] / pr.sum()
            check(name, {**compare_bf16(got, A("expect")),
                         **versus_exact(got, A("expect"), exact)}, scale=2 ** -7)
        elif op == "kv_append":
            k, v = dev.buffer(A("k")), dev.buffer(A("v"))
            kc, vc = dev.buffer(nbytes=A("expect_k").nbytes), dev.buffer(nbytes=A("expect_v").nbytes)
            dev.run(lambda g: L.q35_op_kv_append(g, k, v, kc, vc, c["start"], c["cap"],
                                                 c["kv_heads"], c["D"], c["rows"]))
            check(name + ".k", compare_bf16(dev.read(kc, np.uint16), A("expect_k")), max_ulp=0)
            check(name + ".v", compare_bf16(dev.read(vc, np.uint16), A("expect_v")), max_ulp=0)
        elif op == "gate_mul":
            a, gt = dev.buffer(A("a")), dev.buffer(A("gate"))
            y = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_gate_mul(g, a, gt, y, c["width"], c["D"], c["g_row"],
                                                c["g_head"], c["g_off"], c["rows"]))
            check(name, compare_bf16(dev.read(y, np.uint16), A("expect")), scale=2 ** -7)
        elif op == "swiglu":
            gt, up = dev.buffer(A("gate")), dev.buffer(A("up"))
            y = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_swiglu(g, gt, up, y, c["count"]))
            check(name, compare_bf16(dev.read(y, np.uint16), A("expect")), scale=2 ** -7)
        elif op == "conv_silu":
            x, w, st = dev.buffer(A("x")), dev.buffer(A("w")), dev.buffer(A("state"))
            y = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_conv_silu(g, x, w, st, y, c["rows"], c["C"], c["K"], c["C"]))
            check(name, compare_bf16(dev.read(y, np.uint16), A("expect")), scale=2 ** -7)
            check(name + ".state", compare_bf16(dev.read(st, np.uint16), A("expect_state")),
                  max_ulp=0)
        elif op == "gdn_recur":
            bufs = [dev.buffer(bf16_float(A(k)) if k == "A_log" else A(k))
                    for k in ("conv", "a", "b", "A_log", "dt_bias", "state")]
            y = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_gdn_recur(g, *bufs, y, c["rows"], c["Hk"], c["Hv"], c["Dk"],
                                                 c["Dv"], c["x_row"], f32(c["eps"])))
            check(name, compare_bf16(dev.read(y, np.uint16), A("expect")), scale=2 ** -7)
            check(name + ".state", compare_f32(dev.read(bufs[5], np.float32), A("expect_state")),
                  scale=1e-2)
        elif op == "gated_rmsnorm":
            y, z, w = dev.buffer(A("y")), dev.buffer(A("z")), dev.buffer(A("w"))
            out = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_gated_rmsnorm(g, y, z, w, out, c["Dv"], f32(c["eps"]),
                                                     c["heads"], c["z_row"], c["rows"]))
            check(name, compare_bf16(dev.read(out, np.uint16), A("expect")), max_ulp=0)
        elif op == "loop_boundary":
            H, rows = c["H"], c["rows"]
            h, h2 = dev.buffer(A("h")), dev.buffer(A("h2"))
            proj, init = dev.buffer(A("proj")), dev.buffer(A("initial"))
            sc, dc = dev.buffer(A("scale")), dev.buffer(A("decay"))
            write = dev.buffer(nbytes=rows * H * 2)
            out1, out2 = dev.buffer(nbytes=rows * H * 2), dev.buffer(nbytes=rows * H * 2)
            dev.run(lambda g: L.q35_op_loop_boundary(g, h, proj, write, init, sc, dc, out1, H, 1,
                                                     c["ortho"], c["pos0"], f32(c["eps"]), rows))
            check(name + ".write", compare_bf16(dev.read(write, np.uint16), A("expect_write")),
                  max_ulp=0)
            check(name + ".first", compare_bf16(dev.read(out1, np.uint16), A("expect")), max_ulp=0)
            dev.run(lambda g: L.q35_op_loop_boundary(g, h2, proj, write, init, sc, dc, out2, H, 0,
                                                     c["ortho"], c["pos0"], f32(c["eps"]), rows))
            check(name + ".later", compare_bf16(dev.read(out2, np.uint16), A("expect2")), max_ulp=0)
            # The chain with our projection: linear then boundary.
            pw = dev.buffer(A("proj_w"))
            p2 = dev.buffer(nbytes=rows * H * 2)
            dev.run(lambda g: L.q35_op_linear(g, h, pw, p2, H, H, rows))
            got = dev.read(p2, np.uint16)
            exact = (bf16_float(A("h")).astype(np.float64).reshape(rows, H)
                     @ bf16_float(A("proj_w")).astype(np.float64).reshape(H, H).T)
            check(name + ".projection", {**compare_bf16(got, A("proj")),
                                         **versus_exact(got, A("proj"), exact)}, scale=2 ** -7)
            # Host constants as src/qwen35.c computes them (F32 softplus, exp).
            x = bf16_float(A("dt_bias"))
            step = (np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))).astype(np.float32)
            scale = (step.view(np.uint32) + 0x7FFF + ((step.view(np.uint32) >> 16) & 1)) >> 16
            dec = np.exp(-step * np.exp(bf16_float(A("log_a")))).astype(np.float32)
            decay = (dec.view(np.uint32) + 0x7FFF + ((dec.view(np.uint32) >> 16) & 1)) >> 16
            check(name + ".host_scale", compare_bf16(scale.astype(np.uint16), A("scale")), max_ulp=0)
            check(name + ".host_decay", compare_bf16(decay.astype(np.uint16), A("decay")), max_ulp=0)
        elif op == "linear":
            x, w = dev.buffer(A("x")), dev.buffer(A("w"))
            y = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_linear(g, x, w, y, c["K"], c["N"], c["M"]))
            full = dev.read(y, np.uint16)
            exact = (bf16_float(A("x")).astype(np.float64).reshape(c["M"], c["K"])
                     @ bf16_float(A("w")).astype(np.float64).reshape(c["N"], c["K"]).T)
            check(name, {**compare_bf16(full, A("expect")),
                         **versus_exact(full, A("expect"), exact)}, scale=2 ** -7)
            # Rows 100..399 through q35_linear_range land at the same columns, same bits.
            y2 = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_linear_range(g, x, w, y2, c["K"], 300, c["M"], 100, c["N"],
                                                    100))
            got = dev.read(y2, np.uint16).reshape(c["M"], c["N"])[:, 100:400]
            check(name + ".range_vs_full",
                  compare_bf16(got, full.reshape(c["M"], c["N"])[:, 100:400]), max_ulp=0)
        elif op == "embed":
            ids, table = dev.buffer(A("ids")), dev.buffer(A("table"))
            out = dev.buffer(nbytes=A("expect").nbytes)
            dev.run(lambda g: L.q35_op_embed(g, ids, table, out, c["H"], c["rows"]))
            check(name, compare_bf16(dev.read(out, np.uint16), A("expect")), max_ulp=0)

    # Restricted argmax against numpy (first index among equal maxima).
    rng = np.random.default_rng(7)
    V = 70001
    logits = (rng.standard_normal(V).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    top = logits.view(np.uint16)
    peak = np.uint16(0x4120)  # 10.0 in BF16
    for i in (60000, 12, 33000):
        top[i] = peak
    lg = dev.buffer(top)
    blocks = (V + 4095) // 4096
    pairs, tok, dummy = dev.buffer(nbytes=blocks * 8), dev.buffer(nbytes=16), dev.buffer(nbytes=256)

    def argmax(allow_bits=None, block=None):
        allow = dev.buffer(allow_bits) if allow_bits is not None else 0
        lo, hi = block or (0, 0)
        dev.run(lambda g: L.q35_op_argmax(g, lg, allow, pairs, tok, dummy, V, int(block is not None),
                                          lo, hi))
        return int(dev.read(tok, np.uint32, 1)[0])

    vals = bf16_float(top)
    mask = np.ones(V, bool)
    mask[30000:40000] = False
    mask[12] = False
    bitmap = np.zeros((V + 31) // 32, np.uint32)
    for i in np.nonzero(mask)[0]:
        bitmap[i >> 5] |= np.uint32(1) << np.uint32(i & 31)
    expect = [12, 33000, int(np.argmax(np.where(mask, vals, -np.inf)))]
    got = [argmax(), argmax(block=(0, 20)), argmax(allow_bits=bitmap)]
    none = argmax(allow_bits=np.zeros_like(bitmap))
    ok = got == expect and none == 0xFFFFFFFF
    results.append({"case": "argmax", "expect": expect, "got": got, "none_allowed": none,
                    "pass": ok})
    if not ok:
        failures.append("argmax")

    for r in results:
        print(json.dumps(r))
    print(json.dumps({"cases": len(results), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
