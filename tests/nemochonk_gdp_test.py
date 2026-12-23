"""Metal GDP mixer (src/nemochonk_gdp.*) against Quench's Python oracle.

Usage: python -I tests/nemochonk_gdp_test.py FIXTURE_DIR build/stage_device.dylib build/stages.metallib

FIXTURE_DIR comes from tools/nemochonk_gdp_fixture.py (make nemochonk-gdp-fixture,
CPU only): real NemoChonk GDP blocks with q4g64/q8g64 weights, their BF16 input
and the oracle's outputs and states with the same dequantised weights. The
oracle is tools/nemochonk_reference.py, Quench's own float32 PyTorch reading of
the model, not Mistral's implementation.

Checks, per block:
- prefill (chunked ncg_prefill) at several lengths, including 1, 2 (shorter than
  the conv window) and non-multiples of the 8-token chunk: block output and
  final F32 state against the oracle; and a prefill split over three dispatches
  (64 + 36 + 60 rows), which must also give the single dispatch's bits;
- decode (ncg_decode, one token per dispatch) continuing from a 13-token
  prefill to the end of the prompt: every output row and the final state;
- rollback: a captured four-row verify batch is bit-identical to four single
  steps; restoring the checkpoint after two accepted rows and decoding on gives
  the same bits as the uninterrupted run;
- a negative control (Householder-major k/v/beta layout in the oracle) must
  fail the tolerance by a wide margin.
Also reported: the gap to the oracle's output with the checkpoint's own BF16
weights and float32 input (quantisation plus activation rounding).
Drives the emit helpers through ctypes (numpy only).
"""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np

U32 = ct.c_uint32

# Largest |difference| / largest |reference| allowed. The kernels' inputs are
# the same BF16 activations and dequantised weights as the oracle's; what
# remains is BF16 rounding of the activations between kernels (q, k, v, z,
# the gates' logits, the normed output) against the oracle's float32. Each
# BF16 rounding is up to 2^-9 relative; q, k and v pass two (projection,
# conv), so a one-token state (beta v k^T) can be off by about 4 * 2^-9 =
# 0.008 in its largest entry. The negative control lands near 2.
TOL_OUT = 1e-2
TOL_STATE = 1e-2
NEG_MARGIN = 10.0


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", U32 * 15), ("params", U32 * 8),
                ("groups", U32 * 3), ("width", U32), ("count", ct.c_uint8)]


class Graph(ct.Structure):
    _fields_ = [("ops", ct.POINTER(Op)), ("count", U32), ("max", U32), ("failed", ct.c_int),
                ("error", ct.c_char_p), ("error_size", ct.c_size_t)]


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


class Dims(ct.Structure):
    _fields_ = [("heads", U32), ("key_dim", U32), ("value_dim", U32), ("householder", U32),
                ("conv", U32), ("dim", U32), ("eps", ct.c_float)]


class Matrix(ct.Structure):
    _fields_ = [("weight", U32), ("scales", U32), ("biases", U32), ("bits", U32), ("group", U32)]


class Weights(ct.Structure):
    _fields_ = [(n, Matrix) for n in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo")] + \
               [(n, U32) for n in ("conv_w", "a_log", "dt_bias", "o_norm", "wk_row", "wv_row",
                                  "wo_gate_row", "w_beta_row")]


class Scratch(ct.Structure):
    _fields_ = [(n, U32) for n in ("qkv", "ab", "z", "conv_out", "y", "normed")]


class Cache(ct.Structure):
    _fields_ = [(n, U32) for n in ("state", "conv", "state_ckpt", "conv_ckpt", "dummy")]


PREFILL, DECODE, CAPTURE = 0, 1, 2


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
        P = ct.POINTER
        lib.ncg_emit_block.argtypes = [ct.c_void_p, P(Dims), P(Weights), P(Scratch), P(Cache),
                                       U32, U32, U32, U32]
        lib.ncg_emit_restore.argtypes = [ct.c_void_p, P(Dims), P(Cache), U32]
        assert lib.ncg_ops_register() == 0
        assert lib.stage_open(metallib.encode()) == 0, "cannot open Metal"
        self.ops = (Op * 64)()
        self.error = ct.create_string_buffer(256)
        self.graph = Graph(ct.cast(self.ops, ct.POINTER(Op)), 0, 64, 0,
                           ct.cast(self.error, ct.c_char_p), 256)
        self.sizes = {}

    def buffer(self, data=None, nbytes=None):
        size = data.nbytes if data is not None else nbytes
        h = self.lib.stage_buffer(max(size, 16))
        assert h >= 0
        self.sizes[h] = size
        ct.memset(self.lib.stage_data(h), 0, max(size, 16))
        if data is not None:
            self.write(h, data)
        return h

    def write(self, h, data):
        data = np.ascontiguousarray(data)
        assert data.nbytes <= self.sizes[h]
        ct.memmove(self.lib.stage_data(h), data.ctypes.data, data.nbytes)

    def zero(self, h):
        ct.memset(self.lib.stage_data(h), 0, self.sizes[h])

    def read(self, h, dtype, count=None):
        n = self.sizes[h] // np.dtype(dtype).itemsize if count is None else count
        return np.ctypeslib.as_array(ct.cast(self.lib.stage_data(h), ct.POINTER(
            np.ctypeslib.as_ctypes_type(dtype))), shape=(n,)).copy()

    def run(self, emit):
        self.graph.count = 0
        self.graph.failed = 0
        assert emit(ct.byref(self.graph)) == 0 and not self.graph.failed, self.error.value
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
        return seconds


def bf16_float(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def rel(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    top = float(np.abs(ref).max())
    return {"max_rel": float(np.abs(got - ref).max() / top),
            "rms_rel": float(np.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean())),
            "max_ref": top}


class Block:
    def __init__(self, dev, meta, arrays, rows):
        self.dev, self.meta, self.a = dev, meta, arrays
        H, Dk, Dv, J, K, D = (meta[k] for k in ("H", "Dk", "Dv", "J", "conv", "dim"))
        self.dims = Dims(H, Dk, Dv, J, K, D, meta["eps"])
        self.C = H * Dk * (1 + J) + H * J * Dv
        self.D, self.rows = D, rows
        w = {}
        for name in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo"):
            codes = arrays[f"{name}.codes"]
            bits = 32 * codes.shape[1] // arrays[f"{name}.scales"].shape[1] // 64
            w[name] = Matrix(dev.buffer(codes), dev.buffer(arrays[f"{name}.scales"]),
                             dev.buffer(arrays[f"{name}.biases"]), bits, 64)
        self.w = Weights(**w, conv_w=dev.buffer(arrays["conv_w"]), a_log=dev.buffer(arrays["A_log"]),
                         dt_bias=dev.buffer(arrays["dt_bias"]), o_norm=dev.buffer(arrays["o_norm"]))
        o = H * Dv
        self.s = Scratch(dev.buffer(nbytes=rows * self.C * 2), dev.buffer(nbytes=rows * H * (1 + J) * 2),
                         dev.buffer(nbytes=rows * o * 2), dev.buffer(nbytes=rows * self.C * 2),
                         dev.buffer(nbytes=rows * o * 4), dev.buffer(nbytes=rows * o * 2))
        self.state_words = H * Dv * Dk
        self.c = Cache(dev.buffer(nbytes=self.state_words * 4), dev.buffer(nbytes=(K - 1) * self.C * 2),
                       dev.buffer(nbytes=8 * self.state_words * 4),
                       dev.buffer(nbytes=8 * (K - 1) * self.C * 2), dev.buffer(nbytes=16))
        self.x = dev.buffer(nbytes=rows * D * 2)
        self.out = dev.buffer(nbytes=rows * D * 2)
        self.xbits = arrays["x"]

    def reset(self):
        self.dev.zero(self.c.state)
        self.dev.zero(self.c.conv)

    def step(self, start, count, mode):
        self.dev.write(self.x, self.xbits[start:start + count])
        L, P = self.dev.lib, ct.byref
        self.dev.run(lambda g: L.ncg_emit_block(g, P(self.dims), P(self.w), P(self.s), P(self.c),
                                                self.x, self.out, count, mode))
        return self.dev.read(self.out, np.uint16, count * self.D).reshape(count, self.D)

    def prefill(self, count):
        return self.step(0, count, PREFILL)

    def state(self):
        return self.dev.read(self.c.state, np.float32)

    def conv(self):
        return self.dev.read(self.c.conv, np.uint16)

    def restore(self, accepted):
        L, P = self.dev.lib, ct.byref
        self.dev.run(lambda g: L.ncg_emit_restore(g, P(self.dims), P(self.c), accepted))


def main():
    root = Path(sys.argv[1])
    if not (root / "meta.json").exists():
        sys.exit(f"{root}/meta.json missing: run make nemochonk-gdp-fixture first (CPU)")
    meta = json.loads((root / "meta.json").read_text())
    dev = Device(sys.argv[2], sys.argv[3])
    N = len(meta["ids"])
    failures, report = [], []

    def check(name, stats, tol):
        ok = stats["max_rel"] <= tol
        report.append({"case": name, **{k: round(v, 7) for k, v in stats.items()}, "tol": tol,
                       "pass": ok})
        if not ok:
            failures.append(name)

    for b in meta["blocks"]:
        a = dict(np.load(root / b["file"]))
        blk = Block(dev, meta, a, N)
        tag = f"block{b['index']:02d}"
        # Prefill at each prefix length.
        for T in meta["lengths"]:
            blk.reset()
            out = bf16_float(blk.prefill(T))
            check(f"{tag} prefill {T} out", rel(out, a[f"u.{T}"]), TOL_OUT)
            S = blk.state().reshape(a[f"S.{T}"].shape)
            check(f"{tag} prefill {T} state", rel(S, a[f"S.{T}"]), TOL_STATE)
            conv = bf16_float(blk.conv()).reshape(a[f"conv.{T}"].shape)
            check(f"{tag} prefill {T} conv window", rel(conv, a[f"conv.{T}"]), TOL_OUT)
            if T == N:
                full = out
        # Prefill carried across dispatches (64 + 36 + 60 rows, the last two
        # off the chunk boundary): states at each cut, the joined output, and
        # the same bits as the single 160-row dispatch.
        if N == 160 and all(f"S.{T}" in a for T in (64, 100)):
            blk.reset()
            parts, cuts = [], [(0, 64), (64, 36), (100, 60)]
            for start, count in cuts:
                parts.append(blk.step(start, count, PREFILL))
                end = start + count
                S = blk.state().reshape(a[f"S.{end}"].shape)
                check(f"{tag} prefill 64+36+60 state at {end}", rel(S, a[f"S.{end}"]), TOL_STATE)
            joined = np.concatenate(parts)
            check(f"{tag} prefill 64+36+60 out", rel(bf16_float(joined), a[f"u.{N}"]), TOL_OUT)
            same = np.array_equal(bf16_float(joined), full)
            report.append({"case": f"{tag} prefill 64+36+60 equals one dispatch", "bit_equal": same,
                           "pass": same})
            if not same:
                failures.append(f"{tag} split prefill bits")
        neg = rel(full, a["u_neg"])
        ok = neg["max_rel"] > NEG_MARGIN * TOL_OUT
        report.append({"case": f"{tag} negative control (Householder-major)",
                       "max_rel": round(neg["max_rel"], 4), "must_exceed": NEG_MARGIN * TOL_OUT,
                       "pass": ok})
        if not ok:
            failures.append(f"{tag} negative control")
        gap = rel(full, a["u_ref"])
        report.append({"case": f"{tag} gap to checkpoint weights (not gated)",
                       **{k: round(v, 5) for k, v in gap.items()}})

        # Decode from a 13-token prefill (off the chunk boundary), one token a step.
        T0 = 13
        blk.reset()
        rows = [blk.prefill(T0)]
        states = {}
        for t in range(T0, N):
            rows.append(blk.step(t, 1, DECODE))
            states[t + 1] = (blk.state(), blk.conv())
        dec = np.concatenate(rows)
        check(f"{tag} decode {T0}..{N} out", rel(bf16_float(dec[T0:]), a[f"u.{N}"][T0:]), TOL_OUT)
        S = blk.state().reshape(a[f"S.{N}"].shape)
        check(f"{tag} decode state at {N}", rel(S, a[f"S.{N}"]), TOL_STATE)
        same = rel(bf16_float(dec), full)
        report.append({"case": f"{tag} decode vs prefill kernel (not gated)",
                       **{k: round(v, 7) for k, v in same.items()}})

        # Rollback: a captured four-row verify, accept two, restore, continue.
        blk.reset()
        blk.prefill(T0)
        batch = blk.step(T0, 4, DECODE | CAPTURE)
        bit_batch = np.array_equal(batch, dec[T0:T0 + 4])
        after4 = np.array_equal(blk.state(), states[T0 + 4][0])
        blk.restore(2)
        restored = (np.array_equal(blk.state(), states[T0 + 2][0]) and
                    np.array_equal(blk.conv(), states[T0 + 2][1]))
        cont = [blk.step(t, 1, DECODE) for t in range(T0 + 2, N)]
        bit_cont = np.array_equal(np.concatenate(cont), dec[T0 + 2:]) and \
            np.array_equal(blk.state(), states[N][0])
        ok = bit_batch and after4 and restored and bit_cont
        report.append({"case": f"{tag} rollback (verify 4, accept 2, continue)",
                       "batch_equals_steps": bit_batch, "state_after_4": after4,
                       "restore_equals_step_2": restored, "continuation_equal": bit_cont,
                       "pass": ok})
        if not ok:
            failures.append(f"{tag} rollback")

        # Timing (not gated): one full-prompt prefill and one decode step.
        blk.reset()
        L, P = dev.lib, ct.byref
        dev.write(blk.x, blk.xbits[:N])
        pre_s = min(dev.run(lambda g: L.ncg_emit_block(g, P(blk.dims), P(blk.w), P(blk.s), P(blk.c),
                                                       blk.x, blk.out, N, PREFILL)) for _ in range(3))
        dec_s = min(dev.run(lambda g: L.ncg_emit_block(g, P(blk.dims), P(blk.w), P(blk.s), P(blk.c),
                                                       blk.x, blk.out, 1, DECODE)) for _ in range(5))
        report.append({"case": f"{tag} timing (not gated)", "prefill_rows": N,
                       "prefill_ms": round(pre_s * 1e3, 3), "decode_ms": round(dec_s * 1e3, 3)})

    for r in report:
        print(json.dumps(r))
    if failures:
        print(f"nemochonk GDP: {len(failures)} failures: {failures}")
        return 1
    print(f"nemochonk GDP: {len(meta['blocks'])} blocks pass (out tol {TOL_OUT}, state tol {TOL_STATE},"
          " max |diff| / max |oracle|)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
