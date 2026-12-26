"""Metal latent MoE (src/nemochonk_moe.*) against Quench's Python oracle.

Usage: python -I tests/nemochonk_moe_test.py FIXTURE_DIR build/stage_device.dylib build/stages.metallib

FIXTURE_DIR comes from tools/nemochonk_moe_fixture.py (make nemochonk-moe-fixture,
CPU only): real NemoChonk MoE blocks with requantised weights (routed experts at
2, 3 or 4 bits by expert ID, the rest q4g64/q8g64), their F32 residual streams,
and the oracle's MoE update with the same weights. The oracle is
tools/nemochonk_reference.py, Quench's own float32 PyTorch reading of the model,
not Mistral's implementation.

Checks, per block:
- routing: each row's top-10 set against the oracle's; a row whose set differs
  passes only as a near-tie (the oracle's 10th-to-11th key margin under
  TIE_MARGIN) and is left out of the output check;
- prefill (grouped kernels) over all rows and at lengths that straddle the
  16-row tiles and 64-row runs; decode (one row a dispatch) over every row,
  and 4- and 8-row batches: the block's update against the oracle;
- coverage: slots at each expert width in prefill and decode; a forced routing
  (one row repeated 100 and 200 times) so experts take several runs, whose
  rows must all equal the single row's bits;
- negative controls: with the router bias dropped, most selections must move
  (and match the oracle's own choice without the bias) and the update must fail
  the tolerance; 3-bit experts handed over in the split (q3_K-style) layout
  must miss the update by ten times the tolerance.
Also reported, not gated: decode against prefill, the gap to the checkpoint's
own weights, coverage histograms and timings.
Drives the emit helpers through ctypes (numpy only).
"""
import ctypes as ct
import json
from pathlib import Path
import sys
import time

import numpy as np

U32 = ct.c_uint32

# Largest |difference| / largest |reference| allowed on the block's update.
# The oracle uses the same dequantised weights (code * scale + bias in F32) and
# BF16-rounded reader outputs. What remains is BF16 between kernels (the
# latent, the normed latent, the routed and shared outputs, the shared hidden
# layer, and the experts' hidden layer in prefill) and the BF16 weight tiles of
# the matrix-unit kernels, each up to 2^-9 relative. The negative controls land
# far above.
TOL = 1e-2
# Per row (max |diff| over the largest value of the row's update or either of
# its parts): up to five BF16 roundings stack on one element (latent, normed
# latent, routed output, shared hidden layer, shared output), about 5 * 2^-9.
# The worst of the 4,096 rows checked reached 1.09% (block 3 with the router
# bias dropped), so a 1% row gate was too tight; the block-wide gate stays 1%.
ROW_TOL = 2e-2
# Routing weights are F32 throughout, but an element of the BF16 reader output
# can land on the neighbouring BF16 value when the F32 sums differ in their
# last bit; one such element moves a logit by about 1e-4.
TOL_WTS = 1e-3
TIE_MARGIN = 1e-4  # oracle key margin below which a different top-10 is a near-tie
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
    _fields_ = [(n, U32) for n in ("dim", "latent", "hidden", "shared_hidden", "experts",
                                   "topk", "streams")] + \
               [(n, ct.c_float) for n in ("routed_scale", "clamp", "eps")]


class Matrix(ct.Structure):
    _fields_ = [("weight", U32), ("scales", U32), ("biases", U32), ("bits", U32), ("group", U32)]


class Weights(ct.Structure):
    _fields_ = [("gate", Matrix), ("router_bias", U32), ("down", Matrix), ("up", Matrix),
                ("shared_w1", Matrix), ("shared_w2", Matrix)] + \
               [(n, U32) for n in ("latent_norm", "sc_read", "ffn_read", "sc_norm", "ffn_norm",
                                   "table", "codes", "scales", "up_codes", "up_scales",
                                   "down_codes", "down_scales", "up_ggml", "down_ggml",
                                   "up_stride", "down_stride")]


SCRATCH = ("sc", "xf", "logits", "ids", "wts", "lat", "mid", "y", "normed", "routed", "sh_mid",
           "shared", "pos", "runs", "packed")


class Scratch(ct.Structure):
    _fields_ = [(n, U32) for n in SCRATCH]


class Sizes(ct.Structure):
    _fields_ = [(n, ct.c_uint64) for n in SCRATCH]


PREFILL, DECODE = 0, 1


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
        lib.ncm_emit_block.argtypes = [ct.c_void_p, P(Dims), P(Weights), P(Scratch), U32, U32, U32,
                                       U32, U32]
        lib.ncm_scratch_size.argtypes = [P(Dims), U32, U32]
        lib.ncm_scratch_size.restype = Sizes
        assert lib.ncm_ops_register() == 0
        assert lib.stage_open(metallib.encode()) == 0, "cannot open Metal"
        self.ops = (Op * 64)()
        self.error = ct.create_string_buffer(256)
        self.graph = Graph(ct.cast(self.ops, ct.POINTER(Op)), 0, 64, 0,
                           ct.cast(self.error, ct.c_char_p), 256)
        self.sizes = {}

    def buffer(self, data=None, nbytes=None):
        size = data.nbytes if data is not None else nbytes
        h = self.lib.stage_buffer(max(size, 16))
        assert h >= 0, f"cannot allocate {size} bytes"
        self.sizes[h] = size
        ct.memset(self.lib.stage_data(h), 0, max(size, 16))
        if data is not None:
            self.write(h, data)
        return h

    def write(self, h, data):
        data = np.ascontiguousarray(data)
        assert data.nbytes <= self.sizes[h]
        ct.memmove(self.lib.stage_data(h), data.ctypes.data, data.nbytes)

    def read(self, h, dtype, count=None):
        n = self.sizes[h] // np.dtype(dtype).itemsize if count is None else count
        return np.ctypeslib.as_array(ct.cast(self.lib.stage_data(h), ct.POINTER(
            np.ctypeslib.as_ctypes_type(dtype))), shape=(n,)).copy()

    def record(self, emit):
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
        return self.graph.count

    def replay(self, emit, begin, end, copies):
        """GPU seconds per copy of ops [begin, end) recorded copies times back to
        back in one command buffer, after one run of the whole graph."""
        n = self.record(emit)
        for _ in range(copies):
            for i in range(begin, end):
                o = self.ops[i]
                sig = self.lib.qd_lookup(o.kernel)
                mask = ((1 << o.count) - 1) & ~sig.contents.writes
                assert self.lib.stage_op_with_read_mask(o.kernel, o.buffers, o.count, o.params,
                                                        o.groups[0], o.groups[1], o.groups[2],
                                                        o.width, mask) == 0, o.kernel
        assert self.lib.stage_run_range(0, n) >= 0
        total = self.lib.stage_run_range(n, n + copies * (end - begin))
        self.lib.stage_truncate_ops(0)
        assert total >= 0, "Metal dispatch failed"
        return total / copies

    def run(self, emit, ranges=()):
        """Runs the whole graph; then each (begin, end) op range again, timed."""
        n = self.record(emit)
        seconds = self.lib.stage_run_range(0, n)
        assert seconds >= 0, "Metal dispatch failed"
        parts = [self.lib.stage_run_range(a, b) for a, b in ranges]
        self.lib.stage_truncate_ops(0)
        return seconds, parts


def bf16_float(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def rel(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    top = float(np.abs(ref).max())
    out = {"max_rel": float(np.abs(got - ref).max() / top),
           "rms_rel": float(np.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean())),
           "max_ref": top}
    if got.ndim == 2:  # the worst row against that row's own largest value
        out["row_max_rel"] = float((np.abs(got - ref).max(1) / np.abs(ref).max(1)).max())
    return out


def parts_rel(got, ref, routed, shared):
    """rel(), plus the worst row's max |diff| over the largest value of that row's
    update or either of its parts: the BF16 rounding errors scale with the routed
    and shared outputs, which can cancel in their sum."""
    out = rel(got, ref)
    scale = np.maximum(np.abs(ref).max(1), np.maximum(np.abs(routed).max(1), np.abs(shared).max(1)))
    out["row_parts_rel"] = float((np.abs(np.asarray(got, np.float64) - ref).max(1) / scale).max())
    return out


def split3(words, cols):
    """3-bit LSB-first rows (rows, cols * 3 / 32 words) -> the split layout:
    per 32 codes, two words of low 2-bit fields and one word of high bits."""
    rows = words.shape[0]
    w = words.astype(np.uint64).reshape(rows, cols // 32, 3)
    codes = np.zeros((rows, cols // 32, 32), np.uint64)
    for i in range(32):
        k, sh = divmod(3 * i, 32)
        v = w[:, :, k] >> np.uint64(sh)
        if sh + 3 > 32:
            v |= w[:, :, k + 1] << np.uint64(32 - sh)
        codes[:, :, i] = v & np.uint64(7)
    out = np.zeros((rows, cols // 32, 3), np.uint64)
    for i in range(32):
        out[:, :, i // 16] |= (codes[:, :, i] & np.uint64(3)) << np.uint64(2 * (i % 16))
        out[:, :, 2] |= (codes[:, :, i] >> np.uint64(2)) << np.uint64(i)
    return out.astype(np.uint32).reshape(rows, cols * 3 // 32)


class Block:
    def __init__(self, dev, meta, root, info, rows):
        self.dev, self.meta = dev, meta
        a = self.a = dict(np.load(root / info["file"]))
        self.dims = Dims(meta["dim"], meta["latent"], meta["hidden"], meta["shared_hidden"],
                         meta["experts"], meta["topk"], meta["streams"], meta["routed_scale"],
                         meta["clamp"], meta["eps"])
        self.D, self.K, self.S = meta["dim"], meta["topk"], meta["streams"]
        mats = {}
        for name in ("gate", "down_proj", "up_proj", "shared_w1", "shared_w2"):
            codes = a[f"{name}.codes"]
            bits = 32 * codes.shape[1] // a[f"{name}.scales"].shape[1] // 64
            mats[name] = Matrix(dev.buffer(codes), dev.buffer(a[f"{name}.scales"]),
                                dev.buffer(a[f"{name}.biases"]), bits, 64)
        self.codes = np.fromfile(root / info["codes"], np.uint32)
        sb = np.fromfile(root / info["scales"], np.uint16)
        assert self.codes.size == info["code_words"] and sb.size == info["scale_values"]
        self.code_buf = dev.buffer(self.codes)
        self.w = Weights(gate=mats["gate"], router_bias=dev.buffer(a["router_bias"]),
                         down=mats["down_proj"], up=mats["up_proj"], shared_w1=mats["shared_w1"],
                         shared_w2=mats["shared_w2"], latent_norm=dev.buffer(a["latent_norm"]),
                         sc_read=dev.buffer(a["sc_read"]), ffn_read=dev.buffer(a["ffn_read"]),
                         sc_norm=dev.buffer(a["sc_norm"]), ffn_norm=dev.buffer(a["ffn_norm"]),
                         table=dev.buffer(a["table"]), codes=self.code_buf, scales=dev.buffer(sb))
        need = {}
        for mode, r in ((PREFILL, rows), (DECODE, 8)):
            s = dev.lib.ncm_scratch_size(ct.byref(self.dims), r, mode)
            for n in SCRATCH:
                need[n] = max(need.get(n, 0), getattr(s, n))
        self.s = Scratch(**{n: dev.buffer(nbytes=max(need[n], 16)) for n in SCRATCH})
        self.rows = rows
        self.s_in = dev.buffer(nbytes=rows * self.S * self.D * 4)
        self.s_mid = dev.buffer(nbytes=rows * self.S * self.D * 4)
        self.out = dev.buffer(nbytes=rows * self.D * 4)

    def emit(self, count, mode, w=None):
        L, P = self.dev.lib, ct.byref
        w = w or self.w
        return lambda g: L.ncm_emit_block(g, P(self.dims), P(w), P(self.s), self.s_in, self.s_mid,
                                          self.out, count, mode)

    def run(self, rows, mode, w=None, ranges=()):
        """rows: indices into the fixture's rows. Returns (update [n, D], ids, wts, seconds)."""
        n = len(rows)
        self.dev.write(self.s_in, self.a["s_in"][rows])
        self.dev.write(self.s_mid, self.a["s_mid"][rows])
        sec, parts = self.dev.run(self.emit(n, mode, w), ranges)
        u = self.dev.read(self.out, np.float32, n * self.D).reshape(n, self.D)
        ids = self.dev.read(self.s.ids, np.uint32, n * self.K).reshape(n, self.K)
        wts = self.dev.read(self.s.wts, np.float32, n * self.K).reshape(n, self.K)
        return u, ids, wts, sec, parts


def main():
    root = Path(sys.argv[1])
    if not (root / "meta.json").exists():
        sys.exit(f"{root}/meta.json missing: run make nemochonk-moe-fixture first (CPU)")
    meta = json.loads((root / "meta.json").read_text())
    dev = Device(sys.argv[2], sys.argv[3])
    N = len(meta["ids"])
    failures, report = [], []

    def note(case, **kw):
        report.append({"case": case, **kw})
        print(json.dumps(report[-1]), flush=True)

    def check(name, stats, tol, row_key=None, row_tol=None):
        row_tol = tol if row_tol is None else row_tol
        ok = stats["max_rel"] <= tol and (row_key is None or stats[row_key] <= row_tol)
        extra = {"row_tol": row_tol} if row_key else {}
        note(name, **{k: round(v, 7) for k, v in stats.items()}, tol=tol, **extra, **{"pass": ok})
        if not ok:
            failures.append(name)
        return ok

    def gate(name, ok, **kw):
        note(name, **kw, **{"pass": bool(ok)})
        if not ok:
            failures.append(name)

    for info in meta["blocks"]:
        blk = Block(dev, meta, root, info, N)
        a, tag, K = blk.a, f"block{info['index']:02d}", meta["topk"]
        ref_sets = np.sort(a["ids"], 1)
        bits = a["expert_bits"]

        def routing(name, rows, ids, wts):
            """Compare a run's top-10 sets with the oracle's; returns the rows that agree."""
            got = np.sort(ids.astype(np.int64), 1)
            same = (got == ref_sets[rows]).all(1)
            bad = np.flatnonzero(~same)
            margins = a["margin"][np.asarray(rows)[bad]]
            ties_ok = bool((margins < TIE_MARGIN).all())
            gate(f"{tag} {name} routing", ties_ok, rows=len(rows), differing=int(bad.size),
                 differing_margins=[float(f"{m:.3g}") for m in margins[:8]],
                 tie_margin=TIE_MARGIN)
            if same.any():
                order = np.argsort(ids[same], 1)
                ref_order = np.argsort(a["ids"][np.asarray(rows)[same]], 1)
                w_got = np.take_along_axis(wts[same], order, 1)
                w_ref = np.take_along_axis(a["wts"][np.asarray(rows)[same]], ref_order, 1)
                check(f"{tag} {name} routing weights", rel(w_got, w_ref), TOL_WTS, "row_max_rel")
            return same

        def compare(name, rows, mode, slots=None):
            rows = list(rows)
            u, ids, wts, _, _ = blk.run(rows, mode)
            same = routing(name, rows, ids, wts)
            r = np.asarray(rows)[same]
            check(f"{tag} {name} update", parts_rel(u[same], a["u"][r], a["routed"][r], a["shared"][r]),
                  TOL, "row_parts_rel", ROW_TOL)
            if slots is not None:
                slots.append(ids.ravel())
            return u

        # Prefill over every row, and at lengths across tile and run edges.
        pre_slots = []
        full = compare(f"prefill {N}", range(N), PREFILL, pre_slots)
        sc_gpu = dev.read(blk.s.sc, np.uint16, N * blk.D).astype(np.int32)
        sc_ref = (a["sc"].astype(np.float32).view(np.uint32) >> 16).astype(np.int32).ravel()
        note(f"{tag} BF16 reader output against the oracle's rounding (not gated)",
             elements_differing=int((sc_gpu != sc_ref).sum()), elements=int(sc_ref.size),
             max_ulps=int(np.abs(sc_gpu - sc_ref).max()))
        for T in (1, 9, 16, 17, 100):
            compare(f"prefill {T}", range(T), PREFILL)
        # Decode one row a dispatch, then 4- and 8-row batches.
        dec_slots, dec, dec_s = [], [], []
        for t in range(N):
            u, ids, wts, sec, _ = blk.run([t], DECODE)
            dec.append(u[0])
            dec_slots.append(ids.ravel())
            dec_s.append(sec)
        dec = np.stack(dec)
        ids_dec = np.concatenate(dec_slots).reshape(N, K)
        same = (np.sort(ids_dec.astype(np.int64), 1) == ref_sets).all(1)
        bad = np.flatnonzero(~same)
        gate(f"{tag} decode 1x{N} routing", bool((a["margin"][bad] < TIE_MARGIN).all()),
             differing=int(bad.size), differing_margins=[float(f"{m:.3g}") for m in a["margin"][bad][:8]])
        check(f"{tag} decode 1x{N} update",
              parts_rel(dec[same], a["u"][same], a["routed"][same], a["shared"][same]), TOL, "row_parts_rel", ROW_TOL)
        for B in (4, 8):
            compare(f"decode {B} rows at 40", range(40, 40 + B), DECODE)
        note(f"{tag} decode vs prefill (not gated)", **{k: round(v, 7) for k, v in rel(dec, full).items()})
        note(f"{tag} gap to checkpoint weights (not gated)",
             **{k: round(v, 5) for k, v in rel(full, a["u_ref"]).items()})

        # Coverage: slots at each width, and the per-expert histogram.
        for name, sl in (("prefill", pre_slots[0]), ("decode", np.concatenate(dec_slots))):
            by = np.bincount(bits[sl], minlength=5)[2:5]
            hist = np.bincount(sl, minlength=meta["experts"])
            gate(f"{tag} {name} slots at 2/3/4 bits", (by > 0).all(), slots=by.tolist(),
                 experts_used=int((hist > 0).sum()), max_rows_one_expert=int(hist.max()))
        # Forced routing: one row repeated, so its experts take several 64-row runs.
        for R in (100, 200):
            r0 = int(np.flatnonzero(same)[3])
            u, ids, _, _, _ = blk.run([r0] * R, PREFILL)
            hist = np.bincount(ids.ravel(), minlength=meta["experts"])
            identical = bool((u == u[0]).all())
            ok = identical and hist.max() == R and rel(u[:1], a["u"][r0:r0 + 1])["max_rel"] <= TOL
            gate(f"{tag} forced routing {R} x row {r0}", ok, rows_per_expert=int(hist.max()),
                 runs_per_expert=-(-R // 64), all_rows_bit_equal=identical,
                 max_rel=round(rel(u[:1], a["u"][r0:r0 + 1])["max_rel"], 7))

        # Negative control 1: router bias dropped.
        w_nb = Weights.from_buffer_copy(blk.w)
        w_nb.router_bias = dev.buffer(np.zeros(meta["experts"], np.float32))
        u, ids, _, _, _ = blk.run(list(range(N)), PREFILL, w_nb)
        moved = float((np.sort(ids.astype(np.int64), 1) != ref_sets).any(1).mean())
        agrees_nb = float((np.sort(ids.astype(np.int64), 1) == np.sort(a["ids_nobias"], 1)).all(1).mean())
        miss = rel(u, a["u"])["max_rel"]
        routed = bf16_float(dev.read(blk.s.routed, np.uint16, N * blk.D)).reshape(N, blk.D)
        miss_routed = rel(routed, a["routed"])["max_rel"]
        check(f"{tag} router bias dropped against the oracle without bias",
              parts_rel(u, a["u_nobias"], a["u_nobias"] - a["shared"], a["shared"]), TOL, "row_parts_rel", ROW_TOL)
        # The shared expert is unchanged and the routed weights still sum to
        # routed_scale, so the update moves less than the selections: gate on the
        # selections moving and the update failing the check the real path passes.
        gate(f"{tag} negative control: router bias dropped",
             moved > 0.5 and agrees_nb > 0.9 and miss > TOL,
             rows_moved=round(moved, 3), agrees_with_oracle_without_bias=round(agrees_nb, 3),
             max_rel=round(miss, 4), routed_max_rel=round(miss_routed, 4), must_exceed=TOL)
        # Negative control 2: 3-bit experts in the split layout.
        bad_codes = blk.codes.copy()
        L, H = meta["latent"], meta["hidden"]
        for e in np.flatnonzero(bits == 3):
            rec = a["table"][e]
            for off, r_, c_ in ((rec[1], H, L), (rec[3], L, H)):
                n = r_ * c_ * 3 // 32
                bad_codes[off:off + n] = split3(blk.codes[off:off + n].reshape(r_, c_ * 3 // 32), c_).ravel()
        w_split = Weights.from_buffer_copy(blk.w)
        w_split.codes = dev.buffer(bad_codes)
        del bad_codes
        u_p, _, _, _, _ = blk.run(list(range(N)), PREFILL, w_split)
        u_d, _, _, _, _ = blk.run(list(range(8)), DECODE, w_split)
        mp, md = rel(u_p, a["u"])["max_rel"], rel(u_d, a["u"][:8])["max_rel"]
        gate(f"{tag} negative control: 3-bit split layout", min(mp, md) > NEG_MARGIN * TOL,
             prefill_max_rel=round(mp, 4), decode_max_rel=round(md, 4),
             must_exceed=NEG_MARGIN * TOL)

        # Timing (not gated): one command buffer per dispatch of the whole block
        # (submission included), and the block or its routed-expert ops replayed
        # back to back in one command buffer (GPU time per copy, best of three;
        # the same rows each copy, so the same experts stay warm in decode).
        def timing(rows, mode, copies):
            n = len(rows)
            dev.write(blk.s_in, a["s_in"][rows])
            dev.write(blk.s_mid, a["s_mid"][rows])
            ops = 13 if mode == DECODE else 15
            experts = (5, 8) if mode == DECODE else (5, 10)
            single = min(blk.run(rows, mode)[3] for _ in range(5))
            block = min(dev.replay(blk.emit(n, mode), 0, ops, copies) for _ in range(3))
            exp = min(dev.replay(blk.emit(n, mode), *experts, copies) for _ in range(3))
            return {"submit_ms": round(single * 1e3, 3), "block_ms": round(block * 1e3, 3),
                    "experts_ms": round(exp * 1e3, 3)}
        t = {f"decode_{n}": timing(list(range(n)), DECODE, 32) for n in (1, 4)}
        t.update({f"prefill_{n}": timing(list(range(n)), PREFILL, 4) for n in (160, N)})
        used = np.unique(pre_slots[0])
        moved = sum(8 * int(meta["hidden"]) * int(meta["latent"]) * int(bits[e]) // 32 +
                    4 * 2 * int(meta["hidden"]) * int(meta["latent"]) // 128 for e in used)
        note(f"{tag} timing (not gated)", **t,
             decode_each_row_submit_ms_median=round(float(np.median(dec_s)) * 1e3, 3),
             prefill_expert_bytes_once=moved)

    if failures:
        print(f"nemochonk MoE: {len(failures)} failures: {failures}")
        return 1
    print(f"nemochonk MoE: {len(meta['blocks'])} blocks pass (update tol {TOL} max |diff| / max |oracle|,"
          f" routing differences only at oracle key margins under {TIE_MARGIN})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
