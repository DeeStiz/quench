"""Metal sparse attention (src/nemochonk_attn.*) against Quench's Python oracle.

Usage: python -I tests/nemochonk_attn_test.py FIXTURE_DIR build/stage_device.dylib build/stages.metallib

FIXTURE_DIR comes from tools/nemochonk_attn_fixture.py (make nemochonk-attn-fixture,
CPU only): the first NemoChonk attention block with q4g64/q8g64 weights, its
BF16 input on 4,100 IDs of real text and the oracle's outputs, caches,
indexer scores and selections with the same dequantised weights and FP8
indexer keys. The oracle is tools/nemochonk_reference.py, Quench's own float32
PyTorch reading of the model, not Mistral's implementation.

Checks (max |Metal - oracle| / max |oracle| unless stated):
- prefill from position 0 at 1, 2, 7, 64, 513, 2,048, 2,049, 2,100 and 4,100
  rows: the output, and the rows past 2,048 on their own; K, V and the FP8
  indexer-key cache after 4,100 rows;
- indexer scores of every row past 2,048 against every key;
- selection: every key where Metal and the oracle disagree must sit within a
  stated margin of the row's cutoff score;
- attention fed the oracle's own selection (the kernel without the indexer);
- the dense path (q35_attention) and nca_attend's dense rows give the same
  bits; a prefill split 2,000 + 100 + 2,000 rows gives the single dispatch's
  bits; decode from 2,040 to 4,100 one row a step gives the prefill's bits;
- rollback for MTP verify, at 1,000 and at 2,046 (straddling 2,048): a
  four-row verify batch whose last two drafts are wrong, accept two, decode
  on; the rows and caches must equal the uninterrupted run bit for bit. The
  caches past the live length hold NaN throughout, so any read past
  pos0 + row shows;
- nca_select against a stable top-k of the very scores it read (every
  sparse row of both cases, selection slots pre-filled with a sentinel), and
  alone on synthetic rows: ties across the cutoff, all equal, a negative
  cutoff, signed zeros, and 131,072 keys;
- top-k 64 on the first 320 rows (most rows drop most keys): scores and
  selection; the output of prefill and decode on the rows whose selection
  agrees with the oracle's, and with the oracle's selection fed in (one
  near-tie swap among 64 keys moves a row past the tolerance, so all rows
  together are reported, not gated);
- negative controls: the oracle with the query heads read dim-major, and
  with the indexer query heads read dim-major (top-k 64), must fail the
  output tolerance by a wide margin; the dense oracle (no top-k) must fail it
  on the rows past 2,048, so the test can see the selection at all.
Drives the emit helpers through ctypes (numpy only).
"""
import ctypes as ct
import json
from pathlib import Path
import sys
import time

import numpy as np

U32 = ct.c_uint32

# The kernels see the same BF16 input and dequantised weights as the oracle.
# What differs is the BF16 rounding of q, k, v, the indexer projections and
# the attention output between kernels, against the oracle's float32, and the
# FP8 rounding of indexer keys computed from those BF16 values: an FP8 step is
# 6-12%, so a key element whose LayerNorm input moved by one BF16 bit can land
# one code away (2.2% of the elements here). The fixture's CPU emulation of
# that rounding puts the scores 2.6% from the oracle (0.6% with the oracle's
# own keys), so the score tolerance is 4%, and a selection disagreement is a
# key within that distance of the row's cutoff.
TOL_OUT = 1e-2
TOL_CACHE = 1e-2    # K and V (BF16 projections against float32)
TOL_SCORE = 4e-2    # indexer scores, max |diff| / max |oracle score| per call
SEL_MARGIN = TOL_SCORE  # disagreements allowed within this of the cutoff (same scale)
SEL_AGREE = 0.97    # share of the oracle's selected keys Metal also selects
KEY_EQUAL = 0.97    # share of FP8 indexer-key values equal to the oracle's
NEG_MARGIN = 10.0   # a layout control must exceed TOL_OUT by this factor
SELECTION_FLOOR = 2.0  # the dense oracle must exceed TOL_OUT by this factor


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
    _fields_ = [(n, U32) for n in ("heads", "head_dim", "kv_heads", "index_heads", "index_dim",
                                   "topk", "dim")] + [("eps", ct.c_float)]


class Matrix(ct.Structure):
    _fields_ = [("weight", U32), ("scales", U32), ("biases", U32), ("bits", U32), ("group", U32)]


class Weights(ct.Structure):
    _fields_ = [(n, Matrix) for n in ("wq", "wk", "wv", "wo", "iq", "ik", "iw")] + \
               [(n, U32) for n in ("q_norm_w", "q_norm_b", "k_norm_w", "k_norm_b",
                                  "wk_row", "wv_row")]


class Scratch(ct.Structure):
    _fields_ = [(n, U32) for n in ("q", "ik", "xn", "iq", "iw", "scores", "sel", "attn")]


class Cache(ct.Structure):
    _fields_ = [(n, U32) for n in ("k", "v", "ik", "iks", "cap")]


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
        lib.nca_emit_block.argtypes = [ct.c_void_p, P(Dims), P(Weights), P(Scratch), P(Cache),
                                       U32, U32, U32, U32]
        lib.nca_emit_attend.argtypes = [ct.c_void_p, P(Dims), P(Weights), P(Scratch), P(Cache),
                                        U32, U32, U32]
        assert lib.nca_ops_register() == 0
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

    def write(self, h, data, offset=0):
        data = np.ascontiguousarray(data)
        assert offset + data.nbytes <= self.sizes[h]
        ct.memmove(self.lib.stage_data(h) + offset, data.ctypes.data, data.nbytes)

    def fill(self, h, byte):
        ct.memset(self.lib.stage_data(h), byte, self.sizes[h])

    def read(self, h, dtype, count=None):
        n = self.sizes[h] // np.dtype(dtype).itemsize if count is None else count
        return np.ctypeslib.as_array(ct.cast(self.lib.stage_data(h), ct.POINTER(
            np.ctypeslib.as_ctypes_type(dtype))), shape=(n,)).copy()

    def run(self, emit):
        self.graph.count = 0
        self.graph.failed = 0
        assert emit(ct.byref(self.graph)) == 0 and not self.graph.failed, self.error.value
        kernels = []
        for i in range(self.graph.count):
            o = self.ops[i]
            sig = self.lib.qd_lookup(o.kernel)
            assert sig, o.kernel
            kernels.append(o.kernel.decode())
            mask = ((1 << o.count) - 1) & ~sig.contents.writes
            assert self.lib.stage_op_with_read_mask(o.kernel, o.buffers, o.count, o.params,
                                                    o.groups[0], o.groups[1], o.groups[2],
                                                    o.width, mask) == 0, o.kernel
        seconds = self.lib.stage_run_range(0, self.graph.count)
        self.lib.stage_truncate_ops(0)
        assert seconds >= 0, "Metal dispatch failed"
        self.kernels = kernels
        return seconds


def bf16_float(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def fp8_float(codes):
    c = codes.astype(np.int64)
    e, m = (c >> 3) & 15, c & 7
    v = np.where(e > 0, (1 + m / 8.0) * np.exp2(e - 7.0), m * 2.0 ** -9)
    return np.where(c & 128, -v, v)


def rel(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    top = float(np.abs(ref).max())
    return {"max_rel": float(np.abs(got - ref).max() / top),
            "rms_rel": float(np.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean())),
            "max_ref": top}


class Block:
    def __init__(self, dev, meta, a, cap):
        self.dev, self.meta, self.a = dev, meta, a
        self.D, self.N, self.cap = meta["dim"], len(meta["ids"]), cap
        self.hd = meta["head_dim"]
        w = {}
        for name in ("wq", "wk", "wv", "wo", "iq", "ik", "iw"):
            codes = a[f"{name}.codes"]
            bits = 32 * codes.shape[1] // a[f"{name}.scales"].shape[1] // 64
            w[name] = Matrix(dev.buffer(codes), dev.buffer(a[f"{name}.scales"]),
                             dev.buffer(a[f"{name}.biases"]), bits, 64)
        self.w = Weights(**w, q_norm_w=dev.buffer(a["q_input_norm.w"]),
                         q_norm_b=dev.buffer(a["q_input_norm.b"]),
                         k_norm_w=dev.buffer(a["k_norm.w"]), k_norm_b=dev.buffer(a["k_norm.b"]))
        H, Hi, Di = meta["heads"], meta["index_heads"], meta["index_dim"]
        R = self.N
        self.s = Scratch(dev.buffer(nbytes=R * H * self.hd * 2), dev.buffer(nbytes=R * Di * 2),
                         dev.buffer(nbytes=R * self.D * 2), dev.buffer(nbytes=R * Hi * Di * 2),
                         dev.buffer(nbytes=R * Hi * 2), dev.buffer(nbytes=min(R * cap * 4, 128 << 20)),
                         dev.buffer(nbytes=R * meta["topk"] * 4),
                         dev.buffer(nbytes=R * H * self.hd * 2))
        self.c = Cache(dev.buffer(nbytes=cap * self.hd * 2), dev.buffer(nbytes=cap * self.hd * 2),
                       dev.buffer(nbytes=cap * Di), dev.buffer(nbytes=cap * 4), cap)
        self.x = dev.buffer(nbytes=R * self.D * 2)
        self.out = dev.buffer(nbytes=R * self.D * 2)
        self.xbits = a["x"]

    def dims(self, topk):
        m = self.meta
        return Dims(m["heads"], m["head_dim"], 1, m["index_heads"], m["index_dim"], topk, m["dim"],
                    m["eps"])

    def poison(self):
        """NaN everywhere in the caches: BF16 0xffff, FP8 0xff, F32 0xffffffff."""
        for h in (self.c.k, self.c.v, self.c.ik, self.c.iks):
            self.dev.fill(h, 0xFF)

    def step(self, pos0, count, topk, xbits=None):
        xb = self.xbits[pos0:pos0 + count] if xbits is None else xbits
        self.dev.write(self.x, xb)
        L, P, d = self.dev.lib, ct.byref, self.dims(topk)
        self.seconds = self.dev.run(lambda g: L.nca_emit_block(g, P(d), P(self.w), P(self.s),
                                                               P(self.c), self.x, self.out, pos0,
                                                               count))
        return self.dev.read(self.out, np.uint16, count * self.D).reshape(count, self.D)

    def attend(self, pos0, count, topk):
        L, P, d = self.dev.lib, ct.byref, self.dims(topk)
        self.dev.run(lambda g: L.nca_emit_attend(g, P(d), P(self.w), P(self.s), P(self.c),
                                                 self.out, pos0, count))
        return self.dev.read(self.out, np.uint16, count * self.D).reshape(count, self.D)

    def caches(self, n):
        hd = self.hd
        return {"K": self.dev.read(self.c.k, np.uint16, n * hd).reshape(n, hd),
                "V": self.dev.read(self.c.v, np.uint16, n * hd).reshape(n, hd),
                "IK": self.dev.read(self.c.ik, np.uint8, n * 128).reshape(n, 128),
                "IKS": self.dev.read(self.c.iks, np.float32, n)}

    def scores(self, rows, keys):
        return self.dev.read(self.s.scores, np.float32, rows * keys).reshape(rows, keys)

    def selection(self, rows, topk):
        return self.dev.read(self.s.sel, np.uint32, rows * topk).reshape(rows, topk)


def selection_check(gpu_sel, ref_sel, ref_scores, topk):
    """Disagreements and the largest distance of a disagreeing key from the
    row's cutoff, over max |score| of the rows."""
    top = float(np.abs(ref_scores[np.isfinite(ref_scores)]).max())
    rows_diff, keys_diff, worst = 0, 0, 0.0
    for r in range(ref_sel.shape[0]):
        a, b = np.asarray(gpu_sel[r], np.int64), np.asarray(ref_sel[r], np.int64)
        if np.array_equal(np.sort(a), b):
            continue
        rows_diff += 1
        sc = ref_scores[r]
        cutoff = np.sort(sc)[::-1][topk - 1]
        odd = np.setxor1d(a, b)
        keys_diff += len(odd)
        worst = max(worst, float(np.abs(sc[odd] - cutoff).max() / top))
    sorted_ok = all(np.all(np.diff(np.asarray(s, np.int64)) > 0) for s in gpu_sel)
    return {"rows": ref_sel.shape[0], "rows_differing": rows_diff, "keys_differing": keys_diff,
            "agree": 1.0 - keys_diff / 2.0 / ref_sel.size, "worst_margin": worst,
            "ascending": bool(sorted_ok)}


def select_exact(scores, sel, first, topk):
    """nca_select against its own input: for each row t >= first (t + 1 keys),
    the topk greatest scores, ties to the lower position, ascending. Returns
    (rows that differ, rows with a tie at the cutoff)."""
    bad = ties = 0
    for r in range(sel.shape[0]):
        s = scores[r, :first + r + 1].astype(np.float64)
        order = np.argsort(-s, kind="stable")
        want = np.sort(order[:topk])
        bad += int(not np.array_equal(np.asarray(sel[r], np.int64), want))
        ties += int(s[order[topk - 1]] == s[order[topk]])
    return bad, ties


def same_rows(gpu_sel, ref_sel):
    """Rows (from the first sparse row) whose selections agree."""
    return np.array([np.array_equal(np.asarray(a, np.int64), np.asarray(b, np.int64))
                     for a, b in zip(gpu_sel, ref_sel)])


def attention_shapes(dev):
    """Exact cases for both the checkpoint shapes and the general loops."""
    def bf(x):
        return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)

    def dispatch(name, values, output, params, groups):
        buffers = [dev.buffer(x) for x in values] + [dev.buffer(nbytes=output.nbytes)]
        dev.fill(buffers[-1], 0xff)
        assert dev.lib.stage_op_with_read_mask(name, (U32 * 15)(*buffers), 5, (U32 * 8)(*params),
                                               *groups, 1, 256, 0xf) == 0
        assert dev.lib.stage_run_range(0, 1) >= 0
        dev.lib.stage_truncate_ops(0)
        got = dev.read(buffers[-1], output.dtype).reshape(output.shape)
        np.testing.assert_array_equal(got, output, err_msg=name.decode())

    # Four real keys on the first row, five on the second. Each query
    # contributes only its last component. E4M3 0x38 decodes to 1.
    one = 0x3f800000
    for heads in (1, 4, 8):
        q = np.zeros((2, heads, 128), np.float32)
        q[:, :, -1] = np.arange(1, heads + 1)
        weights = np.ones((2, heads), np.float32)
        weights[1, -1] = -1
        scales = np.arange(1, 6, dtype=np.float32)
        scores = (q[:, :, -1] * weights).sum(axis=1)[:, None] * scales
        scores[0, 4] = -np.inf
        dispatch(b"nca_index_score", [bf(q), bf(weights), np.full((5, 128), 0x38, np.uint8), scales],
                 scores, [3, 2, 5, heads, one, heads], (1, 2))

    # Equal logits give an exact mean. The first row ignores the forged
    # selection and the second skips position 2. V varies by lane.
    for width in (32, 96, 256):
        v = np.arange(width) % 32 + 4 * np.arange(5)[:, None]
        sel = np.array([[4, 4, 4, 4], [0, 1, 3, 4]], np.uint32)
        out = np.stack((v[:4].mean(axis=0), v[sel[1]].mean(axis=0)))
        dispatch(b"nca_attend", [bf(np.zeros((2, 2, width))), bf(np.zeros_like(v)), bf(v), sel],
                 bf(np.repeat(out[:, None, :], 2, axis=1)), [3, 2, 2, width, one, 4], (2, 2))


def main():
    root = Path(sys.argv[1])
    if not (root / "meta.json").exists():
        sys.exit(f"{root}/meta.json missing: run make nemochonk-attn-fixture first (CPU)")
    meta = json.loads((root / "meta.json").read_text())
    a = dict(np.load(root / "block.npz"))
    dev = Device(sys.argv[2], sys.argv[3])
    attention_shapes(dev)
    N, TOPK = len(meta["ids"]), meta["topk"]
    S, SK = meta["small_rows"], meta["small_topk"]
    blk = Block(dev, meta, a, N + 8)
    U = a["u.main"]
    failures, report = [], []

    def note(case, ok, **info):
        report.append({"case": case, **info, "pass": bool(ok)})
        if not ok:
            failures.append(case)

    def check(case, stats, tol):
        note(case, stats["max_rel"] <= tol, **{k: round(v, 7) for k, v in stats.items()}, tol=tol)

    # Unwritten selection slots read as cap - 1, a NaN-poisoned cache row.
    sentinel = np.full(blk.dev.sizes[blk.s.sel] // 4, blk.cap - 1, np.uint32)

    def prefill(T, topk=TOPK):
        blk.poison()
        dev.write(blk.s.sel, sentinel)
        return blk.step(0, T, topk)

    # 1. Prefill at each length, then the caches after the longest.
    outs = {}
    for T in (1, 2, 7, 64, 513, 2048, 2049, 2100, N):
        out = prefill(T)
        outs[T] = out
        path = "sparse" if T > TOPK else "dense"
        check(f"prefill {T} ({path}) out", rel(bf16_float(out), U[:T]), TOL_OUT)
        if T > TOPK:
            check(f"prefill {T} rows past {TOPK}", rel(bf16_float(out[TOPK:]), U[TOPK:T]), TOL_OUT)
    # The dense kernel and nca_attend's dense rows: the same bits.
    same = np.array_equal(outs[2048], outs[2049][:2048]) and np.array_equal(outs[2048], outs[N][:2048])
    note("q35_attention (2,048 rows) equals nca_attend dense rows (2,049 and 4,100)", same)
    full = outs[N]
    ca = blk.caches(N)
    check("K cache", rel(bf16_float(ca["K"]), a["K"]), TOL_CACHE)
    check("V cache", rel(bf16_float(ca["V"]), a["V"]), TOL_CACHE)
    # FP8 indexer keys. Every value that differs from the oracle's must be
    # one E4M3 step away at the larger magnitude, or (near zero, where the
    # LayerNorm's BF16 input moves a value by many fine steps) within 2^-10
    # of the position's largest key value.
    ik = fp8_float(ca["IK"]) * ca["IKS"][:, None]
    ref_ik = a["KI"].astype(np.float64)
    big = np.maximum(np.abs(ik), np.abs(ref_ik)) / ca["IKS"][:, None]
    ulp = np.where(big < 2.0 ** -6, 2.0 ** -9,
                   np.exp2(np.floor(np.log2(np.maximum(big, 1e-30)))) / 8) * ca["IKS"][:, None]
    rowmax = np.abs(ref_ik).max(1, keepdims=True)
    diff = np.abs(ik - ref_ik)
    within = (diff <= ulp * (1 + 1e-9)) | (diff <= rowmax * 2.0 ** -10)
    equal = float(np.mean(diff == 0))
    emu_equal = float(np.mean(ik == a["emu.KI"]))
    note("indexer key cache (FP8)", bool(within.all()) and equal >= KEY_EQUAL,
         values_equal=round(equal, 5), outside_bound=int((~within).sum()),
         one_step=int(((diff > 0) & (diff <= ulp * (1 + 1e-9))).sum()),
         max_rel=round(rel(ik, ref_ik)["max_rel"], 5), min_equal=KEY_EQUAL,
         equal_to_cpu_emulation=round(emu_equal, 6))

    # 2. Scores and selection of the 4,100-row prefill (rows past 2,048).
    sc = blk.scores(N, N)[TOPK:]
    ref_sc = a["scores.main"]
    fin = np.isfinite(ref_sc)
    note("scores past the causal edge are -inf", bool(np.all(np.isneginf(sc[~fin]))))
    check("indexer scores, rows past 2,048", rel(sc[fin], ref_sc[fin]), TOL_SCORE)
    e = rel(sc[fin], a["emu.scores.main"][fin])
    report.append({"case": "indexer scores against the CPU emulation of their rounding (not gated)",
                   **{k: round(v, 7) for k, v in e.items()}})
    gsel = blk.selection(N, TOPK)[TOPK:]
    s = selection_check(gsel, a["sel.main"], ref_sc, TOPK)
    note("selection top-2,048, rows past 2,048",
         s["worst_margin"] <= SEL_MARGIN and s["ascending"] and s["agree"] >= SEL_AGREE,
         **s, margin=SEL_MARGIN, min_agree=SEL_AGREE)
    bad, ties = select_exact(sc, gsel, TOPK, TOPK)
    note("nca_select equals a stable top-2,048 of its own scores", bad == 0, rows=len(gsel),
         rows_differing=bad, rows_tied_at_cutoff=ties)

    # 3. Attention fed the oracle's own selection.
    sel_ref = np.zeros((N, TOPK), np.uint32)
    sel_ref[TOPK:] = a["sel.main"]
    dev.write(blk.s.sel, sel_ref)
    fed = blk.attend(0, N, TOPK)
    check("attention over the oracle's selection", rel(bf16_float(fed), U), TOL_OUT)

    # 4. Prefill split across 2,048: the single dispatch's bits.
    blk.poison()
    parts = [blk.step(p, n, TOPK) for p, n in ((0, 2000), (2000, 100), (2100, N - 2100))]
    joined = np.concatenate(parts)
    note("prefill 2,000 + 100 + 2,000 equals one dispatch", np.array_equal(joined, full))
    check("prefill 2,000 + 100 + 2,000 out", rel(bf16_float(joined), U), TOL_OUT)

    # 5. Decode across 2,048, one row a step.
    T0 = 2040
    blk.poison()
    rows = [blk.step(0, T0, TOPK)]
    for t in range(T0, N):
        rows.append(blk.step(t, 1, TOPK))
    dec = np.concatenate(rows)
    check(f"decode {T0}..{N} out", rel(bf16_float(dec[T0:]), U[T0:]), TOL_OUT)
    note(f"decode {T0}..{N} equals the prefill", np.array_equal(dec, full))
    dca = blk.caches(N)
    note("decode caches equal the prefill's", all(np.array_equal(dca[k], ca[k]) for k in ca))

    # 6. Rollback: verify four rows (the last two drafts wrong), accept two,
    # decode on; compare with the uninterrupted prefill.
    rng = np.random.default_rng(0)
    for P in (1000, 2046):
        blk.poison()
        blk.step(0, P, TOPK)
        drafts = blk.xbits[P:P + 4].copy()
        drafts[2:] = blk.xbits[rng.integers(0, N, 2)]
        batch = blk.step(P, 4, TOPK, drafts)
        ok_batch = np.array_equal(batch[:2], full[P:P + 2])
        cont = np.concatenate([blk.step(t, 1, TOPK) for t in range(P + 2, P + 12)])
        ok_cont = np.array_equal(cont, full[P + 2:P + 12])
        cc = blk.caches(P + 12)
        ok_cache = all(np.array_equal(cc[k], ca[k][:P + 12]) for k in cc)
        note(f"rollback at {P} (verify 4, accept 2, decode 10)", ok_batch and ok_cont and ok_cache,
             accepted_rows_equal=bool(ok_batch), continuation_equal=bool(ok_cont),
             caches_equal=bool(ok_cache))

    # 7. Top-k 64 on the first 320 rows.
    # With 64 keys a row, one near-tie swap moves the output by more than
    # the tolerance, so the output is gated on the rows whose selection
    # agrees and with the oracle's selection fed in; all rows are reported.
    Us = a["u.small"]
    out_s = prefill(S, SK)
    sc_s = blk.scores(S, S)[SK:]
    ref_s = a["scores.small"]
    fin = np.isfinite(ref_s)
    check("top-64 indexer scores", rel(sc_s[fin], ref_s[fin]), TOL_SCORE)
    gsel_s = blk.selection(S, SK)[SK:]
    s = selection_check(gsel_s, a["sel.small"], ref_s, SK)
    note("top-64 selection", s["worst_margin"] <= SEL_MARGIN and s["ascending"] and
         s["agree"] >= SEL_AGREE, **s, margin=SEL_MARGIN, min_agree=SEL_AGREE)
    bad, ties = select_exact(sc_s, gsel_s, SK, SK)
    note("nca_select equals a stable top-64 of its own scores", bad == 0, rows=len(gsel_s),
         rows_differing=bad, rows_tied_at_cutoff=ties)
    agree = np.concatenate([np.ones(SK, bool), same_rows(gsel_s, a["sel.small"])])
    check(f"top-64 prefill {S}, {int(agree.sum())} rows with the oracle's selection",
          rel(bf16_float(out_s[agree]), Us[agree]), TOL_OUT)
    g = rel(bf16_float(out_s), Us)
    report.append({"case": f"top-64 prefill {S}, all rows (near-tie swaps; not gated)",
                   **{k: round(v, 7) for k, v in g.items()}})
    sel_ref = np.zeros((S, SK), np.uint32)
    sel_ref[SK:] = a["sel.small"]
    dev.write(blk.s.sel, sel_ref)
    check("top-64 attention over the oracle's selection",
          rel(bf16_float(blk.attend(0, S, SK)), Us), TOL_OUT)
    blk.poison()
    rows = [blk.step(0, 40, SK)] + [blk.step(t, 1, SK) for t in range(40, S)]
    dec_s = np.concatenate(rows)
    sub = agree.copy()
    sub[:40] = False
    check(f"top-64 decode 40..{S}, rows with the oracle's selection",
          rel(bf16_float(dec_s[sub]), Us[sub]), TOL_OUT)
    note("top-64 decode equals the prefill", np.array_equal(dec_s, out_s))

    # 8. nca_select alone on synthetic rows: ties across the cutoff, all
    # equal, a negative cutoff, signed zeros among negatives, and 131,072 keys.
    rng = np.random.default_rng(1)
    big = 131072
    sbuf = dev.buffer(nbytes=big * 4)
    obuf = dev.buffer(nbytes=2048 * 4)
    sig = dev.lib.qd_lookup(b"nca_select")
    rows_syn = {
        "ties across the cutoff (integers 0-9), 2,049 keys": rng.integers(0, 10, 2049).astype(np.float32),
        "all equal, 5,000 keys": np.full(5000, 0.25, np.float32),
        "negative cutoff with ties, 3,000 keys": -rng.integers(1, 50, 3000).astype(np.float32),
        "signed zeros among negatives, 2,500 keys":
            rng.choice(np.array([-0.0, 0.0, -1.0, -2.5, 3.0], np.float32), 2500, p=[.3, .3, .2, .1, .1]),
        "131,072 keys, 4,096 distinct values": rng.integers(-2048, 2048, big).astype(np.float32) / 64,
        "131,072 keys, continuous": rng.standard_normal(big).astype(np.float32),
    }
    for name, s in rows_syn.items():
        n = len(s)
        dev.write(sbuf, s)
        dev.write(obuf, np.full(2048, 0xFFFFFFFF, np.uint32))
        bufs = (U32 * 15)(sbuf, obuf)
        params = (U32 * 8)(n - 1, n, 2048)
        assert dev.lib.stage_op_with_read_mask(b"nca_select", bufs, 2, params, 1, 1, 1, 1024,
                                               1 & ~sig.contents.writes) == 0
        assert dev.lib.stage_run_range(0, 1) >= 0
        dev.lib.stage_truncate_ops(0)
        got = dev.read(obuf, np.uint32).astype(np.int64)
        want = np.sort(np.argsort(-s.astype(np.float64), kind="stable")[:2048])
        note(f"nca_select alone: {name}", np.array_equal(got, want))

    # A full-size key stride needs two score bands (512 rows and 16).
    # Seed the cache from real projected keys, including ties. Compare to
    # separate calls which each fit one band, with a different split point.
    cap, rows, split = 65536, 528, 256
    start = cap - rows
    big_block = Block(dev, dict(meta, ids=meta["ids"][:rows]), a, cap)
    indices = np.arange(start) % N
    for key, buf in (("K", big_block.c.k), ("V", big_block.c.v),
                     ("IK", big_block.c.ik), ("IKS", big_block.c.iks)):
        dev.write(buf, ca[key][indices])
    x = a["x"][:rows]
    whole = big_block.step(start, rows, TOPK, x)
    chosen = big_block.selection(rows, TOPK)
    parts, selections = [], []
    for begin, end in ((0, split), (split, rows)):
        dev.fill(big_block.s.sel, 0xff)
        parts.append(big_block.step(start + begin, end - begin, TOPK, x[begin:end]))
        selections.append(big_block.selection(end - begin, TOPK))
    note("two score bands match separate calls at 65,536 keys",
         np.array_equal(whole, np.vstack(parts)) and np.array_equal(chosen, np.vstack(selections)),
         rows=rows, selected=int(chosen.size))

    # 9. Controls.
    def control(case, got, ref, factor):
        r = rel(got, ref)["max_rel"]
        note(case, r > factor * TOL_OUT, max_rel=round(r, 5), must_exceed=factor * TOL_OUT)

    control("negative: query heads dim-major", bf16_float(full), a["u.neg_q"], NEG_MARGIN)
    control("negative: indexer heads dim-major (top-64, rows past 64)", bf16_float(out_s[SK:]),
            a["u.small_neg_index"][SK:], NEG_MARGIN)
    control("selection visible: dense oracle, rows past 2,048", bf16_float(full[TOPK:]),
            a["u.dense"][TOPK:], SELECTION_FLOOR)
    control("selection visible: dense oracle, top-64 rows past 64", bf16_float(out_s[SK:]),
            a["u.small_dense"][SK:], SELECTION_FLOOR)
    for name, key in (("float32 indexer keys", "u.f32keys"),
                      ("checkpoint weights, float32 input", "u.gap")):
        g = rel(bf16_float(full), a[key])
        report.append({"case": f"gap to the oracle with {name} (not gated)",
                       **{k: round(v, 5) for k, v in g.items()}})

    # 10. Timing (not gated).
    t = {}
    blk.poison()
    t["prefill_4100_ms"] = min((blk.step(0, N, TOPK), blk.seconds)[1] for _ in range(3)) * 1e3
    t["decode_at_1000_ms"] = min((blk.step(1000, 1, TOPK), blk.seconds)[1] for _ in range(5)) * 1e3
    t["decode_at_4099_ms"] = min((blk.step(N - 1, 1, TOPK), blk.seconds)[1] for _ in range(5)) * 1e3
    report.append({"case": "timing (not gated)", **{k: round(v, 3) for k, v in t.items()}})

    for r in report:
        print(json.dumps(r))
    if failures:
        print(f"nemochonk attention: {len(failures)} failures: {failures}")
        return 1
    print(f"nemochonk attention: all {len(report)} cases pass (out tol {TOL_OUT}, score tol"
          f" {TOL_SCORE}, max |diff| / max |oracle|)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
