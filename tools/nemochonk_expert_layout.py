"""NemoChonk routed-expert layout spike (docs/nemochonk.md#expert-layout).

Tooling only, not the engine. Writes synthetic latent-MoE experts in the two
candidate layouts, computes a float64 numpy reference, and checks the Metal
harness (tools/nemochonk_expert_layout.m) against it.

    python -I tools/nemochonk_expert_layout.py gen DATA
    python -I tools/nemochonk_expert_layout.py check DATA OUT.bin BITS|ks33
    python -I tools/nemochonk_expert_layout.py selftest

Layout a is the converter tests' packing: one LSB-first bit stream per row in
little-endian uint32 words. Layout b differs only for 3-bit codes: each run of
32 codes is two words of 2-bit low fields (LSB-first stream) and one word of
high bits. Scales and biases are BF16, one per 128 codes, [rows, cols/128].
"""
import sys
from pathlib import Path

import numpy as np

E, HID, LAT, TOPK, GROUP = 512, 4096, 768, 10, 128
T = 52                     # verify tokens (spread and shared routings; see the harness)
KS33 = (5879, 7984, 473)   # q2g128a, q3g128c, q4g128c experts in KS-33m


def pack_stream(codes, bits):
    """(rows, cols) codes -> (rows, cols*bits/32) uint32, one LSB-first stream per row."""
    rows, cols = codes.shape
    c = codes.astype(np.uint64).reshape(rows, cols // 32, 32)
    words = np.zeros((rows, cols // 32, bits), np.uint64)
    for i in range(32):
        bit = i * bits
        k, sh = divmod(bit, 32)
        words[:, :, k] |= (c[:, :, i] << np.uint64(sh)) & np.uint64(0xFFFFFFFF)
        if sh + bits > 32:
            words[:, :, k + 1] |= c[:, :, i] >> np.uint64(32 - sh)
    return words.astype(np.uint32).reshape(rows, cols * bits // 32)


def pack_split3(codes):
    """3-bit codes -> per 32 codes: 2 words of low 2-bit fields, 1 word of high bits."""
    rows, cols = codes.shape
    c = codes.astype(np.uint32).reshape(rows, cols // 32, 32)
    lo = pack_stream((c & 3).reshape(rows, cols), 2).reshape(rows, cols // 32, 2)
    hi = np.zeros((rows, cols // 32, 1), np.uint32)
    for i in range(32):
        hi[:, :, 0] |= ((c[:, :, i] >> 2) & 1) << np.uint32(i)
    return np.concatenate([lo, hi], axis=2).reshape(rows, cols * 3 // 32)


def matrix_codes(rng, bits, rows, cols):
    return rng.integers(0, 1 << bits, (rows, cols), dtype=np.uint8)


def matrix_sb(rng, bits, rows, cols):
    """BF16 scale and bias (as uint16), [rows, cols/128] each."""
    n = (rows, cols // GROUP)
    scale = np.abs(rng.normal(0.02, 0.005, n)).astype(np.float32) / (1 << bits)
    bias = -scale * ((1 << bits) - 1) / 2 + rng.normal(0, 0.002, n).astype(np.float32)
    to_bf = lambda a: (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return to_bf(scale), to_bf(bias)


def expert(bits, e):
    """Codes and BF16 tables of expert e at a width, deterministic."""
    rng = np.random.default_rng([bits, e])
    up = matrix_codes(rng, bits, HID, LAT)
    down = matrix_codes(rng, bits, LAT, HID)
    up_sb = matrix_sb(rng, bits, HID, LAT)
    down_sb = matrix_sb(rng, bits, LAT, HID)
    return up, down, up_sb, down_sb


def bf(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant32(codes, sb):
    """float32 fma(code, scale, bias): code*scale is exact, so one rounding."""
    s = np.repeat(bf(sb[0]), GROUP, axis=1)
    b = np.repeat(bf(sb[1]), GROUP, axis=1)
    return (codes.astype(np.float32) * s + b).astype(np.float32)


def matrix_hash(w32):
    idx = np.arange(w32.size, dtype=np.uint64)
    mult = (idx * np.uint64(2654435761) + np.uint64(1)) & np.uint64(0xFFFFFFFF)
    return int((w32.ravel().view(np.uint32).astype(np.uint64) * mult).sum() & 0xFFFFFFFF)


def act(v):
    t = np.maximum(16.0 * np.tanh(v / 16.0), 0.0)
    return t * t


def gen(data):
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(33)
    # KS-33m's proportions over one layer's 512 experts, shuffled.
    counts = np.round(np.array(KS33) / sum(KS33) * E).astype(int)
    counts[1] += E - counts.sum()
    mix = np.repeat(np.array([2, 3, 4], np.uint8), counts)
    rng.shuffle(mix)
    (data / "mix_ks33.u8").write_bytes(mix.tobytes())
    x = rng.standard_normal((T, LAT)).astype(np.float32)
    (data / "x.f32").write_bytes(x.tobytes())
    files = {"q2": [2, None], "q3a": [3, None], "q3b": [3, None], "q4": [4, None]}
    outs = {k: open(data / f"{k}.codes", "wb") for k in files}
    sbs = {b: open(data / f"q{b}.sb", "wb") for b in (2, 3, 4)}
    ref = {b: np.zeros((T * TOPK, LAT)) for b in (2, 3, 4)}
    hashes = {b: np.zeros((E, 2), np.uint32) for b in (2, 3, 4)}
    for e in range(E):
        for b in (2, 3, 4):
            up, down, up_sb, down_sb = expert(b, e)
            for name in (["q3a", "q3b"] if b == 3 else [f"q{b}"]):
                pk = pack_split3 if name == "q3b" else (lambda c: pack_stream(c, b))
                outs[name].write(pk(up).tobytes())
                outs[name].write(pk(down).tobytes())
            for a in (*up_sb, *down_sb):
                sbs[b].write(a.tobytes())
            wu, wd = dequant32(up, up_sb), dequant32(down, down_sb)
            hashes[b][e] = (matrix_hash(wu), matrix_hash(wd))
            for s in range(e, T * TOPK, E):
                mid = act(wu.astype(np.float64) @ x[s // TOPK].astype(np.float64))
                ref[b][s] = wd.astype(np.float64) @ mid
        if e % 64 == 63:
            print(f"expert {e + 1}/{E}", flush=True)
    for f in (*outs.values(), *sbs.values()):
        f.close()
    for b in (2, 3, 4):
        np.save(data / f"ref_q{b}.npy", ref[b])
        np.save(data / f"hash_q{b}.npy", hashes[b])


def shared_reference(data, bits):
    """float64 outputs for the shared routing: token t -> experts 50j + t%4."""
    x = np.fromfile(data / "x.f32", np.float32).reshape(T, LAT).astype(np.float64)
    out = np.zeros((T * TOPK, LAT))
    for j in range(TOPK):
        for r in range(4):
            e = 50 * j + r
            up, down, up_sb, down_sb = expert(int(bits[e]), e)
            wu = dequant32(up, up_sb).astype(np.float64)
            wd = dequant32(down, down_sb).astype(np.float64)
            for t in range(r, T, 4):
                out[t * TOPK + j] = wd @ act(wu @ x[t])
    return out


def check(data, out, mix):
    raw = np.fromfile(out, np.uint8)
    hash_gpu = raw[:E * 8].view(np.uint32).reshape(E, 2)
    y = raw[E * 8:].view(np.float32).reshape(4, T * TOPK, LAT).astype(np.float64)
    bits = (np.frombuffer((data / "mix_ks33.u8").read_bytes(), np.uint8) if mix == "ks33"
            else np.full(E, int(mix), np.uint8))
    ref = {b: np.load(data / f"ref_q{b}.npy") for b in (2, 3, 4)}
    hashes = {b: np.load(data / f"hash_q{b}.npy") for b in (2, 3, 4)}
    want_hash = np.stack([hashes[b][e] for e, b in enumerate(bits)])
    spread = np.stack([ref[bits[s % E]][s] for s in range(T * TOPK)])
    shared = shared_reference(data, bits)
    bad = int((hash_gpu != want_hash).any(axis=1).sum())
    res = {"mix": mix, "experts": E, "hash_mismatch": bad}
    ok = bad == 0
    for k, (name, want) in enumerate((("spread_decode", spread), ("spread_prefill", spread),
                                      ("shared_decode", shared), ("shared_prefill", shared))):
        err = np.abs(y[k] - want).max()
        res[f"{name}_max_abs"] = float(err)
        res[f"{name}_max_rel"] = float(err / np.abs(want).max())
        ok &= res[f"{name}_max_rel"] < 1e-5
    print(res)
    return 0 if ok else 1


def selftest():
    """The stream packer against the converter tests' spec; split3 round-trips."""
    rng = np.random.default_rng(0)
    for bits in (2, 3, 4, 6, 8):
        cols = 128
        codes = rng.integers(0, 1 << bits, (3, cols), dtype=np.uint32)
        words = pack_stream(codes, bits)
        for r in range(3):
            stream = sum(int(c) << (i * bits) for i, c in enumerate(codes[r]))
            expect = [(stream >> (32 * k)) & 0xFFFFFFFF for k in range(cols * bits // 32)]
            assert words[r].tolist() == expect, bits
    codes = rng.integers(0, 8, (2, 128), dtype=np.uint32)
    w = pack_split3(codes).reshape(2, 4, 3)
    for r in range(2):
        for i in range(128):
            blk, j = divmod(i, 32)
            lo = (int(w[r, blk, j // 16]) >> (2 * (j % 16))) & 3
            hi = (int(w[r, blk, 2]) >> j) & 1
            assert lo | hi << 2 == codes[r, i]
    print("selftest ok")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen(Path(sys.argv[2]))
    elif cmd == "check":
        sys.exit(check(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]))
    elif cmd == "selftest":
        sys.exit(selftest())
    else:
        sys.exit(__doc__)
