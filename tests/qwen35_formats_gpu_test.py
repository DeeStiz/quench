"""The 5 and 6-bit Qwen3.5 kernels against the 8-bit ones (GPU, synthetic).

    python tests/qwen35_formats_gpu_test.py build/stage_device.dylib build/stages.metallib

An 8-bit matrix can hold the codes of a 5 or 6-bit one with the same scales and
biases. The weights are then equal, so every kernel must return the same bytes:
embedding rows, projections of one to many rows (also from a weight row onwards
and into part of a wider output), the matrix-unit prefill tiles and their GLU.
The row kernels are also held to the FP64 product of the weights rounded to
BF16, as they round them. Their error against the unrounded weights is printed.
tests/qwen35_ops_test.py, qwen35_rows_test.py and qwen35_prefill_test.py hold
the 8-bit kernels to references. Run inside the GPU guard.
"""
import ctypes as ct
import sys

import numpy as np

from qwen35_rows_test import U32, Device, Matrix, bf16, bf16_float

CANARY = 0x4E4E
ROWS = (1, 2, 7, 8, 9, 15, 16, 17, 64, 130)
# (K, N, group): MLP, attention and GatedDeltaNet projections, and small ones.
SHAPES = ((1024, 3584, 64), (3584, 1024, 64), (2560, 32, 64), (5120, 48, 64), (4096, 2560, 64),
          (64, 1, 64), (128, 5, 64), (192, 66, 64))


def pack(codes, bits):
    """MLX's layout: a little-endian bit stream along each row, in 32-bit words."""
    stream = ((codes[..., None] >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8)
    flat = np.packbits(stream.reshape(codes.shape[0], -1), axis=1, bitorder="little")
    return np.ascontiguousarray(flat).view(np.uint32)


def pair(dev, rng, n, k, bits, group):
    """The same weights in `bits` bits and in 8, then as they are and rounded to BF16."""
    codes = rng.integers(0, 1 << bits, (n, k), dtype=np.uint32)
    codes[0, :2] = 0, (1 << bits) - 1
    tables = [bf16(rng, n * k // group, 0.02) for _ in range(2)]
    s, b = (dev.buffer(t) for t in tables)
    exact = codes * np.repeat(bf16_float(tables[0]).astype(np.float64).reshape(n, -1), group, 1)
    exact += np.repeat(bf16_float(tables[1]).astype(np.float64).reshape(n, -1), group, 1)
    formats = [Matrix(dev.buffer(pack(codes, w)), s, b, w, group) for w in (bits, 8)]
    return formats, exact, bf16_float(to_bf16(exact)).astype(np.float64)


def to_bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class Check:
    def __init__(self, dev):
        self.dev, self.count, self.kernels = dev, 0, set()

    def same(self, name, emit, shape):
        """Both formats write the same bytes, and nothing around them."""
        results = []
        for which in range(2):
            y = self.dev.buffer(np.full(shape, CANARY, np.uint16))
            kernels, _ = self.dev.run(lambda g: emit(g, which, y))
            results.append(self.dev.read(y, np.uint16).reshape(shape))
            if not which:
                self.kernels.update(kernels)
        wrong = np.argwhere(results[0] != results[1])
        assert not len(wrong), f"{name}: {len(wrong)} values differ, first at {wrong[0]}"
        self.count += 1
        return results[0]


def main():
    dev = Device(sys.argv[1], sys.argv[2])
    L, rng, check = dev.lib, np.random.default_rng(1223), Check(dev)
    L.q35_matrix_embed.argtypes = [ct.c_void_p, U32, Matrix, U32, U32, U32]
    L.q35_matrix_embed.restype = None
    L.q35_matrix_staged.argtypes = [ct.c_void_p, U32, Matrix] + [U32] * 6
    L.q35_glu_staged.argtypes = [ct.c_void_p, U32, Matrix, Matrix] + [U32] * 4

    def ok(call, *args):
        assert call(*args) == 0

    worst = {}  # per width: largest error against rounded and unrounded weights
    for bits in (5, 6):
        for K, N, group in SHAPES:
            (w, up), exact, rounded = zip(*(pair(dev, rng, N, K, bits, group) for _ in range(2)))
            name = f"q{bits} {K}x{N}"
            xs = bf16(rng, (max(ROWS), K))
            want = bf16_float(xs).astype(np.float64) @ exact[0].T
            near = bf16_float(xs).astype(np.float64) @ rounded[0].T
            for M in ROWS:
                x = dev.buffer(xs[:M])
                got = check.same(f"{name} M={M} range",
                                 lambda g, i, y: L.q35_matrix_range(g, x, w[i], y, K, N, M, 0, N, 0),
                                 (M + 1, N))
                assert (got[M] == CANARY).all(), f"{name} M={M} wrote past the last row"
                error, plain = (np.abs(bf16_float(got[:M]) - to[:M]).max() / np.abs(to[:M]).max()
                                for to in (near, want))
                worst[bits] = np.maximum(worst.get(bits, 0), (error, plain))
                assert error < 2.0 ** -8, f"{name} M={M}: relative error {error}"
                for call in ("q35_matrix_rows", "q35_matrix_project"):
                    again = check.same(f"{name} M={M} {call}",
                                       lambda g, i, y: getattr(L, call)(g, x, w[i], y, K, N, M, 0, N, 0),
                                       (M + 1, N))
                    assert (again == got).all(), f"{name} M={M}: {call} and the row kernel differ"
                # The rows from w_row on, into columns 32 onwards of a wider output.
                skip, stride = N // 2, N + 40
                part = check.same(f"{name} M={M} part",
                                  lambda g, i, y: L.q35_matrix_project(g, x, w[i], y, K, N - skip, M, skip,
                                                                       stride, 32), (M + 1, stride))
                assert (part[:M, 32:32 + N - skip] == got[:M, skip:]).all(), f"{name} M={M} part"
                part[:M, 32:32 + N - skip] = CANARY
                assert (part == CANARY).all(), f"{name} M={M} part wrote outside its columns"
                if M < 16 or N % 64:
                    continue
                tile = check.same(f"{name} M={M} staged",
                                  lambda g, i, y: ok(L.q35_matrix_staged, g, x, w[i], y, K, N, M, stride, 32),
                                  (M + 1, stride))
                error = np.abs(bf16_float(tile[:M, 32:32 + N]) - want[:M]).max() / np.abs(want[:M]).max()
                assert error < 2.0 ** -7, f"{name} M={M} staged: relative error {error}"
                tile[:M, 32:32 + N] = CANARY
                assert (tile == CANARY).all(), f"{name} M={M} staged wrote outside its columns"
                glu = check.same(f"{name} M={M} glu",
                                 lambda g, i, y: ok(L.q35_glu_staged, g, x, w[i], up[i], y, K, N, M),
                                 (M + 1, N))
                assert (glu[M] == CANARY).all(), f"{name} M={M} glu wrote past the last row"
            if K % 256:
                continue
            ids = rng.integers(0, N, 37, dtype=np.uint32)
            ids[:3] = 0, N - 1, 0xFFFFFFFF  # the last is an image row, left alone
            handle = dev.buffer(ids)
            rows = check.same(f"{name} embedding",
                              lambda g, i, y: L.q35_matrix_embed(g, handle, w[i], y, K, len(ids)),
                              (len(ids) + 1, K))
            assert (rows[2] == CANARY).all() and (rows[-1] == CANARY).all()
            keep = np.arange(len(ids)) != 2
            off = np.abs(bf16_float(rows[:-1][keep]) - exact[0][ids[keep]])
            assert (off <= np.abs(exact[0][ids[keep]]) * 2.0 ** -8 + 1e-30).all(), name
    wide = {k for k in check.kernels if "_q5" in k or "_q6" in k}
    count = U32()
    L.q35_wide_table.restype = ct.POINTER(type(L.qd_lookup(b"q35_copy").contents))
    table = L.q35_wide_table(ct.byref(count))
    assert wide == {table[i].name.decode() for i in range(count.value)}, wide
    for bits, (error, plain) in worst.items():
        print(f"{bits}-bit row kernels: largest error {error:.6f} against BF16-rounded weights "
              f"(limit {2.0 ** -8:.6f}), {plain:.6f} against unrounded ones")
    print(f"Qwen3.5 5 and 6-bit kernels: {check.count} results equal the 8-bit ones ({len(wide)} kernels)")


if __name__ == "__main__":
    main()
