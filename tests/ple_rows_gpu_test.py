"""Check the kernels that unpack GGUF's n-gram rows on the GPU.

Usage: python tests/ple_rows_gpu_test.py [--host build/stage_device.dylib]
       [--metallib build/stages.metallib]

Every value must be the BF16 nearest to the exact one, and nothing may be
written past the last row.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
from native_stages import Device  # noqa: E402

HEADS, VALUES, GUARD = 16, 128, 0x5A5A


def to_bf16(values):
    """Round to the nearest BF16, ties to even."""
    raw = np.asarray(values, np.float32).view(np.uint32)
    return ((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def q8_0(rng, rows):
    """Blocks of an FP16 scale and 32 signed bytes, and their values."""
    scales = np.exp(rng.uniform(-9, 0, (rows * 4, 1))).astype(np.float16)
    codes = rng.integers(-128, 128, (rows * 4, 32), np.int8)
    packed = np.concatenate([scales.view(np.uint8), codes.view(np.uint8)], axis=1)
    return packed, to_bf16(scales.astype(np.float32) * codes)


def bf16(rng, rows):
    values = to_bf16(rng.normal(0, 0.25, (rows, VALUES)))
    return values, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    parser.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    args = parser.parse_args()
    rng = np.random.default_rng(1225)
    device = Device(args.host, args.metallib)
    checks = []
    for name, make in (("ple_rows_q8_0", q8_0), ("ple_rows_bf16", bf16)):
        for tokens in (1, 3, 8, 65, 512):
            packed, expected = make(rng, tokens * HEADS)
            count = tokens * HEADS * VALUES
            out = device.upload(np.full(count + 64, GUARD, np.uint16))
            device.op(name, [device.upload(packed), out], [tokens], (count // 128, 1, 1), 128)
            checks.append((name, tokens, out, count, expected.reshape(-1)))
    device.run()
    for name, tokens, out, count, expected in checks:
        got = device.read(out, (count + 64,), np.uint16)
        assert (got[count:] == GUARD).all(), f"{name} wrote past {tokens} tokens"
        np.testing.assert_array_equal(got[:count], expected, f"{name}, {tokens} tokens")
    device.close()
    print(f"GGUF n-gram rows: {len(checks)} cases match")


if __name__ == "__main__":
    main()
