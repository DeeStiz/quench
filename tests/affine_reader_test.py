"""CPU check for tests/affine_oracle.py. Needs MLX and NumPy, no model."""
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from affine_oracle import weight_reader


def main():
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(60271)
    shape = 137, 512
    x = mx.array(rng.standard_normal(shape).astype(np.float32))
    tensors = {"fp.weight": x, "bf.weight": x.astype(mx.bfloat16)}
    expected = {name: value.astype(mx.float32) for name, value in tensors.items()}
    config = {"bits": 4}
    prefix = "language_model."
    for bits in (4, 5, 6, 8):
        name = f"q{bits}"
        if bits != 4:
            config[prefix + name] = {"bits": bits}
        packed = mx.quantize(tensors["bf.weight"], group_size=64, bits=bits)
        for leaf, data in zip(("weight", "scales", "biases"), packed, strict=True):
            tensors[f"{name}.{leaf}"] = data
        codes, scales, biases = packed
        expected[name + ".weight"] = mx.dequantize(
            codes, scales.astype(mx.float32), biases.astype(mx.float32), group_size=64, bits=bits)

    # A single reverse row can have a negative stride and still be contiguous.
    selections = (slice(None), slice(3, 128), slice(0, 40, 2), slice(None, None, -1),
                  slice(1, 0, -1), slice(1, 3, -1), np.array([1, 17, 5, 17, 19, 0, 136, -2]),
                  rng.integers(0, shape[0], 300), rng.integers(0, shape[0], (8, 9)))
    with TemporaryDirectory() as tmp:
        mx.save_safetensors(str(Path(tmp) / "model.safetensors"),
                            {prefix + name: t for name, t in tensors.items()})
        _, dense = weight_reader(tmp, config)
        for name, target in expected.items():
            all_rows = np.array(target)
            for rows in selections:
                want = all_rows[rows]
                got = np.array(dense(name, rows))
                assert got.dtype == np.float32 and got.shape == want.shape, name
                assert got.tobytes() == want.tobytes(), (name, rows)
    print(f"affine reader: {len(expected) * len(selections)} FP32 arrays matched")


if __name__ == "__main__":
    main()
