"""Top-k IDs and weights for shared routers. Run with qwen35_gpu_guard.sh."""
from pathlib import Path

import numpy as np

from matrix_kernels_test import from_bf16, open_library, to_bf16


def check(d, experts, k, softmax):
    rng = np.random.default_rng(9)
    rows, scale = 37, np.float32(1.75)
    x = rng.normal(size=(rows, experts))
    x[0] = 0  # exact ties
    x[1, ::16] = 4
    if softmax:
        x[2] += 1024  # a direct exp would overflow
        x[3] -= 1024
    bits = to_bf16(x)
    scores = from_bf16(bits).astype(np.float64)
    inputs = [d.upload(bits)]
    if softmax:
        rank = scores
        op, width = "expert_route_softmax", 32
    else:
        bias = np.arange(experts, dtype=np.float32) / 4096
        inputs.append(d.upload(bias))
        scores = 1 / (1 + np.exp(-scores))
        rank = scores + bias
        op, width = "expert_route", 256
    expected = np.argsort(-rank, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(scores, expected, axis=1)
    if softmax:
        selected = np.exp(selected - selected[:, :1])
    want = scale * selected / selected.sum(axis=1, keepdims=True)

    shape = (rows + 1, k)
    ids = d.upload(np.full(shape, 0xffffffff, np.uint32))
    weights = d.upload(np.full(shape, -1, np.float32))
    d.op(op, [*inputs, ids, weights], [experts, k, scale.view(np.uint32)], (1, rows, 1), width)
    d.run()
    got_ids, got = d.read(ids, shape, np.uint32), d.read(weights, shape, np.float32)
    assert (got_ids[-1] == 0xffffffff).all() and (got[-1] == -1).all()
    np.testing.assert_array_equal(got_ids[:-1], expected)
    np.testing.assert_allclose(got[:-1], want, atol=1e-7, rtol=2e-6)
    print(op, experts, k, "ok")


if __name__ == "__main__":
    build = Path(__file__).resolve().parents[1] / "build"
    device, _ = open_library(build / "stage_device.dylib", build / "stages.metallib")
    try:
        for experts, k in ((17, 1), (48, 7), (128, 8), (256, 8), (256, 16)):
            for softmax in (False, True):
                check(device, experts, k, softmax)
    finally:
        device.close()
