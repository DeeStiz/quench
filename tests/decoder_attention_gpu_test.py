"""GPT-OSS rotation, cache writes and attention. Run with qwen35_gpu_guard.sh."""
from pathlib import Path

import numpy as np

from matrix_attention_test import Result, max_rms, summary, wrong_plans
from matrix_kernels_test import from_bf16, open_library, rounded, to_bf16


HEADS, KV, D = 16, 2, 64
GUARD = 0x7FC0


def check_heads(d, rng, cache_only):
    start, rows = 126, 5
    scale = np.float32(1 + 0.1 * np.log(32))
    freqs = np.geomspace(1, 1e-5, D // 2, dtype=np.float32)
    angle = np.arange(start, start + rows, dtype=np.float32)[:, None, None] * freqs

    def rotate(x):
        a, b = np.split(rounded(x * scale), 2, axis=-1)
        s, c = np.sin(angle), np.cos(angle)
        return np.concatenate((a * c - b * s, a * s + b * c), axis=-1)

    x = [rounded(rng.normal(size=(rows, n, D))) for n in (HEADS, KV, KV)]
    bias = [rounded(rng.normal(size=a.shape[1:])) for a in x]
    q, k, v = [rounded(a + b) for a, b in zip(x, bias)]
    shapes = [(rows + 1, HEADS, D)] + [(start + rows + 1, KV, D)] * 2
    out = [d.upload(np.full(s, GUARD, np.uint16)) for s in shapes]
    heads = 0 if cache_only else HEADS
    args = [d.upload(to_bf16(a)) for a in x + bias] + [d.upload(freqs)] + out
    d.initialize([("decoder_biased_heads", args, [start, heads, KV, scale.view(np.uint32)],
                   (heads + KV, rows, 1), 32)])
    qr, kc, vc = [d.read(h, s, np.uint16) for h, s in zip(out, shapes)]
    for cache in (kc, vc):
        assert (cache[:start] == GUARD).all() and (cache[-1] == GUARD).all()
    np.testing.assert_array_equal(vc[start:-1], to_bf16(v))
    np.testing.assert_allclose(from_bf16(kc[start:-1]), rotate(k), rtol=0.005, atol=2e-5)
    assert (qr[-1] == GUARD).all()
    if cache_only:
        assert (qr == GUARD).all()
    else:
        np.testing.assert_allclose(from_bf16(qr[:-1]), rotate(q), rtol=0.005, atol=2e-5)


def check_attention(d, rng, start, rows, window):
    count = start + rows
    q = rounded(rng.normal(size=(rows, HEADS, D)))
    k, v = rounded(rng.normal(size=(2, count, KV, D)))
    sinks = rounded(np.linspace(-4, 8, HEADS))
    # Give the first head a uniform score. A large value falls out of the
    # window partway through the batch and the sink competes with all keys.
    q[:, 0] = 0
    v[:, 0, 0] = 0
    v[max(0, start - 125), 0, 0] = 128
    sinks[0] = 5
    owners = np.arange(HEADS) // (HEADS // KV)
    scores = np.einsum("rhd,thd->rht", q.astype(np.float64), k[:, owners]) / np.sqrt(D)
    distance = np.arange(start, count)[:, None] - np.arange(count)
    visible = (distance >= 0) & (distance < (window or count))
    weights = np.where(visible[:, None, :], np.exp(scores), 0)
    weights /= weights.sum(axis=-1, keepdims=True) + np.exp(sinks.astype(np.float64))[:, None]
    expected = np.einsum("rht,thd->rhd", weights, v[:, owners])

    inputs = [d.upload(to_bf16(a)) for a in (q, k, v, sinks)]
    shape = (rows + 1, HEADS, D)
    out = d.upload(np.full(shape, GUARD, np.uint16))
    if rows >= 16:
        d.initialize([("decoder_prefill_64_sinks", inputs + [out], [start, rows, HEADS, KV, window],
                       (HEADS // 4, (rows + 15) // 16, 1), 128)])
    else:
        parts = 1 if window or count < 128 else 4
        partial = d.alloc(rows * HEADS * parts * (D + 2) * 4)
        d.initialize([
            ("decoder_spans_64_sinks", inputs + [partial], [start, parts, HEADS, KV, window],
             (HEADS // 8, parts, rows), 64),
            ("decoder_merge_64", [partial, out], [parts, HEADS], (HEADS, rows, 1), D),
        ])
    got = d.read(out, shape, np.uint16)
    assert (got[-1] == GUARD).all()
    actual = from_bf16(got[:-1])
    case = (start, rows, window)
    # With one nonzero value a one-key mask error is observable even when
    # the expected value is zero. Keep this exact for both arithmetic paths.
    np.testing.assert_array_equal(actual[:, 0, 0] != 0, expected[:, 0, 0] != 0)
    if rows < 16:
        np.testing.assert_allclose(actual, expected, rtol=0.005, atol=2e-5, err_msg=str(case))
        return
    # For tiled probability/value products use the same maximum and RMS
    # error bounds as the other attention kernels. Relative error on one
    # element is unbounded when positive and negative values cancel.
    error = summary(actual - expected)
    floor = summary(rounded(expected) - expected)
    print(case, "max/RMS", max_rms([error]), "BF16 rounding", max_rms([floor]))
    assert not wrong_plans({case: Result(error, None, 0)}, {case: floor}), case


if __name__ == "__main__":
    build = Path(__file__).resolve().parents[1] / "build"
    device, _ = open_library(build / "stage_device.dylib", build / "stages.metallib")
    try:
        rng = np.random.default_rng(57)
        for cache_only in (False, True):
            check_heads(device, rng, cache_only)
        for window in (128, 0):
            for start, rows in ((0, 1), (124, 8), (125, 33), (381, 1), (381, 17)):
                check_attention(device, rng, start, rows, window)
        print("decoder biased heads, sinks, sliding and full attention: ok")
    finally:
        device.close()
