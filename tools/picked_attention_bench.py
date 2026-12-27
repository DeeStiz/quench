"""Measure Qwen4's picked attention kernels and compare every partial.

Build each library with make stage-probe. Use --dry-run before a Quench
benchmark window. Each argument is a distinct path to a .metallib.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from competitive_bench import isolated
from memory_probe import host_state

CASES = [
    # Previous tokens, rows, partitions, scores.
    (0, 1, 32, "random"),
    (1023, 1, 32, "random"),
    (1536, 3, 32, "ties"),
    (2047, 8, 32, "random"),
    (2051, 3, 32, "extreme"),
    (4099, 1, 32, "random"),
    (4099, 3, 32, "random"),
    (4099, 8, 32, "random"),
    (16381, 1, 32, "random"),
    (16381, 8, 32, "random"),
    (4099, 17, 16, "random"),
]
DIMS = [(kv, *case) for kv in ("bf16", "nvfp4") for case in CASES
        if kv == "nvfp4" or case[1] <= 8]


def bf16(x):
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def expand(x):
    if x.dtype == np.uint16:
        return (x.astype(np.uint32) << 16).view(np.float32)
    # The GPU multiplies E2M1 values by a per-16-channel scale in FP16.
    table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float16)
    pair = x[:, :128]
    codes = np.stack((pair & 15, pair >> 4), axis=-1).reshape(-1, 16, 16)
    scale = x[:, 128:].copy().view(np.float16)
    return (table[codes] * scale[:, :, None]).reshape(-1, 256).astype(np.float32)


def fixture(i):
    kv, past, rows, parts, kind = DIMS[i]
    rng = np.random.default_rng(701 + i)
    cap = past + rows + 17
    q = rng.standard_normal((rows, 16, 256), dtype=np.float32)
    if kind == "ties":
        q.fill(0)
    if kind == "extreme":
        q *= 128
    picks = np.zeros((rows, 512), np.uint32)
    for row in range(rows):
        blocks = (past + row + 1) // 4
        if blocks > 512:
            picks[row] = rng.choice(blocks, 512, replace=False)

    def cache():
        if kv == "bf16":
            x = rng.standard_normal((2, cap, 256), dtype=np.float32)
            x[:, past + rows:] = np.nan
            return bf16(x)
        x = rng.integers(0, 256, (2, cap, 160), dtype=np.uint8)
        scales = rng.uniform(.1, .6, (2, cap, 16)).astype(np.float16)
        scales[:, past + rows:] = np.nan
        x[:, :, 128:] = scales.view(np.uint8)
        return x

    return bf16(q), cache(), cache(), picks


def reference(i, inputs):
    # Check the outer and inner heads of each group on the first and last rows.
    _, past, rows, _, _ = DIMS[i]
    query, keys, values, picks = inputs
    expected = {}
    for row in sorted({0, rows - 1}):
        end = past + row + 1
        positions = np.arange(end)
        if end // 4 > 512:
            full = (4 * picks[row, :, None] + np.arange(4)).ravel()
            positions = np.r_[full, np.arange(end - end % 4, end)]
        assert len(set(positions)) == min(512, end // 4) * 4 + end % 4
        assert min(positions) >= 0 and max(positions) < end
        for kv in range(2):
            k = expand(keys[kv, positions]).astype(np.float64)
            v = expand(values[kv, positions]).astype(np.float64)
            for h in (8 * kv, 8 * kv + 7):
                q = expand(query[row, h]).astype(np.float64)
                scores = (k * q).sum(axis=1) / 16
                w = np.exp(scores - scores.max())
                out = (v * w[:, None]).sum(axis=0) / w.sum()
                assert np.all(np.isfinite(out))
                expected[row, h] = out
    return expected


def error(partials, expected):
    assert np.all(np.isfinite(partials))
    maximum = 0.
    for (row, head), target in expected.items():
        a = partials[row, head].astype(np.float64)
        w = np.exp(a[:, 256] - a[:, 256].max())
        assert np.dot(a[:, 257], w) > 0
        pred = (a[:, :256] * w[:, None]).sum(axis=0) / np.dot(a[:, 257], w)
        maximum = max(maximum, float(np.max(np.abs(pred - target))))
    return maximum


def sample(device, i, inputs, expected, trials):
    kv, past, rows, parts, kind = DIMS[i]
    shape = (rows, 16, parts, 258)
    handles = [device.upload(x) for x in inputs]
    target = device.upload(np.full(shape, np.nan, np.float32))
    name = "attention_picked_gqa" + ("_q4" if kv == "nvfp4" else "")
    repeat = 24 if rows <= 3 else 12
    first = device.count()
    for _ in range(repeat):
        device.op(name, [*handles, target], [past, rows, inputs[1].shape[1], parts],
                  (2, rows, parts), 128)
    last = device.count()
    device.run_range(first, last)
    a = device.read(target, shape, "float32")
    worst = error(a, expected)
    if worst > (1e-3 if kind == "extreme" else 1e-5):
        raise ValueError(f"case {i} differs from the FP64 reference by {worst}")
    pre = [*host_state(), device.api.stage_thermal()]
    wall, gpu, cpu = [], [], []
    for _ in range(trials):
        start = time.process_time()
        elapsed = device.run_range(first, last)
        cpu.append((time.process_time() - start) * 1e6 / repeat)
        seconds = device.api.stage_gpu_seconds()
        assert seconds > 0 and math.isfinite(seconds)
        gpu.append(1e6 * seconds / repeat)
        wall.append(1e6 * elapsed / repeat)
    post = [*host_state(), device.api.stage_thermal()]
    assert a.tobytes() == device.read(target, shape, "float32").tobytes()
    return dict(case=i, shape=DIMS[i], pre=pre, post=post, repeat=repeat,
                gpu=gpu, wall=wall, cpu=cpu, gpu_us=statistics.median(gpu),
                wall_us=statistics.median(wall), cpu_us=statistics.median(cpu),
                metal=device.api.stage_bytes(), footprint=device.api.stage_footprint(),
                error=worst, words=a.size, sha256=hashlib.sha256(a.tobytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("libraries", type=Path, nargs="+")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--trials", type=int, default=17)
    args = p.parse_args()
    if not __debug__ or args.trials < 1 or len(args.libraries) < 2:
        p.error("need assertions, positive trial count and at least two libraries")
    libs = {path.stem: path for path in args.libraries}
    assert len(libs) == len(args.libraries) and not args.output.exists()
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in libs.items()}
    assert Path("build/stage_device.dylib").is_file()
    if args.dry_run:
        for i in range(len(DIMS)):
            reference(i, fixture(i))
        print("CPU fixtures", len(DIMS), "libraries", hashes)
        return
    isolated()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/reference"))
    from native_stages import Device

    labels = list(libs)
    # Balanced first-order carryover for two or four libraries.
    order = [0, 1, 3, 2] if len(libs) == 4 else list(range(len(libs)))
    refs, signatures = {}, {}
    with args.output.open("x") as out:
        print(json.dumps(dict(libraries=hashes)), file=out, flush=True)
        for turn in range(len(libs)):
            for offset in order:
                isolated()
                label = labels[(turn + offset) % len(libs)]
                device = Device("build/stage_device.dylib", libs[label], barriers="all")
                try:
                    for i in range(len(DIMS)):
                        inputs = fixture(i)
                        if i not in refs:
                            refs[i] = reference(i, inputs)
                        result = sample(device, i, inputs, refs[i], args.trials)
                        signatures.setdefault(i, set()).add(result["sha256"])
                        print(json.dumps(dict(turn=turn, label=label, **result)), file=out, flush=True)
                finally:
                    device.close()
                print("sampled", turn, label, flush=True)
    different = [case for case, hashes in signatures.items() if len(hashes) != 1]
    if different:
        raise SystemExit(f"partial buffer mismatch in cases {different}")
    print("all partials matched", len(signatures), "shapes")


if __name__ == "__main__":
    main()
