"""Compare the shared Qwen3.5, ACE and NemoChonk attention stage bit for bit.

Run in a Quench benchmark window with both libraries built by make stage-probe.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np

from memory_probe import host_state

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/reference"))
from native_stages import Device


def cases():
    for heads, groups in ((8, 2), (16, 4), (16, 1)):
        for past, rows in ((0, 1), (0, 64), (0, 512), (0, 2048), (2047, 1), (3584, 512)):
            yield heads, groups, 256, past, rows, False
    for rows in (6, 128, 512, 1536):
        yield 8, 2, 256, 0, rows, True
    for width in (32, 64, 96, 128, 160, 192, 224):
        yield 4, 2, width, 37, 5, False
        yield 4, 2, width, 0, 23, True


def sample(dev, trials, seed, heads, groups, width, past, rows, bidirectional):
    rng = np.random.default_rng(seed)
    filled = past + rows
    cap = filled + 17

    def upload(shape, *, cache=False):
        x = rng.standard_normal(shape, dtype=np.float32)
        if cache:
            x[:, filled:] = np.nan
        return dev.upload((x.view(np.uint32) >> 16).astype(np.uint16))

    shape = (rows, heads, width)
    inputs = [upload(shape), upload((groups, cap, width), cache=True),
              upload((groups, cap, width), cache=True)]
    target = dev.upload(np.full(shape, 0xffff, np.uint16))
    scale = int(np.float32(width ** -0.5).view(np.uint32))
    params = [past, rows, cap, heads, groups, width, scale, rows if bidirectional else 0]
    repeat = 6 if rows <= 64 else 1
    first = dev.count()
    for _ in range(repeat):
        dev.op("q35_attention", [*inputs, target], params, (heads, rows, 1), 256)
    last = dev.count()
    dev.run_range(first, last)
    values = dev.read(target, shape, "uint16")
    assert np.all((values & 0x7f80) != 0x7f80)
    before = [*host_state(), dev.api.stage_thermal()]
    wall_us, gpu_us = [], []
    for _ in range(trials):
        wall = dev.run_range(first, last)
        gpu = dev.api.stage_gpu_seconds()
        if not math.isfinite(gpu) or gpu <= 0:
            raise RuntimeError("missing Metal GPU timestamps")
        wall_us.append(wall * 1e6 / repeat)
        gpu_us.append(gpu * 1e6 / repeat)
    after = [*host_state(), dev.api.stage_thermal()]
    return dict(repeat=repeat, before=before, after=after, wall_us=wall_us, gpu_us=gpu_us,
                median_wall_us=statistics.median(wall_us), median_gpu_us=statistics.median(gpu_us),
                sha=hashlib.sha256(values.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=17)
    parser.add_argument("--small", action="store_true", help="limit rows for Metal validation")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("QUENCH_SLOT") != "exclusive":
        parser.error("use quench-build benchmark and enable assertions")
    if args.trials < 1:
        parser.error("--trials must be positive")
    libraries = {"baseline": args.baseline, "candidate": args.candidate}
    with args.output.open("x") as report:
        print(json.dumps({"sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest()
                                     for k, v in libraries.items()}}), file=report, flush=True)
        for i, dims in enumerate(cases()):
            if args.small and dims[4] > 64:
                continue
            pair = {}
            for label in (libraries if i % 2 else reversed(libraries)):
                dev = Device("build/stage_device.dylib", str(libraries[label]))
                try:
                    pair[label] = sample(dev, args.trials, 213 + i, *dims)
                finally:
                    dev.close()
            print(json.dumps(dict(shape=dims, **pair)), file=report, flush=True)
            assert pair["baseline"]["sha"] == pair["candidate"]["sha"], dims
            print("matched", *dims, flush=True)


if __name__ == "__main__":
    main()
