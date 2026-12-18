"""Compare the NemoChonk sparse-attention kernels in two Quench metallibs.

Run inside a quench-build benchmark window with a matching stage-probe.
Both libraries must use the banded nca_index_score/nca_select interface.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

from memory_probe import host_state

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/reference"))
from native_stages import Device


def fixture(dev, past, rows):
    """Return the three stages in dependency order with reproducible inputs."""
    rng = np.random.default_rng(700 + past * 13 + rows * 333)
    keys = past + rows
    k = 2048

    def bf(shape):
        x = rng.standard_normal(shape, dtype=np.float32)
        return dev.upload((x.view(np.uint32) >> 16).astype(np.uint16))

    def bits(x):
        return int(np.float32(x).view(np.uint32))

    q = bf((rows, 4, 128))
    weights = bf((rows, 4))
    fp8 = rng.integers(0, 255, (keys, 128), dtype=np.uint8)
    fp8[fp8 == 127] = 0  # exclude both E4M3FN NaN encodings
    index = dev.upload(fp8)
    scales = dev.upload(rng.choice(np.array([1/256, 1/128, 1/64], np.float32), keys))
    scores = dev.alloc(rows * keys * 4)
    selected = dev.alloc(rows * k * 4)
    queries = bf((rows, 16, 256))
    key, value = bf((keys, 256)), bf((keys, 256))
    output = dev.alloc(rows * 16 * 256 * 2)

    yield ("nca_index_score", [q, weights, index, scales, scores],
           [past, rows, keys, 4, bits(1 / (128 * 4) ** .5), 4], ((keys + 31) // 32, rows, 1),
           256, (rows, keys), "uint32")
    yield ("nca_select", [scores, selected], [past, keys, k], (rows, 1, 1),
           1024, (rows, k), "uint32")
    # Include an independent cutoff check before trusting the selected keys.
    score = dev.view(scores, (rows, keys), "float32")
    positions = dev.view(selected, (rows, k), "uint32")
    for i in {0, rows - 1}:
        top = np.argsort(-score[i, :past+i+1], stable=True)[:k]
        np.testing.assert_array_equal(positions[i], np.sort(top))
    yield ("nca_attend", [queries, key, value, selected, output],
           [past, rows, 16, 256, bits(1/16), k], (16, rows, 1),
           256, (rows, 16, 256), "uint16")


def measure(dev, past, rows, trials):
    repeat = 6 if rows == 1 else 2
    before = host_state()
    for name, handles, params, grid, width, shape, dtype in fixture(dev, past, rows):
        sentinel = np.iinfo(dtype).max
        dev.view(handles[-1], shape, dtype).fill(sentinel)
        start = dev.count()
        for _ in range(repeat):
            dev.op(name, handles, params, grid, width)
        end = dev.count()
        dev.run_range(start, end)
        output = dev.read(handles[-1], shape, dtype)
        assert not np.any(output == sentinel), name
        times = [dev.run_range(start, end) * 1e6 / repeat for _ in range(trials)]
        assert min(times) > 0
        yield dict(kernel=name, sha=hashlib.sha256(output.tobytes()).hexdigest(),
                   repeat=repeat, median_us=statistics.median(times), us=times,
                   thermal=dev.api.stage_thermal(), before=before, after=host_state())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=17)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("QUENCH_SLOT") != "exclusive":
        parser.error("use quench-build benchmark and enable assertions")
    if args.trials < 1:
        parser.error("--trials must be positive")
    libraries = {"baseline": args.baseline, "candidate": args.candidate}
    with args.output.open("x") as report:
        print(json.dumps({"sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest()
                                     for k, v in libraries.items()}}), file=report, flush=True)
        for i, past in enumerate((2048, 3583, 8191, 32767, 65535, 130976)):
            for j, rows in enumerate((1, 64)):
                gold = {}
                order = list(libraries) if (i + j) % 2 == 0 else list(reversed(libraries))
                for label in order:
                    dev = Device("build/stage_device.dylib", str(libraries[label]))
                    try:
                        for result in measure(dev, past, rows, args.trials):
                            assert gold.setdefault(result["kernel"], result["sha"]) == result["sha"], (
                                result["kernel"], past, rows, label)
                            print(json.dumps(dict(build=label, rows=rows, past=past, **result)),
                                  file=report, flush=True)
                    finally:
                        dev.close()
                print(f"{past} + {rows} rows matched", flush=True)


if __name__ == "__main__":
    main()
