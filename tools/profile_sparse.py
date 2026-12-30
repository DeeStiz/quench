"""Profile isolated sparse attention dispatches on a pinned chunk after warming the full graph."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import mlx.core as mx
from memory_probe import MemoryProbe, limit_bytes
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, Stage, Weights
from pin_check import verify_gate_bundle
from stage_replay import load_boundary


class ProfileDevice(Device):
    def __init__(self, host, lib):
        super().__init__(host, lib)
        self.names = []
        self.api.stage_run_range.argtypes = [ct.c_uint32, ct.c_uint32]
        self.api.stage_run_range.restype = ct.c_double

    def op(self, kernel, *args, **kwargs):
        super().op(kernel, *args, **kwargs)
        self.names.append(kernel)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "bundle", "host", "metallib", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--offsets", nargs="+", type=int, default=[32768])
    a = p.parse_args()
    verify_gate_bundle(a.checkpoint, a.bundle)
    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 << 30)
    root = a.bundle / "chunks"
    hashes = json.loads((root / "hashes.json").read_bytes())
    results = {}
    for offset in a.offsets:
        fields = load_boundary(
            root / f"{offset}-layers.3.self_attn-in.safetensors", hashes
        )
        d = ProfileDevice(a.host, a.metallib)
        try:
            Stage(d, Weights(a.checkpoint), 3, "self_attn", fields, offset)
            with MemoryProbe(d.api.stage_footprint):
                d.run()
                times = [[] for n in d.names]
                for i in range(5):
                    for j in range(len(times)):
                        elapsed = d.api.stage_run_range(j, j + 1)
                        if elapsed <= 0:
                            raise ValueError(d.names[j])
                        times[j].append(elapsed)
                results[str(offset)] = [
                    {"kernel": n, "seconds": t} for n, t in zip(d.names, times)
                ]
        finally:
            d.close()
    with a.report.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
