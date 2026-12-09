"""Compare the one-row MoE kernels at the first and last checkpoint experts."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_forward import ForwardDevice
from native_stages import Stage, Weights


class FixedLogits(Stage):
    def __init__(self, *args, logits, **kwargs):
        self.logits = logits
        super().__init__(*args, **kwargs)

    def linear(self, x, name, k, **kwargs):
        if name == "gate":
            return self.d.upload(self.logits)
        return super().linear(x, name, k, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    weights = Weights(args.checkpoint)
    device = ForwardDevice(args.build / "stage_device.dylib", args.build / "stages.metallib")
    try:
        extents = {}
        for name, shard in weights.index.items():
            if name.startswith("language_model.model.layers.0.mlp."):
                array = weights.tensor(name)
                extents[name] = dict(shard=shard, offset=array.offset, bytes=array.nbytes)
        device.bind_extents(args.checkpoint, extents)
        source = device.persistent_alloc(32 * 2048 * 2)
        # BF16 inputs with both signs and a repeatable, nonuniform channel pattern.
        values = np.random.default_rng(917).standard_normal(2048).astype(np.float32)
        device.view(source, (2048,), np.uint16)[:] = values.view(np.uint32) >> 16
        for experts in ((0, 1, 2, 3, 252, 253, 254, 255), (255, 1, 2, 3, 4, 7, 201, 0)):
            logits = np.zeros((1, 256), np.uint16)
            for index, expert in enumerate(experts):
                logits[0, expert] = np.float32(2 + index * 0.5).view(np.uint32) >> 16
            results = []
            for fused in (False, True):
                device.fuse_decode_experts = fused
                with device.scratch_scope():
                    stage = FixedLogits(device, weights, 0, "mlp", {}, 0, input_handle=source,
                                        live_rows=1, logits=logits)
                    encoded = [kernel for kernel, _ in device.graph]
                    assert ("moe_one_glu" in encoded) == fused, encoded
                    device.flush()
                    ids = device.read(stage.routing[0], (8,), np.uint32)
                    assert set(ids.tolist()) == set(experts), ids
                    probs = device.read(stage.routing[1], (8,), np.uint16)
                    output = device.read(stage.outputs["output"][0], (2048,), np.uint16)
                    results.append((ids, probs, output))
            for baseline, candidate in zip(*results):
                np.testing.assert_array_equal(candidate, baseline)
    finally:
        device.close()
    print("One-row expert IDs, weights and BF16 outputs matched both endpoint cases")


if __name__ == "__main__":
    main()
