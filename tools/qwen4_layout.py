"""Inspect Qwen4 affine layouts and estimate packed bytes from headers only.

Run build/quench inspect first for full index and range validation. This report
separates SSD-backed PLE from other tensors. It does not predict working set.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def inspect(root):
    cfg = json.loads((root / "config.json").read_bytes())
    quant = cfg["quantization"]
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    tensors = {}
    for filename in sorted(set(index.values())):
        path = root / filename
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"shard outside model directory: {filename}")
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= 100_000_000:
                raise ValueError(f"invalid header size for {filename}")
            header = json.loads(f.read(n))
        for key, shard in index.items():
            if filename == shard:
                tensors[key] = header[key]

    sizes, layouts, projected = Counter(), Counter(), Counter()
    unsupported = []
    for key, t in tensors.items():
        kind = "ple" if ".ngram_embedding.shards." in key else "other"
        start, end = t["data_offsets"]
        sizes[kind] += end - start
        if t["dtype"] != "U32" or not key.endswith(".weight"):
            continue
        name = key[:-7]
        q = quant.get(name, quant)
        bits, group = q["bits"], q["group_size"]
        if q.get("mode", "affine") != "affine" or bits not in (4, 6, 8) or group not in (32, 64, 128):
            raise ValueError(f"invalid quantization for {name}")
        scales = tensors[name + ".scales"]
        biases = tensors[name + ".biases"]
        shape = scales["shape"]
        if (scales["dtype"] != "BF16" or biases["dtype"] != "BF16" or
                biases["shape"] != shape or shape[:-1] != t["shape"][:-1] or
                t["shape"][-1] * 32 != shape[-1] * bits * group):
            raise ValueError(f"inconsistent affine layout for {name}")
        layouts[f"{kind}/q{bits}/g{group}"] += 1
        if bits == 4:
            projected[kind] += math.prod(shape) * group * 2 // 8
        if bits == 6 and name != "language_model.lm_head":
            unsupported.append(name)
    return dict(tensor_bytes=sizes, matrices=layouts, extra_bytes_if_all_q4_become_q6=projected,
                unqualified_q6_count=len(unsupported), first_unqualified_q6=unsupported[:3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(json.dumps(inspect(parser.parse_args().model), indent=2, sort_keys=True))
