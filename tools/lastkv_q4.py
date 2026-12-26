"""Make an experimental group-64 affine LastKV copy, keeping vectors in BF16."""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def quantize(weight):
    rows, width = weight.shape
    assert width % 64 == 0 and weight.dtype == torch.bfloat16
    packed = torch.empty(rows, width // 8, dtype=torch.uint32)
    biases = torch.empty(rows, width // 64, dtype=torch.bfloat16)
    scales = torch.empty_like(biases)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    for start in range(0, rows, 512):
        block = slice(start, start + 512)
        x = weight[block].float().reshape(-1, width // 64, 64)
        lo, hi = torch.aminmax(x, dim=-1)
        biases[block] = lo
        scales[block] = (hi - lo) / 15
        d = scales[block].float()
        codes = ((x - lo[..., None]) / d.masked_fill(d == 0, 1)[..., None]).round().clamp_(0, 15)
        words = codes.int().reshape(-1, width // 8, 8) << shifts
        packed[block] = words.sum(-1, dtype=torch.int32).view(torch.uint32)
    return packed, scales, biases


def convert(src, dst):
    index = "model.safetensors.index.json"
    files = json.loads((src / index).read_text())["weight_map"]
    dst.mkdir()
    out = {}
    total = 0
    for filename in sorted(set(files.values())):
        if Path(filename).name != filename:
            raise ValueError(filename)
        tensors = {}
        for name, w in load_file(src / filename, device="cpu").items():
            if w.ndim == 1:
                tensors[name] = w
            else:
                assert name.endswith(".weight")
                for field, t in zip(("weight", "scales", "biases"), quantize(w), strict=True):
                    tensors[name.removesuffix("weight") + field] = t
        save_file(tensors, dst / filename)
        out.update(dict.fromkeys(tensors, filename))
        total += sum(t.nbytes for t in tensors.values())
        print(filename, total, flush=True)
    shutil.copyfile(src / "config.json", dst / "config.json")
    (dst / index).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": out}))


if __name__ == "__main__":
    torch.set_num_threads(2)
    convert(*map(Path, sys.argv[1:]))
