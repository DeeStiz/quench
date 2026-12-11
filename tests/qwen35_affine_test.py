"""Run inside the GPU guard. Compare full logits with expanded BF16 weights."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import mlx.core as mx

mx.set_default_device(mx.cpu)


def run(path, config, weights):
    (path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    commands = [{"open": dict(model=str(path), metallib="build/stages.metallib",
                              capacity=64, chunk=8)},
                {"ids": [1, 2, 3, 4, 17], "max_tokens": 8, "logits": True}]
    result = subprocess.check_output(["build/qwen35_cli"], text=True,
                                     input="".join(json.dumps(c) + "\n" for c in commands))
    return [json.loads(line) for line in result.splitlines()]


def compare(source, path, bits, group):
    cfg = json.loads((source / "config.json").read_text())
    plain = mx.load(str(source / "model.safetensors"))
    packed = dict(plain)
    for name, w in plain.items():
        if name.endswith(".weight") and w.ndim == 2 and w.shape[1] % group == 0:
            q, a, b = mx.quantize(w, group_size=group, bits=bits)
            packed[name] = q
            packed[name[:-6] + "scales"] = a
            packed[name[:-6] + "biases"] = b
            plain[name] = mx.dequantize(q, a.astype(mx.float32), b.astype(mx.float32),
                                        group_size=group, bits=bits).astype(mx.bfloat16)
    assert len(packed) > len(plain)
    opened, expected = run(path, cfg, plain)
    assert opened["opened"] and len(expected["logits"]) == 8
    cfg["quantization"] = dict(bits=bits, group_size=group, mode="affine")
    opened, actual = run(path, cfg, packed)
    assert opened["opened"], opened
    assert actual["out"] == expected["out"]
    assert actual["logits"] == expected["logits"]
    del packed[next(k for k in packed if k.endswith(".biases"))]
    assert "missing tensor" in run(path, cfg, packed)[0]["error"]
    print(f"Qwen3.5 affine {bits}-bit g{group}: equal IDs and logits, missing bias rejected")


with tempfile.TemporaryDirectory(dir="build") as tmp:
    for bits, group in ((4, 32), (4, 64), (8, 128)):
        compare(Path(sys.argv[1]), Path(tmp), bits, group)
