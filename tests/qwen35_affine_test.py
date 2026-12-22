"""Run inside the GPU guard. Compare full logits with expanded BF16 weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mlx.core as mx

mx.set_default_device(mx.cpu)
# Packed and expanded weights share bits only on the row kernels.
os.environ.update(QUENCH_QWEN35_PREFILL="rows", QUENCH_QWEN35_DECODE="rows")


def run(path, config, weights):
    (path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    commands = [{"open": dict(model=str(path), metallib="build/stages.metallib",
                              capacity=64, chunk=16)},
                {"ids": [1, 2, 3, 4, 17], "max_tokens": 8, "logits": True},
                {"ids": list(range(13)), "max_tokens": 3, "logits": True,
                 "head": {"allow": [[3, 19], [37, config["text_config"]["vocab_size"] - 1]]}}]
    result = subprocess.check_output(["build/qwen35_cli"], text=True,
                                     input="".join(json.dumps(c) + "\n" for c in commands))
    return [json.loads(line) for line in result.splitlines()]


def compare(source, path, bits, group):
    cfg = json.loads((source / "config.json").read_text())
    plain = mx.load(str(source / "model.safetensors"))
    # Real multimodal files contain a five-dimensional patch convolution.
    plain["vision_tower.patch_embed.proj.weight"] = mx.zeros((4, 2, 2, 2, 3), mx.bfloat16)
    if bits == 4:
        for name, w in plain.items():
            if name.endswith(".A_log"):
                plain[name] = w.astype(mx.float32)
    packed = dict(plain)
    for name, w in plain.items():
        if (name.endswith(".weight") and w.ndim == 2 and w.shape[1] % group == 0
                and not name.endswith("layers.0.mlp.up_proj.weight")):
            q, a, b = mx.quantize(w, group_size=group, bits=bits)
            packed[name] = q
            packed[name[:-6] + "scales"] = a
            packed[name[:-6] + "biases"] = b
            plain[name] = mx.dequantize(q, a.astype(mx.float32), b.astype(mx.float32),
                                        group_size=group, bits=bits).astype(mx.bfloat16)
    assert len(packed) > len(plain)
    baseline, *expected = run(path, cfg, plain)
    assert baseline["opened"] and [len(r["logits"]) for r in expected] == [8, 3]
    cfg["quantization"] = dict(bits=bits, group_size=group, mode="affine")
    opened, *actual = run(path, cfg, packed)
    assert opened["opened"], opened
    assert opened["device_bytes"] < baseline["device_bytes"], (opened, baseline)
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a["out"] == b["out"]
        assert a["logits"] == b["logits"]
    del packed[next(k for k in packed if k.endswith(".biases"))]
    assert "missing tensor" in run(path, cfg, packed)[0]["error"]
    print(f"Qwen3.5 affine {bits}-bit g{group}: equal IDs and logits, missing bias rejected")


with tempfile.TemporaryDirectory(dir="build") as tmp:
    for bits, group in ((4, 32), (4, 64), (4, 128), (8, 32), (8, 64), (8, 128)):
        compare(Path(sys.argv[1]), Path(tmp), bits, group)
