"""Compare a single-file MLX affine text checkpoint with its BF16 expansion.

Run under the GPU guard with a trusted local model. Only the test expands
weights. Temporary files live under build and are discarded on exit.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mlx.core as mx
from tokenizers import Tokenizer

mx.set_default_device(mx.cpu)


def expand(model, dest):
    config = json.loads((model / "config.json").read_text())
    quant = config.pop("quantization")
    config.pop("quantization_config", None)
    assert quant.get("mode", "affine") == "affine"
    weights = mx.load(str(model / "model.safetensors"))
    count = 0
    for name in list(weights):
        if not name.endswith(".weight") or weights[name].dtype != mx.uint32:
            continue
        prefix = name[:-6]
        scale = weights.pop(prefix + "scales").astype(mx.float32)
        bias = weights.pop(prefix + "biases").astype(mx.float32)
        weights[name] = mx.dequantize(weights[name], scale, bias, bits=quant["bits"],
                                      group_size=quant["group_size"]).astype(mx.bfloat16)
        mx.eval(weights[name])
        count += 1
    assert count
    (dest / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(dest / "model.safetensors"), weights)
    return config["text_config"]["vocab_size"]


def run(model, dump, vocab, prompts):
    commands = [{"open": dict(model=str(model), metallib="build/stages.metallib",
                              capacity=128, chunk=16)}]
    for i, ids in enumerate(prompts):
        commands.append(dict(ids=ids, max_tokens=16, dump=str(dump / str(i))))
    # The row kernels: only they give packed and expanded weights the same bits.
    # tests/qwen35_prefill_accuracy.py holds the matrix-unit route to them, and
    # tests/qwen35_decode_accuracy.py the decode kernels.
    result = subprocess.check_output(["build/qwen35_cli"], text=True,
                                     env=dict(os.environ, QUENCH_QWEN35_PREFILL="rows",
                                              QUENCH_QWEN35_DECODE="rows"),
                                     input="".join(json.dumps(c) + "\n" for c in commands))
    opened, *runs = map(json.loads, result.splitlines())
    assert opened["opened"], opened
    assert len(runs) == len(prompts)
    logits = [(dump / f"{i}.logits").read_bytes() for i in range(len(runs))]
    assert all(len(row) == 16 * vocab * 2 for row in logits)
    assert all(r["generated"] == 16 for r in runs), runs
    print(model, opened, runs, flush=True)
    return opened["device_bytes"], [r["out"] for r in runs], logits


with tempfile.TemporaryDirectory(dir="build") as tmp:
    source, root = Path(sys.argv[1]), Path(tmp)
    expanded = root / "expanded"
    expanded.mkdir()
    vocab = expand(source, expanded)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    texts = ["The capital of France is",
             "Write a Python function to compute the sum of the squares of the first "
             "n positive integers. Return an integer and use constant space.\n"]
    prompts = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
    assert len(prompts[0]) < 16 < len(prompts[1])
    baseline, ids, logits = run(expanded, root, vocab, prompts)
    packed, actual, rows = run(source, root, vocab, prompts)
    assert packed < baseline, (packed, baseline)
    assert actual == ids, (actual, ids)
    assert rows == logits
    print(f"Matched 32 IDs and {32 * vocab} BF16 logits, Metal bytes {baseline} -> {packed}")
