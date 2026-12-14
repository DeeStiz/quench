"""Compare the Klein Qwen3 context with MLX-LM in sequential processes."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def main(root):
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("Use quench-build gpu in an exclusive window")
    data = subprocess.check_output(["build/klein_probe", root])
    actual = np.frombuffer(data, "<f4").reshape(512, 3, 2560)

    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(root / "tokenizer/tokenizer.json"))
    prompt = "<|im_start|>user\na blue teapot<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = tokenizer.encode(prompt).ids
    inputs = mx.array([ids + [tokenizer.token_to_id("<|endoftext|>")] * (512 - len(ids))])
    causal = mx.tril(mx.ones((512, 512), dtype=mx.bool_))
    mask = causal & (mx.arange(512) < len(ids))
    directory = root / "text_encoder"
    config = json.loads((directory / "config.json").read_text())
    model = Model(ModelArgs.from_dict(config))
    weights = {}
    for shard in sorted(directory.glob("model-*.safetensors")):
        weights.update(mx.load(str(shard)))
    model.load_weights(list(weights.items()))
    x = model.model.embed_tokens(inputs)
    for i, layer in enumerate(model.model.layers[:27], 1):
        x = layer(x, mask=mask)
        mx.eval(x)
        if i % 9:
            continue
        ref = np.asarray(x[0].astype(mx.float32))
        got = actual[:, i // 9 - 1]
        for label, section in [("real", slice(None, len(ids))), ("padded", slice(len(ids), None))]:
            a, b = got[section].flatten(), ref[section].flatten()
            score = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            print(f"layer {i} {label}: cosine {score:.6f}, max abs {np.max(np.abs(a-b)):.5g}")
            if not score > .99:
                raise AssertionError("Klein text encoder drift")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
