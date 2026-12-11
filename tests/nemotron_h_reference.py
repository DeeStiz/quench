"""mlx-lm reference for the Nemotron-H adapter (GPU; oMLX Python).

Usage: $PY tests/nemotron_h_reference.py MODEL_DIR OUT.json [--tokens N]

Tokenizes fixed prompts with the checkpoint's tokenizer, runs greedy decoding
with mlx-lm, and writes per prompt: the prompt IDs, the greedy IDs, and at each
step the top-5 IDs and logits (to judge near-ties) plus the logit of every
token so a Quench token can be scored against MLX.
"""
import argparse
import json

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

TEXTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Photosynthesis is the process by which green plants",
    "1, 2, 3, 4, 5, 6, 7,",
]


def run(model, ids, n):
    cache = make_prompt_cache(model)
    logits = model(mx.array(ids)[None], cache=cache)[0, -1].astype(mx.float32)
    out, steps = [], []
    for _ in range(n):
        order = mx.argsort(-logits)[:5]
        mx.eval(order, logits)
        steps.append({"top": [int(i) for i in order],
                      "logits": [float(logits[i]) for i in order]})
        tok = int(order[0])
        out.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)[0, -1].astype(mx.float32)
    return out, steps


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("out")
    a.add_argument("--tokens", type=int, default=24)
    args = a.parse_args()
    model, tok = load(args.model)
    cases = []
    for text in TEXTS:
        ids = tok.encode(text)
        out, steps = run(model, ids, args.tokens)
        cases.append({"text": text, "ids": ids, "greedy": out, "steps": steps,
                      "decoded": tok.decode(out)})
        print(json.dumps({"text": text, "ids": len(ids), "greedy": out[:12],
                          "decoded": tok.decode(out)}))
    json.dump(cases, open(args.out, "w"))


if __name__ == "__main__":
    main()
