"""mlx-lm long-prompt reference and timing for the Nemotron-H adapter (GPU).

Usage: $PY tests/nemotron_h_long_reference.py MODEL_DIR TEXT_FILE OUT.json
       [--prompt-tokens N] [--tokens N]

Takes the first N tokens of TEXT_FILE as the prompt, writes the same record
shape as nemotron_h_reference.py (one case) and prints MLX prefill and decode
timing (prompt in one call; decode one token per call, evaluated each step).
"""
import argparse
import json
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("text")
    a.add_argument("out")
    a.add_argument("--prompt-tokens", type=int, default=4000)
    a.add_argument("--tokens", type=int, default=64)
    args = a.parse_args()
    model, tok = load(args.model)
    ids = tok.encode(open(args.text).read())[: args.prompt_tokens]
    # Warm the kernels on a short prompt first.
    c = make_prompt_cache(model)
    mx.eval(model(mx.array(ids[:64])[None], cache=c))

    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    logits = model(mx.array(ids)[None], cache=cache)[0, -1].astype(mx.float32)
    mx.eval(logits)
    prefill = time.perf_counter() - t0
    out, steps = [], []
    t1 = time.perf_counter()
    for _ in range(args.tokens):
        order = mx.argsort(-logits)[:5]
        mx.eval(order, logits)
        steps.append({"top": [int(i) for i in order],
                      "logits": [float(logits[i]) for i in order]})
        t = int(order[0])
        out.append(t)
        logits = model(mx.array([[t]]), cache=cache)[0, -1].astype(mx.float32)
    mx.eval(logits)
    decode = time.perf_counter() - t1
    json.dump([{"text": f"{args.text}[:{len(ids)}]", "ids": ids, "greedy": out,
                "steps": steps, "decoded": tok.decode(out)}], open(args.out, "w"))
    print(json.dumps({"prompt": len(ids), "mlx_prefill_s": round(prefill, 3),
                      "mlx_prefill_tok_s": round(len(ids) / prefill, 1),
                      "mlx_decode_tok_s": round(args.tokens / decode, 1),
                      "peak_gib": round(mx.get_peak_memory() / 2**30, 2),
                      "decoded": tok.decode(out)[:200]}))


if __name__ == "__main__":
    main()
