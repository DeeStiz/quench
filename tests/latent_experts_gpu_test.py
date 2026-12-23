"""Latent attention and expert layers against mlx-lm, on tiny random models (GPU).

  python tests/latent_experts_gpu_test.py make DIR
  python tests/latent_experts_gpu_test.py run DIR build/qwen35_cli build/stream_cli build/stages.metallib

make writes models of one and three layers in GLM-4.7-Flash's design, in 4, 5, 6 and 8
bits, with mlx-lm's logits for them in float32 and in BF16. It needs only the
CPU. run compares Quench's logits: prompts of one row up to several chunks, then
one row at a time. The median error of a prompt's rows against float32 may be at
most LIMIT times that of mlx-lm's BF16. (Not the largest: random routers nearly
tie, so in any precision a few rows take another expert.) Replies with copied
drafts must equal the plain ones up to a near tie: a block that crosses 128, 256,
... positions splits the cached rows into other parts than a single row does, and
so rounds differently. Where a reply leaves the plain one, both choices must be
within TIE of float32's best, in standard deviations of its logits. With experts
that is too strict for single IDs: rounding can send a row to another expert, and
mlx-lm's own BF16 replies to such prompts have up to 13 of 200 IDs further off than
TIE, by as much as 1.3. There at most FAR of a reply's IDs may be. Experts keep no
state, so the model without them, "attention", is the one that shows a wrong
cached row. run saves the replies as replies.json beside each model. A prompt so
long that keys and values no longer fit for all heads at once must give the same
logits in chunks that compute them and in short ones that don't, up to SAME. run
it inside the GPU guard.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

STEPS, VOCAB, CHUNK, LIMIT = 6, 1024, 256, 3.0
TIE = 0.05  # the engine's own error is about 0.01, and the largest of 1,024 IDs is some four times that
FAR = 0.1
PROMPTS = (1, 2, 15, 16, 17, 191, 192, 255, 700)
LONG, SAME = 18000, 0.03  # rows, and the error between two roundings of one prompt
# Sizes that the 30B model has not: heads, a query bottleneck and experts of
# other widths, and two shared experts.
SHAPES = {
    "attention": {"num_hidden_layers": 1},  # and a dense MLP, no experts
    "small": {},
    "wide": {"num_attention_heads": 12, "num_key_value_heads": 12, "q_lora_rank": 192, "num_experts_per_tok": 7,
             "n_routed_experts": 48, "moe_intermediate_size": 512, "n_shared_experts": 2},
}
BASE = {
    "model_type": "glm4_moe_lite", "architectures": ["Glm4MoeLiteForCausalLM"], "vocab_size": VOCAB,
    "hidden_size": 512, "intermediate_size": 1024, "moe_intermediate_size": 192, "num_hidden_layers": 3,
    "num_attention_heads": 4, "num_key_value_heads": 4, "n_shared_experts": 1, "n_routed_experts": 16,
    "routed_scaling_factor": 1.8, "kv_lora_rank": 512, "q_lora_rank": 128, "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 192, "v_head_dim": 256, "topk_method": "noaux_tc", "norm_topk_prob": True, "n_group": 1,
    "topk_group": 1, "num_experts_per_tok": 4, "first_k_dense_replace": 1, "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-5, "rope_theta": 1e6, "attention_bias": False, "tie_word_embeddings": False,
    "num_nextn_predict_layers": 0, "eos_token_id": VOCAB - 1,
}
CASES = [("attention", 4)] + [("small", bits) for bits in (4, 5, 6, 8)] + [("wide", bits) for bits in (4, 8)]


def make(folder):
    import mlx.core as mx
    from mlx.utils import tree_map_with_path
    from mlx_lm.models.glm4_moe_lite import Model, ModelArgs
    from mlx_lm.utils import quantize_model, save_config, save_model
    from decoder_oracle import logits, to_f32
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(3)
    ids = [rng.integers(0, VOCAB - 1, n + STEPS).tolist() for n in PROMPTS]
    for name, bits in CASES:
        mx.random.seed(len(name) * 10 + bits)
        config = BASE | SHAPES[name]
        net = Model(ModelArgs.from_dict(config))

        def weight(path, x):
            if path.endswith("e_score_correction_bias"):
                return mx.random.normal(x.shape) * 0.05
            if "norm" in path:
                return (1 + 0.2 * mx.random.normal(x.shape)).astype(mx.bfloat16)
            # Soft attention, whose rounding errors stay small, and layers whose
            # output counts beside what it is added to.
            gain = 0.4 if "q_b_proj" in path else 40 if "embed_tokens" in path else 1.5
            return (mx.random.normal(x.shape) * gain / x.shape[-1] ** 0.5).astype(mx.bfloat16)
        net.update(tree_map_with_path(weight, net.parameters()))
        net, config = quantize_model(net, config, 64, bits)
        root = Path(folder) / f"{name}-{bits}"
        root.mkdir(parents=True, exist_ok=True)
        save_model(root, net)
        save_config(config, root / "config.json")
        saved = {f"ids{i}": np.array(x) for i, x in enumerate(ids)}
        for kind in ("bf16", "f32"):
            if kind == "f32":
                to_f32(net)
            for i, x in enumerate(ids):
                saved[f"{kind}{i}"] = np.array(logits(net, x)[-STEPS - 1:-1])
        np.savez(root / "reference.npz", **saved)
        print(root, flush=True)


def talk(cli, *lines):
    run = subprocess.run([cli], input="".join(json.dumps(x) + "\n" for x in lines), text=True, capture_output=True)
    if run.returncode:
        sys.exit(run.stderr[-2000:] + run.stdout[-2000:])
    return [json.loads(line) for line in run.stdout.splitlines()]


def error(got, truth):
    spread = truth - truth.mean(-1, keepdims=True)
    return np.sqrt(((got - truth) ** 2).mean(-1) / (spread ** 2).mean(-1))


def leaves(root, ids, plain, other, experts):
    """Where a reply leaves the plain one, how far below float32's best the choices there are, the
    larger share of both replies' IDs that are further below it than TIE, and whether that passes;
    or None. CPU only."""
    if plain == other:
        return None
    from decoder_oracle import f32_logits
    at = next((i for i, (a, b) in enumerate(zip(plain, other)) if a != b), None)
    if at is None:
        return len(plain), float("inf"), 1.0, False  # one just stops
    below = []
    for out, y in zip((plain, other), f32_logits(root, [ids + plain[:-1], ids + other[:-1]])):
        y = np.array(y[len(ids) - 1:])
        below.append((y.max(-1) - y[np.arange(len(out)), out]) / y.std(-1))
    gap, far = float(max(x[at] for x in below)), float(max((x > TIE).mean() for x in below))
    return at, gap, far, far <= FAR if experts else gap <= TIE


def run_all(folder, cli, stream, metallib):
    failed = 0
    for name, bits in CASES:
        root = Path(folder) / f"{name}-{bits}"
        saved = np.load(root / "reference.npz")
        base = {"model": str(root), "metallib": metallib, "capacity": 2048, "chunk": CHUNK}
        ids = [saved[f"ids{i}"].tolist() for i in range(len(PROMPTS))]
        talk(cli, {"open": base}, *({"ids": x[:n], "max_tokens": STEPS, "force": x[n:], "dump": str(root / str(n))}
                                    for n, x in zip(PROMPTS, ids)), {"close": True})
        for i, n in enumerate(PROMPTS):
            raw = np.fromfile(root / f"{n}.logits", np.uint16).astype(np.uint32) << 16
            got, truth = raw.view(np.float32).reshape(STEPS, -1), saved[f"f32{i}"]
            mine, theirs = error(got, truth), error(saved[f"bf16{i}"], truth)
            ok = np.median(mine) <= LIMIT * np.median(theirs)
            failed += not ok
            if not ok or n == PROMPTS[-1]:
                print(f"{'ok' if ok else 'FAILED':6} {name}, {bits} bits, {n} rows: error {mine[0]:.4f} after the "
                      f"prompt, median {np.median(mine):.4f} (mlx-lm in BF16 {np.median(theirs):.4f})", flush=True)
        if name == "wide":
            x = (ids[-1] * (LONG // len(ids[-1]) + 1))[:LONG + STEPS]
            long = []
            for chunk in (100, 1024):
                talk(cli, {"open": base | {"capacity": LONG + 64, "chunk": chunk}},
                     {"ids": x[:LONG], "max_tokens": STEPS, "force": x[LONG:], "dump": str(root / f"long{chunk}")},
                     {"close": True})
                raw = np.fromfile(root / f"long{chunk}.logits", np.uint16).astype(np.uint32) << 16
                long.append(raw.view(np.float32).reshape(STEPS, -1))
            apart = np.median(error(long[1], long[0]))
            ok = apart <= SAME
            failed += not ok
            print(f"{'ok' if ok else 'FAILED':6} {name}, {bits} bits, {LONG} rows: chunks of 1024 and of 100 are "
                  f"{apart:.4f} apart", flush=True)
        prompts = [x[:24] * 3 for x in ids if len(x) >= 24]
        replies = [talk(stream, {"open": base | {"copy_gram": gram}},
                        *({"ids": x, "max_tokens": 200} for x in prompts), {"close": True})[1:-1] for gram in (0, 2)]
        (root / "replies.json").write_text(json.dumps([prompts, *([r["out"] for r in x] for x in replies)]))
        parted = [leaves(root, x, a["out"], b["out"], name != "attention") for x, a, b in zip(prompts, *replies)]
        good = all(p is None or p[3] for p in parted)
        used = sum(b["accepted"] for b in replies[1]), sum(b["proposed"] for b in replies[1])
        failed += not good or not used[1]
        print(f"{'ok' if good and used[1] else 'FAILED':6} {name}, {bits} bits, copied drafts: {parted.count(None)} of "
              f"{len(parted)} replies the same, {used[0]} of {used[1]} IDs accepted"
              + "".join(f", one leaves at ID {p[0]}, {p[1]:.4f} below the best, {p[2]:.1%} of IDs far off" for p in parted if p), flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    {"make": make, "run": run_all}[sys.argv[1]](*sys.argv[2:])
