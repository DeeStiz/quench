"""Repeat the draft steps that tests/gemma4_draft_bench.c dumped, in FP32 on the CPU.

  python -I tests/gemma4_draft_reference.py DUMP DRAFT

DRAFT is Google's assistant folder or a GGUF file. The draft model here is
written from its published configuration with numpy alone, and shares nothing with
the engine but the dump: the target's caches, its residual row, its norm's output
and its scaled embedding of each token. The engine packs the matrices to 8 bits and
computes in BF16, so logits differ a little. Prints how much, and fails where the
two choose tokens that FP32 doesn't put close together.
"""
import json
from pathlib import Path
import struct
import sys

import numpy as np

MARGIN = 0.5


def bf16(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


def safetensors(path):
    with open(path, "rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
        for name, t in header.items():
            if name == "__metadata__" or t["dtype"] != "BF16":
                continue
            begin, end = t["data_offsets"]
            f.seek(8 + size + begin)
            yield name, bf16(f.read(end - begin)).reshape(t["shape"])


NAMES = {"token_embd": "model.embed_tokens", "output_norm": "model.norm",
         "nextn.pre_projection": "pre_projection", "nextn.post_projection": "post_projection",
         "attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj",
         "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
         "post_attention_norm": "post_attention_layernorm", "ffn_norm": "pre_feedforward_layernorm",
         "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
         "post_ffw_norm": "post_feedforward_layernorm", "layer_output_scale": "layer_scalar"}


def gguf(path):
    with open(path, "rb") as f:
        def read(kind):
            return struct.unpack("<" + kind, f.read(struct.calcsize("<" + kind)))

        def value(kind):
            if kind == 8:
                return f.read(read("Q")[0])
            if kind == 9:
                inner, n = read("IQ")
                return [value(inner) for _ in range(n)]
            return read({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q",
                         11: "q", 12: "d"}[kind])[0]
        magic, _, tensors, keys = read("4sIQQ")
        assert magic == b"GGUF"
        for _ in range(keys):
            f.read(read("Q")[0])
            value(read("I")[0])
        index = []
        for _ in range(tensors):
            name = f.read(read("Q")[0]).decode()
            shape = read(f"{read('I')[0]}Q")
            index.append((name, shape, *read("IQ")))
        base = (f.tell() + 31) // 32 * 32
        for name, shape, kind, offset in index:
            if name == "rope_freqs.weight":
                continue
            n = int(np.prod(shape))
            f.seek(base + offset)
            if kind == 0:
                x = np.frombuffer(f.read(n * 4), "<f4")
            else:
                assert kind == 8, f"{name} is not Q8_0"
                blocks = np.frombuffer(f.read(n // 32 * 34), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
                x = (blocks["d"].astype(np.float32)[:, None] * blocks["q"]).reshape(-1)
            stem = name.removesuffix(".weight")
            prefix = ""
            if stem.startswith("blk."):
                _, layer, stem = stem.split(".", 2)
                prefix = f"model.layers.{layer}."
            end = "" if stem == "layer_output_scale" else ".weight"
            yield prefix + NAMES[stem] + end, x.reshape(shape[::-1])


def norm(x, w):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6) * w


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def rotate(q, position, full):
    d = q.shape[-1]
    turns = np.zeros(d // 2)
    used = d // 8 if full else d // 2  # a quarter of the pairs in full layers
    turns[:used] = position * (1e6 if full else 1e4) ** (-np.arange(used) * 2.0 / d)
    a, b = q[..., :d // 2], q[..., d // 2:]
    c, s = np.cos(turns), np.sin(turns)
    return np.concatenate([a * c - b * s, b * c + a * s], -1).astype(np.float32)


def step(w, cache, row, heads, position):
    x = w["pre_projection.weight"] @ row
    for i in range(4):
        p = f"model.layers.{i}."
        full = i == 3
        keys, values = cache[full]
        kv, d = keys.shape[1:]
        q = w[p + "self_attn.q_proj.weight"] @ norm(x, w[p + "input_layernorm.weight"])
        q = rotate(norm(q.reshape(heads, d), w[p + "self_attn.q_norm.weight"]), position, full)
        out = []
        for h in range(heads):
            source = h // (heads // kv)
            scores = keys[:, source] @ q[h]
            share = np.exp(scores - scores.max())
            out.append(share / share.sum() @ values[:, source])
        x = x + norm(w[p + "self_attn.o_proj.weight"] @ np.concatenate(out),
                     w[p + "post_attention_layernorm.weight"])
        y = norm(x, w[p + "pre_feedforward_layernorm.weight"])
        y = gelu(w[p + "mlp.gate_proj.weight"] @ y) * (w[p + "mlp.up_proj.weight"] @ y)
        x = x + norm(w[p + "mlp.down_proj.weight"] @ y, w[p + "post_feedforward_layernorm.weight"])
        x = x * w[p + "layer_scalar"]
    x = norm(x, w["model.norm.weight"])
    return w["model.embed_tokens.weight"] @ x, w["post_projection.weight"] @ x


def main():
    dump, draft = Path(sys.argv[1]), Path(sys.argv[2])
    if draft.is_dir():
        draft = draft / "model.safetensors"
    w = dict((safetensors if draft.suffix == ".safetensors" else gguf)(draft))
    with open(dump, "rb") as f:
        T, H, _, heads, kv, full_kv, rows, position, _, steps, V = struct.unpack("<11I", f.read(44))

        def take(*shape):
            return bf16(f.read(int(np.prod(shape)) * 2)).reshape(shape)
        cache = [(take(rows, kv, 256), take(rows, kv, 256)),
                 (take(position, full_kv, 512), take(position, full_kv, 512))]
        take(T)  # the residual row, whose norm is in the first input
        got = []
        for _ in range(steps):
            pair = take(2 * T)
            token, confidence = struct.unpack("<If", f.read(8))
            got.append((pair, token, confidence, take(V)))
    assert w["pre_projection.weight"].shape == (H, 2 * T)
    failed, hidden = 0, got[0][0][T:]
    for i, (pair, token, confidence, logits) in enumerate(got):
        near = np.linalg.norm(pair[T:] - hidden) / np.linalg.norm(hidden)
        want, hidden = step(w, cache, np.concatenate([pair[:T], hidden]), heads, position)
        want[[258882, 258883]] = logits[[258882, 258883]] = -np.inf
        best = int(want.argmax())
        gap = float(want[best] - want[token])
        share = np.exp(want - want[best])
        sure = float(share[token] / share.sum())
        finite = np.isfinite(want)
        off = logits[finite] - want[finite]
        ok = gap < MARGIN and abs(sure - confidence) < 0.1 and near < 0.1
        failed += not ok
        print(f"{'ok' if ok else 'FAILED':6} step {i + 1}: token {token} (FP32 {best}, gap {gap:.3f}), "
              f"confidence {confidence:.3f} (FP32 {sure:.3f}), logits off by {np.sqrt(np.mean(off ** 2)):.3f} "
              f"rms and {np.abs(off).max():.2f} at most, input row off by {near:.4f}")
    return failed


if __name__ == "__main__":
    sys.exit(main())
