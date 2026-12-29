"""Nemotron-Labs-Dory2.0 in float32 numpy: the CPU reference for the Metal adapter.

Written from the published modelling code (NVIDIA's vLLM and llama.cpp branches)
and kept independent of Quench. It reads the BF16 checkpoint and the packed one
(NVFP4 and MXFP8), one matrix at a time, so it needs about 2 GiB.

    python3.15 -I tests/dory2_reference.py MODEL OUT.npz IDS [IDS ...]
        [--loops N] [--rows]

Each IDS is a comma-separated token list or a file holding one, and is an
independent sequence. OUT gets `logits<i>` (every row with --rows, else the
last), and `visits<i>`: the last row after the embedding, each layer visit, and
the final norm.
"""
import argparse
import json
import mmap
import os
import struct

import numpy as np

F = np.float32
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], F)
E2M1 = np.concatenate([E2M1, -E2M1])


def e4m3_table():
    code = np.arange(256)
    e, m = code >> 3 & 15, code & 7
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7.0))
    return (np.where(code & 128, -1, 1) * v).astype(F)


E4M3 = e4m3_table()


class Weights:
    """Tensors of a safetensors folder as float32, unpacked when asked for."""

    def __init__(self, folder):
        self.at = {}
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".safetensors"):
                continue
            with open(os.path.join(folder, name), "rb") as f:
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            size = struct.unpack("<Q", data[:8])[0]
            for key, t in json.loads(data[8:8 + size]).items():
                if key != "__metadata__":
                    begin, end = t["data_offsets"]
                    self.at[key] = (data, 8 + size + begin, end - begin, t["dtype"], t["shape"])

    def codes(self, key, rows=None):
        data, at, size, dtype, shape = self.at[key]
        if rows is None:
            return np.frombuffer(data, np.uint8, size, at), dtype, shape
        step = size // shape[0]
        out = np.stack([np.frombuffer(data, np.uint8, step, at + int(r) * step) for r in rows])
        return out.reshape(-1), dtype, [len(rows)] + shape[1:]

    def tensor(self, key, rows=None):
        raw, dtype, shape = self.codes(key, rows)
        if dtype == "BF16":
            return (raw.view("<u2").astype(np.uint32) << 16).view(F).reshape(shape)
        if dtype == "F32":
            return raw.view(F).reshape(shape)
        raise ValueError(f"{key}: {dtype}")

    def matrix(self, name, rows=None):
        key = name + ".weight"
        if name + ".weight_scale" not in self.at:
            return self.tensor(key, rows)
        raw, dtype, shape = self.codes(key, rows)
        scale, kind, _ = self.codes(name + ".weight_scale", rows)
        if dtype == "F8_E4M3" and kind == "U8":  # MXFP8: a power of two per 32 weights
            w, step = E4M3[raw], np.ldexp(F(1), scale.astype(np.int32) - 127)
        elif dtype == "U8" and kind == "F8_E4M3":  # NVFP4: two codes a byte, low half first
            w = E2M1[np.stack([raw & 15, raw >> 4], -1).reshape(-1)]
            step = E4M3[scale] * self.tensor(name + ".weight_scale_2")
        else:
            raise ValueError(f"{key}: {dtype} with {kind}")
        w = w.reshape(len(step), -1) * step[:, None]
        return w.reshape(shape[0], -1).astype(F)

    def linear(self, name, x):
        y = x @ self.matrix(name).T
        return y + self.tensor(name + ".bias") if name + ".bias" in self.at else y


def sigmoid(x):
    return np.exp(-np.logaddexp(F(0), -x))


def softplus(x):
    return np.logaddexp(F(0), x)


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + F(eps))


def unit(x):
    return x / np.sqrt(np.sum(x * x, -1, keepdims=True) + F(1e-6))


class Dory2:
    def __init__(self, folder, loops=0):
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            self.c = c = json.load(f)
        self.w = Weights(folder)
        self.loops = loops or c["n_recurrent_loops"]

    def condition(self, step):
        """The conditioning vector of one loop; `step == loops` is the output block."""
        top = self.c["loop_conditioning_max_loops"]
        size = self.c["loop_conditioning_hidden_size"]
        half = size // 2
        freqs = np.exp(-np.log(100.0) * np.arange(half) / half)
        parts = []
        for value in (min(1.0, (step + 1) / self.loops), min(self.loops, top) / top):
            angle = value * freqs * 100
            parts += [np.cos(angle), np.sin(angle)]
        h = self.w.linear("model.loop_conditioner.mlp.0", np.concatenate(parts).astype(F))
        return self.w.linear("model.loop_conditioner.mlp.2", h * sigmoid(h))

    def attention(self, p, x):
        c, w = self.c, self.w
        heads, groups, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        n = len(x)
        q = w.linear(p + "q_proj", x).reshape(n, heads, d)
        k = w.linear(p + "k_proj", x).reshape(n, groups, d)
        v = w.linear(p + "v_proj", x).reshape(n, groups, d)
        out = np.empty((n, heads, d), F)
        mask = np.triu(np.full((n, n), -np.inf, F), 1)
        for h in range(heads):
            g = h * groups // heads
            s = q[:, h] @ k[:, g].T / F(np.sqrt(d)) + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            out[:, h] = s / s.sum(-1, keepdims=True) @ v[:, g]
        return w.linear(p + "o_proj", out.reshape(n, -1))

    def gdp(self, p, x):
        c, w = self.c, self.w
        m, hv, dv = c["linear_num_householder"], c["linear_num_value_heads"], c["linear_value_head_dim"]
        hk, dk, taps = c["linear_num_key_heads"], c["linear_key_head_dim"], c["linear_conv_kernel_dim"]
        n = len(x)
        z, a, b = (w.linear(p + s, x) for s in ("z_proj", "a_proj", "b_proj"))
        joined = np.concatenate([w.linear(p + s, x) for s in ("v_proj", "k_proj", "q_proj")], -1)
        padded = np.concatenate([np.zeros((taps - 1, joined.shape[1]), F), joined])
        taps_w = w.tensor(p + "conv1d.weight")[:, 0]
        y = sum(padded[t:t + n] * taps_w[:, t] for t in range(taps))
        y = y * sigmoid(y)
        v, k, q = np.split(y, [m * hv * dv, m * (hv * dv + hk * dk)], -1)
        v = v.reshape(n, m, hv, dv)
        k = unit(k.reshape(n, m, hk, dk))
        q = unit(q.reshape(n, hk, dk)) * F(dk ** -0.5)
        beta = sigmoid(b).reshape(n, m, hv)
        decay = np.exp(-np.exp(w.tensor(p + "A_log")) * softplus(a + w.tensor(p + "dt_bias")))
        share = hv // hk
        state = np.zeros((hk, share, dv, dk), F)
        out = np.empty((n, hk, share, dv), F)
        for t in range(n):
            state *= decay[t].reshape(hk, share, 1, 1)
            for j in range(m):
                error = v[t, j].reshape(hk, share, dv) - np.einsum("gsvk,gk->gsv", state, k[t, j])
                error *= beta[t, j].reshape(hk, share, 1)
                state += error[..., None] * k[t, j][:, None, None]
            out[t] = np.einsum("gsvk,gk->gsv", state, q[t])
        y = (out.reshape(n, -1) * z * sigmoid(z)).reshape(n, hk, -1)
        y = rms(y, 1e-5).reshape(n, -1) * w.tensor(p + "norm.weight")
        return w.linear(p + "out_proj", y)

    def layer(self, i, x, cond):
        p, w = f"model.layers.{i}.", self.w
        y = rms(x, self.c["rms_norm_eps"]) * w.tensor(p + "norm.weight")
        gate = F(1)
        if cond is not None:
            q = p + "loop_conditioning."
            y = (1 + w.linear(q + "gamma_head", cond)) * y + w.linear(q + "beta_head", cond)
            down = w.linear(q + "down_proj", y) * w.linear(q + "adapter_gate", cond)
            y = y + w.linear(q + "up_proj", down)
            gate = 1 + w.linear(q + "gate_head", cond)
        p += "mixer."
        kind = self.c["layer_types"][i]
        if kind == "mlp":
            y = w.linear(p + "down_proj", np.maximum(w.linear(p + "up_proj", y), 0) ** 2)
        else:
            y = (self.gdp if kind == "linear_attention" else self.attention)(p, y)
        return x + gate * y

    def run(self, ids, every_row=False):
        c, w = self.c, self.w
        x = w.tensor("model.embed_tokens.weight", ids)
        visits = [x[-1]]

        def block(x, first, count, cond):
            for i in range(first, first + count):
                x = self.layer(i, x, cond)
                visits.append(x[-1])
            return x

        first, middle, last = (c[k] for k in ("n_input_layers", "n_recurrent_layers", "n_output_layers"))
        x = state = entry = block(x, 0, first, None)
        for t in range(self.loops):
            cond, seam = self.condition(t), "model.loop_seam."
            x = loop_input = state + entry
            if t:
                x = rms(x, c["rms_norm_eps"]) * w.tensor(seam + "entry_norm.weight")
                x = (1 + w.linear(seam + "entry_gamma", cond)) * x + w.linear(seam + "entry_beta", cond)
                x = x + w.linear(seam + "input_mix", cond) * entry
            x = block(x, first, middle, cond)
            step = sigmoid(w.linear("model.state_update.proj", loop_input))
            step = step * softplus(w.tensor("model.state_update.base_alpha_raw"))
            state = state + ((t == 0) + w.linear(seam + "exit_gate", cond)) * step * (x - state)
        x = block(state, first + middle, last, self.condition(self.loops))
        x = rms(x, c["rms_norm_eps"]) * w.tensor("model.norm_f.weight")
        visits.append(x[-1])
        rows = x if every_row else x[-1:]
        logits = np.concatenate([rows @ w.matrix("lm_head", range(r, min(r + 8192, c["vocab_size"]))).T
                                 for r in range(0, c["vocab_size"], 8192)], -1)
        return logits, np.stack(visits)


def token_list(text):
    if os.path.exists(text):
        with open(text, encoding="utf-8") as f:
            text = f.read()
    return [int(t) for t in text.replace(",", " ").split()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("ids", nargs="+", type=token_list)
    parser.add_argument("--loops", type=int, default=0)
    parser.add_argument("--rows", action="store_true")
    args = parser.parse_args()
    model = Dory2(args.model, args.loops)
    out = {}
    for i, ids in enumerate(args.ids):
        out[f"logits{i}"], out[f"visits{i}"] = model.run(ids, args.rows)
        top = np.argsort(-out[f"logits{i}"][-1])[:5]
        print(i, len(ids), "top:", [(int(t), round(float(out[f"logits{i}"][-1, t]), 3)) for t in top])
    np.savez(args.out, **out)


if __name__ == "__main__":
    main()
