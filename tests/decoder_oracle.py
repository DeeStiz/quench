"""Shared decoder logits against mlx-lm (a test oracle only).

  python tests/decoder_oracle.py reference MODEL OUT.npz
  python tests/decoder_oracle.py native MODEL OUT.npz
  python tests/decoder_oracle.py compare MODEL OUT.npz build/qwen35_cli build/stages.metallib [DIR]
  python tests/decoder_oracle.py yarn MODEL

reference runs whole token sequences in one uncached pass in float32 on the CPU,
one layer at a time, so that a model needs little more memory than one layer,
and native adds the same in the checkpoint's own precision on the GPU. compare
prefills the first part of each and feeds the rest back one ID at a time, so it
covers chunked prefill and single-row decoding. It keeps Quench's logits in DIR,
if given. Quench must stay as close to the float32 logits as the
reference's own precision does (within a factor), with the same greedy IDs
wherever the float32 margin is clear. A file with F16 scales, such as Llama's, is
held to a mean KL of F16_KL instead: mlx-lm runs it in F16, which is finer than
the BF16 that Quench keeps between kernels. native and compare use the GPU: run
them in an exclusive window. yarn prints the loss on this repository's text with the scale
that mlx-lm gives YaRN's sine and cosine and with none, for checkpoints that
name one the references don't read (docs/runtime.md#shared-decoder).
"""
import json
from pathlib import Path
import sys

import numpy as np

from lfm3_oracle import ROOT, STEPS
import lfm3_oracle

F16_KL = 0.002


def tokenizer(model):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(f"{model}/tokenizer.json")


def sequences(model):
    """(IDs, prompt length): a chat, one odd chunk, and more than two chunks."""
    tok = tokenizer(model)
    if json.loads((Path(model) / "config.json").read_text())["model_type"] == "gpt_oss":
        # Unpack only selected experts. Cover a single step and a prompt
        # longer than the 128-key local window, without an enormous FP32 head.
        code = tok.encode((ROOT / "src/scratch_pool.c").read_text()).ids
        return [(code[:n + STEPS], n) for n in (1, 129)]
    from transformers import AutoTokenizer
    prose = tok.encode("".join((ROOT / f"docs/{name}.md").read_text()
                               for name in ("adding-a-model", "commands"))).ids
    code = tok.encode((ROOT / "src/scratch_pool.c").read_text()).ids
    chat = AutoTokenizer.from_pretrained(model).apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"},
         {"role": "assistant", "content": "The capital of France is Paris. It lies on the Seine, in "
          "the north of the country, and has about two million inhabitants."}], tokenize=False)
    assert len(code) >= 601 and len(prose) >= 2700
    chat = tok.encode(chat, add_special_tokens=False).ids
    return [(ids, len(ids) - STEPS) for ids in (chat, code[:601], prose[:2700])]


def load(model, gpu=False, lazy=False):
    import mlx.core as mx
    from mlx_lm.utils import load_model
    mx.set_default_device(mx.gpu if gpu else mx.cpu)
    return load_model(Path(model), lazy=lazy)[0]


def to_f32(net):
    """FP32 weights, unpacked as they're used so that 8B fits beside other work."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map_with_path
    from mlx_lm.models.mla import QuantizedMultiLinear
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    class Dense(nn.Module):
        def __init__(self, m):
            super().__init__()
            self._m, self.embedding = m, isinstance(m, nn.QuantizedEmbedding)

        def weight(self, rows=...):
            m = self._m
            if getattr(m, "mode", None) == "mxfp4":
                return mx.dequantize(m.weight[rows], m.scales[rows], group_size=m.group_size,
                                     bits=m.bits, mode=m.mode, dtype=mx.float32)
            return mx.dequantize(m.weight[rows], m.scales[rows].astype(mx.float32),
                                 m.biases[rows].astype(mx.float32), m.group_size, m.bits)

        def __call__(self, x):
            if self.embedding:
                return self.weight(x)
            y = x @ self.weight().T
            return y + self._m.bias if "bias" in self._m else y

        def as_linear(self, x):
            return x @ self.weight().T

    class Heads(Dense):  # one matrix per head
        def __call__(self, x, transpose=True):
            w = self.weight()
            return x @ (w.swapaxes(-1, -2) if transpose else w)

    class Experts(Dense):  # one per expert, each unpacked for the rows that take it
        def __call__(self, x, indices, sorted_indices=False):
            ids = np.array(indices).reshape(-1)
            rows = mx.broadcast_to(x[..., 0, :], (*indices.shape, x.shape[-1])).reshape(len(ids), -1)
            order = np.argsort(ids, kind="stable")
            parts = []
            for e in np.unique(ids):
                parts.append(rows[mx.array(np.flatnonzero(ids == e))] @ self.weight(int(e)).T)
                mx.eval(parts[-1])
            y = mx.concatenate(parts)[mx.array(np.argsort(order))]
            y = y.reshape(*indices.shape, 1, -1)
            if "bias" in self._m:
                y = y + mx.expand_dims(self._m.bias[indices], -2)
            return y

    kinds = {nn.QuantizedLinear: Dense, nn.QuantizedEmbedding: Dense, QuantizedMultiLinear: Heads,
             QuantizedSwitchLinear: Experts}
    net.update_modules(tree_map_with_path(lambda _, m: kinds[type(m)](m) if type(m) in kinds else m,
                                          net.leaf_modules(), is_leaf=nn.Module.is_module))
    net.set_dtype(mx.float32)


def logits(net, ids):
    import mlx.core as mx
    y = net(mx.array(ids)[None])[0].astype(mx.float32)
    mx.eval(y)
    return y


def f32_logits(model, sequences, *, gpu=False):
    """The float32 logits of each sequence of IDs. A layer's weights are read when it runs, then dropped."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    net = load(model, gpu=gpu, lazy=True)
    to_f32(net)
    body = net.model
    rows = [body.embed_tokens(mx.array(ids)[None]) for ids in sequences]
    masks = [create_attention_mask(h, None, return_array=True) for h in rows]
    local = None
    if net.args.model_type == "gpt_oss":
        local = [create_attention_mask(h, None, window_size=net.args.sliding_window,
                                       return_array=True) for h in rows]
    for i in range(len(body.layers)):
        use = local if local and body.layer_types[i] == "sliding_attention" else masks
        rows = [body.layers[i](h, mask, None) for h, mask in zip(rows, use)]
        mx.eval(rows)
        body.layers[i] = None
        mx.clear_cache()
    head = net.lm_head if "lm_head" in net else body.embed_tokens.as_linear
    result = []
    for h in rows:
        y = head(body.norm(h))[0].astype(mx.float32)
        mx.eval(y)
        result.append(y)
    return result


def reference(model, out):
    cases = sequences(model)
    result = {f"ids{i}": np.array(ids) for i, (ids, _) in enumerate(cases)}
    for i, y in enumerate(f32_logits(model, [ids for ids, _ in cases])):
        result[f"f32{i}"] = np.array(y[cases[i][1] - 1:-1])
        print("f32", i, len(cases[i][0]), flush=True)
    np.savez(out, **result)


def native(model, saved):
    result = dict(np.load(saved))
    net = load(model, gpu=True)
    for i in range(sum(name.startswith("ids") for name in result)):
        result[f"native{i}"] = np.array(logits(net, result[f"ids{i}"].tolist())[-STEPS - 1:-1])
    np.savez(saved, **result)


def f16(model):
    import mlx.core as mx
    return any(x.dtype == mx.float16 for path in Path(model).glob("*.safetensors")
               for x in mx.load(str(path)).values())


def compare(model, saved, cli, metallib, keep=None):
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
    lfm3_oracle.compare(model, saved, cli, metallib, F16_KL if f16(model) else None, keep)


def yarn(model):
    import mlx.core as mx
    import mlx.nn as nn
    net, tok = load(model), tokenizer(model)
    to_f32(net)
    ropes = [m for _, m in net.named_modules() if hasattr(m, "mscale")]
    assert ropes, "the model has no YaRN positions"
    scale = ropes[0].mscale
    names = ("docs/adding-a-model.md", "docs/hardware.md", "src/scratch_pool.c", "src/chat_lfm3.c")
    for value in (scale, 1.0):
        for rope in ropes:
            rope.mscale = value
        losses = []
        for name in names:
            ids = tok.encode((ROOT / name).read_text()).ids[:1500]
            y = logits(net, ids[:-1])
            losses.append(nn.losses.cross_entropy(y, mx.array(ids[1:]), reduction="mean").item())
        print(f"scale {value:.4f}: loss " + ", ".join(f"{x:.4f}" for x in losses) +
              f", mean {np.mean(losses):.4f}", flush=True)


if __name__ == "__main__":
    {"reference": reference, "native": native, "compare": compare, "yarn": yarn}[sys.argv[1]](*sys.argv[2:])
