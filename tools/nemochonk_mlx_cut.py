#!/usr/bin/env python3
"""Check the engine on the oQ4e layout without a Mac that holds the whole model
(docs/nemochonk.md#mlx-files). Test tooling.

    write   the first blocks of Mistral's release as an MLX file in the oQ4e
            layout: --config is the published export's config.json, whose
            quantization block decides every format (numpy, CPU)
    quench  greedy runs of build/stream_cli over it, in the GPU window
    truth   the same positions from tools/nemochonk_reference.py in FP32, over
            weights this file decodes from the MLX file itself (torch, CPU)
    judge   compare them

The cut model is no use as a model. Its layers, file layout and code paths are
the published file's.
"""
import argparse
import json
import mmap
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemochonk_convert as nc  # noqa: E402

LM = "language_model.model."
NP = {"U8": np.uint8, "U32": np.uint32, "BF16": np.uint16, "F32": np.float32}
# Release module under a sublayer -> module under language_model.model.layers.N.
RENAME = [("attention_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"),
          ("attention_connection.reader", "attention_wide_residual"),
          ("attention_connection.writer.discount", "attention_wide_residual"),
          ("attention_connection.writer", "attention_wide_residual"),
          ("ffn_connection.reader", "ffn_wide_residual"),
          ("ffn_connection.writer.discount", "ffn_wide_residual"),
          ("ffn_connection.writer", "ffn_wide_residual"),
          ("shortcut_moe_reader", "mlp.shortcut_wide_residual"),
          ("shortcut_moe_pre_norm", "mlp.shortcut_norm"), ("attention.decay", "self_attn"),
          ("attention.indexer", "self_attn.indexer"), ("attention.o_norm", "self_attn.o_norm"),
          ("attention.wo", "self_attn.o_proj"), ("ffn.ffn", "mlp"), ("gate", "mlp.gate"),
          ("router_biases", "mlp.router_biases"), ("shared_experts", "mlp.shared_experts"),
          ("routed_expert", "mlp.routed_expert")]
TOP = {"tok_embeddings.weight": LM + "embed_tokens.weight", "norm.weight": LM + "norm.weight",
       "output.weight": "language_model.lm_head.weight",
       "wide_residual_readout.read_logit": LM + "wide_residual_readout.read_logit"}
# Vectors the export widens to F32.
WIDE = ("_logit", ".A_log", ".dt_bias", ".router_biases")
# Matrices and convolutions joined by rows, in this order.
JOINED = {"M": [("self_attn.wqkv_gate.weight", "attention.{}.weight", ("wq", "wk", "wv", "wo_gate")),
                ("self_attn.w_decay_beta.weight", "attention.{}.weight", ("w_decay", "w_beta")),
                ("self_attn.conv1d.weight", "attention.{}_conv1d.weight", ("q", "k", "v"))],
          "*": [("self_attn.qkv_proj.weight", "attention.{}.weight", ("wq", "wk", "wv"))]}


def blocks(pattern):
    """Sublayer index -> block, and each block's mixer."""
    of, mixers = [], []
    for symbol in pattern:
        if symbol in "M*":
            mixers.append(symbol)
        of.append(len(mixers) - 1)
    return of, mixers


def rename(rel):
    for old, new in RENAME:
        if rel.startswith(old) and rel[len(old):len(old) + 1] in (".", "_", ""):
            return new + rel[len(old):]
    raise KeyError(rel)


# ---- write ------------------------------------------------------------------


def write(a):
    src = nc.Source(a.release)
    config = json.loads(Path(a.config).read_text())
    text, formats = config["text_config"], config["quantization"]
    of, mixers = blocks(text["hybrid_layer_pattern"])
    cut = of.index(a.blocks) if a.blocks < len(mixers) else len(of)
    text.update(num_hidden_layers=a.blocks, hybrid_layer_pattern=text["hybrid_layer_pattern"][:cut])
    for key in ("layer_types", "ffn_layer_types", "index_topk_pattern"):
        text[key] = text[key][:a.blocks]
    items = {}  # name -> (dtype, shape, function giving the bytes)

    def affine(name, get, rows, cols):
        """A matrix in the format the published config gives its module."""
        module = name.removesuffix(".weight")
        f = formats.get(module)
        if not f:
            items[name] = "BF16", [rows, cols], lambda: get()
            return
        assert f["mode"] == "affine" and f["group_size"] == 64, (module, f)
        made = {}

        def part(field):
            if not made:
                made["q"] = nc.quantize(nc.bf16_value(get()), f["bits"], 64)
            return getattr(made["q"], field)
        items[name] = "U32", [rows, cols * f["bits"] // 32], lambda: part("codes")
        for field in ("scales", "biases"):
            items[f"{module}.{field}"] = "BF16", [rows, cols // 64], lambda field=field: part(field)

    def add(name, sources):
        """One tensor from release tensors joined by rows."""
        shapes = [src.shape(s) for s in sources]
        kinds = {src.dtype(s) for s in sources}
        rows = sum(s[0] for s in shapes)

        def get():
            return np.concatenate([src.read(s) for s in sources])
        if len(shapes[0]) == 2 and "conv1d" not in name:
            assert kinds == {"BF16"}
            affine(name, get, rows, shapes[0][1])
        elif name.endswith(WIDE):
            items[name] = "F32", shapes[0], lambda: src.float32(sources[0])
        else:
            tail = [1] if "conv1d" in name else []
            items[name] = kinds.pop(), [rows, *shapes[0][1:], *tail], get

    for old, new in TOP.items():
        add(new, [old])
    names = [n for n in src.where if n.startswith("layers.") and int(n.split(".")[1]) < cut]
    experts = {}
    for n in names:
        _, sub, rel = n.split(".", 2)
        layer = f"{LM}layers.{of[int(sub)]}."
        joined = JOINED[mixers[of[int(sub)]]]
        parts = {template.format(p) for _, template, ps in joined for p in ps}
        if rel.startswith("experts."):
            experts.setdefault((layer, sub), 0)
            experts[layer, sub] += rel.endswith(".w1.weight")
        elif rel in parts:
            for name, template, ps in joined:
                if rel == template.format(ps[0]):
                    add(layer + name, [f"layers.{sub}.{template.format(p)}" for p in ps])
        elif not rel.endswith("qscale_weight"):
            add(layer + rename(rel), [n])
    for (layer, sub), count in experts.items():
        for w in ("w1", "w2"):
            module, old = f"{layer}mlp.switch_mlp.{w}", f"layers.{sub}.experts.{{}}.{w}."
            assert formats[module] == {"bits": 4, "group_size": 32, "mode": "mxfp4"}, formats[module]
            for suffix, new, dtype in (("weight", "weight", "U32"), ("weight_scale", "scales", "U8")):
                rows, width = src.shape(old.format(0) + suffix)

                def get(old=old, suffix=suffix, count=count):
                    every = [old.format(e) + suffix for e in range(count)]
                    got = src.read_many(every)
                    return np.stack([got[n] for n in every])
                items[f"{module}.{new}"] = \
                    dtype, [count, rows, width // (4 if dtype == "U32" else 1)], get
    config["quantization"] = {k: v for k, v in formats.items()
                              if not isinstance(v, dict) or k + ".weight" in items}
    config.pop("quantization_config", None)
    out = Path(a.out)
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config))
    header, at = {"__metadata__": {"format": "mlx"}}, 0
    for name, (dtype, shape, _) in items.items():
        size = int(np.prod(shape)) * NP[dtype]().itemsize
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (len(head) % 2 == 0)  # an odd length, as published: no tensor is aligned
    with open(out / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for name, (_, shape, get) in items.items():
            data = np.ascontiguousarray(get())
            begin, end = header[name]["data_offsets"]
            assert data.nbytes == end - begin and f.tell() == 8 + len(head) + begin, name
            f.write(data.tobytes())
    print(f"{out}: {a.blocks} blocks, {len(items)} tensors, {at / 2**30:.2f} GiB")


# ---- the reference's view of the MLX file -----------------------------------


class Export:
    """The interface of nemochonk_reference.Checkpoint over an MLX file. Affine
    matrices come back as code * scale + bias in FP32."""

    def __init__(self, root, release):
        import torch
        self.torch, root = torch, Path(root)
        self.config = json.loads((root / "config.json").read_text())
        pattern = self.config["text_config"]["hybrid_layer_pattern"]
        self.params = json.loads((Path(release).expanduser() / "params.json").read_text())
        self.params.update(hybrid_layer_pattern=pattern, n_layers=len(pattern))
        sharing = self.params["dsa"].get("sharing")
        if sharing:
            self.params["dsa"]["sharing"] = ",".join(sharing.split(",")[:len(pattern)])
        self.of, self.mixers = blocks(pattern)
        self.file = open(root / "model.safetensors", "rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        n, = struct.unpack("<Q", self.map[:8])
        self.header, self.base = json.loads(self.map[8:8 + n]), 8 + n

    def place(self, name):
        """(MLX tensor, first row, rows or None, expert or None)."""
        if name in TOP:
            return TOP[name], 0, None, None
        _, sub, rel = name.split(".", 2)
        if int(sub) >= len(self.of) or rel.endswith("qscale_weight"):
            return None
        block = self.of[int(sub)]
        layer = f"{LM}layers.{block}."
        if rel.startswith("experts."):
            _, e, w, kind = rel.split(".")
            return f"{layer}mlp.switch_mlp.{w}." + ("weight" if kind == "weight" else "scales"), \
                0, None, int(e)
        g, p, moe = self.params["gdp"], self.params, None
        q, v = g["n_qk_heads"] * g["qk_head_dim"], g["n_v_heads"] * g["v_head_dim"]
        j, one = g["num_householder"], p["head_dim"]
        size = {"wq": q, "wk": j * q, "wv": j * v, "wo_gate": v, "w_decay": g["n_v_heads"],
                "w_beta": j * g["n_v_heads"], "q": q, "k": j * q, "v": j * v}
        if self.mixers[block] == "*":
            size = {"wq": p["n_heads"] * one, "wk": one, "wv": one}
        for joined, template, parts in JOINED[self.mixers[block]]:
            for i, part in enumerate(parts):
                if rel == template.format(part):
                    return layer + joined, sum(size[x] for x in parts[:i]), size[part], moe
        try:
            return layer + rename(rel), 0, None, None
        except KeyError:
            return None

    def has(self, name):
        at = self.place(name)
        return at is not None and at[0] in self.header

    def raw(self, name, begin=0, rows=None):
        h = self.header[name]
        rows = h["shape"][0] - begin if rows is None else rows
        a, b = h["data_offsets"]
        row = (b - a) // h["shape"][0]
        data = self.map[self.base + a + begin * row:self.base + a + (begin + rows) * row]
        return np.frombuffer(data, NP[h["dtype"]]).reshape(rows, *h["shape"][1:])

    def value(self, name, begin=0, rows=None):
        data, module = self.raw(name, begin, rows), name.removesuffix(".weight")
        if module + ".biases" in self.header:
            q = nc.Quant(data, self.raw(module + ".scales", begin, rows),
                         self.raw(module + ".biases", begin, rows))
            bits = data.shape[1] * 32 // (q.scales.shape[1] * 64)
            assert self.config["quantization"].get(module, self.config["quantization"])["bits"] == bits
            return nc.dequantize(q, bits, 64)
        return nc.bf16_value(data) if self.header[name]["dtype"] == "BF16" else data

    def read(self, name):
        mlx, begin, rows, expert = self.place(name)
        if expert is not None:  # as the release stores one expert: bytes
            data = self.raw(mlx, expert, 1)[0]
            data = data.copy().view(np.uint8)
        else:
            data = self.value(mlx, begin, rows)
            data = data[..., 0] if data.ndim == 3 else data
        return self.torch.from_numpy(np.ascontiguousarray(data).copy())

    def read_many(self, names, gap=0):
        return {n: self.read(n) for n in names}

    def rows(self, name, ids):
        mlx = self.place(name)[0]
        return self.torch.from_numpy(np.concatenate([self.value(mlx, i, 1) for i in ids.tolist()]))


# ---- runs ---------------------------------------------------------------------

PREFILL = (9, 513, 2040, 2400)  # the last passes the 2,048 keys the indexer selects
DECODE = ((600, 32), (2040, 32))


def quench(a):
    ids = json.loads(Path(a.ids).read_text())
    assert len(ids) >= max(PREFILL)
    out = {}
    with subprocess.Popen([Path(a.build) / "stream_cli"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as cli:
        def call(**body):
            print(json.dumps(body), file=cli.stdin, flush=True)
            r = json.loads(cli.stdout.readline())
            assert "error" not in r, r
            return r
        call(open=dict(model=a.model, metallib=str(Path(a.build) / "stages.metallib"),
                       capacity=4096, chunk=512, copy_gram=0, park=0))
        for n, tokens in (*((n, 1) for n in PREFILL), *DECODE):
            r = call(ids=ids[:n], max_tokens=tokens, logits=True, reuse=False)
            assert len(r["out"]) == tokens
            key = f"{n}+{tokens}"
            out[key + " ids"] = np.array(ids[:n] + r["out"])
            out[key] = np.array([int(r["logits"][i:i + 4], 16)
                                 for i in range(0, len(r["logits"]), 4)], np.uint16)
            print(key, "first ID", round(1000 * r["first_id_s"], 1), "ms", flush=True)
        cli.stdin.close()
    np.savez(a.out, **out)


def truth(a):
    import torch
    import nemochonk_reference as reference
    got = np.load(a.quench)
    torch.set_grad_enabled(False)
    # The Metal cache keeps indexer keys in FP8, as params.json says.
    model = reference.Model.__new__(reference.Model)
    torch.set_num_threads(a.threads)
    model.ck, model.opts = Export(a.model, a.release), reference.Options(fp8_index_keys=True)
    model.cfg = reference.Config.from_checkpoint(model.ck)
    model.verbose, model.on_block, model.collect_usage, model.timings = True, None, False, {}
    head, out = model.ck.read("output.weight"), {}
    runs = [(f"{max(PREFILL)}+1", {f"{n}+1": [n - 1] for n in PREFILL})]
    runs += [(f"{n}+{t}", {f"{n}+{t}": range(n - 1, n + t - 1)}) for n, t in DECODE]
    for ids, wanted in runs:
        tokens = torch.from_numpy(got[ids + " ids"][:-1])[None]
        hidden, = model.forward(tokens, [reference.Variant("export", reference.Policy())])
        for key, positions in wanted.items():
            out[key] = model.logits(hidden[0, list(positions)], head).numpy()
    np.savez(a.out, **out)


def judge(a):
    got, ref, bad = np.load(a.quench), np.load(a.truth), 0
    for key in ref.files:
        want, have = ref[key].astype(np.float64), nc.bf16_value(got[key]).astype(np.float64)
        p = want[-1] - np.logaddexp.reduce(want[-1])
        q = have - np.logaddexp.reduce(have)
        kl = float((np.exp(p) * (p - q)).sum())
        ids = got[key + " ids"][-len(want):]
        gap = want.max(1) - want[np.arange(len(want)), ids]
        ok = kl <= 0.01 and gap.max() < 0.5
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {key}: KL {kl:.5f}, largest score difference "
              f"{np.abs(have - want[-1]).max():.3f} of {np.ptp(want[-1]):.0f}, "
              f"same choice {int((gap == 0).sum())}/{len(want)}, largest gap {gap.max():.3f}")
    keys = list(ref.files)
    wrong = nc.bf16_value(got[keys[0]]).astype(np.float64)
    p, q = (x - np.logaddexp.reduce(x) for x in (ref[keys[1]][-1].astype(np.float64), wrong))
    kl = float((np.exp(p) * (p - q)).sum())
    print(f"control, another position's scores: KL {kl:.2f}")
    sys.exit(bool(bad) or kl < 0.3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for run, names in ((write, ("release", "config", "out")), (quench, ("model", "ids", "build", "out")),
                       (truth, ("model", "release", "quench", "out")), (judge, ("quench", "truth"))):
        c = sub.add_parser(run.__name__)
        c.set_defaults(run=run)
        for name in names:
            c.add_argument(name)
        if run is write:
            c.add_argument("--blocks", type=int, default=5, help="blocks to keep (5: every kind)")
        if run is truth:
            c.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
