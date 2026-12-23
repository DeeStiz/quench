"""Gemma 4 in the MLX affine formats against mlx-lm and an FP32 forward (test oracles only).

  python tests/affine_oracle.py widen MODEL COPY LAYOUT [noise]
  python tests/affine_oracle.py mlx MODEL build/chat_cli MLX.npz
  python tests/affine_oracle.py quench MODEL MLX.npz build QUENCH.npz
  python tests/affine_oracle.py truth MODEL MLX.npz TRUTH.npz [CASE ...]
  python tests/affine_oracle.py judge MLX.npz QUENCH.npz TRUTH.npz
  python tests/affine_oracle.py decode MODEL MLX.npz build DECODE.npz
  python tests/affine_oracle.py judge-decode MLX.npz DECODE.npz TRUTH.npz

widen copies a 4-bit file into a layout of LAYOUTS with the same weights: code c
of scale s becomes code c << n of scale s / 2^n, which is the same number. One
FP32 forward of the 4-bit file therefore judges every copy, except where a
layout stores its routers in BF16, which rounds them. With noise the n low bits
are random, so that every code occurs, and the copy needs its own FP32 forward.

mlx generates greedy IDs with mlx-lm and keeps the logits of the first STEPS.
quench feeds Quench those IDs, prefilling the prompt in chunks of 2,048 and of
256, and then lets it generate alone, with and without copied drafts. truth
runs mlx-lm's layers over the same IDs in FP32 on the CPU, with one layer's
weights in memory at a time. judge needs no model: Quench must be as close to
the FP32 logits as mlx-lm is, within a factor, choose the same ID wherever the
FP32 margin is clear, and part from mlx-lm's IDs only at a near tie. In
files without decode kernels, copied drafts may do so elsewhere than plain
decoding, since attention then splits its keys by the rows of a step.

decode and judge-decode are for the decode kernels (src/gemma4_step.h), which
round differently from the row kernels they replace. decode feeds the IDs of
MLX.npz to both after the same prefill. judge-decode measures the two against
FP32 at every position but each reply's first, which comes from the prompt.
Over all of them the decode kernels must keep
  - a mean KL to FP32 of at most NEAR times the row kernels';
  - at most two positions more above a KL of FAR;
  - at most two of FP32's top IDs fewer;
  - FP32's top ID wherever its margin exceeds 0.5 and the row kernels have it.
It prints mlx-lm's distance too, for comparison only. STEPS=N in the environment
of every command changes how many IDs of a reply are scored.

mlx, quench and decode use the GPU: run them in an exclusive window.
"""
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
from lfm3_oracle import distance  # noqa: E402
from muse_glimmer_oracle import CAPACITY, CHUNKS, FAR, STEPS, cases, mlx, session  # noqa: E402

NEAR = 1.25  # as muse_glimmer_oracle.py allows its wide draft blocks
COPIES = {"copy_gram": 8}  # with up to seven drafts, as the server makes them


def mixed(module):
    """Every pair of gate and up widths, over 16 layers."""
    if ".layers." not in module:
        return 6
    layer = int(module.split(".layers.")[1].split(".")[0])
    step = {"gate_proj": layer, "up_proj": layer // 4, "down_proj": layer + layer // 4}
    return (4, 5, 6, 8)[step.get(module.rsplit(".", 1)[1], layer + len(module)) % 4]


# A module's bits, 0 for a plain BF16 matrix. The names say which published
# files have the layout.
LAYOUTS = {
    "5bit": lambda module: 5,
    "6bit": lambda module: 6,
    "8bit": lambda module: 8,
    # LM Studio's 4-bit 26B-A4B: dense MLP and router at 8 bits.
    "lmstudio": lambda module: 8 if ".mlp." in module or "router" in module else 4,
    # oQ4e 26B-A4B: experts at 4 bits, embedding at 5, routers unquantized.
    "oq4e": lambda module: (0 if "router" in module else 4 if "experts" in module
                            else 5 if "embed_tokens" in module else 8),
    # Gate and up projections that differ, as in OptiQ's files.
    "mixed": mixed,
}


def shards(model):
    """(name, dtype, shape, bytes) of every tensor, in file order."""
    for path in sorted(Path(model).glob("*.safetensors")):
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        data = np.memmap(path, np.uint8, "r", 8 + size)
        for name, t in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            yield name, t["dtype"], t["shape"], data[slice(*t["data_offsets"])]


def widened(codes, bits, rng):
    """A 4-bit code stream, code c stored as c << (bits - 4), with low bits from rng."""
    four = np.arange(1 << 16, dtype=np.uint32)
    table = sum((four >> 4 * i & 15) << (bits - 4) << bits * i for i in range(4) if bits < 8)
    low = sum(((1 << bits - 4) - 1) << bits * i for i in range(2 if bits == 8 else 4))
    for part in np.split(codes, range(1 << 26, codes.size, 1 << 26)):
        words = part.size if bits == 8 else part.size // 2
        noise = rng.integers(0, 1 << 32, words, np.uint32) & low if rng else 0
        if bits == 8:
            both = part.astype(np.uint16)
            yield ((both & 15) << 4 | (both & 240) << 8 | noise).astype(np.uint16).tobytes()
            continue
        out = table[part.view("<u2")] | noise  # four codes in 20 or 24 bits
        if bits == 5:
            out = out[::2].astype(np.uint64) | out[1::2].astype(np.uint64) << 20
        yield out.view(np.uint8).reshape(-1, out.itemsize)[:, :bits if bits == 5 else 3].tobytes()


def bf16(raw):
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)


def to_bf16(values):
    raw = values.astype(np.float32).view(np.uint32)
    return ((raw + 0x7FFF + (raw >> 16 & 1)) >> 16).astype(np.uint16)


def widen(model, out, layout, noise=None):
    rng = np.random.default_rng(4) if noise else None
    model, out, bits_of = Path(model), Path(out), LAYOUTS[layout]
    config = json.loads((model / "config.json").read_text())
    old = config["quantization"]
    assert old["bits"] == 4 and old["group_size"] == 64, "start from a 4-bit file"
    tensors = {name: (dtype, shape, raw) for name, dtype, shape, raw in shards(model)}
    modules = {name[:-7]: bits_of(name[:-7]) for name in tensors if name.endswith(".scales")}
    default = max(set(modules.values()) - {0}, key=list(modules.values()).count)
    quantization = {"group_size": 64, "bits": default, "mode": "affine"}
    header, end = {"__metadata__": {"format": "mlx"}}, 0
    for name, (dtype, shape, raw) in tensors.items():
        module, leaf = name.rsplit(".", 1)
        bits, size = modules.get(module), raw.size
        if bits is not None:
            was = old.get(module, old)["bits"]
            if bits and bits != default:
                quantization[module] = {"group_size": 64, "bits": bits, "mode": "affine"}
            if leaf == "weight":
                k = shape[-1] * 32 // was
                dtype, shape = ("U32", [*shape[:-1], k * bits // 32]) if bits else (
                    "BF16", [*shape[:-1], k])
                size = int(np.prod(shape)) * (4 if bits else 2)
            elif not bits:
                continue
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [end, end + size]}
        end += size
    text = json.dumps(header).encode()
    out.mkdir(parents=True)
    with open(out / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for name in list(header)[1:]:
            module, leaf = name.rsplit(".", 1)
            raw, bits = tensors[name][2], modules.get(module)
            was = old.get(module, old)["bits"]
            if bits is None or bits == was or leaf == "bias" or (bits and leaf == "biases" and not rng):
                f.write(raw)  # "bias" is a layer's own, not a table
            elif not bits:
                scales, biases = (bf16(tensors[f"{module}.{t}"][2]) for t in ("scales", "biases"))
                codes = np.unpackbits(np.asarray(raw), bitorder="little").reshape(-1, was)
                codes = codes @ (1 << np.arange(was)).astype(np.float32)
                f.write(to_bf16(codes * np.repeat(scales, 64) + np.repeat(biases, 64)).tobytes())
            elif was == 4 and leaf == "weight":
                for part in widened(np.asarray(raw), bits, rng):
                    f.write(part)
            elif was == 4:
                scales = bf16(tensors[f"{module}.scales"][2]) / (1 << (bits - 4))
                if leaf == "biases":  # less the mean of the noise
                    scales = bf16(raw) - scales * ((1 << (bits - 4)) - 1) / 2
                f.write(to_bf16(scales).tobytes())
            else:
                raise SystemExit(f"{module}: cannot go from {was} to {bits} bits")
        assert f.tell() == 8 + len(text) + end
    config["quantization"] = config["quantization_config"] = quantization
    (out / "config.json").write_text(json.dumps(config, indent=1))
    for path in model.iterdir():
        if path.suffix in (".json", ".jinja") and "config.json" != path.name and "index" not in path.name:
            shutil.copy(path, out)
    print(f"{out}: {layout}, {end / 1e9:.2f} GB")


def quench(model, saved, build, out):
    saved, build = np.load(saved), Path(build)
    todo, result = list(cases(saved)), {}
    options = {"model": model, "metallib": str(build / "stages.metallib"), "capacity": CAPACITY}
    for chunk in CHUNKS:
        with tempfile.TemporaryDirectory(dir=Path(out).parent) as tmp:
            session(build / "qwen35_cli", options | {"chunk": chunk}, [
                {"ids": ids, "max_tokens": STEPS, "force": made[:STEPS], "dump": f"{tmp}/{i}"}
                for i, ids, made in todo])
            for i, _, _ in todo:
                result[f"forced{i}_{chunk}"] = np.fromfile(f"{tmp}/{i}.logits", np.uint16)
    for name, extra in (("plain", {}), ("copies", COPIES)):
        outs = session(build / "stream_cli", options | {"chunk": CHUNKS[0]} | extra,
                       [{"ids": ids, "max_tokens": len(made)} for _, ids, made in todo])
        result |= {f"{name}{i}": np.array(reply["out"]) for i, reply in enumerate(outs)}
    np.savez(out, **result)


class Gemma4:
    def __init__(self, config):
        from mlx_lm.models import gemma4_text
        self.args = gemma4_text.ModelArgs.from_dict(config["text_config"])
        self.layer = lambda i: gemma4_text.DecoderLayer(self.args, i)
        # Both engines round the scale of the embedding to BF16, as the original does.
        self.scale = bf16(to_bf16(np.array([self.args.hidden_size**0.5])).tobytes()).item()
        self.head = "model.embed_tokens"

    def run(self, layer, i, h, causal):
        sliding = self.args.layer_types[i] == "sliding_attention"
        return layer(h, causal(h.shape[1], window_size=self.args.sliding_window if sliding else None))[0]

    def scores(self, logits):
        cap = self.args.final_logit_softcapping
        return np.tanh(logits / cap) * cap


FAMILIES = {"gemma4": Gemma4, "gemma4_unified": Gemma4}


def truth(model, saved, out, *only):
    import mlx.core as mx
    from mlx_lm.models.base import create_causal_mask
    mx.set_default_device(mx.cpu)
    config = json.loads((Path(model) / "config.json").read_text())
    family = FAMILIES[config["model_type"]](config)
    args, prefix, quantization = family.args, "language_model.", config["quantization"]
    tensors = {name.removeprefix(prefix): (dtype, shape, raw)
               for name, dtype, shape, raw in shards(model) if name.startswith(prefix)}

    def dense(name, rows=slice(None)):
        """A tensor, or rows of a matrix, in FP32."""
        dtype, shape, raw = tensors[name]
        if dtype == "BF16":
            return mx.array(bf16(raw.tobytes()).reshape(shape)[rows])
        if dtype == "F32":
            return mx.array(np.frombuffer(raw.tobytes(), np.float32).reshape(shape)[rows])
        module = name.removesuffix(".weight")
        bits = quantization.get(prefix + module, quantization)["bits"]
        codes = mx.array(np.frombuffer(raw.tobytes(), np.uint32).reshape(shape)[rows])
        tables = [mx.array(bf16(tensors[f"{module}.{t}"][2].tobytes()).reshape(
            tensors[f"{module}.{t}"][1])[rows]) for t in ("scales", "biases")]
        return mx.dequantize(codes, *tables, group_size=64, bits=bits)

    result = dict(np.load(out)) if Path(out).exists() else {}
    todo = [c for c in cases(np.load(saved)) if not only or str(c[0]) in only]
    states = [dense("model.embed_tokens.weight", np.array(ids + made[:-1]))[None] * family.scale
              for _, ids, made in todo]
    for i in range(args.num_hidden_layers):
        layer, at = family.layer(i), f"model.layers.{i}."
        layer.load_weights([(name.removeprefix(at), dense(name)) for name in tensors
                            if name.startswith(at) and not name.endswith((".scales", ".biases"))])
        for n, h in enumerate(states):
            states[n] = family.run(layer, i, h, create_causal_mask)
            mx.eval(states[n])
        print(f"layer {i}", flush=True)
    norm = dense("model.norm.weight")
    last = [mx.fast.rms_norm(h[0, -len(made):], norm, args.rms_norm_eps)
            for h, (_, _, made) in zip(states, todo)]
    logits = [[] for _ in todo]
    for first in range(0, args.vocab_size, 16384):
        part = dense(family.head + ".weight", slice(first, first + 16384))
        for h, columns in zip(last, logits):
            columns.append(np.array(h @ part.T))
    for (i, _, _), columns in zip(todo, logits):
        scores = family.scores(np.concatenate(columns, -1))
        top = np.argsort(scores, -1)[:, -8:]
        result |= {f"f32{i}": scores[:STEPS], f"top{i}": top,
                   f"score{i}": np.take_along_axis(scores, top, -1)}
    np.savez(out, **result)


def judge(saved, ours, exact):
    saved, ours, exact, failed = np.load(saved), np.load(ours), np.load(exact), False
    for i, ids, made in cases(saved):
        f32 = exact[f"f32{i}"]
        order = np.sort(f32, -1)
        clear = order[:, -1] - order[:, -2] > 0.5
        # mlx-lm's log probabilities, up to a constant per row.
        kl0, _ = distance(f32, saved[f"mlx{i}"])
        for chunk in CHUNKS:
            got = bf16(ours[f"forced{i}_{chunk}"].tobytes()).reshape(len(f32), -1)
            kl, worst = distance(f32, got)
            same = got.argmax(-1) == f32.argmax(-1)
            ok = same[clear].all() and kl.mean() < 2 * kl0.mean() + 1e-4
            failed |= not ok
            print(f"case {i}, {len(ids)} prompt IDs, chunk {chunk}: KL to FP32 {kl.mean():.2e} "
                  f"(mlx-lm {kl0.mean():.2e}), largest logit error {worst.max():.2f}, greedy "
                  f"{same.sum()}/{len(f32)}: {'ok' if ok else 'FAILED'}")
        for name in ("plain", "copies"):
            out = ours[f"{name}{i}"].tolist()
            n = next((j for j, (x, y) in enumerate(zip(made, out)) if x != y), None)
            if n is None:
                failed |= len(out) != len(made)
                print(f"case {i}, {name}: {len(out)} of {len(made)} IDs match mlx-lm"
                      + (": FAILED" if len(out) != len(made) else ""))
                continue
            score = dict(zip(exact[f"top{i}"][n].tolist(), exact[f"score{i}"][n].tolist()))
            theirs, mine = score.get(made[n], -np.inf), score.get(out[n], -np.inf)
            print(f"case {i}, {name}: parts from mlx-lm at ID {n} of {len(made)}, FP32 takes "
                  f"{'Quench' if mine > theirs else 'mlx-lm'}'s by {abs(mine - theirs):.3f}")
            failed |= not theirs - mine < 0.5  # a near tie, not an error
    sys.exit(failed)


def decode(model, saved, build, out):
    todo, build, result = list(cases(np.load(saved))), Path(build), {}
    options = {"model": model, "metallib": str(build / "stages.metallib"), "capacity": CAPACITY,
               "chunk": CHUNKS[0]}
    for route in ("rows", "decode"):
        os.environ["QUENCH_GEMMA4_DECODE"] = route  # anything but rows: the default
        with tempfile.TemporaryDirectory(dir=Path(out).parent) as tmp:
            session(build / "qwen35_cli", options, [
                {"ids": ids, "max_tokens": STEPS, "force": made[:STEPS], "dump": f"{tmp}/{i}"}
                for i, ids, made in todo])
            for i, _, _ in todo:
                result[f"{route}{i}"] = np.fromfile(f"{tmp}/{i}.logits", np.uint16)
    np.savez(out, **result)


def judge_decode(saved, ours, exact):
    saved, ours, exact = np.load(saved), np.load(ours), np.load(exact)
    kls, tops = ({route: [] for route in ("mlx", "rows", "decode")} for _ in range(2))
    clear, where = [], []
    for i, _, _ in cases(saved):
        f32 = exact[f"f32{i}"]
        got = {route: bf16(ours[f"{route}{i}"].tobytes()).reshape(STEPS, -1)
               for route in ("rows", "decode")} | {"mlx": saved[f"mlx{i}"]}
        assert (got["rows"][0] == got["decode"][0]).all(), f"case {i}: the prompts were read differently"
        order = np.partition(f32[1:], -2, -1)
        clear.append(order[:, -1] - order[:, -2] > 0.5)
        where += [f"case {i} ID {j}" for j in range(1, STEPS)]
        for route, scores in got.items():
            kls[route].append(distance(f32[1:], scores[1:])[0])
            tops[route].append(scores[1:].argmax(-1) == f32[1:].argmax(-1))
    clear, routes = np.concatenate(clear), {}
    for route in kls:
        kl, same = routes[route] = np.concatenate(kls[route]), np.concatenate(tops[route])
        print(f"{route}, {len(kl)} positions: mean KL to FP32 {kl.mean():.5f} "
              f"({', '.join(f'{x.mean():.5f}' for x in kls[route])}), "
              f"{(kl > FAR).sum()} above {FAR}, FP32's top ID at {same.sum()}")
    (kl0, same0), (kl, same) = routes["rows"], routes["decode"]
    lost = clear & same0 & ~same
    ok = (kl.mean() <= NEAR * kl0.mean() and (kl > FAR).sum() <= (kl0 > FAR).sum() + 2 and
          same.sum() >= same0.sum() - 2 and not lost.any())
    print(f"{kl.mean() / kl0.mean():.2f} times the row kernels' mean, {lost.sum()} clear choices "
          f"lost: {'ok' if ok else 'FAILED'}")
    change = np.argsort(kl - kl0)
    for name, picks in (("further", change[:-6:-1]), ("closer", change[:5])):
        print(f"  {name}: " + ", ".join(f"{where[p]} {kl0[p]:.4f} to {kl[p]:.4f}" for p in picks))
    sys.exit(not ok)


if __name__ == "__main__":
    {"widen": widen, "mlx": mlx, "quench": quench, "truth": truth, "judge": judge,
     "decode": decode, "judge-decode": judge_decode}[sys.argv[1]](*sys.argv[2:])
