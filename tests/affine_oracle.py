"""Gemma 4 and Qwen3.5 in the MLX affine formats against mlx-lm and an FP32 forward
(test oracles only).

  python tests/affine_oracle.py widen MODEL COPY LAYOUT [noise]
  python tests/affine_oracle.py mlx MODEL build/chat_cli MLX.npz
  python tests/affine_oracle.py quench MODEL MLX.npz build QUENCH.npz
  python tests/affine_oracle.py truth MODEL MLX.npz TRUTH.npz [CASE ...]
  python tests/affine_oracle.py judge MLX.npz QUENCH.npz TRUTH.npz
  python tests/affine_oracle.py decode MODEL MLX.npz build DECODE.npz
  python tests/affine_oracle.py judge-decode MLX.npz DECODE.npz TRUTH.npz
  python tests/affine_oracle.py raw MODEL IDS.json build DIR
  python tests/affine_oracle.py raw-mlx MODEL DIR
  python tests/affine_oracle.py raw-truth MODEL DIR
  python tests/affine_oracle.py judge-raw DIR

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

raw, raw-mlx, raw-truth and judge-raw look at the three cases that missed the
limits of tests/qwen35_decode_accuracy.py: documentation as raw text, where the
row kernels' own 64 greedy IDs are the reply. IDS.json holds the prompts. Each
case is saved to DIR as soon as it is scored. First the scores must reproduce
the KL between the two sets of kernels that the first run printed (RAW). Then
every case must keep the four limits above by itself, over its 63 positions,
and at the position with a KL of 2.23 between them (3,000 prompt IDs) the decode
kernels' KL to FP32 must be at most NEAR times the larger of the row kernels'
and mlx-lm's. The same figures are printed for the other two cases.

mlx, quench, decode, raw and raw-mlx use the GPU: run them in an exclusive window.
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
# Prompt IDs: mean and largest KL(row kernels || decode kernels), first run.
RAW = {27: (0.00832217299307186, 0.2114560105462294),
       600: (0.01974364927620489, 0.2992148374903294),
       3000: (0.07397592349967662, 2.2300887872388855)}
RAW_STEPS = 64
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


def bf16(raw, shape=-1, rows=slice(None)):
    bits = np.frombuffer(raw, np.uint16).reshape(shape)[rows]
    return (bits.astype(np.uint32) << 16).view(np.float32)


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
        self.owners = self.args.num_hidden_layers - (self.args.num_kv_shared_layers or 0)
        self.inputs, self.kv = {}, {}

    def begin(self, n, ids, h, dense):
        """The per-layer inputs of case n (E2B and E4B), from its IDs and scaled embedding."""
        import mlx.core as mx
        width, layers = self.args.hidden_size_per_layer_input, self.args.num_hidden_layers
        if not width:
            return
        table = dense("model.embed_tokens_per_layer.weight", np.array(ids)) * width**0.5
        projected = h[0] @ dense("model.per_layer_model_projection.weight").T
        projected = mx.fast.rms_norm(
            (projected * self.args.hidden_size**-0.5).reshape(len(ids), layers, width),
            dense("model.per_layer_projection_norm.weight"), self.args.rms_norm_eps)
        self.inputs[n] = (projected + table.reshape(len(ids), layers, width)) * 2**-0.5
        mx.eval(self.inputs[n])

    def reads(self, i, name):
        """Whether layer i uses a tensor: some files keep projections that none does."""
        return i < self.owners or not name.startswith(
            ("self_attn.k_proj", "self_attn.v_proj", "self_attn.k_norm"))

    def run(self, layer, i, h, causal, n):
        kind = self.args.layer_types[i]
        window = self.args.sliding_window if kind == "sliding_attention" else None
        shared, offset = self.kv.get((n, kind), (None, None)) if i >= self.owners else (None, None)
        inputs = self.inputs[n][None, :, i] if n in self.inputs else None
        h, kv, offset = layer(h, causal(h.shape[1], window_size=window), per_layer_input=inputs,
                              shared_kv=shared, offset=offset)
        # Later layers without a cache read the last one of their kind.
        if i < self.owners and self.owners < self.args.num_hidden_layers:
            self.kv[n, kind] = kv, offset
        return h

    def scores(self, logits):
        cap = self.args.final_logit_softcapping
        return np.tanh(logits / cap) * cap


class Qwen35:
    def __init__(self, config):
        from mlx_lm.models import qwen3_5
        self.args = qwen3_5.TextModelArgs.from_dict(config["text_config"])
        self.layer = lambda i: qwen3_5.DecoderLayer(self.args, i)
        self.scale = 1
        tied = config["text_config"].get("tie_word_embeddings", config.get("tie_word_embeddings"))
        self.head = "model.embed_tokens" if tied else "lm_head"

    def begin(self, n, ids, h, dense):
        pass

    def reads(self, i, name):
        return True

    def run(self, layer, i, h, causal, n):
        return layer(h, None if layer.is_linear else causal(h.shape[1]))

    def scores(self, logits):
        return logits


FAMILIES = {"gemma4": Gemma4, "gemma4_unified": Gemma4, "qwen3_5": Qwen35}


def weight_reader(model, quantization):
    """Map a text tower and return its named tensors and an FP32 row reader."""
    import mlx.core as mx
    prefix = "language_model."
    tensors = {name.removeprefix(prefix): (dtype, shape, raw)
               for name, dtype, shape, raw in shards(model) if name.startswith(prefix)}

    def select(name, rows):
        # Take the requested rows of the mapping first. The embedding and
        # output head can share a table of several hundred megabytes.
        dtype, shape, raw = tensors[name]
        if dtype == "BF16":
            return mx.array(bf16(raw, shape, rows))
        kind = np.float32 if dtype == "F32" else np.uint32
        selected = np.frombuffer(raw, kind).reshape(shape)[rows]
        # NumPy can report a one-row reverse slice as contiguous.
        # MLX requires nonnegative strides even for that row.
        if any(step < 0 for step in selected.strides):
            selected = selected.copy()
        return mx.array(selected)

    def dense(name, rows=slice(None)):
        """A tensor, or rows of a matrix, in FP32."""
        values = select(name, rows)
        if tensors[name][0] in ("BF16", "F32"):
            return values
        module = name.removesuffix(".weight")
        bits = quantization.get(prefix + module, quantization)["bits"]
        if not values.size:
            # dequantize cannot infer the leading dimension of an empty batch.
            return mx.zeros((*values.shape[:-1], values.shape[-1] * 32 // bits), mx.float32)
        tables = [select(f"{module}.{t}", rows) for t in ("scales", "biases")]
        return mx.dequantize(values, *tables, group_size=64, bits=bits)

    return tensors, dense


def truth(model, saved, out, *only):
    import mlx.core as mx
    from mlx_lm.models.base import create_causal_mask
    mx.set_default_device(mx.cpu)
    config = json.loads((Path(model) / "config.json").read_text())
    family = FAMILIES[config["model_type"]](config)
    args = family.args
    tensors, dense = weight_reader(model, config["quantization"])
    result = dict(np.load(out)) if Path(out).exists() else {}
    todo = [c for c in cases(np.load(saved)) if not only or str(c[0]) in only]
    states = [dense("model.embed_tokens.weight", np.array(ids + made[:-1]))[None] * family.scale
              for _, ids, made in todo]
    for n, (_, ids, made) in enumerate(todo):
        family.begin(n, ids + made[:-1], states[n], dense)
    for i in range(args.num_hidden_layers):
        layer, at = family.layer(i), f"model.layers.{i}."
        layer.load_weights([(name.removeprefix(at), dense(name)) for name in tensors
                            if name.startswith(at) and not name.endswith((".scales", ".biases"))
                            and family.reads(i, name.removeprefix(at))])
        for n, h in enumerate(states):
            states[n] = family.run(layer, i, h, create_causal_mask, n)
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


def limits(f32, rows, decode, mlx, name):
    """The rule of judge-decode over the given positions, and each KL to FP32."""
    order = np.partition(f32, -2, -1)
    clear = order[:, -1] - order[:, -2] > 0.5
    routes = {}
    for route, scores in (("mlx", mlx), ("rows", rows), ("decode", decode)):
        kl, same = routes[route] = (distance(f32, scores)[0], scores.argmax(-1) == f32.argmax(-1))
        print(f"{name}{route}, {len(kl)} positions: mean KL to FP32 {kl.mean():.5f}, "
              f"{(kl > FAR).sum()} above {FAR}, FP32's top ID at {same.sum()}")
    (kl0, same0), (kl, same) = routes["rows"], routes["decode"]
    lost = clear & same0 & ~same
    ok = (kl.mean() <= NEAR * kl0.mean() and (kl > FAR).sum() <= (kl0 > FAR).sum() + 2 and
          same.sum() >= same0.sum() - 2 and not lost.any())
    print(f"{name}{kl.mean() / kl0.mean():.2f} times the row kernels' mean, {lost.sum()} clear "
          f"choices lost: {'ok' if ok else 'FAILED'}")
    return ok, {route: kl for route, (kl, _) in routes.items()}


def judge_decode(saved, ours, exact):
    saved, ours, exact = np.load(saved), np.load(ours), np.load(exact)
    parts, where = [], []
    for i, _, _ in cases(saved):
        rows, decode = (bf16(ours[f"{route}{i}"].tobytes()).reshape(STEPS, -1)
                        for route in ("rows", "decode"))
        assert (rows[0] == decode[0]).all(), f"case {i}: the prompts were read differently"
        parts.append([x[1:] for x in (exact[f"f32{i}"], rows, decode, saved[f"mlx{i}"])])
        where += [f"case {i} ID {j}" for j in range(1, STEPS)]
    ok, kls = limits(*map(np.concatenate, zip(*parts)), "")
    kl0, kl = kls["rows"], kls["decode"]
    change = np.argsort(kl - kl0)
    for name, picks in (("further", change[:-6:-1]), ("closer", change[:5])):
        print(f"  {name}: " + ", ".join(f"{where[p]} {kl0[p]:.4f} to {kl[p]:.4f}" for p in picks))
    sys.exit(not ok)


def raw(model, prompts, build, out):
    from qwen35_prefill_accuracy import drive
    prompts, out = json.loads(Path(prompts).read_text()), Path(out)
    assert [len(ids) for ids in prompts] == list(RAW) and str(build) == "build"
    out.mkdir(parents=True, exist_ok=True)
    for ids in prompts:
        n, made, scores = len(ids), None, {}
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            for route in ("rows", "decode"):
                command = {"ids": ids, "max_tokens": RAW_STEPS, "dump": f"{tmp}/{route}"}
                reply, = drive(model, {"QUENCH_GEMMA4_DECODE": route},
                               [command | ({"force": made} if made else {})],
                               max(RAW) + RAW_STEPS + 8)
                made = made or reply["out"]
                scores[route] = np.fromfile(f"{tmp}/{route}.logits", np.uint16).reshape(RAW_STEPS, -1)
        np.savez(out / f"quench{n}.npz", ids=np.array(ids), made=np.array(made), **scores)
        print(f"{n} prompt IDs: saved", flush=True)


def raw_mlx(model, out):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model
    net, _ = load_model(Path(model))
    for n in RAW:
        case = np.load(Path(out) / f"quench{n}.npz")
        ids, made = case["ids"].tolist(), case["made"].tolist()
        cache, kept = make_prompt_cache(net), []
        if n > 1:
            net(mx.array(ids[:-1])[None], cache=cache)
            mx.eval([c.state for c in cache])
        for token in [ids[-1], *made[:-1]]:  # one ID a step, as it decodes
            kept.append(np.array(net(mx.array([[token]]), cache=cache)[0, -1].astype(mx.float32)))
        np.savez(Path(out) / f"mlx{n}.npz", mlx=np.stack(kept))
        print(f"{n} prompt IDs: saved", flush=True)


def raw_truth(model, out):
    out, joined = Path(out), {}
    for i, n in enumerate(RAW):
        case = np.load(out / f"quench{n}.npz")
        joined |= {f"ids{i}": case["ids"], f"made{i}": case["made"]}
    np.savez(out / "cases.npz", **joined)
    assert STEPS == RAW_STEPS, f"set STEPS={RAW_STEPS}"
    truth(model, out / "cases.npz", out / "truth.npz")


def judge_raw(out):
    from qwen35_prefill_accuracy import log_softmax
    out, failed = Path(out), False
    exact = np.load(out / "truth.npz")
    for i, (n, (mean, largest)) in enumerate(RAW.items()):
        case, f32 = np.load(out / f"quench{n}.npz"), exact[f"f32{i}"]
        rows, decode = (bf16(case[route].tobytes()).reshape(RAW_STEPS, -1)
                        for route in ("rows", "decode"))
        assert len(f32) == RAW_STEPS and (rows[0] == decode[0]).all()
        lr, ld = (log_softmax(x.astype(np.float64)) for x in (rows, decode))
        between = (np.exp(lr) * (lr - ld)).sum(-1)
        again = np.allclose([between[1:].mean(), between.max()], [mean, largest], rtol=1e-6)
        print(f"{n}: KL between the kernels {between[1:].mean():.5f}, largest {between.max():.4f}: "
              f"{'as in the first run' if again else 'FAILED to reproduce the first run'}")
        mlx = np.load(out / f"mlx{n}.npz")["mlx"]
        ok, kls = limits(f32[1:], rows[1:], decode[1:], mlx[1:], f"{n}: ")
        at = between[1:].argmax()
        ours, others = kls["decode"][at], max(kls["rows"][at], kls["mlx"][at])
        judged = n == 3000  # the position at 2.23
        near = not judged or ours <= NEAR * others
        print(f"{n}: at ID {at + 1}, where the kernels differ most, KL to FP32 is {ours:.4f}, "
              f"rows {kls['rows'][at]:.4f}, mlx-lm {kls['mlx'][at]:.4f}: "
              f"{('ok' if near else 'FAILED') if judged else 'not judged'}")
        failed |= not (again and ok and near)
    sys.exit(failed)


if __name__ == "__main__":
    {"widen": widen, "mlx": mlx, "quench": quench, "truth": truth, "judge": judge,
     "decode": decode, "judge-decode": judge_decode, "raw": raw, "raw-mlx": raw_mlx,
     "raw-truth": raw_truth, "judge-raw": judge_raw}[sys.argv[1]](*sys.argv[2:])
