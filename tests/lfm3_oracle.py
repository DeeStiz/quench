"""LFM3 logits against mlx-vlm (a test oracle only).

  python tests/lfm3_oracle.py reference MODEL OUT.npz
  python tests/lfm3_oracle.py compare MODEL OUT.npz build/qwen35_cli build/stages.metallib
  python tests/lfm3_oracle.py vision MODEL build/lfm3_vision_cli [cpu]

reference runs whole token sequences in one uncached pass, in float32 and in
the checkpoint's own precision. compare prefills the first part of each and
feeds the rest back one ID at a time, so it covers chunked prefill, the rings
and single-row decoding. Quench must stay as close to the float32 logits as
the reference's own BF16 run does (within a factor), with the same greedy IDs
wherever the float32 margin is clear. vision runs one synthetic image through
both towers from the same pixels, so it does not cover image resizing. The FP32
runs use the CPU, the rest the GPU: run all three in an exclusive window.
"""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

STEPS = 24
ROOT = Path(__file__).resolve().parents[1]


def sequences(model):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{model}/tokenizer.json")
    prose = tok.encode("".join((ROOT / f"docs/{name}.md").read_text()
                               for name in ("adding-a-model", "commands"))).ids
    code = tok.encode((ROOT / "src/scratch_pool.c").read_text()).ids
    chat = tok.encode("<|startoftext|><|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
                      "<|im_start|>assistant\n<think></think>The capital of France is Paris. It lies "
                      "on the Seine, in the north of the country, and has about two million "
                      "inhabitants.").ids
    # (IDs, prompt length): short, one odd chunk, and past the window and a chunk.
    assert len(code) >= 601 and len(prose) >= 2700
    return [(ids, len(ids) - STEPS) for ids in (chat, code[:601], prose[:2700])]


def to_f32(net):
    """Plain FP32 weights on the CPU: FP32 on the M5 GPU was up to 10% off on image rows."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map_with_path
    mx.set_default_device(mx.cpu)

    def dense(_, m):
        if not isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            return m
        w = mx.dequantize(m.weight, m.scales, m.biases, m.group_size, m.bits)
        y = (nn.Embedding(1, 1) if isinstance(m, nn.QuantizedEmbedding)
             else nn.Linear(1, 1, bias="bias" in m))
        y.weight = w
        if "bias" in m:
            y.bias = m.bias
        return y
    net.update_modules(tree_map_with_path(dense, net.leaf_modules(), is_leaf=nn.Module.is_module))
    net.set_dtype(mx.float32)


def reference(model, out):
    import mlx.core as mx
    from mlx_vlm.utils import load_model
    # The IDs are saved too: the texts they come from change with the repository.
    cases = sequences(model)
    result = {f"ids{i}": np.array(ids) for i, (ids, _) in enumerate(cases)}
    net = load_model(Path(model))
    for name in ("native", "f32"):
        if name == "f32":
            to_f32(net)
        for i, (ids, n) in enumerate(cases):
            y = net.language_model(mx.array(ids)[None])
            y = getattr(y, "logits", y)[0, n - 1:-1].astype(mx.float32)
            mx.eval(y)
            result[f"{name}{i}"] = np.array(y)
            print(name, i, len(ids), flush=True)
    np.savez(out, **result)


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def distance(truth, x):
    p, q = log_softmax(truth), log_softmax(x)
    return (np.exp(p) * (p - q)).sum(-1), np.abs(truth - x).max(-1)


def compare(model, saved, cli, metallib, limit=None, keep=None):
    truth = np.load(saved)
    cases = []
    while f"ids{len(cases)}" in truth:
        ids = truth[f"ids{len(cases)}"].tolist()
        cases.append((ids, len(ids) - STEPS))
    assert cases, "the reference has no IDs: make lfm3-reference again"
    failed = False
    with nullcontext(keep) if keep else tempfile.TemporaryDirectory() as tmp:
        lines = [{"open": {"model": model, "metallib": metallib, "capacity": 4096, "chunk": 1024}}]
        for i, (ids, n) in enumerate(cases):
            lines.append({"ids": ids[:n], "max_tokens": STEPS, "force": ids[n:],
                          "dump": f"{tmp}/{i}"})
        lines.append({"close": True})
        run = subprocess.run([cli], input="".join(json.dumps(x) + "\n" for x in lines),
                             text=True, capture_output=True)
        if run.returncode:
            sys.exit(run.stderr + run.stdout[-2000:])
        for i in range(len(cases)):
            raw = np.fromfile(f"{tmp}/{i}.logits", np.uint16).astype(np.uint32) << 16
            got = raw.view(np.float32).reshape(STEPS, -1)
            f32, native = truth[f"f32{i}"], truth[f"native{i}"]
            kl, worst = distance(f32, got)
            kl0, worst0 = distance(f32, native)
            order = np.sort(f32, -1)
            clear = order[:, -1] - order[:, -2] > 0.5
            same = got.argmax(-1) == f32.argmax(-1)
            ok = same[clear].all() and kl.mean() < (limit or 4 * kl0.mean() + 1e-3)
            failed |= not ok
            print(f"case {i}: KL {kl.mean():.2e} (reference's own precision {kl0.mean():.2e}), largest logit "
                  f"error {worst.max():.2f} ({worst0.max():.2f}), greedy {same.sum()}/{STEPS}: "
                  f"{'ok' if ok else 'FAILED'}")
    sys.exit(failed)


def vision(model, cli, backend="metal"):
    import mlx.core as mx
    from mlx_vlm.utils import load_model
    h, w = 7, 11  # merged patches, not square
    y, x = np.mgrid[0:32 * h, 0:32 * w]
    rgba = np.stack([x * 255 // x.max(), y * 255 // y.max(), (x // 24 + y // 24) % 2 * 200,
                     np.full_like(x, 255)], -1).astype(np.uint8)
    rgba[40:90, 60:200, :3] = np.random.default_rng(1).integers(0, 256, (50, 140, 3))
    planes = (rgba[..., :3] / 127.5 - 1).astype(np.float32).transpose(2, 0, 1)
    patches = np.repeat(planes[:, None], 2, 1).reshape(3, 2, h, 2, 16, w, 2, 16)
    patches = patches.transpose(2, 5, 3, 6, 0, 1, 4, 7).reshape(-1, 1536)
    with tempfile.TemporaryDirectory() as tmp:
        rgba.tofile(f"{tmp}/in")
        run = subprocess.run([cli, model, str(h), str(w), f"{tmp}/in", f"{tmp}/out",
                              backend], text=True, capture_output=True)
        if run.returncode:
            sys.exit(run.stderr)
        raw = np.fromfile(f"{tmp}/out", np.uint16).astype(np.uint32) << 16
    got = raw.view(np.float32).reshape(h * w, -1)
    net = load_model(Path(model))

    def features():
        y = net.encode_images(mx.array(patches), image_grid_thw=mx.array([[1, 2 * h, 2 * w]]))
        return np.array(y.astype(mx.float32))
    native = features()
    to_f32(net)
    truth = features()

    def error(a):
        return np.linalg.norm(a - truth, axis=-1) / np.linalg.norm(truth, axis=-1)
    ok = error(got).max() < 5e-3  # BF16 rounding of the result alone is 1.7e-3
    print(f"image rows: relative error mean {error(got).mean():.2e} max {error(got).max():.2e} "
          f"(reference BF16 {error(native).mean():.2e} {error(native).max():.2e}), "
          f"{run.stdout.split()[-2]} ms {backend}: {'ok' if ok else 'FAILED'}")
    sys.exit(not ok)


if __name__ == "__main__":
    {"reference": reference, "compare": compare, "vision": vision}[sys.argv[1]](*sys.argv[2:])
