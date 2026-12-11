"""Where Quench's DiT departs from float32: per-layer residuals and single blocks on identical inputs.

Usage:
    python tests/ace_dit_layers_test.py ORACLE_DIR BUILD_DIR --ref ~/Worktrees/ace-music-ref
        [--case continue] [--forwards 0,8,15] [--out report.json]

ORACLE_DIR comes from tests/ace_dit_reference.py. For each chosen forward of the case's float32
trajectory (its state and time), three runs of the same DiT forward are compared on the valid rows:
upstream MLX in float32 (the oracle), upstream MLX in BF16, and Quench (GPU, through
tests/qwen35_gpu_guard.sh):

  accumulated   the residual stream before each layer and after the last one, every run from the
                same state (errors compound through the tower);
  single block  each layer alone on one identical input: the float32 run's residual before that
                layer, rounded to BF16. The error of the block's update (output - input) against
                float32 on that same rounded input isolates the block's own rounding.

The upstream code runs unmodified: the residuals are read by wrapping dit.py's `_rms` (called with
each layer's input_layernorm weight and with the final norm), and a single block runs by
restricting dit.py's `enumerate` to one (index, layer) pair, so the refiner and scan direction keep
their layer index. Prints a table and exits 1 when a block's update error exceeds 1.1x MLX BF16's
for the same block (the decision rule recorded in docs/ace-dit.md).
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import mlx.core as mx

mx.set_default_device(mx.cpu)

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "tests" / "qwen35_gpu_guard.sh"
sys.path.insert(0, str(ROOT / "tests"))
import ace_dit_reference as reference  # noqa: E402


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def guarded(cmd):
    run = subprocess.run(["sh", str(GUARD), *map(str, cmd)], capture_output=True, text=True)
    if run.returncode in (3, 4, 5):
        sys.exit(f"GPU guard refused or the live server changed (exit {run.returncode}): "
                 f"{run.stderr.strip()} -- stopping GPU work")
    if run.returncode:
        sys.exit(f"{cmd[0]} failed ({run.returncode}): {run.stderr.strip()}")


class Recorder:
    """Wraps a dit module's _rms; keeps x for calls with the watched weights."""

    def __init__(self, module, tower):
        self.module, self.tower = module, tower
        self.original = module._rms
        self.watch = {id(layer.input_layernorm.weight) for layer in tower.layers} | {id(tower.norm)}
        self.seen = []

    def __enter__(self):
        def rms(x, weight, eps):
            if id(weight) in self.watch:
                self.seen.append(np.array(x.astype(mx.float32)))
            return self.original(x, weight, eps)

        self.module._rms = rms
        return self

    def __exit__(self, *exc):
        self.module._rms = self.original


def sequence(module, model, latent, time, window_args):
    """dit.py _forward up to the tower input (same expressions)."""
    mxm = module.mx
    static, music, text, attention, reverse = window_args
    target = model._linear(latent.astype(mxm.bfloat16), "target_proj")
    patches = mxm.concatenate((target, static), axis=1).reshape(latent.shape[0] // model.patch, -1)
    audio = mxm.addmm(model.weights["model.proj_in.bias"], patches, model.input_weight.T) + music
    frequencies = mxm.exp(-math.log(10000) * mxm.arange(128, dtype=mxm.float32) / 128)
    theta = time * frequencies
    temb = mxm.concatenate((mxm.cos(theta), mxm.sin(theta)))[None].astype(mxm.bfloat16)
    temb = model._linear(module.nn.silu(model._linear(temb, "t_embed.mlp.0")), "t_embed.mlp.2")
    return mxm.concatenate((text, temb, audio))[None], attention, reverse, text.shape[0] + 1


def tower_residuals(module, model, x, attention, reverse, audio_start, only=None):
    """Residuals before each layer and after the last (only: run that one layer on x)."""
    tower = model.backbone
    saved = module.__dict__.get("enumerate")
    if only is not None:
        module.enumerate = lambda layers: [(only, layers[only])]
    try:
        with Recorder(module, tower) as r:
            mx.eval(tower.forward(x, attention, reverse, audio_start))
    finally:
        if only is not None:
            if saved is None:
                del module.enumerate
            else:
                module.enumerate = saved
    return [s[0] for s in r.seen]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("oracle")
    parser.add_argument("build")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--case", default="continue")
    parser.add_argument("--forwards", default="0,8,15")
    parser.add_argument("--out")
    args = parser.parse_args()
    oracle, build = Path(args.oracle), Path(args.build)
    case_dir = oracle / args.case
    request = json.loads((case_dir / "request.json").read_text())
    frames = len(request["music_tokens"])
    work = case_dir / "layers"
    work.mkdir(exist_ok=True)

    bf16_mod, f32_mod = reference.load_upstream(Path(args.ref).expanduser())
    runs = {"bf16": reference.build(bf16_mod, oracle / "model"), "f32": reference.build(f32_mod, oracle / "model")}
    reference_latent = np.load(case_dir / "reference.npy")
    noise = np.fromfile(case_dir / "noise.f32", np.float32).reshape(768, 128)
    window = {}
    for prec, (model, trace) in runs.items():
        # One Euler step records the window's constant inputs (static, music, text, mask, reverse).
        trace.clear()
        model.generate(request["music_tokens"], request, mx.array(reference_latent), seed=0, redo=request["redo"],
                       steps=1, scale=1.0, sampler="euler", noise=mx.array(noise))
        window[prec] = model.window_args

    states = np.load(case_dir / "f32" / "states.npy")
    times = np.load(case_dir / "f32" / "times.npy")
    cond = np.load(case_dir / "f32" / "uncond.npy") == 0
    states, times = states[cond], times[cond]
    model_dir = oracle / "model"
    report = {"case": args.case, "forwards": []}
    worst = []
    for e in (int(i) for i in args.forwards.split(",")):
        state = states[e]  # [frames, 128] (the oracle saved the valid rows)
        t = np.float32(times[e])
        padded = np.concatenate((state, noise[frames:])) if frames < 768 else state
        res, seq = {}, {}
        for prec in ("f32", "bf16"):
            module = f32_mod if prec == "f32" else bf16_mod
            model = runs[prec][0]
            x, attention, reverse, start = sequence(module, model, mx.array(padded), mx.array(t), window[prec])
            seq[prec] = (attention, reverse, start)
            res[prec] = tower_residuals(module, model, x, attention, reverse, start)
        layers = len(res["f32"]) - 1
        rows = window["f32"][2].shape[0] + 1 + frames  # text + time + valid audio rows
        np.save(work / "state.npy", state)
        guarded([build / "quench-dit", "--model", model_dir, "--metallib", build / "stages.metallib",
                 "--request", case_dir / "request.json", "--tower", work / "state.npy", "--time", float(t).hex(),
                 "-o", work / "quench_residuals.npy"])
        quench = np.load(work / "quench_residuals.npy")
        assert quench.shape[0] == layers + 1 and quench.shape[1] == rows, (quench.shape, layers, rows)
        acc = []
        for i in range(layers + 1):
            exact = res["f32"][i][:rows]
            acc.append({"layer": i, "quench": rel(quench[i], exact), "mlx_bf16": rel(res["bf16"][i][:rows], exact)})
        blocks = []
        for i in range(layers):
            inp = res["f32"][i].astype(np.float32)
            rounded = np.array(mx.array(inp).astype(mx.bfloat16).astype(mx.float32))
            outs = {}
            for prec in ("f32", "bf16"):
                module = f32_mod if prec == "f32" else bf16_mod
                attention, reverse, start = seq[prec]
                x = mx.array(rounded[None])
                if prec == "bf16":
                    x = x.astype(mx.bfloat16)
                outs[prec] = tower_residuals(module, runs[prec][0], x, attention, reverse, start, only=i)[-1]
            np.save(work / "hidden.npy", rounded[:rows])
            guarded([build / "quench-dit", "--model", model_dir, "--metallib", build / "stages.metallib",
                     "--request", case_dir / "request.json", "--tower", work / "state.npy", "--time",
                     float(t).hex(), "--hidden", work / "hidden.npy", "--range", f"{i}:{i + 1}",
                     "-o", work / "quench_block.npy"])
            q = np.load(work / "quench_block.npy")[-1]
            base = rounded[:rows].astype(np.float64)
            exact = outs["f32"][:rows] - base
            blocks.append({"layer": i, "quench": rel(q - base, exact), "mlx_bf16": rel(outs["bf16"][:rows] - base, exact)})
        report["forwards"].append({"index": e, "time": float(t), "accumulated": acc, "blocks": blocks})
        print(f"forward {e} (t = {float(t):.4f}): residual error vs float32 (Quench / MLX BF16)")
        for a, b in zip(acc, blocks + [None]):
            line = f"  before layer {a['layer']:2d}: {a['quench']:.5f} / {a['mlx_bf16']:.5f}"
            if b:
                kind = "attn" if (b["layer"] + 1) % 4 == 0 else ("gdn-rev" if b["layer"] % 2 else "gdn")
                ratio = b["quench"] / max(b["mlx_bf16"], 1e-12)
                worst.append((ratio, e, b["layer"]))
                line += (f"   block {b['layer']:2d} ({kind}{', refiner' if b['layer'] >= 18 else ''}) "
                         f"update error {b['quench']:.5f} / {b['mlx_bf16']:.5f} ({ratio:.2f}x)")
            print(line)
    worst.sort(reverse=True)
    report["worst_block_ratio"] = [{"ratio": r, "forward": e, "layer": i} for r, e, i in worst[:5]]
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    ratio, e, i = worst[0]
    print(f"largest single-block ratio Quench / MLX BF16: {ratio:.2f}x (forward {e}, layer {i})")
    if ratio > 1.1:
        sys.exit(f"block {i} of forward {e}: Quench's update error is {ratio:.2f}x MLX BF16's")


if __name__ == "__main__":
    main()
