"""Time one- or two-row decode QMV kernels on the checkpoint's mapped projection weights.

Each repetition dispatches one projection per layer with a barrier between
layers, as decode does, and reports GPU time and effective weight bandwidth.
Candidate kernels must reproduce affine_vector's output bit for bit.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_forward import ForwardDevice  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "language_model.model.layers."
FAMILIES = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
            "self_attn.q_proj", "self_attn.o_proj", "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.down_proj")


def quant(config, name):
    q = config["quantization"]
    entry = q.get(name)
    if isinstance(entry, dict):
        return entry["bits"], entry["group_size"]
    return q["bits"], q["group_size"]


def tensors(device, handles, model, family):
    config = json.loads((Path(model) / "config.json").read_bytes())
    out = []
    for layer in range(40):
        name = f"{PREFIX}{layer}.{family}"
        if name + ".weight" not in handles:
            continue
        bits, group = quant(config, name)
        rows, words = device.shapes[name + ".weight"]
        k = words * 32 // bits
        out.append((layer, [handles[name + s] for s in (".weight", ".scales", ".biases")],
                    k, rows, bits, group))
    return out


def run(device, ops, reps):
    api = device.api
    times, outputs = [], None
    for _ in range(reps + 1):
        for kernel, buffers, params, groups, width in ops:
            device.op(kernel, buffers, params, groups, width)
        count = api.stage_op_count()
        if api.stage_run_mask(0, count, None) < 0:
            raise RuntimeError("submission failed")
        times.append(api.stage_gpu_seconds())
        api.stage_truncate_ops(0)
        device.graph.clear()
        device.cpu_cursor.clear()
    return statistics.median(times[1:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--families", nargs="+", default=FAMILIES)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--inputs", type=int, choices=(1, 2), default=1)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--simdgroups", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--kinds", nargs="+")
    a = p.parse_args()
    if a.kinds and "affine_split" in a.kinds:
        p.error("split Q8 is included automatically for eligible shapes")
    if a.reps < 1 or min(a.rows + a.simdgroups) < 1:
        p.error("reps, rows and simdgroups must be positive")
    if a.inputs == 2:
        if a.kinds:
            p.error("two inputs require the two-row kernel")
        a.kinds = ["affine_vector_n_2"]
        a.rows = [2]
    elif not a.kinds:
        a.kinds = ["affine_vector_rows"]
    device = ForwardDevice(a.build / "stage_device.dylib", a.build / "stages.metallib")
    handles = device.bind_backbone(a.model, a.build / "quench")
    device.shapes = {}
    from native_stages import Weights
    weights = Weights(a.model)
    for name in handles:
        if name.endswith(".weight") and any(f in name for f in a.families):
            device.shapes[name] = weights.tensor(name).shape
    rng = np.random.default_rng(3)
    results = []
    for family in a.families:
        items = tensors(device, handles, a.model, family)
        if not items:
            continue
        _, _, k, n, bits, group = items[0]
        if k % 512 or n % 8 or bits not in (4, 8):
            print(f"{family}: k={k} n={n} bits={bits} not on the fast path, skipped")
            continue
        x = device.upload((rng.standard_normal(a.inputs * k) * 0.5).astype(np.float32).view(np.uint32)
                          .__rshift__(16).astype(np.uint16))
        nbytes = sum(device.sizes[h] for _, hs, *_ in items for h in hs)
        word = np.uint16
        outs = {layer: device.persistent_alloc(a.inputs * n * 2) for layer, *_ in items}
        baseline = "affine_vector"

        def ops_for(kernel, rows, sgs):
            ops = []
            for layer, hs, k_, n_, bits_, group_ in items:
                if kernel == "affine_vector":
                    ops.append((kernel, [x, *hs, outs[layer], device.dummy, device.dummy],
                                [k_, n_, bits_, group_, 0], (n_, a.inputs, 1), 32))
                else:
                    ops.append((kernel, [x, *hs, outs[layer]], [k_, n_, bits_, group_],
                                (n_ if kernel == "affine_split_q8" else n_ // (rows * sgs), 1, 1),
                                32 * sgs))
            return ops

        base_t = run(device, ops_for(baseline, 1, 1), a.reps)
        reference = {l: device.read(o, (a.inputs * n,), word).copy() for l, o in outs.items()}
        line = dict(inputs=a.inputs, family=family, layers=len(items), k=k, n=n, bits=bits, group=group,
                    mib=round(nbytes / 2**20, 1), base_ms=round(base_t * 1e3, 3),
                    base_gbs=round(nbytes / base_t / 1e9), variants=[])
        candidates = [(kind, r, s) for kind in a.kinds for r in a.rows for s in a.simdgroups]
        if a.inputs == 1 and bits == 8 and k <= 4096:
            candidates.append(("affine_split", 1, 4))
        for kind, rows, sgs in candidates:
            if n % (rows * sgs) or (bits == 8 and rows > 4):
                continue
            kernel = "affine_split_q8" if kind == "affine_split" else f"{kind}_q{bits}_r{rows}"
            # Poison every word, including positions whose expected bits are zero.
            for layer, o in outs.items():
                device.view(o, (a.inputs * n,), word)[:] = ~reference[layer]
            t = run(device, ops_for(kernel, rows, sgs), a.reps)
            exact = all(np.array_equal(device.read(o, (a.inputs * n,), word), reference[l])
                        for l, o in outs.items())
            line["variants"].append(dict(kind=kind, rows=rows, simdgroups=sgs, ms=round(t * 1e3, 3),
                                         gbs=round(nbytes / t / 1e9), exact=exact))
        results.append(line)
        best = min((v for v in line["variants"] if v["exact"]), key=lambda v: v["ms"], default=None)
        print(json.dumps({**{k_: v for k_, v in line.items() if k_ != "variants"}, "best": best}))
    json.dump(results, sys.stderr)


if __name__ == "__main__":
    main()
