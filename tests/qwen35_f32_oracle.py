"""Float32 oracle for the qwen35 synthetic parity model (scratch, not committed).

Runs the upstream looped model (mlx_lm qwen3_5 + acemusic flash_loop) with every
parameter cast to float32 on the CPU, teacher-forced on the bf16 reference's own
IDs, and measures how far the bf16 MLX reference and Quench (qwen35_cli) each
sit from it. Usage: PY q35_f32.py MODEL_ROOT BUILD_DIR"""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)
import numpy as np
from mlx.utils import tree_map

root, build = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "tests")
sys.path.insert(0, "~/Worktrees/ace-music-ref")
ref_mod = importlib.import_module("qwen35_reference")
flash_loop = importlib.import_module("acemusic.lm.flash_loop")
flash_loop.CORE = range(ref_mod.LAYOUT[0], ref_mod.LAYOUT[0] + ref_mod.LAYOUT[1])
ref = json.loads((root / "reference.json").read_text())


def f32(u):
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def to_f32(model):
    model.update(tree_map(lambda a: a.astype(mx.float32) if isinstance(a, mx.array) and a.dtype == mx.bfloat16 else a,
                          model.parameters()))
    loop = model.language_model.model.layers[ref_mod.LAYOUT[0]]._loop
    for name in ("projection", "scale", "decay", "initial"):
        setattr(loop, name, getattr(loop, name).astype(mx.float32))
    return model


def forced_logits(model, prompt, ids, k):
    cache = model.make_cache()
    out = model(mx.array([prompt + ids[:k]]), cache=cache)[0, -1]
    mx.eval(out)
    return np.array(out.astype(mx.float32))


class Cli:
    def __init__(self, depth):
        self.p = subprocess.Popen([str(build / "qwen35_cli")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        o = self.send({"open": {"model": str(root / "loop"), "metallib": str(build / "stages.metallib"),
                                "capacity": 64, "chunk": 64, "loop_depth": depth}})
        assert o.get("opened"), o

    def send(self, c):
        self.p.stdin.write(json.dumps(c) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.send({"close": True})
        self.p.stdin.close()
        self.p.wait(timeout=60)


for depth in (1, 2, 3):
    os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
    model = to_f32(ref_mod.load(root / "loop", flash_loop))
    cli = Cli(depth)
    run = ref["runs"][f"loop{depth}"]
    err_ref, err_ours, flips = [], [], []
    for i, prompt in enumerate(ref["prompts"]):
        ids, logits = run[i]["ids"], run[i]["logits"]
        for k in range(len(ids)):
            exact = forced_logits(model, prompt, ids, k)
            bf_ref = f32(logits[k])
            ours = f32(cli.send({"ids": prompt + ids[:k], "max_tokens": 1, "logits": True})["logits"][0])
            scale = float(np.abs(exact).max())
            err_ref.append(float(np.abs(bf_ref - exact).max()) / scale)
            err_ours.append(float(np.abs(ours - exact).max()) / scale)
            top = np.argsort(exact)[::-1]
            if int(np.argmax(ours)) != ids[k] or int(np.argmax(exact)) != ids[k]:
                flips.append((i, k, ids[k], int(np.argmax(ours)), int(top[0]),
                              float(exact[top[0]] - exact[top[1]])))
    cli.close()
    print(f"depth{depth}: rel max err vs f32  bf16-MLX median {np.median(err_ref):.4f} max {max(err_ref):.4f} | "
          f"Quench median {np.median(err_ours):.4f} max {max(err_ours):.4f}")
    for i, k, r, o, e, gap in flips:
        print(f"  prompt{i} step{k}: bf16-ref {r}  quench {o}  f32 {e}  f32 top-2 gap {gap:.4f}")
