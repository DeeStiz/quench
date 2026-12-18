"""CPU oracles for the Qwen3.5 synthetic fixtures (test-only, never on the inference path).

The upstream model (mlx_lm qwen3_5 for plain checkpoints; acemusic flash_loop for the
ACE loop sidecar, CORE set to the fixture layout) on the MLX CPU device, either in its
own BF16 or with every parameter, and the loop's derived constants, cast to float32.
Logits and per-logical-layer hidden rows are full recomputations of a context
(teacher forcing), so they can follow any trajectory, Quench's included.
"""
import importlib
import os
from pathlib import Path
import sys

import mlx.core as mx

mx.set_default_device(mx.cpu)

import numpy as np  # noqa: E402
from mlx.utils import tree_map  # noqa: E402

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import qwen35_reference as fixture  # noqa: E402

ACE_REF = os.environ.get("ACE_REF", str(Path.home() / "Worktrees/ace-music-ref"))


def flash_loop(ace_ref=ACE_REF):
    if ace_ref not in sys.path:
        sys.path.insert(0, ace_ref)
    module = importlib.import_module("acemusic.lm.flash_loop")
    module.CORE = range(fixture.LAYOUT[0], fixture.LAYOUT[0] + fixture.LAYOUT[1])
    return module


def bf16_bits_to_f32(u):
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


class Oracle:
    """One model (plain or looped at a depth) in BF16 or float32."""

    def __init__(self, model_dir, depth=None, f32=True, ace_ref=ACE_REF):
        self.fl = flash_loop(ace_ref)
        if depth:
            os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
            model = fixture.load(model_dir, self.fl)
        else:
            model = fixture.load(model_dir)
        self.tower = model.language_model.model
        if f32:
            model.update(tree_map(
                lambda a: a.astype(mx.float32)
                if isinstance(a, mx.array) and a.dtype == mx.bfloat16 else a,
                model.parameters()))
            if depth:
                loop = self.tower.layers[fixture.LAYOUT[0]]._loop
                for name in ("projection", "scale", "decay", "initial"):
                    setattr(loop, name, getattr(loop, name).astype(mx.float32))
        self.model = model
        self.layers = len(self.tower.layers)

    def logits(self, context):
        out = self.model(mx.array([list(context)]))[0, -1]
        mx.eval(out)
        return np.array(out.astype(mx.float32))

    def hidden(self, context, layers):
        """{logical layer: [rows, hidden] float32} after each of layers (prefill of context)."""
        seen = {}
        fl = self.fl

        class Recorder(fl._Wrapped):
            def __init__(self, layer, index):
                super().__init__(layer, None)
                self._index = index

            def __call__(self, hidden, mask=None, cache=None):
                result = self.layer(hidden, mask=mask, cache=cache)
                seen[self._index] = result
                return result

        original = list(self.tower.layers)
        try:
            for i in layers:
                self.tower.layers[i] = Recorder(original[i], i)
            self.model(mx.array([list(context)]))
            mx.eval(list(seen.values()))
        finally:
            self.tower.layers = original
        return {i: np.array(seen[i][0].astype(mx.float32)) for i in layers}
