"""Check the kernels that read routed experts in ggml's packed blocks.

Usage: python tests/ggml_experts_gpu_test.py [--host build/stage_device.dylib]
       [--dry-run] [METALLIB ...]

For every packed type it compares the kernels for a few rows and for prompts with
products of the same weights, which src/ggml_unpack.c decodes. By default it checks
the library for the M5's matrix units and the one for M1 to M4.
"""
import argparse
import ctypes as ct
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from matrix_kernels_test import (  # noqa: E402
    GUARD, GUARD_ROWS, NAN_BF16, dense_plan, expert_plan, from_bf16, open_library, to_bf16)

EXPERTS, HIDDEN, INNER, ROWS, PROMPT = 8, 2048, 512, 3, 80
# A block's weights and bytes, and where it has FP16 numbers.
BLOCKS = {2: (32, 18, (0,)), 8: (32, 34, (0,)), 10: (256, 84, (80, 82)), 11: (256, 110, (108,)),
          12: (256, 144, (0, 2)), 13: (256, 176, (0, 2)), 14: (256, 210, (208,)), 42: (64, 18, (0,)),
          16: (256, 66, (0,)), 17: (256, 74, (0,)), 18: (256, 98, (0,)), 19: (256, 50, (0,)),
          21: (256, 110, (0,)), 22: (256, 82, (0,)), 23: (256, 136, (0,)), 29: (256, 56, ()),
          3: (32, 20, (0, 2)), 6: (32, 22, (0,)), 7: (32, 24, (0, 2)), 20: (32, 18, (0,)),
          39: (32, 17, ()), 40: (64, 36, ())}


def types():
    text = (ROOT / "src/ggml_types.h").read_text()
    # nvfp4_wide is not in any GGUF file. tests/dory2_gpu.py runs its kernels.
    return [(int(number), name) for number, name in re.findall(r"X\((\d+), (\w+)\)", text)
            if name != "nvfp4_wide"]


def blocks_of(rng, host, number, count):
    """Blocks of any codes for count weights, and those weights, about 0.03 in size."""
    weights, size, halves = BLOCKS[number]
    blocks = rng.integers(0, 256, (count // weights, size), np.uint8)
    values, factor = np.empty(count, np.uint16), 1e-2
    if number == 39:  # an exponent
        blocks[:, 0] = rng.integers(118, 122, len(blocks))
    if number == 40:  # four 8-bit numbers with four bits of exponent
        blocks[:, :4] = rng.integers(8, 24, (len(blocks), 4))
    for _ in range(2):  # the first round finds the size
        for at in halves:
            scales = (factor * rng.uniform(0.5, 2, len(blocks))).astype(np.float16)
            blocks[:, at : at + 2] = scales.view(np.uint8).reshape(-1, 2)
        if number == 29:  # IQ1_M has four bits of it in each of four places
            scales = (factor * rng.uniform(0.5, 2, len(blocks))).astype(np.float16).view(np.uint16)
            for part in range(4):
                blocks[:, 49 + 2 * part] = blocks[:, 49 + 2 * part] & 15 | (scales >> 4 * part & 15) << 4
        pointer = ct.c_void_p
        assert not host.qd_ggml_unpack(number, blocks.ctypes.data_as(pointer), ct.c_uint64(count),
                                       values.ctypes.data_as(pointer))
        factor *= 0.03 / from_bf16(values).std()
    return blocks, from_bf16(values)


def bank(rng, host, number, inputs, outputs):
    """Blocks for every expert, and their weights."""
    blocks, weights = blocks_of(rng, host, number, EXPERTS * outputs * inputs)
    return blocks, weights.reshape(EXPERTS, outputs, inputs)


def sigmoid_linear(gate, up):
    gate = gate.astype(np.float64)
    return gate / (1 + np.exp(-gate)) * up


def geglu(gate, up):
    """Gemma's activation, with the tanh GELU."""
    gate = gate.astype(np.float64)
    return 0.5 * gate * (1 + np.tanh(np.sqrt(2 / np.pi) * (gate + 0.044715 * gate**3))) * up


def softcap(gate, up, scale=1.0, result=1.0):
    """Inkling-2's, with an expert's factors for its inputs and its result."""
    gate, up = gate.astype(np.float64) * scale, up.astype(np.float64) * scale
    return 4 * np.tanh(gate / 4) / (1 + np.exp(-gate)) * 25 * np.tanh(up / 25) * result


class Case:
    """The inputs and exact results for one type, made without a GPU."""

    def __init__(self, host, number, name):
        rng = np.random.default_rng(number)
        self.name = name
        self.gate, gate = bank(rng, host, number, HIDDEN, INNER)
        self.up, up = bank(rng, host, number, HIDDEN, INNER)
        self.down, down = bank(rng, host, number, INNER, HIDDEN)
        self.x = to_bf16(rng.standard_normal((PROMPT, HIDDEN)))
        self.hidden = to_bf16(rng.standard_normal((PROMPT, INNER)))
        x, hidden = from_bf16(self.x), from_bf16(self.hidden)
        # A few rows: eight experts in any order for each.
        self.ids = np.array([rng.permutation(EXPERTS) for _ in range(ROWS)], np.uint32)
        self.shares = to_bf16(rng.uniform(0, 0.25, (ROWS, 8)))
        self.shared = to_bf16(rng.standard_normal((ROWS, HIDDEN)))
        self.routed = to_bf16(rng.standard_normal((ROWS, 8, INNER)))
        self.few_glu = np.stack([[sigmoid_linear(gate[e] @ x[r], up[e] @ x[r]) for e in self.ids[r]]
                                 for r in range(ROWS)])
        self.few_down = from_bf16(self.shared) + np.stack(
            [sum(from_bf16(self.shares[r, j]) * (down[e] @ from_bf16(self.routed[r, j]))
                 for j, e in enumerate(self.ids[r])) for r in range(ROWS)])
        # The kernels for experts of any size (src/expert_layer.h).
        self.scale, self.result = rng.uniform(0.5, 3, (2, EXPERTS)).astype(np.float32)
        self.weights = rng.uniform(0, 0.25, (ROWS, 8)).astype(np.float32)
        few = [(e, gate[e] @ x[r], up[e] @ x[r]) for r in range(ROWS) for e in self.ids[r]]
        self.few_any = {"geglu": np.stack([geglu(g, u) for _, g, u in few]),
                        "softcap": np.stack([softcap(g, u) for _, g, u in few]),
                        "scaled softcap": np.stack([softcap(g, u, self.scale[e], self.result[e])
                                                    for e, g, u in few])}
        self.few_down_any = np.stack(
            [sum(self.weights[r, j] * (down[e] @ from_bf16(self.routed[r, j]))
                 for j, e in enumerate(self.ids[r])) for r in range(ROWS)])
        # Prompts: runs of several lengths, and rows of one expert.
        groups = [(e, rng.choice(PROMPT, n, replace=False)) for e, n in ((5, 1), (2, 9), (7, 33), (0, 70))]
        self.plans = [expert_plan(groups, 16, gap=1), expert_plan(groups, 32, gap=1), dense_plan(PROMPT)]
        pairs = [(x @ gate[e].T, x @ up[e].T) for e in range(EXPERTS)]
        self.glu = {"": [sigmoid_linear(*pair) for pair in pairs],
                    "_geglu": [geglu(*pair) for pair in pairs],
                    "_softcap": [softcap(*pair, self.scale[e], self.result[e])
                                 for e, pair in enumerate(pairs)]}
        self.linear = {"down": [hidden @ down[e].T for e in range(EXPERTS)],
                       "gate": [x @ gate[e].T for e in range(EXPERTS)]}

    def run(self, d):
        gate, up, down = (d.upload(a) for a in (self.gate, self.up, self.down))
        x, ids = d.upload(self.x), d.upload(self.ids)
        checks = []

        def output(rows, columns):
            return d.upload(np.full((rows + GUARD_ROWS, columns), GUARD, np.uint16))

        out = output(ROWS * 8, INNER)
        d.op(f"moe_routed_glu_{self.name}", [x, gate, gate, gate, up, up, up, ids, out], [],
             (INNER // 4, 8, ROWS), 128)
        checks.append(("glu", out, self.few_glu.reshape(-1, INNER), None))
        for kind, columns, width in (("combine", 4, 128), ("parallel", 2, 256)):
            out = output(ROWS, HIDDEN)
            d.op(f"moe_routed_down_{kind}_{self.name}",
                 [d.upload(self.routed), down, down, down, ids, d.upload(self.shares),
                  d.upload(self.shared), out], [], (HIDDEN // columns, ROWS, 1), width)
            checks.append((f"down {kind}", out, self.few_down, None))
        scales = d.upload(self.scale), d.upload(self.result)
        weights, alone = d.upload(self.weights), []
        for kind, exact in self.few_any.items():
            params = [HIDDEN, INNER, 8, int("softcap" in kind), int("scaled" in kind)]
            out = output(ROWS * 8, INNER)
            d.op(f"ggml_expert_glu_{self.name}", [x, ids, gate, up, *scales, out], params,
                 (INNER // 4, ROWS * 8, 1), 128)
            checks.append((kind, out, exact, None))
            one = output(8, INNER)
            d.op(f"ggml_expert_glu_{self.name}",
                 [d.upload(self.x[1:2]), d.upload(self.ids[1:2]), gate, up, *scales, one], params,
                 (INNER // 4, 8, 1), 128)
            alone.append((kind, out, one, 8, INNER))
        out, one = output(ROWS, HIDDEN), output(1, HIDDEN)
        d.op(f"ggml_expert_down_{self.name}", [d.upload(self.routed), down, ids, weights, out],
             [INNER, HIDDEN, 8], (HIDDEN // 4, ROWS, 1), 128)
        d.op(f"ggml_expert_down_{self.name}",
             [d.upload(self.routed[1:2]), down, d.upload(self.ids[1:2]), d.upload(self.weights[1:2]), one],
             [INNER, HIDDEN, 8], (HIDDEN // 4, 1, 1), 128)
        checks.append(("down of any size", out, self.few_down_any, None))
        alone.append(("down of any size", out, one, 1, HIDDEN))
        for plan in self.plans:
            owner, runs, rows = d.upload(plan.owner), d.upload(plan.runs), len(plan.source)
            params = [HIDDEN, INNER, rows, 64, plan.mode, 1]
            source = d.upload(plan.source)
            for kind, exact in self.glu.items():
                out = output(rows, INNER)
                first, second = scales if kind == "_softcap" else (gate, up)
                d.op(f"affine_staged_{self.name}_glu_dual32{kind}",
                     [x, gate, first, gate, out, owner, runs, up, second, up, source], params,
                     (INNER // 32, plan.bound, 1), 128)
                checks.append((f"prompt glu{kind}, {plan.name()}", out, exact, plan))
            for part, weights, inputs, columns in (("down", down, self.hidden, HIDDEN),
                                                   ("gate", gate, self.x, INNER)):
                packed = np.full((rows, inputs.shape[1]), NAN_BF16, np.uint16)
                for _, first, tokens in plan.real:
                    packed[first : first + len(tokens)] = inputs[tokens]
                out = output(rows, columns)
                d.op(f"affine_staged_{self.name}",
                     [d.upload(packed), weights, weights, weights, out, owner, runs],
                     [inputs.shape[1], columns, *params[2:]], (columns // 64, plan.bound, 1), 128)
                checks.append((f"prompt {part}, {plan.name()}", out, self.linear[part], plan))
        d.run()
        for name, batch, one, count, columns in alone:  # row 1 with others and by itself
            rows = d.read(batch, (2 * count, columns), np.uint16)[count:]
            assert (rows == d.read(one, (count, columns), np.uint16)).all(), \
                f"{self.name}, {name}: a row changes with the others"
        return [self.error(d, *check) for check in checks]

    def error(self, d, name, out, exact, plan):
        rows = len(exact) if plan is None else len(plan.source)
        columns = exact.shape[1] if plan is None else exact[0].shape[1]
        words = d.read(out, (rows + GUARD_ROWS, columns), np.uint16)
        written = np.ones(rows, bool) if plan is None else plan.scheduled
        assert (words[np.append(~written, np.ones(GUARD_ROWS, bool))] == GUARD).all(), \
            f"{self.name}, {name}: wrote outside its output"
        if plan is None:
            got, want = from_bf16(words[:rows]), exact
        else:
            got = np.concatenate([from_bf16(words[f : f + len(t)]) for _, f, t in plan.real])
            want = np.concatenate([exact[key[0]][t] for key, _, t in plan.real])
        error = np.sqrt(np.mean((got - want) ** 2) / np.mean(want**2))
        # BF16 rounds to 0.17% on average. NaN fails too.
        assert error < 0.006, f"{self.name}, {name}: relative error {error:.4f}"
        return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metallibs", nargs="*", type=Path,
                        default=[ROOT / "build/stages.metallib", ROOT / "build/stages-mma.metallib"])
    parser.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    parser.add_argument("--dry-run", action="store_true", help="only make the inputs and exact results")
    args = parser.parse_args()
    host = ct.CDLL(str(args.host))
    cases = [Case(host, *kind) for kind in types()]
    if args.dry_run:
        print(f"{len(cases)} types: inputs ready")
        return
    for path in args.metallibs:
        device, bind = open_library(args.host, path)
        bind()
        for case in cases:
            errors = case.run(device)
            print(f"{path.name}, {case.name}: {len(errors)} checks, "
                  f"largest relative error {max(errors):.2%}")
        device.close()


if __name__ == "__main__":
    main()
