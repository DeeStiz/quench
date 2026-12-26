"""Shared routers and packed expert graphs. Run with qwen35_gpu_guard.sh."""
import ctypes as ct
from pathlib import Path

import numpy as np

from ggml_experts_gpu_test import EXPERTS, bank, sigmoid_linear, types
from matrix_kernels_test import from_bf16, open_library, rounded, to_bf16
from nemochonk_mlx_gpu_test import mxfp4, weight
from qwen35_rows_test import Graph, Matrix, Op, Signature, U32
from qwen35_step_test import GGML, Step


def check(d, experts, k, softmax):
    rng = np.random.default_rng(9)
    rows, scale = 37, np.float32(1.75)
    x = rng.normal(size=(rows, experts))
    x[0] = 0  # exact ties
    x[1, ::16] = 4
    if softmax:
        x[2] += 1024  # a direct exp would overflow
        x[3] -= 1024
    bits = to_bf16(x)
    scores = from_bf16(bits).astype(np.float64)
    inputs = [d.upload(bits)]
    if softmax:
        rank = scores
        op, width = "expert_route_softmax", 32
    else:
        bias = np.arange(experts, dtype=np.float32) / 4096
        inputs.append(d.upload(bias))
        scores = 1 / (1 + np.exp(-scores))
        rank = scores + bias
        op, width = "expert_route", 256
    expected = np.argsort(-rank, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(scores, expected, axis=1)
    if softmax:
        selected = np.exp(selected - selected[:, :1])
    want = scale * selected / selected.sum(axis=1, keepdims=True)

    shape = (rows + 1, k)
    ids = d.upload(np.full(shape, 0xffffffff, np.uint32))
    weights = d.upload(np.full(shape, -1, np.float32))
    d.op(op, [*inputs, ids, weights], [experts, k, scale.view(np.uint32)], (1, rows, 1), width)
    d.run()
    got_ids, got = d.read(ids, shape, np.uint32), d.read(weights, shape, np.float32)
    assert (got_ids[-1] == 0xffffffff).all() and (got[-1] == -1).all()
    np.testing.assert_array_equal(got_ids[:-1], expected)
    np.testing.assert_allclose(got[:-1], want, atol=1e-7, rtol=2e-6)
    print(op, experts, k, "ok")


# src/expert_layer.h. Exercise the graph builder, including the BF16 router,
# so a wrong choice of a packed kernel cannot hide behind a direct dispatch.
class Shape(ct.Structure):
    _fields_ = [("hidden", U32), ("inter", U32), ("experts", U32), ("top_k", U32),
                ("scale", ct.c_float), ("softmax", ct.c_int), ("exl3", ct.c_int),
                ("mxfp4", ct.c_int)]


class Layer(ct.Structure):
    _fields_ = [("router", Matrix), ("bias", U32), ("gate", Matrix), ("up", Matrix),
                ("down", Matrix), ("offsets", U32 * 3)]


class Work(ct.Structure):
    _fields_ = [(field, U32) for field in
                "scores ids weights mid pos owner runs source packed rot dots out".split()]


def packed(d, gate_type, down_type, H, F, k):
    rng = np.random.default_rng(gate_type)
    rows = 17  # a partial 16-row tile even when all experts are selected
    shape = Shape(H, F, EXPERTS, k, 1, 1, 0)
    layer = Layer(router=Matrix(d.upload(to_bf16(np.eye(EXPERTS, H))), 0, 0, 0, 64))
    banks = []
    for name, number, inputs, outputs in (("gate", gate_type, H, F), ("up", gate_type, H, F),
                                          ("down", down_type, F, H)):
        blocks, values = bank(rng, d.api, number, inputs, outputs)
        handle = d.upload(blocks)
        setattr(layer, name, Matrix(handle, handle, handle, GGML + number, 64))
        banks.append(values)

    # The router reads one column per expert. Distinct BF16 logits keep the
    # reference independent of reduction order and exercise shuffled top-k.
    x = to_bf16(rng.normal(size=(rows, H)))
    x[:, :EXPERTS] = to_bf16([rng.permutation(EXPERTS) / 4 - 1 for _ in range(rows)])
    x = from_bf16(x)
    scores = x[:, :EXPERTS]
    ids = np.argsort(-scores, axis=1)[:, :k]
    weights = np.exp(np.take_along_axis(scores, ids, axis=1))
    weights /= weights.sum(axis=1, keepdims=True)
    want = np.zeros_like(x)
    for e, (gate, up, down) in enumerate(zip(*banks)):
        r, slot = np.where(ids == e)
        mid = sigmoid_linear(x[r] @ gate.T, x[r] @ up.T)
        want[r] += weights[r, slot, None] * (mid.astype(np.float32) @ down.T)

    check_graph(d, rng, shape, layer, x, ids, weights, want, f"{gate_type}/{down_type}")


def biased_mxfp4(d):
    # The 20B model's router and hidden width. A smaller expert width also
    # checks that the gate/up and down projections use their own strides.
    rng = np.random.default_rng(65)
    H, F, E, k, rows = 2880, 192, 32, 4, 81
    shape = Shape(H, F, E, k, 1, 1, 0, 1)
    # Q8 g64 picks one of the last 32 channels, outside the last whole
    # 512-channel run. Expert zero wins every row only with its logit bias.
    codes = np.full((E, H), 128, np.uint8)
    codes[np.arange(E), np.arange(H - E, H)] = 130
    scales = np.full((E, H // 64), 0.5)
    router = Matrix(d.upload(codes.view(np.uint32)), d.upload(to_bf16(scales)),
                    d.upload(to_bf16(-128 * scales)), 8, 64)
    bias = np.zeros(E, np.float32)
    bias[0], bias[-5:] = 3.5, np.arange(5) / 32
    layer = Layer(router=router, bias=d.upload(to_bf16(bias)))
    x = rounded(rng.normal(size=(rows, H)))
    x[:, -E:] = -4
    x[:, -E] = -2
    x[:, -5:] = [rng.permutation(5) / 4 for _ in range(rows)]
    scores = x[:, -E:] + bias
    ids = np.argsort(-scores, axis=1)[:, :k]
    weights = np.exp(np.take_along_axis(scores, ids, axis=1))
    weights /= weights.sum(axis=1, keepdims=True)

    banks = {}
    for name, inputs, outputs in (("gate", H, F), ("up", H, F), ("down", F, H)):
        codes, scales = mxfp4(rng, E, outputs, inputs)
        b = rounded(rng.normal(0, 0.5, (E, outputs)))
        if name != "down":
            # Include both clamp boundaries and exact cancellation of up + 1.
            scales[:, :3] = 0
            b[:, :3] = [10, -10, 3] if name == "gate" else [10, -10, -1]
        setattr(layer, name, Matrix(d.upload(codes), d.upload(scales), d.upload(to_bf16(b)), 4, 32))
        banks[name] = codes, scales, b

    def project(name, expert, values):
        codes, scales, b = banks[name]
        product = values @ weight(codes[expert], scales[expert]).T
        return rounded(rounded(product) + b[expert])

    want = np.zeros_like(x)
    for e in np.unique(ids):
        r, slot = np.where(ids == e)
        gate = np.minimum(project("gate", e, x[r]), 7)
        up = np.clip(project("up", e, x[r]), -7, 7)
        mid = rounded((up + 1) * gate / (1 + np.exp(-1.702 * gate)))
        want[r] += rounded(weights[r, slot, None] * project("down", e, mid))
    check_graph(d, rng, shape, layer, x, ids, weights, rounded(want), "MXFP4")


def check_graph(d, rng, shape, layer, x, ids, weights, want, tag):
    # The short paths add into the residual. The prompt returns just the sum.
    H, F, E, k = shape.hidden, shape.inter, shape.experts, shape.top_k
    rows = len(x)
    residual = to_bf16(rng.normal(0, 0.05, (rows, H)))
    tag = f"{tag} H={H} F={F}"
    for n in (1, 8 if shape.mxfp4 else 3, rows):
        slots = n * k
        out = np.full((n + 1, H), 0x7fc0, np.uint16)
        if n != rows:
            out[:n] = residual[:n]
        work = Work(scores=d.alloc(n * E * 2), ids=d.alloc(slots * 4),
                    weights=d.alloc(slots * 4), out=d.upload(out))
        ops = (Op * 8)()
        graph = Graph(ops, 0, len(ops))
        if n == rows:
            tiles = E + (slots - E) // 16
            runs = E + (slots - E) // 64
            work.pos, work.owner, work.runs = (d.alloc(i * 4) for i in (slots, tiles, runs + 1))
            work.source = d.alloc(tiles * 16 * 4)
            work.mid, work.packed = (d.alloc(tiles * 16 * i * 2) for i in (F, H))
            d.api.qd_expert_chunk(graph, shape, layer, work, d.upload(to_bf16(x)), n)
            expected = want
        else:
            # An inverse RMS of 1/2 should recover x from the scaled input.
            work.mid = d.alloc(slots * F * 2)
            step = Step(work.out, d.upload(to_bf16(2 * x[:n])),
                        d.upload(np.full((n, H // 16), 64, np.float32)), H, n, 0, 0, n > 1, 0)
            d.api.qd_expert_step(graph, shape, layer, work, step)
            expected = want[:n] + from_bf16(residual[:n])
        assert not graph.failed and graph.count == (6 if n == rows else 4) + shape.mxfp4, (tag, n)
        if shape.mxfp4:
            names = [op.kernel.decode() for op in ops[:graph.count]]
            assert names[1:3] == ["q35_bias_add", "expert_route_softmax"], names
            if n == rows:
                assert names[3:] == ["expert_plan", "expert_glu_mxfp4_mm",
                                     "expert_down_mxfp4_mm", "expert_combine"], names
            else:
                assert names[3:] == ["expert_glu_mxfp4", "expert_down_mxfp4"], names
        for op in ops[:graph.count]:
            sig = d.api.qd_lookup(op.kernel)
            assert sig and sig.contents.count == op.count, op.kernel
        d.initialize((op.kernel.decode(), op.buffers[:op.count], op.params, op.groups, op.width)
                     for op in ops[:graph.count])
        np.testing.assert_array_equal(d.read(work.ids, (n, k), np.uint32), ids[:n])
        np.testing.assert_allclose(d.read(work.weights, (n, k), np.float32), weights[:n], rtol=2e-6)
        if shape.mxfp4:
            # Check the bias-only channels directly. Clamping the negative
            # gate to -7 would be hard to detect in the norm of the final sum.
            mid = d.read(work.mid, (tiles * 16 if n == rows else slots, F), np.uint16)
            if n == rows:
                mid = mid[d.read(work.pos, (slots,), np.uint32)]
            channels = [56, 60 / (1 + np.exp(17.02)), 0]
            np.testing.assert_allclose(from_bf16(mid[:, :3]), np.tile(channels, (slots, 1)),
                                       rtol=0.005)
        got = d.read(work.out, out.shape, np.uint16)
        np.testing.assert_array_equal(got[-1], out[-1])
        if n == 1:
            first = got[0]
        elif n != rows:
            np.testing.assert_array_equal(got[0], first)
        # GGML steps rebuild FP16 weights, while the CPU and prompt round to BF16.
        error = np.linalg.norm(from_bf16(got[:n]) - expected) / np.linalg.norm(expected)
        assert error < 0.015, (tag, n, error)
    print("packed experts", tag, "ok")


def check_banks(d):
    common = [ct.POINTER(t) for t in (Graph, Shape, Layer, Work)]
    d.api.qd_expert_step.argtypes = common + [ct.POINTER(Step)]
    d.api.qd_expert_chunk.argtypes = common + [U32, U32]
    d.api.qd_expert_step.restype = d.api.qd_expert_chunk.restype = None
    d.api.qd_lookup.argtypes, d.api.qd_lookup.restype = [ct.c_char_p], ct.POINTER(Signature)
    assert d.api.qd_expert_register() == 0
    biased_mxfp4(d)
    for number, name in types():
        if name == "q2_k":  # Qwen3-30B-A3B
            packed(d, number, 11, 2048, 768, 8)
        elif name == "iq2_xxs":  # Qwen3.5-35B-A3B
            packed(d, number, 18, 2048, 512, 8)
        else:
            packed(d, number, {11: 10, 18: 16}.get(number, number), 256, 256, 3)


if __name__ == "__main__":
    build = Path(__file__).resolve().parents[1] / "build"
    device, _ = open_library(build / "stage_device.dylib", build / "stages.metallib")
    try:
        for experts, k in ((17, 1), (48, 7), (128, 8), (256, 8), (256, 16)):
            for softmax in (False, True):
                check(device, experts, k, softmax)
        check_banks(device)
    finally:
        device.close()
