"""Localize MoE, hyper-connection and sparse attention replay differences."""

import argparse
import ctypes as ct
import json
import sys
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from bench_stages import reference
from mlx import nn
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, Stage, Weights
from memory_probe import limit_bytes
from pin_check import verify_gate_bundle
from stage_replay import check_outputs, load_boundary, model_for_replay
from trace_delta import compare_array

STAGES = ("mlp", "attn_hyper_connection", "mlp_hyper_connection", "self_attn")


class TraceDevice(Device):
    def __init__(self, host, lib, rows):
        super().__init__(host, lib)
        self.rows = rows
        self.index = 0
        self.samples = {}
        self.api.stage_run_range.argtypes = [ct.c_uint32, ct.c_uint32]
        self.api.stage_run_range.restype = ct.c_double

    def bf(self, h, shape):
        return mx.array(self.read(h, shape, "uint16")).view(mx.bfloat16)

    def op(self, kernel, buffers, params, groups, width=32):
        super().op(kernel, buffers, params, groups, width)
        if kernel == "swiglu":
            # Sample only assigned token/expert records in the padded routed buffer.
            if "inverse" in self.samples and "routed_activation" not in self.samples:
                key = "routed_activation"
                rows = self.samples["inverse"].reshape(-1)[:: max(1, self.rows // 8)]
            else:
                key = "shared_activation"
                rows = np.arange(self.rows)
            extent = self.sizes[buffers[0]] // (512 * 2)
            gate, up = [
                mx.array(self.view(h, (extent, 512), "uint16")[rows]).view(mx.bfloat16)
                for h in buffers[:2]
            ]
            expected = nn.silu(gate) * up
            mx.eval(expected)
        elapsed = self.api.stage_run_range(self.index, self.index + 1)
        if elapsed <= 0:
            raise ValueError(kernel)
        self.index += 1
        if kernel == "select_blocks":
            self.samples["selected_blocks"] = self.read(
                buffers[-1], (self.rows, 512), "uint32"
            )
        if kernel == "normalize_rope" and params[1] == 16:
            self.samples["q"] = self.bf(buffers[-1], (1, self.rows, 16, 256))
        if kernel == "pack_tokens":
            self.samples["inverse"] = self.read(buffers[-1], (self.rows, 8), "uint32")
        if kernel == "swiglu":
            self.samples[key] = compare_array(
                self.view(buffers[2], (extent, 512), "uint16")[rows], expected
            )
        if kernel in ("hc_norm", "hc_window_norm", "hc_low", "hc_window_low"):
            col = 8192 if kernel.endswith("norm") else 256
            self.samples[kernel.replace("hc_window_", "hc_")] = self.bf(
                buffers[-1], (1, self.rows, col)
            )
        if kernel == "moe_scatter":
            e, _inv, _probs, shared, gate, _out = buffers
            mapping = self.samples["inverse"]
            self.samples["experts"] = mx.array(
                self.view(e, (self.sizes[e] // 4096, 2048), "uint16")[mapping]
            ).view(mx.bfloat16)[None]
            self.samples["shared"] = self.bf(shared, (1, self.rows, 2048))
            self.samples["shared_gate"] = self.bf(gate, (1, self.rows, 1))


def checked(actual, ref):
    return compare_array(np.asarray(actual.view(mx.uint16)), ref)


def trace(args, model, weights, hashes, name, offset):
    layer_num = 3 if name == "self_attn" else 0
    key = f"{offset}-layers.{layer_num}.{name}"
    root = args.bundle / "chunks"
    fields, expected = [
        load_boundary(root / f"{key}-{t}.safetensors", hashes) for t in ("in", "out")
    ]
    x = fields["input"]
    layer = model.model.layers[layer_num][name]
    ref_input = {}
    calls = set()
    blocks = []

    def observe(frame, event, value):
        path = frame.f_code.co_filename
        if event != "return" or not any(
            t in path
            for t in (
                "qwen",
                "switch_layers",
                "attn_fused",
                "hc_fused",
                "qsa_",
                "sdpa",
                "moe_router",
            )
        ):
            return
        fn = frame.f_code.co_name
        if not fn.startswith("<"):
            calls.add(
                Path(path).name + "." + fn + (" returned None" if value is None else "")
            )
        if (
            fn in ("_native_sparse_gqa_attention", "_nax_sparse_gqa_attention")
            and value is not None
        ):
            blocks.append(frame.f_locals["selected_blocks"])
        if fn == "_fast_moe" and value is not None:
            ref_input["routing"] = (frame.f_locals["inds"], frame.f_locals["scores"])
        if fn == "fused_router_topk" and value is not None:
            ref_input["routing"] = value
        if fn == "_prep_qk" and value is not None:
            ref_input["q"] = value[0].transpose(0, 2, 1, 3)

    def invoke():
        old = sys.getprofile()
        sys.setprofile(observe)
        try:
            return reference(model, layer_num, name, fields)
        finally:
            sys.setprofile(old)

    if name == "self_attn":
        projection = layer.o_proj
        original = type(projection).__call__

        def capture(mod, x, *a, **kw):
            if mod is projection:
                ref_input["out_proj"] = x
            return original(mod, x, *a, **kw)

        with patch.object(type(projection), "__call__", capture):
            _, arrays, meta = invoke()
    else:
        _, arrays, meta = invoke()
    if not all(v["equal"] for v in check_outputs(expected, arrays, meta).values()):
        raise ValueError("pinned replay changed")
    d = TraceDevice(args.host, args.metallib, x.shape[1])
    try:
        refs = {"reference_path": sorted(calls)}

        class Traced(Stage):
            def linear(self, inp, name, k, *, grouped=None, columns=None):
                if name == "o_proj" and "out_proj" in ref_input:
                    refs["attention_gated"] = checked(
                        d.bf(inp, (1, self.rows, k)), ref_input["out_proj"]
                    )
                    # Identify rows that amplify pre-projection differences.
                    y = ref_input["out_proj"]
                    z = d.bf(inp, (1, self.rows, k))
                    a = np.asarray(mx.sum((z != y).astype(mx.int32), axis=-1))[0]
                    refs["gated_row_summary"] = {
                        "different_rows": int((a != 0).sum()),
                        "largest_rows": np.flatnonzero(a)[
                            np.argsort(-a[a != 0], kind="stable")[:6]
                        ].tolist(),
                    }
                return super().linear(inp, name, k, grouped=grouped, columns=columns)

        stage = Traced(d, weights, layer_num, name, fields, offset, tune=False)
        for field in stage.outputs:
            refs[field] = compare_array(stage.view_output(field), expected[field])
        if blocks and "selected_blocks" in d.samples:
            native = d.samples["selected_blocks"]
            ref = np.asarray(mx.concatenate(blocks, axis=1))[0]
            refs["different_block_rows"] = np.flatnonzero(
                np.any(native != ref, axis=-1)
            ).tolist()
        if "q" in ref_input:
            refs["normalized_q"] = checked(d.samples["q"], ref_input["q"])
        if name == "mlp":
            ids = mx.array(d.read(stage.routing[0], (1, stage.rows, 8), "uint32"))
            official, score = ref_input["routing"]
            refs["different_id_order"] = int(mx.sum(ids != official).item())
            refs["normalized_route_weights"] = checked(
                d.bf(stage.routing[1], score.shape), score
            )
            refs["experts_before_scatter"] = checked(
                d.samples["experts"], layer.switch_mlp(x, ids)
            )
            refs["shared_down"] = checked(d.samples["shared"], layer.shared_expert(x))
            refs["shared_gate_logit"] = checked(
                d.samples["shared_gate"], layer.shared_expert_gate(x)
            )
            refs.update(
                (k, d.samples[k]) for k in ("routed_activation", "shared_activation")
            )
        if name.endswith("hyper_connection"):
            norm = layer.hc_norm(expected["output.1"])
            refs["composed_hc_norm"] = checked(d.samples["hc_norm"], norm)
            refs["composed_hc_low"] = checked(
                d.samples["hc_low"], nn.silu(layer.input_mix_weight_down(norm) * 0.25)
            )
        return refs
    finally:
        d.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "bundle", "host", "metallib", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--offsets", nargs="+", type=int, default=[0, 63488, 65531])
    p.add_argument("--stages", choices=STAGES, nargs="+", default=STAGES)
    args = p.parse_args()
    verify_gate_bundle(args.checkpoint, args.bundle)
    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    model = model_for_replay(args.checkpoint)
    weights = Weights(args.checkpoint)
    hashes = json.loads((args.bundle / "chunks/hashes.json").read_bytes())
    results = {}
    for off in args.offsets:
        for name in args.stages:
            result = trace(args, model, weights, hashes, name, off)
            results[f"{off}.{name}"] = result
            print(
                off,
                name,
                {
                    k: (v["unequal"], v["outside"])
                    if isinstance(v, dict) and "unequal" in v
                    else v
                    for k, v in result.items()
                },
                flush=True,
            )
            mx.clear_cache()
    with args.report.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
