"""Trace a native DeltaNet stage against the intermediates of pinned oMLX."""

import argparse
import json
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


def compare_array(actual, expected):
    ref = np.asarray(expected.astype(mx.float32)).reshape(-1)
    if actual.dtype == np.uint16:
        actual = (actual.astype(np.uint32) << 16).view(np.float32)
    actual = actual.reshape(-1)
    if actual.shape != ref.shape:
        raise ValueError((actual.shape, ref.shape))
    delta = np.abs(actual - ref)
    if not np.all(np.isfinite(delta)):
        raise ValueError("nonfinite intermediate")
    outside = delta > (2**-10 + 2**-7 * np.abs(ref))
    first = np.flatnonzero(outside)
    return {
        "count": ref.size,
        "unequal": int(np.count_nonzero(actual != ref)),
        "outside": int(outside.sum()),
        "max_abs": float(delta.max()),
        "first_outside": int(first[0]) if len(first) else None,
    }


class TraceDevice(Device):
    def __init__(self, host, lib, rows):
        super().__init__(host, lib)
        self.rows = rows
        self.samples = {}

    def op(self, kernel, buffers, params, groups, width=32):
        super().op(kernel, buffers, params, groups, width)
        if kernel in (
            "delta_qkv_z",
            "causal_conv",
            "delta_qk",
            "delta_gates",
            "delta_scan",
            "delta_scan_prefill",
            "delta_norm_gate",
        ):
            self.run()
            if kernel == "delta_qkv_z":
                self.samples["in_proj_qkv"] = self.read(buffers[7], (self.rows, 8192), "uint16")
                self.samples["in_proj_z"] = self.read(buffers[8], (self.rows, 4096), "uint16")
            if kernel == "causal_conv":
                self.samples["conv_silu"] = self.read(
                    buffers[3], (self.rows, 8192), "uint16"
                )
            if kernel == "delta_qk":
                qkv = self.read(buffers[0], (self.rows, 8192), "uint16")
                for name, x in zip(
                    ("q", "k", "v"), np.split(qkv, [2048, 4096], axis=-1)
                ):
                    self.samples[name] = x
            if kernel == "delta_gates":
                pair = self.read(buffers[4], (self.rows, 32, 2), "float32")
                self.samples["g"], self.samples["beta"] = pair[:, :, 0], pair[:, :, 1]
            if kernel in ("delta_scan", "delta_scan_prefill"):
                self.samples["recurrent"] = self.read(
                    buffers[4], (self.rows, 4096), "uint16"
                )
            if kernel == "delta_norm_gate":
                self.samples["gated"] = self.read(
                    buffers[3], (self.rows, 4096), "uint16"
                )


class TraceStage(Stage):
    def linear(self, x, name, k, *, grouped=None, paired=None):
        y = super().linear(x, name, k, grouped=grouped, paired=paired)
        self.d.run()
        n = self.weights.tensor(self.prefix + name + ".weight").shape[-2]
        if paired is None:
            self.d.samples[name] = self.d.read(y, (self.rows, n), "uint16")
        else:
            values = self.d.read(y, (self.rows, 2 * n), "uint16")
            self.d.samples[name], self.d.samples[paired] = np.split(values, 2, axis=-1)
        return y


def trace(model, weights, root, offset, host, lib, layer_id=0, connected=False):
    from mlx_vlm.models.qwen3_5 import gated_delta as gd
    from mlx_vlm.models.qwen3_5 import language as q35

    hashes = json.loads((root / "hashes.json").read_bytes())
    case = f"{offset}-layers.{layer_id}.linear_attn"
    fields, expected = [
        load_boundary(root / f"{case}-{end}.safetensors", hashes)
        for end in ("in", "out")
    ]
    layer = model.model.layers[layer_id].linear_attn
    samples = {}
    original = q35.gated_delta_update

    def capture(q, k, v, a, b, A_log, dt_bias, *args, **kwargs):
        samples.update(q=q, k=k, v=v, in_proj_a=a, in_proj_b=b)
        samples["g"], samples["beta"] = gd._compute_g_beta(A_log, a, b, dt_bias)
        y, state = original(q, k, v, a, b, A_log, dt_bias, *args, **kwargs)
        samples["recurrent"] = y
        return y, state

    with patch.object(q35, "gated_delta_update", capture):
        _, arrays, meta = reference(model, layer_id, "linear_attn", fields)
    if not all(c["equal"] for c in check_outputs(expected, arrays, meta).values()):
        raise ValueError("instrumented reference differs from fixture")
    x = fields["input"]
    samples["in_proj_qkv"] = layer.in_proj_qkv(x)
    samples["in_proj_z"] = layer.in_proj_z(x)
    prior = fields.get("cache_state.0")
    if prior is None:
        prior = mx.zeros((1, 3, 8192), dtype=x.dtype)
    samples["conv_silu"] = nn.silu(
        layer.conv1d(mx.concatenate([prior, samples["in_proj_qkv"]], axis=1))
    )
    samples["gated"] = layer.norm(
        samples["recurrent"], samples["in_proj_z"].reshape(samples["recurrent"].shape)
    ).reshape(1, x.shape[1], 4096)
    samples["out_proj"] = arrays["output"]
    if not mx.array_equal(layer.out_proj(samples["gated"]), samples["out_proj"]).item():
        raise ValueError("gated diagnostic reconstruction differs")
    device = TraceDevice(host, lib, x.shape[1])
    try:
        input_handle = None
        if connected:
            path = root / f"{offset}-layers.{layer_id}.attn_hyper_connection-in.safetensors"
            upstream = Stage(device, weights, layer_id, "attn_hyper_connection",
                             load_boundary(path, hashes), offset)
            input_handle = upstream.outputs["output.0"][0]
            device.run()
            device.samples["stage_input"] = device.read(input_handle, x.shape, "uint16")
            samples["stage_input"] = x
        stage = TraceStage(device, weights, layer_id, "linear_attn", fields, offset,
                           input_handle=input_handle)
        findings = {
            name: compare_array(got, samples[name])
            for name, got in device.samples.items()
        }
        for name, (handle, shape, dtype) in stage.outputs.items():
            if name.startswith("cache_state"):
                findings[name] = compare_array(
                    device.read(handle, shape, dtype), expected[name]
                )
        return findings
    finally:
        device.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "bundle", "host", "metallib", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--offsets", type=int, nargs="+", default=[32768, 65531])
    p.add_argument("--fixtures", type=Path, help="alternate captured activation directory")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--connected", action="store_true",
                   help="feed the preceding native hyper-connection into DeltaNet")
    a = p.parse_args()
    if a.report.exists():
        p.error("report exists")
    verify_gate_bundle(a.checkpoint, a.bundle)
    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    model = model_for_replay(a.checkpoint)
    report = {}
    for offset in a.offsets:
        report[str(offset)] = trace(
            model, Weights(a.checkpoint), a.fixtures or a.bundle / "chunks", offset,
            a.host, a.metallib, a.layer, a.connected,
        )
        print(
            offset,
            [(k, v["unequal"], v["outside"]) for k, v in report[str(offset)].items()],
            flush=True,
        )
    with a.report.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
