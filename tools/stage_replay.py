"""Replay the measured four gate-stage boundaries using the pinned reference implementation."""

import argparse
import importlib
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import utils as vlm
from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
from omlx.model_settings import ModelSettings
from omlx.utils.model_loading import maybe_apply_pre_load_patches
from memory_probe import limit_bytes
from pin_check import digest, verify
from prefill_hooks import flatten


def load_boundary(path, hashes):
    if digest(path) != hashes[path.name]:
        raise ValueError(f"fixture hash mismatch: {path.name}")
    data, meta = mx.load(str(path), return_metadata=True)
    fields = dict(data, **json.loads(meta["scalars"]))
    return fields


def unpack(fields, key):
    if key in fields:
        return fields[key]
    return [
        fields[f"{key}.{i}"]
        for i in range(sum(k.startswith(key + ".") for k in fields))
    ]


def owner_for_replay(checkpoint, *, mtp_depth=0):
    settings = ModelSettings(qwen4_ple_ssd_offload=True, mtp_enabled=bool(mtp_depth))
    maybe_apply_pre_load_patches(str(checkpoint), settings, for_vlm=True)
    with _force_qwen4_exp_sanitize_on_load(checkpoint):
        owner = vlm.load_model(checkpoint, lazy=True)
    model = owner.language_model
    for module, name in [
        ("sdpa256_attention", "sdpa256_attention"),
        ("qwen35_fa256_attention", "qwen35_fa256_attention"),
        ("qwen35_gdn_prework", "qwen35_gdn_prework"),
        ("qwen35_gdn_chunked", "qwen35_gdn_prefill"),
        ("qwen35_q4_mlp", "qwen35_q4_mlp"),
        ("qwen35_moe_router", "qwen35_moe_router"),
        ("qwen35_moe_routed_decode", "qwen35_moe_routed_decode"),
        ("qwen35_moe_weighted_sum", "qwen35_moe_weighted_sum"),
    ]:
        getattr(
            importlib.import_module("omlx.patches." + module),
            "apply_" + name + "_patch",
        )()
    from omlx.patches.qwen35_q4_mlp import apply_qwen35_q4_prefill_linear_patch

    apply_qwen35_q4_prefill_linear_patch(model)
    return owner


def model_for_replay(checkpoint):
    return owner_for_replay(checkpoint).language_model


def check_outputs(expected, outputs, scalars):
    if set(expected) != (outputs.keys() | scalars.keys()) or any(
        expected[k] != v for k, v in scalars.items()
    ):
        raise ValueError("replay field layout differs")
    checks = {}
    for k, array in outputs.items():
        target = expected[k]
        if array.shape != target.shape or array.dtype != target.dtype:
            raise ValueError(f"unexpected {k} shape or dtype")
        same = mx.array_equal(
            mx.contiguous(array).view(mx.uint8), mx.contiguous(target).view(mx.uint8)
        ).item()
        diff = (
            0.0
            if same
            else mx.max(
                mx.abs(array.astype(mx.float32) - target.astype(mx.float32))
            ).item()
        )
        checks[k] = {"equal": same, "max_abs": diff}
    return checks


def replay_stage(model, index, name, fields, expected):
    stage = model.model.layers[index][name]
    mx.eval(stage.parameters())
    kwargs = {
        key: fields[key]
        for key in ("position_ids", "mask", "target_verify")
        if key in fields
    }
    if "write" in fields or "write.0" in fields:
        kwargs["write"] = unpack(fields, "write")
    timings = []
    outputs, scalars = {}, {}
    for trial in range(6):
        if "cache_meta" in fields:
            cache = model.make_cache()[index]
            state = unpack(fields, "cache_state")
            # Reuse immutable inputs. Each call receives a fresh mutable cache object.
            if any(v is not None for v in state):
                cache.state = [mx.array(v) if v is not None else None for v in state]
            if fields["cache_meta"]:
                cache.meta_state = fields["cache_meta"]
            kwargs["cache"] = cache
        mx.eval([v for v in fields.values() if isinstance(v, mx.array)])
        if "cache" in kwargs:
            ready = {}
            flatten(ready, {}, "state", kwargs["cache"].state)
            mx.eval(list(ready.values()))
        mx.synchronize()
        start = time.perf_counter_ns()
        value = stage(fields["input"], **kwargs)
        outputs, scalars = {}, {}
        flatten(outputs, scalars, "output", value)
        if "cache" in kwargs:
            flatten(outputs, scalars, "cache_state", kwargs["cache"].state)
            flatten(outputs, scalars, "cache_meta", kwargs["cache"].meta_state)
        mx.eval(list(outputs.values()))
        mx.synchronize()
        if trial:
            timings.append(time.perf_counter_ns() - start)
        sample = check_outputs(expected, outputs, scalars)
        if not trial:
            checks = sample
        else:
            for key, values in sample.items():
                checks[key]["equal"] &= values["equal"]
                checks[key]["max_abs"] = max(checks[key]["max_abs"], values["max_abs"])
    return {
        "dispatch_sync_ns": timings,
        "outputs": checks,
        "bit_exact": all(check["equal"] for check in checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "inputs", "wheel", "chunks", "report"):
        parser.add_argument(key, type=Path)
    opt = parser.parse_args()
    print("Verifying benchmark inputs", flush=True)
    verify(opt.checkpoint, json.loads(opt.inputs.read_bytes()), opt.wheel)
    hashes = json.loads((opt.chunks / "hashes.json").read_bytes())
    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 * 2**30)
    mx.set_cache_limit(512 * 2**20)
    print("Loading lazy backbone", flush=True)
    model = model_for_replay(opt.checkpoint.resolve())
    result = {}
    for start in (0, 32768, 63488, 65531):
        for index, name in [
            (0, "linear_attn"),
            (0, "mlp"),
            (0, "attn_hyper_connection"),
            (0, "mlp_hyper_connection"),
            (3, "self_attn"),
        ]:
            prefix = f"{start}-layers.{index}.{name}"
            print("Starting", prefix, flush=True)
            fields = load_boundary(opt.chunks / (prefix + "-in.safetensors"), hashes)
            expected = load_boundary(opt.chunks / (prefix + "-out.safetensors"), hashes)
            result[prefix] = replay_stage(model, index, name, fields, expected)
            print(prefix, result[prefix]["bit_exact"], flush=True)
            del fields, expected
            mx.clear_cache()
    with opt.report.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    return 0 if all(run["bit_exact"] for run in result.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
