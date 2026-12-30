"""Capture fixed-token activations from the pinned oMLX Qwen4 text path."""

import argparse
import hashlib
import json
import platform
import sys
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from mlx_vlm import utils as vlm
from omlx.custom_kernels import native_kernel_status
from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
from omlx.model_settings import ModelSettings
from omlx.utils.model_loading import maybe_apply_pre_load_patches
from memory_probe import limit_bytes
from pin_check import PIN, WHEEL_SHA256, verify


def collect(arrays, name, value):
    if isinstance(value, mx.array):
        arrays[name] = value
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            collect(arrays, f"{name}.{i}", item)


def record(model, tokens, destination):
    arrays = {}
    labels = {}
    for index, layer in enumerate(model.model.layers):
        prefix = f"layers.{index}"
        labels[id(layer)] = (type(layer), prefix)
        for name in (
            "linear_attn",
            "self_attn",
            "attn_hyper_connection",
            "mlp_hyper_connection",
            "mlp",
            "ple",
        ):
            if name in layer:
                obj = layer[name]
                labels[id(obj)] = (type(obj), f"{prefix}.{name}")
        for name in ("gate", "switch_mlp", "shared_expert"):
            if name in layer.mlp:
                obj = layer.mlp[name]
                labels[id(obj)] = (type(obj), f"{prefix}.mlp.{name}")

    def observe(call):
        def wrapper(instance, *args, **kwargs):
            entry = labels.get(id(instance))
            if entry:
                name = entry[1]
                collect(arrays, name + ".input", args[0])
                if kwargs.get("write") is not None:
                    collect(arrays, name + ".incoming_write", kwargs["write"])
                if name.endswith(".switch_mlp") and len(args) > 1:
                    collect(arrays, name + ".routes", args[1])
            result = call(instance, *args, **kwargs)
            if entry:
                collect(arrays, name + ".output", result)
            return result

        return wrapper

    with ExitStack() as hooks:
        for cls in {entry[0] for entry in labels.values()}:
            hooks.enter_context(patch.object(cls, "__call__", observe(cls.__call__)))
        cache = model.make_cache()
        result = model(tokens, cache=cache).logits
        for index, state in enumerate(cache):
            collect(arrays, f"layers.{index}.cache_after", state.state)
        arrays["tokens"] = tokens
        arrays["logits"] = result
        mx.eval(list(arrays.values()))
        mx.save_safetensors(str(destination), arrays)
    return result, len(arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("short_default", "short_disabled", "multi_turn", "tool_followup"),
        default=["short_default", "short_disabled", "multi_turn", "tool_followup"],
    )
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_bytes())
    if inputs["reference_target"]["commit"] != PIN or version("omlx") != "0.8.6rc1":
        parser.error("expected the pinned v0.8.6rc1 build")
    if args.output.resolve().is_relative_to(args.checkpoint.resolve()):
        parser.error("choose an output outside the checkpoint")
    verify(args.checkpoint, inputs, args.wheel)
    args.output.mkdir(parents=True, exist_ok=False)
    kernels = native_kernel_status()
    if len(kernels) != 5 or not all(v["available"] for v in kernels.values()):
        raise RuntimeError("missing pinned native kernel extension")
    guard = limit_bytes()
    mx.set_memory_limit(guard)
    mx.set_cache_limit(512 * 2**20)
    model_dir = args.checkpoint.resolve()
    settings = ModelSettings(qwen4_ple_ssd_offload=True, mtp_enabled=False)
    maybe_apply_pre_load_patches(str(model_dir), settings, for_vlm=True)

    def load():
        with _force_qwen4_exp_sanitize_on_load(model_dir):
            model = vlm.load_model(model_dir, lazy=True).language_model
        ple = model.model.layers[1].ple.ple_embedding.ngram_embedding
        if type(ple).__name__ != "DiskBackedShardedEmbedding":
            raise RuntimeError(f"unexpected PLE residency: {type(ple).__name__}")
        return model

    report = {
        "reference_commit": PIN,
        "wheel_sha256": WHEEL_SHA256,
        "versions": {k: version(k) for k in ("omlx", "mlx", "mlx-lm", "mlx-vlm")},
        "python": sys.version,
        "jit": sys._jit.is_enabled(),
        "macos": platform.mac_ver()[0],
        "device": mx.device_info(),
        "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        "mtp": False,
        "ple": "DiskBackedShardedEmbedding",
        "guard_bytes": guard,
        "timing": "batch=1 layer-streamed forward; fresh lazy weights, synchronized layers; diagnostic wall time only",
        "tolerances": {"logit_atol": 0.0, "logit_rtol": 0.0},
        "cases": {},
    }
    for case in args.cases:
        tokens = mx.array([inputs["fixtures"][case]["token_ids"]], dtype=mx.int32)
        temp = args.output / f"{case}.partial.safetensors"
        passes = []
        for capture in (False, True):
            model = load()
            cls = type(model.model.layers[0])
            call = cls.__call__

            def bounded_layer(layer, *args, _call=call, **kwargs):
                output = _call(layer, *args, **kwargs)
                live = {}
                collect(live, "output", output)
                if kwargs.get("cache") is not None:
                    collect(live, "cache", kwargs["cache"].state)
                mx.eval(list(live.values()))
                layer.clear()
                mx.clear_cache()
                return output

            with patch.object(cls, "__call__", bounded_layer):
                start = time.perf_counter()
                if capture:
                    observed, count = record(model, tokens, temp)
                else:
                    cache = model.make_cache()
                    base = model(tokens, cache=cache).logits
                    mx.eval(base)
                    del cache
                mx.synchronize()
                passes.append(time.perf_counter() - start)
            del model
            mx.clear_cache()
            print(case, "captured" if capture else "control", passes[-1], flush=True)
        diff = mx.max(
            mx.abs(base.astype(mx.float32) - observed.astype(mx.float32))
        ).item()
        if (
            diff != 0
            or not mx.array_equal(
                mx.argmax(base, axis=-1), mx.argmax(observed, axis=-1)
            ).item()
        ):
            temp.unlink()
            raise RuntimeError(f"{case}: capture changed logits by {diff}")
        path = args.output / f"{case}.safetensors"
        temp.replace(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["cases"][case] = {
            "tokens": tokens.shape[1],
            "control_wall_s": passes[0],
            "capture_wall_s": passes[1],
            "arrays": count,
            "logits_max_abs": diff,
            "greedy_next": mx.argmax(base[:, -1, :]).item(),
            "fixture_sha256": digest,
            "fixture_bytes": path.stat().st_size,
        }
        print(case, report["cases"][case], flush=True)
        del base, observed
        mx.clear_cache()
    pending = args.output / "reference.partial.json"
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(args.output / "reference.json")


if __name__ == "__main__":
    main()
