"""Record selected prefill stage boundaries from the pinned oMLX server."""

import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from pin_check import digest


def flatten(arrays, scalars, name, value):
    if isinstance(value, mx.array):
        arrays[name] = value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            flatten(arrays, scalars, f"{name}.{index}", item)
    elif value is None or isinstance(value, (str, bool, int, float)):
        scalars[name] = value
    else:
        raise TypeError(f"unsupported replay field {name}: {type(value).__name__}")


def install(output, *, timings=False, layers=None, all_chunks=False):
    """Install before the server accepts the single cold 64K request."""
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpModel

    output = Path(output)
    output.mkdir()
    original = Qwen4ExpModel.__call__
    history = 0

    def save(prefix, values):
        arrays, scalars = {}, {}
        for name, value in values.items():
            flatten(arrays, scalars, name, value)
        mx.save_safetensors(
            str(output / (prefix + ".safetensors")),
            arrays,
            metadata={"scalars": json.dumps(scalars)},
        )

    def finish(result):
        if history == 65536:
            hashes = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}
            (output / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
        return result

    def model_call(model, inputs, *args, **kwargs):
        nonlocal history
        rows = inputs.shape[1]
        if (history == 0 and rows < 512) or history >= 65536:
            return original(model, inputs, *args, **kwargs)
        if history + rows > 65536:
            raise ValueError("unexpected 64K prompt boundary")
        start = history
        history += rows
        with (output / "chunks.jsonl").open("a") as log:
            print(json.dumps({"start": start, "rows": rows}), file=log)
        selected = start in {0, 32768, 63488, 65531} or all_chunks
        if timings or selected:
            save(f"{start}-tokens", {"tokens": inputs})
        if not selected:
            return finish(original(model, inputs, *args, **kwargs))
        targets = {}
        linear = next(i for i, layer in enumerate(model.layers) if layer.is_linear)
        attention = next(
            i for i, layer in enumerate(model.layers) if not layer.is_linear
        )
        if layers is None:
            stages = [
                (linear, "linear_attn"),
                (linear, "mlp"),
                (linear, "attn_hyper_connection"),
                (linear, "mlp_hyper_connection"),
                (attention, "self_attn"),
            ]
            routers = [linear]
        else:
            stages = [
                (i, name)
                for i in layers
                for name in (
                    "attn_hyper_connection",
                    "linear_attn" if model.layers[i].is_linear else "self_attn",
                    "mlp_hyper_connection",
                    "mlp",
                )
            ]
            routers = layers
        for i, name in stages:
            child = model.layers[i][name]
            targets[id(child)] = (type(child), f"{start}-layers.{i}.{name}")
        if not timings:
            for i in routers:
                gate = model.layers[i].mlp.gate
                targets[id(gate)] = (type(gate), f"{start}-layers.{i}.mlp.gate")

        def observe(call):
            def wrapped(instance, x, *extra, **options):
                entry = targets.get(id(instance))
                if not entry:
                    return call(instance, x, *extra, **options)
                prefix = entry[1]
                fields = {"input": x, "args": extra}
                for name, value in options.items():
                    if name == "cache" and value is not None:
                        fields["cache_state"] = value.state
                        fields["cache_meta"] = value.meta_state
                    else:
                        fields[name] = value
                if timings:
                    ready = {}
                    for key, value in fields.items():
                        flatten(ready, {}, key, value)
                    mx.eval(list(ready.values()))
                    mx.synchronize()
                    begin = time.perf_counter_ns()
                    result = call(instance, x, *extra, **options)
                    ready.clear()
                    flatten(ready, {}, "output", result)
                    if options.get("cache") is not None:
                        flatten(ready, {}, "cache", options["cache"].state)
                    mx.eval(list(ready.values()))
                    mx.synchronize()
                    elapsed = time.perf_counter_ns() - begin
                    with (output / "stages.jsonl").open("a") as log:
                        print(
                            json.dumps({"stage": prefix, "rows": rows, "ns": elapsed}),
                            file=log,
                        )
                    return result
                save(prefix + "-in", fields)
                result = call(instance, x, *extra, **options)
                result_fields = {"output": result}
                if options.get("cache") is not None:
                    result_fields["cache_state"] = options["cache"].state
                    result_fields["cache_meta"] = options["cache"].meta_state
                save(prefix + "-out", result_fields)
                return result

            return wrapped

        with ExitStack() as hooks:
            for cls in {entry[0] for entry in targets.values()}:
                hooks.enter_context(
                    patch.object(cls, "__call__", observe(cls.__call__))
                )
            result = original(model, inputs, *args, **kwargs)
        return finish(result)

    Qwen4ExpModel.__call__ = model_call
