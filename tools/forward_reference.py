"""Save greedy IDs and optional layer boundaries for a fixed-token pinned oMLX run."""
import argparse
from contextlib import ExitStack
import ctypes
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from pin_check import PIN, verify_gate_bundle
from memory_probe import MemoryProbe, wait_for_idle_memory
from stage_replay import model_for_replay


def bits(value):
    return np.array(value.astype(mx.bfloat16).view(mx.uint16))


def capture(model, ids, chunk, count, directory, forced=None):
    layers = {id(layer): i for i, layer in enumerate(model.model.layers)}
    outputs = {}
    cls = type(model.model.layers[0])
    call = cls.__call__

    def record(layer, *args, **kwargs):
        result = call(layer, *args, **kwargs)
        if id(layer) in layers:
            if isinstance(result, tuple):
                residual, branch, gates = result
                product = branch[..., None, :] * gates[..., None]
                merged = residual + product.reshape(residual.shape)
            else:
                merged = result
            outputs[f"layer_{layers[id(layer)]}"] = merged
        return result

    mixer = model.model.hyper_connection_mixer
    mixer_call = type(mixer).__call__

    def record_mixer(instance, *args, **kwargs):
        result = mixer_call(instance, *args, **kwargs)
        if instance is mixer:
            outputs["mixed"] = result[0] if isinstance(result, tuple) else result
        return result

    cache = model.make_cache()
    generated, timings = [], []
    sequence = [ids[i:i + chunk] for i in range(0, len(ids), chunk)]
    prefill_chunks = len(sequence)
    with ExitStack() as st:
        if directory:
            st.enter_context(patch.object(cls, "__call__", record))
            st.enter_context(patch.object(type(mixer), "__call__", record_mixer))
        for step in range(prefill_chunks + count - 1):
            fed = forced[step - prefill_chunks] if forced and step >= prefill_chunks else None
            current = sequence[step] if step < prefill_chunks else [generated[-1] if fed is None else fed]
            t = perf_counter()
            logits = model(mx.array([current]), cache=cache).logits[:, -1]
            mx.eval(logits)
            if directory:
                outputs["logits"] = logits
                np.savez(directory / f"step-{step}.npz", **{name: bits(a) for name, a in outputs.items()})
                outputs.clear()
            if step >= prefill_chunks - 1:
                generated.append(mx.argmax(logits).item())
            timings.append(perf_counter() - t)
    decode = timings[prefill_chunks:]
    return dict(generated_ids=generated, first_id_s=sum(timings[:prefill_chunks]),
                step_s=timings, decode_wall_s=sum(decode),
                decode_tokens_s=len(decode)/sum(decode) if decode else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--boundaries", action="store_true")
    p.add_argument("--force-ids", nargs="+", type=int, metavar="ID",
                   help="accuracy check: feed these IDs to the decode steps instead of the greedy picks")
    a = p.parse_args()
    if a.chunk < 1 or a.tokens < 1 or any(not 0 <= i < 248320 for i in a.ids):
        p.error("expected valid token IDs, chunk size and output length")
    if a.force_ids and len(a.force_ids) < a.tokens - 1:
        p.error("--force-ids needs one ID per decode step")
    verify_gate_bundle(a.model, a.bundle)
    a.output.mkdir(parents=True, exist_ok=False)
    mx.set_memory_limit(28 << 30)
    mx.set_cache_limit(512 << 20)
    mx.set_wired_limit(8 << 30)
    wait_for_idle_memory()
    api = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "build/stage_device.dylib"))
    api.stage_footprint.restype = ctypes.c_uint64
    thermal = [api.stage_thermal()]
    with MemoryProbe(api.stage_footprint) as mem:
        t = perf_counter()
        model = model_for_replay(a.model)
        load = perf_counter() - t
        result = capture(model, a.ids, a.chunk, a.tokens, a.output if a.boundaries else None, a.force_ids)
    thermal.append(api.stage_thermal())
    report = dict(reference=PIN, input_ids=a.ids, chunk=a.chunk, diagnostics=a.boundaries,
                  **({"forced_ids": a.force_ids} if a.force_ids else {}),
                  thermal=thermal, peak_process_bytes=mem.peak, swapout_delta=mem.swapout_delta,
                  load_and_setup_s=load, **result)
    (a.output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
