"""Run a fixed-token greedy request through the pinned oMLX batch generator."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
from time import perf_counter

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.mlx_lm_mtp import batch_generator

from memory_probe import MemoryProbe, limit_bytes, wait_for_idle_memory
from pin_check import PIN, verify_release
from prompt_chunks import prompt_chunks
from stage_replay import owner_for_replay


def generate(owner, ids, count, chunk, depth):
    model = owner.language_model
    adapter = VLMModelAdapter(owner)
    if depth and model.get_mtp_module() is None:
        raise ValueError("pinned runtime did not attach the requested MTP head")
    if not batch_generator.apply():
        raise RuntimeError("pinned oMLX batch generation patch unavailable")
    for component in (model, adapter):
        component._omlx_mtp_decode_enabled = bool(depth)
        component._omlx_mtp_depth = depth or 1
        component._omlx_mtp_depth_fixed = True
    gen = BatchGenerator(model=adapter, max_tokens=count, prefill_step_size=chunk,
                         prefill_batch_size=1, completion_batch_size=1, stop_tokens=None)
    seen = False
    stats = None
    tokens = []
    try:
        # BatchGenerator sets its default Metal wired limit in its constructor.
        mx.set_wired_limit(8 << 30)
        start = perf_counter()
        gen.insert([ids])
        while len(tokens) < count:
            produced = gen.next_generated()
            if not produced:
                raise RuntimeError("pinned generation ended before its fixed token budget")
            for item in produced:
                tokens.append(int(item.token))
                if len(tokens) == 1:
                    first = perf_counter()
            state = getattr(gen._generation_batch, "_omlx_mtp_state", None)
            seen |= state is not None
            for each in state if isinstance(state, (list, tuple)) else state.values() if isinstance(state, dict) else [state]:
                if getattr(each, "stats", None) is not None:
                    stats = {k: v for k, v in vars(each.stats).items() if isinstance(v, (int, float, list))}
        done = perf_counter()
    finally:
        gen.close()
    if len(tokens) != count or (seen != bool(depth) and count > 1):
        raise RuntimeError("unexpected output length or MTP activation")
    return dict(generated_ids=tokens, mtp_observed=seen, mtp_stats=stats, first_id_s=first-start,
                decode_wall_s=done-first, decode_tokens_s=(count-1)/(done-first) if count > 1 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=int, nargs="+")
    source.add_argument("--ids-stdin", action="store_true", help="read a JSON array of token IDs from stdin")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--mtp", type=int, choices=range(8), default=0, metavar="DEPTH")
    parser.add_argument("--no-context-copy", action="store_true",
                        help="draft only with the MTP head: disable oMLX's drafts copied from repeated context")
    args = parser.parse_args()
    if args.ids_stdin:
        try:
            args.ids = json.load(sys.stdin)
        except ValueError as exc:
            parser.error(f"invalid JSON input: {exc}")
    if (args.tokens < 1 or args.chunk < 1 or not isinstance(args.ids, list) or not args.ids
            or any(type(t) is not int or not 0 <= t < 248320 for t in args.ids)):
        parser.error("expected positive request length and valid input IDs")
    verify_release(args.model)
    if args.no_context_copy:
        from omlx.patches.mlx_lm_mtp import context_copy
        context_copy.ContextCopy.propose = lambda self, limit, wide_limit=None: []
    mx.set_memory_limit(limit_bytes())
    mx.set_cache_limit(512 << 20)
    mx.set_wired_limit(8 << 30)
    wait_for_idle_memory()
    api = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "build/stage_device.dylib"))
    api.stage_footprint.restype = ctypes.c_uint64
    thermal = [api.stage_thermal()]
    with MemoryProbe(api.stage_footprint) as mem:
        start = perf_counter()
        owner = owner_for_replay(args.model, mtp_depth=args.mtp)
        load = perf_counter() - start
        result = generate(owner, args.ids, args.tokens, args.chunk, args.mtp)
    thermal.append(api.stage_thermal())
    print(json.dumps(dict(reference=PIN, runner="omlx BatchGenerator", input_ids=args.ids,
                          prefill_rows=[len(t) for t in prompt_chunks(args.ids, args.chunk, reserve_last=True)],
                          mtp_depth=args.mtp, context_copy=not args.no_context_copy, chunk=args.chunk, load_and_setup_s=load,
                          thermal=thermal, peak_process_bytes=mem.peak,
                          swapout_delta=mem.swapout_delta, **mem.report(), **result)))


if __name__ == "__main__":
    main()
