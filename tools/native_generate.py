"""Greedy fixed-token Qwen4 generation using native Metal for every model layer."""
import argparse
import base64
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from memory_probe import MemoryProbe
from native_forward import ForwardDevice, NativeForward
from native_decode import LIMIT, NativeDecoder, NativeModel
from native_mtp import NativeMTP, NativeTarget, speculative_greedy
from native_ple import NativePLE
from native_stages import Weights
from native_vocabulary import NativeVocabulary
from prompt_chunks import prompt_chunks

ROOT = Path(__file__).resolve().parents[1]


def decode_ids(checkpoint, ids):
    """Decode the installed Qwen4 byte vocabulary, including split UTF-8 tokens."""
    config = json.loads((checkpoint / "tokenizer_config.json").read_bytes())
    wanted = set(ids)
    pieces = {int(k): v["content"].encode() for k, v in config["added_tokens_decoder"].items()
              if int(k) in wanted}
    with (checkpoint / "tiktoken.model").open("rb") as stream:
        for line in stream:
            raw, rank = line.split()
            ident = int(rank)
            if ident in wanted:
                pieces[ident] = base64.b64decode(raw, validate=True)
            if len(pieces) == len(wanted):
                break
    if wanted - pieces.keys():
        raise ValueError("generated ID absent from the checkpoint tokenizer")
    return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")


def generate(a, device, resources):
    start = perf_counter()
    handles = device.bind_backbone(a.model, a.build / "quench")
    weights = Weights(a.model)
    vocab = NativeVocabulary(device, handles)
    ple = NativePLE(device, weights, a.model)
    resources.callback(ple.close)
    engine = NativeForward(device, weights, len(a.ids) + a.tokens - 1, ple)
    head = (NativeMTP(device, engine, vocab, a.model, engine.capacity,
                      full_history=a.full_mtp_history, draft_vocab_limit=a.experimental_draft_vocab) if a.mtp else None)
    device.reuse_decode_layers = not a.rebuild_layers
    device.direct_outputs = not a.copy_boundaries
    device.fuse_decode_experts = not a.unfused_experts
    native = None
    diagnostics = (a.python_decode or a.boundaries or a.profile_dispatches or a.rebuild_layers
                   or a.copy_boundaries or a.unfused_experts)
    # The C MTP loop covers depths 1-3, single-row or batched verification,
    # while every position stays in the short-context graph; otherwise
    # Python runs it all.
    native_mtp = None
    if (head and not diagnostics and not a.full_mtp_history
            and a.mtp <= 3 and len(a.ids) + a.tokens - 1 <= LIMIT):
        model = NativeModel(device, weights, engine, vocab, ple, head=head,
                            batch=a.experimental_batch_verify, prefill=not a.python_prefill, rows=a.chunk)
        resources.callback(model.close)
        native_mtp = NativeDecoder(model, engine, ple)
        resources.callback(native_mtp.close)
    if not (a.python_decode or head or a.boundaries or a.profile_dispatches or a.rebuild_layers
            or a.copy_boundaries or a.unfused_experts):
        model = NativeModel(device, weights, engine, vocab, ple, prefill=not a.python_prefill, rows=a.chunk)
        resources.callback(model.close)
        native = NativeDecoder(model, engine, ple)
        resources.callback(native.close)
    # --c-prefill: the C loop prefills, then Python decodes.
    prefill_only = None
    if a.c_prefill and not (native or native_mtp):
        model = NativeModel(device, weights, engine, vocab, ple, prefill=True, rows=a.chunk)
        resources.callback(model.close)
        prefill_only = NativeDecoder(model, engine, ple)
        resources.callback(prefill_only.close)
    # Encode the graphs the C loop will replay before the request starts, as a
    # server would at model load; reported separately from decode.
    prewarm = None
    if not a.no_prewarm and (native or native_mtp):
        seconds, variants = (native_mtp.prewarm(a.mtp, head.draft_vocab_limit, a.experimental_batch_verify)
                             if native_mtp else native.prewarm())
        prewarm = dict(seconds=round(seconds, 4), variants=variants)
    native_steps = 0
    native_overlapped = None
    native_phases = None
    ready = perf_counter()
    if a.boundaries:
        a.boundaries.mkdir(parents=True, exist_ok=False)
    traces = {}
    generated, timings = [], []
    chunks = prompt_chunks(a.ids, a.chunk, reserve_last=a.omlx_prefill_schedule)
    count = len(chunks) if head else len(chunks) + a.tokens - 1
    offset = 0
    decode_cpu = decode_gpu = 0.0
    request_start = perf_counter()
    # The C loop prefills every chunk when the decode or MTP loop runs in C
    # and the prompt stays in the short-context graph.
    c_prefill = native_mtp or native or prefill_only
    if a.python_prefill or len(a.ids) > LIMIT:
        c_prefill = None
    # Python prefills up to NativeForward.max_chunk rows; the C graph to 2,048.
    if c_prefill is None and a.chunk > NativeForward.max_chunk:
        raise SystemExit(f"chunks above {NativeForward.max_chunk} rows need the C prefill")
    first_step = 0
    if c_prefill is not None:
        next_id, hidden_row, seconds = c_prefill.prefill(
            a.ids, [len(c) for c in chunks], head=head if c_prefill is native_mtp else None,
            depth=a.mtp, batch_verify=a.experimental_batch_verify)
        first_id_at = last_id_at = perf_counter()
        generated.append(next_id)
        timings.extend(seconds)
        residual = hidden_row.reshape(1, 8192)
        offset = len(a.ids)
        first_step = len(chunks)
        if a.boundaries:
            # The C graph keeps no layer residuals; its last chunk leaves the
            # last row's logits in vocab.scores.
            np.savez(a.boundaries / f"step-{len(chunks) - 1}.npz",
                     logits=device.read(vocab.scores, (1, vocab.size), "uint16"))
    for step in range(first_step, count):
        # --force-ids feeds a reference's IDs; generated still records greedy picks.
        fed = a.force_ids[step - len(chunks)] if a.force_ids and step >= len(chunks) else generated[-1:]
        tokens = chunks[step] if step < len(chunks) else ([fed] if a.force_ids else fed)
        if native is not None and step >= len(chunks):
            # One call decodes every step the C graph covers.
            if native.available():
                native.start()
                steps = min(native.remaining, count - step)
                cpu, gpu = process_time(), native.gpu_seconds()
                ids, seconds = native.run(generated[-1], steps)
                last_id_at = perf_counter()
                generated.extend(ids)
                timings.extend(seconds)
                decode_cpu += process_time() - cpu
                decode_gpu += native.gpu_seconds() - gpu
                native_steps = steps
                native_phases = {k: round(v * 1e3 / steps, 4) for k, v in native.phases().items()}
                native.finish()
            native = None
        if len(chunks) <= step < len(chunks) + native_steps:
            continue  # decoded natively
        if a.profile_dispatches and step == len(chunks):
            device.reset_profile()
        t = perf_counter()
        cpu, gpu = process_time(), device.gpu_seconds
        rows = len(tokens)

        def record(layer, merged):
            key = layer, rows
            if key not in traces:
                traces[key] = device.persistent_alloc(rows * 8192 * 2)
            device.copy_bf16(merged, traces[key], rows * 8192)

        last = step >= len(chunks) - 1
        selected = []

        def select(hidden):
            logits = vocab.project(hidden, rows)
            selected.append((logits, vocab.greedy(logits)))

        hidden = engine.forward(tokens, vocab.embed(tokens), observe=record if a.boundaries else None,
                                on_encoded=select if last and head is None else None)
        if head:
            residual = device.read(engine.last_residual, (rows, 8192), "uint16")
            following = a.ids[offset + 1:offset + 1 + rows]
            head.prime(residual[:len(following)], following)
            offset += rows
        if last or a.boundaries:
            if selected:
                logits, next_id = selected[0]
            else:
                logits = vocab.project(hidden, rows)
                next_id = vocab.greedy(logits)
            if last:
                generated.append(next_id)
                last_id_at = perf_counter()
                if len(generated) == 1:
                    first_id_at = last_id_at
        timings.append(perf_counter() - t)
        if step >= len(chunks):
            decode_cpu += process_time() - cpu
            decode_gpu += device.gpu_seconds - gpu
        if a.boundaries:
            fields = {f"layer_{idx}": device.read(handle, (1, rows, 8192), "uint16")
                      for (idx, n), handle in traces.items() if n == rows}
            fields["mixed"] = device.read(hidden, (1, rows, 2048), "uint16")
            fields["logits"] = device.read(logits, (1, vocab.size), "uint16")
            np.savez(a.boundaries / f"step-{step}.npz", **fields)
    stats = None
    if head:
        if a.profile_dispatches:
            device.reset_profile()
        cpu, gpu = process_time(), device.gpu_seconds
        if native_mtp:
            native_mtp.start()
            generated, stats, _ = native_mtp.speculate(head, generated[0], residual[-1], a.tokens, a.mtp,
                                                       batch_verify=a.experimental_batch_verify,
                                                       overlap=not a.no_overlap)
            native_steps = stats["target_calls"]
            native_overlapped = native_mtp.overlapped
            native_phases = {k: round(v * 1e3 / max(1, a.tokens - 1), 4)
                             for k, v in native_mtp.phases().items()}
            native_mtp.finish()
        else:
            generated, stats = speculative_greedy(NativeTarget(engine, vocab), head, generated[0],
                                                   residual[-1], a.tokens, a.mtp,
                                                   batch_verify=a.experimental_batch_verify)
        if a.tokens > 1:
            last_id_at = perf_counter()
        decode_cpu, decode_gpu = process_time() - cpu, device.gpu_seconds - gpu
    decode_wall = last_id_at - first_id_at
    return dict(input_ids=a.ids, generated_ids=generated, chunk=a.chunk, mtp_depth=a.mtp, mtp=stats,
                **({"forced_ids": a.force_ids} if a.force_ids else {}),
                prefill_rows=[len(tokens) for tokens in chunks], fused_decode_experts=device.fuse_decode_experts,
                mtp_full_history=bool(head and head.full_history),
                draft_vocab_limit=head.draft_vocab_limit if head else None,
                load_and_setup_s=ready-start, first_id_s=first_id_at-request_start,
                step_s=timings, decode_wall_s=decode_wall,
                decode_gpu_s=decode_gpu, decode_process_cpu_s=decode_cpu,
                decode_tokens_s=(a.tokens - 1)/decode_wall if a.tokens > 1 else None,
                native_prefill=c_prefill is not None,
                native_decode_steps=native_steps, native_prewarm=prewarm, native_overlapped_verifications=native_overlapped,
                native_host_ms_per_token=native_phases,
                diagnostics=bool(a.boundaries), saved_layers=len(device.saved_layers),
                dispatch_profile=summarize_profile(device.profile, a.tokens - 1) if a.profile_dispatches else None)


def summarize_profile(prof, tokens):
    """Per-token GPU interval time grouped by kernel family, largest first."""
    per = max(tokens, 1)
    families = {}
    for label, (seconds, count) in prof["groups"].items():
        family = "+".join(sorted({name.split("_")[0] for name in label.split("+")}))
        entry = families.setdefault(family, [0.0, 0])
        entry[0] += seconds
        entry[1] += count
    def table(items):
        return [dict(kernels=k, ms_per_token=round(s * 1e3 / per, 4), intervals_per_token=round(c / per, 2))
                for k, (s, c) in sorted(items.items(), key=lambda kv: -kv[1][0])]
    names = ("objects", "encode", "commit", "commit_to_gpu", "gpu_to_wake")
    return dict(tokens=tokens, submissions_per_token=prof["submissions"] / per,
                ops_per_token=prof["ops"] / per, intervals_per_token=prof["intervals"] / per,
                stamped_gpu_ms_per_token=prof["stamped_s"] * 1e3 / per,
                feedback_gpu_ms_per_token=prof["gpu_s"] * 1e3 / per,
                host_ms_per_token={n: round(v * 1e3 / per, 4) for n, v in zip(names, prof["phases"])},
                families=table(families), groups=table(prof["groups"])[:60])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--ids", nargs="+", type=int, required=True)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--omlx-prefill-schedule", action="store_true",
                   help="reserve the last prompt token for a singleton forward as in oMLX BatchGenerator")
    p.add_argument("--mtp", type=int, choices=range(8), default=0, metavar="DEPTH",
                   help="enable the checkpoint draft head with a depth from 1 to 7")
    p.add_argument("--experimental-batch-verify", action="store_true",
                   help="verify draft blocks with chunked arithmetic that can change greedy IDs")
    p.add_argument("--experimental-draft-vocab", type=int, metavar="SIZE",
                   help="restrict draft guesses to the first SIZE token IDs; verification remains full vocabulary")
    p.add_argument("--full-mtp-history", action="store_true",
                   help="measure full draft-head execution for confirmed history")
    p.add_argument("--copy-boundaries", action="store_true",
                   help="copy each layer output into the next layer's persistent scratch")
    p.add_argument("--python-decode", action="store_true",
                   help="decode in the Python runner instead of the native C loop (control)")
    p.add_argument("--no-prewarm", action="store_true",
                   help="encode native graphs on first use during decode instead of at setup (control)")
    p.add_argument("--python-prefill", action="store_true",
                   help="prefill in the Python runner instead of the native C loop (control)")
    p.add_argument("--c-prefill", action="store_true",
                   help="prefill in the native C loop even when Python decodes (with --python-decode)")
    p.add_argument("--no-overlap", action="store_true",
                   help="encode each batched verification after its drafts are read instead of while they run (control)")
    p.add_argument("--rebuild-layers", action="store_true", help="measure the per-token encoder control")
    p.add_argument("--unfused-experts", action="store_true", help="measure the grouped expert path during decode")
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--boundaries", type=Path, help="write all layer residuals for parity checks")
    p.add_argument("--force-ids", nargs="+", type=int, metavar="ID",
                   help="accuracy check: feed these IDs to the decode steps instead of the greedy picks "
                        "(requires --python-decode and no MTP)")
    p.add_argument("--profile-dispatches", choices=("host", "precise", "relaxed"),
                   help="record host phases, plus GPU timestamps per barrier interval unless 'host' (slows the run)")
    p.add_argument("--profile-skip", help="timing probe: do not encode kernels with these comma-separated prefixes (garbage output)")
    p.add_argument("--profile-only", help="comma-separated kernel-name prefixes; time only intervals starting with them")
    a = p.parse_args()
    if a.experimental_batch_verify and not a.mtp:
        p.error("experimental batch verification requires --mtp")
    if a.experimental_draft_vocab is not None and (not a.mtp or not 1 <= a.experimental_draft_vocab <= NativeVocabulary.size):
        p.error("draft vocabulary requires --mtp and a size within the full vocabulary")
    if a.full_mtp_history and not a.mtp:
        p.error("full draft-head history requires --mtp")
    if a.force_ids and (not a.python_decode or a.mtp or len(a.force_ids) < a.tokens - 1):
        p.error("--force-ids needs --python-decode, no MTP and one ID per decode step")
    if not 1 <= a.chunk <= 2048 or a.tokens < 1:
        p.error("invalid chunk size or output length")
    if a.c_prefill and a.python_prefill:
        p.error("--c-prefill and --python-prefill exclude each other")

    if len(a.ids) + a.tokens - 1 > NativeForward.max_capacity:
        p.error("request exceeds the 65,536-token cache capacity")
    if any(not 0 <= ident < NativeVocabulary.size for ident in a.ids):
        p.error("token ID outside the vocabulary")
    device = ForwardDevice(a.build / "stage_device.dylib", a.build / "stages.metallib")
    if a.profile_dispatches:
        device.enable_profile(a.profile_dispatches, a.profile_only, a.profile_skip)
    try:
        thermal = [device.api.stage_thermal()]
        with ExitStack() as resources, MemoryProbe(device.api.stage_footprint) as mem:
            result = generate(a, device, resources)
        thermal.append(device.api.stage_thermal())
        result.update(thermal=thermal, peak_process_bytes=mem.peak, memory_samples=mem.count, swapout_delta=mem.swapout_delta)
        result["text"] = decode_ids(a.model, result["generated_ids"])
        print(json.dumps(result, ensure_ascii=False))
    finally:
        device.close()


if __name__ == "__main__":
    main()
