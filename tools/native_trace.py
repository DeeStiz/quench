"""Collect fast native Qwen4 logits and decode boundaries for check_accuracy.py.

Build with make all build/stages.metallib build/qwen4_trace.dylib. In the
exclusive window, pass MODEL REFERENCE OUTPUT. REFERENCE is an oMLX boundary
directory. Compare OUTPUT against it with the usual independent noise runs.
The added stores and per-step synchronization make trace times unsuitable
for benchmarks.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from check_accuracy import LAYERS, greedy_id, load_report, read_logits, validate_schedule


U32 = ct.c_uint32
BUFFER = ct.POINTER(ct.c_uint16)
RECORD = ct.CFUNCTYPE(ct.c_int, U32, U32, ct.POINTER(BUFFER))


def trace_inputs(ref, chunk):
    validate_schedule(ref)
    prompt, generated = ref["input_ids"], ref["generated_ids"]
    history = ref.get("forced_ids", generated)
    if (not 1 <= chunk <= 2048 or len(prompt) + len(generated) - 1 > 131200
            or max(prompt) >= 248320 or max(generated) >= 248320
            or any(token >= 248320 for token in history)):
        raise ValueError("chunk, request length or ID outside the Qwen4 range")
    # The last output isn't fed back. Include it to specify the trace length.
    return prompt, history[:len(generated) - 1] + generated[-1:]


def trace(args, prompt, feed, destination=None):
    lib = ct.CDLL("build/qwen4_trace.dylib")
    lib.trace_qwen4.argtypes = [
        ct.c_char_p, ct.c_char_p, U32, ct.c_int, ct.POINTER(U32), U32,
        ct.POINTER(U32), U32, RECORD,
    ]
    picks = []
    errors = []
    last_prefill = (len(prompt) - 1) // args.chunk

    @RECORD
    def record(index, pick, pointers):
        try:
            if index != len(picks):
                raise ValueError("missing trace step")
            step = {"logits": np.ctypeslib.as_array(pointers[0], shape=(1, 248320))}
            greedy_id(read_logits(step, index), pick, index)
            if destination is not None:
                if index:
                    for j, name in enumerate(LAYERS, start=1):
                        width = 2048 if name == "mixed" else 8192
                        step[name] = np.ctypeslib.as_array(pointers[j], shape=(1, 1, width))
                # The next step reuses the buffers. Save the views synchronously.
                np.savez(destination / f"step-{last_prefill + index}.npz", **step)
            picks.append(pick)
            return 0
        except BaseException as e:
            errors.append(e)
            return -1

    status = lib.trace_qwen4(
        os.fsencode(args.model), b"build/stages.metallib", args.chunk, args.kv_cache == "nvfp4",
        (U32 * len(prompt))(*prompt), len(prompt), (U32 * len(feed))(*feed), len(feed), record,
    )
    if errors:
        raise errors[0]
    if status or len(picks) != len(feed):
        raise RuntimeError(f"native trace stopped after {len(picks)} of {len(feed)} steps")
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--kv-cache", choices=("bf16", "nvfp4"), default="bf16")
    args = parser.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        parser.error("use an approved exclusive Quench GPU window")
    prompt, feed = trace_inputs(load_report(args.reference), args.chunk)
    if args.output.exists():
        parser.error("use a new output directory")
    cmd = ["build/quench-generate", args.model, "--metallib", "build/stages.metallib",
           "--ids-stdin", "--tokens", str(len(feed)), "--mtp", "0", "--no-autotune",
           "--chunk", str(args.chunk), "--kv-cache", args.kv_cache]
    normal = json.loads(subprocess.check_output(cmd, input=json.dumps(prompt).encode()))
    native = normal["generated_ids"]
    if len(native) != len(feed) or trace(args, prompt, native) != native:
        raise RuntimeError("instrumentation changed native greedy output")
    args.output.mkdir()
    picks = trace(args, prompt, feed, args.output)
    report = dict(input_ids=prompt, generated_ids=picks, forced_ids=feed,
                  chunk=args.chunk, kv_cache=args.kv_cache, mtp_depth=0,
                  native_ids=native)
    (args.output / "report.json").write_text(json.dumps(report) + "\n")
    print(f"Checked the native replay and saved a {len(picks)}-step trace in {args.output}")


if __name__ == "__main__":
    main()
