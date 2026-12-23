"""Score and time Qwen4's matrix-unit verification against single-row arithmetic.

Usage (exclusive GPU window, after make build/qwen4_trace.dylib build/stages.metallib):
    python tests/qwen4_wide_verify_test.py MODEL CASES.json OUTPUT_DIR [--step replay|judge|time]

CASES.json maps names to {"prompt": [ids], "reply": [ids]}. Each reply is fed
back eight tokens at a time. QUENCH_QWEN4_VERIFY=rows gives every row the bytes
of plain decoding and is the reference. The noise run verifies with the older
kernels, which do the same arithmetic in another order. The test passes when
the matrix units' mean KL divergence and changed top tokens stay within twice
that noise. --step time alternates both routes on the same tokens and prints
the GPU time a block, at seven and eight rows. The scores take about 200 MB a
case and run.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

VOCAB, ROWS = 248320, 8
U32 = ct.c_uint32
RECORD = ct.CFUNCTYPE(ct.c_int, U32, ct.POINTER(ct.c_uint16))
RUNS = {"rows": ("rows", 0), "noise": ("rows", 1), "matrix": ("matrix", 0)}


def library():
    lib = ct.CDLL("build/qwen4_trace.dylib")
    lib.trace_qwen4_wide.argtypes = [ct.c_char_p, ct.c_char_p, U32, ct.c_int, ct.POINTER(U32), U32, ct.POINTER(U32),
                                     U32, RECORD, ct.POINTER(ct.c_double)]
    return lib


def replay(lib, model, case, rows, plain, record):
    """GPU seconds a block."""
    prompt, blocks, seconds = case["prompt"], len(case["reply"]) // rows, ct.c_double()
    feed = case["reply"][:blocks * rows]
    if lib.trace_qwen4_wide(os.fsencode(model), b"build/stages.metallib", rows, plain, (U32 * len(prompt))(*prompt),
                            len(prompt), (U32 * len(feed))(*feed), blocks, record, seconds):
        sys.exit("replay failed")
    return seconds.value / (blocks - 1)


def child(model, cases, output, plain):
    lib = library()
    for name, case in cases.items():
        blocks = len(case["reply"]) // ROWS
        store = np.lib.format.open_memmap(f"{output}-{name}.npy", "w+", np.uint16, (blocks * ROWS, VOCAB))

        @RECORD
        def record(i, logits):
            store[i * ROWS:(i + 1) * ROWS] = np.ctypeslib.as_array(logits, shape=(ROWS, VOCAB))
            return 0

        replay(lib, model, case, ROWS, plain, record)


def timing(model, cases):
    lib = library()
    for rows in (8, 7):
        for name, case in cases.items():
            for pair in range(3):
                ms = {}
                for route in ("rows", "matrix") if pair % 2 else ("matrix", "rows"):
                    os.environ["QUENCH_QWEN4_VERIFY"] = route
                    ms[route] = replay(lib, model, case, rows, 0, RECORD()) * 1e3
                print(f"{rows} rows {name:6s} rows {ms['rows']:.2f} ms, matrix {ms['matrix']:.2f} ms, "
                      f"{ms['matrix'] / ms['rows'] - 1:+.1%}", flush=True)


def log_softmax(raw):
    x = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", choices=RUNS)
    p.add_argument("--step", choices=("replay", "judge", "time"), help="only replay (GPU), only compare saved scores (CPU), or time (GPU)")
    a = p.parse_args()
    cases = json.loads(a.cases.read_text())
    if a.run:
        return child(a.model, cases, a.output / a.run, RUNS[a.run][1])
    if a.step == "time":
        return timing(a.model, cases)
    a.output.mkdir(parents=True, exist_ok=True)
    for run, (route, _) in RUNS.items() if a.step != "judge" else ():
        subprocess.run([sys.executable, __file__, a.model, a.cases, a.output, "--run", run], check=True,
                       env={**os.environ, "QUENCH_QWEN4_VERIFY": route})
    if a.step == "replay":
        return
    total = {}
    for name, case in cases.items():
        logits = {run: np.load(a.output / f"{run}-{name}.npy", mmap_mode="r") for run in RUNS}
        n = len(logits["rows"])
        reply = np.array(case["reply"])
        for first in range(0, n, 64):
            at = slice(first, min(first + 64, n))
            log = {run: log_softmax(x[at]) for run, x in logits.items()}
            base, rows = log["rows"], np.arange(at.stop - at.start)
            known = rows[at.start + rows + 1 < len(reply)]
            for run, x in log.items():
                t = total.setdefault((name, run), [])
                t.append(np.stack([(np.exp(base) * (base - x)).sum(-1), base.argmax(-1) != x.argmax(-1),
                                   np.sort(base, -1)[:, -1] - np.sort(base, -1)[:, -2]]))
                total.setdefault((name, run, "nll"), []).append(-x[known, reply[at.start + known + 1]])
    everything = {}
    for run in ("noise", "matrix"):
        for name in cases:
            kl, changed, margin = np.concatenate(total[name, run], 1)
            nll = [np.concatenate(total[name, r, "nll"]).mean() for r in ("rows", run)]
            everything.setdefault(run, []).append((kl, changed))
            worst = margin[changed > 0].max() if changed.any() else 0
            print(f"{run:7s}{name:6s} {len(kl)} positions: KL mean {kl.mean():.6f} max {kl.max():.4f}, "
                  f"top token changed {int(changed.sum())} (largest margin {worst:.3f}), NLL {nll[0]:.4f} -> {nll[1]:.4f}")
    noise, matrix = (np.concatenate(everything[run], 1).mean(1) for run in ("noise", "matrix"))
    print(f"all: KL {noise[0]:.6f} noise, {matrix[0]:.6f} matrix; changed {noise[1]:.4f} noise, {matrix[1]:.4f} matrix")
    if (matrix > 2 * noise).any():
        sys.exit("FAIL: beyond the rounding noise")
    print("PASS")


if __name__ == "__main__":
    main()
