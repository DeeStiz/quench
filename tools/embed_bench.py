"""Compare Core AI compute-unit preferences with the same EmbeddingGemma 2 file.

Build the optional lane and stage-probe, then run under quench-build benchmark.
Reports fresh process measurements. Do not infer placement of individual ops.
"""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from memory_probe import MemoryProbe, wait_for_idle_memory


PAIRS = (
    ("How to sauté onions", "Cook thinly sliced onions in a little olive oil, stirring, over medium heat."),
    ("What is the capital of France?", "Paris is the capital city of France."),
    ("What is a tree in computer science?", "A tree is a hierarchical structure containing nodes and edges."),
    ("The aquarium water contains ammonia after the power outage. What happened?",
     "If the filter stops during a power cut, the nitrogen cycle may be interrupted, raising ammonia and nitrite levels."),
    ("¿Cómo se alimentan las ballenas?", "Las ballenas filtran el kril del agua para alimentarse."),
    ("電車の切符はどこで買えばいいですか？", "乗車券は駅の自動券売機で購入できます。"),
    ("Which file controls the polling interval?", "The watchdog reads its polling period from server.conf at startup."),
    ("Which method does the ring buffer use if it is full?", "An append to a full circular queue overwrites the oldest slot."),
)
INPUTS = ([f"task: search result | query: {q}" for q, _ in PAIRS] +
          [f"title: none | text: {text}" for _, text in PAIRS] +
          ["first " + "point at the clear sky. " * 160 + " last"])
LANE = Path("build/quench_embed_lane.dylib")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def agreement(a, b):
    return min(dot(x, y) / math.sqrt(dot(x, x) * dot(y, y)) for x, y in zip(a, b, strict=True))


def measure(weights, unit, cache):
    probe = ct.CDLL("build/stage_device.dylib")
    probe.stage_footprint.restype = ct.c_uint64
    lib = ct.CDLL(str(LANE))
    lib.qe_open.argtypes = [ct.c_char_p] * 5 + [ct.c_size_t]
    lib.qe_open.restype = ct.c_void_p
    lib.qe_embed.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int, ct.POINTER(ct.c_float),
                             ct.c_char_p, ct.c_size_t]
    lib.qe_close.argtypes = [ct.c_void_p]
    lib.qe_close.restype = None
    error = ct.create_string_buffer(1024)

    def sweep():
        vectors, times = [], []
        for text in INPUTS:
            data = text.encode()
            vec = (ct.c_float * 768)()
            start = time.perf_counter_ns()
            rc = lib.qe_embed(engine, data, 768, vec, error, len(error))
            times.append((time.perf_counter_ns() - start) / 1e6)
            if rc:
                raise RuntimeError(error.value.decode())
            assert abs(dot(vec, vec) - 1) < 0.001
            vectors.append(list(vec))
        n = len(PAIRS)
        for i, q in enumerate(vectors[:n]):
            scores = [dot(q, d) for d in vectors[n:2 * n]]
            assert scores[i] > max(scores[:i] + scores[i+1:]), (unit, i, scores)
        return vectors, times

    wait_for_idle_memory()
    thermal = [probe.stage_thermal()]
    with MemoryProbe(probe.stage_footprint) as memory:
        start = time.perf_counter()
        engine = lib.qe_open(os.fsencode(weights), None, os.fsencode(cache), unit.encode(), error, len(error))
        load = time.perf_counter() - start
        if not engine:
            raise RuntimeError(error.value.decode())
        try:
            first, cold = sweep()
            thermal.append(probe.stage_thermal())
            vectors, warm = sweep()
            thermal.append(probe.stage_thermal())
        finally:
            lib.qe_close(engine)
    same = agreement(first, vectors)
    assert same > 0.999, same
    return dict(preference=unit, load_s=load, first_ms=cold[0], short_ms=statistics.median(warm[:-1]),
                long_ms=warm[-1], repeat_min_cos=same, vectors=vectors, thermal=thermal,
                peak_footprint=memory.peak, peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **memory.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--unit", choices=("neural_engine", "cpu"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("QUENCH_SLOT") != "exclusive":
        parser.error("use quench-build benchmark and enable assertions")
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.unit:
        args.output.mkdir(exist_ok=True)
        result = measure(args.weights, args.unit, args.output)
        print(json.dumps(result))
        return

    pins = [args.weights, LANE, Path("build/litert/libLiteRtDispatch_AppleCoreAI.dylib"),
            Path("build/litert/CLiteRTLM_mac.xcframework/macos-arm64_x86_64/libCLiteRTLM_mac.dylib")]
    with args.output.open("x") as report, tempfile.TemporaryDirectory(dir="build") as tmp:
        def record(row):
            print(json.dumps(row), file=report, flush=True)

        record(dict(sha256={p.name: digest(p) for p in pins}, inputs=INPUTS,
                    os=subprocess.check_output(["sw_vers"], text=True),
                    power=subprocess.check_output(["pmset", "-g", "batt"], text=True)))
        gold = None
        units = ["neural_engine", "cpu"]
        for pair in range(args.pairs + 1):
            rows = []
            for unit in units if pair % 2 == 0 else reversed(units):
                cmd = [sys.executable, __file__, args.weights, Path(tmp).resolve() / unit, "--unit", unit]
                row = json.loads(subprocess.check_output(cmd, timeout=240))
                vectors = row.pop("vectors")
                if gold is None:
                    gold = vectors
                row["min_cos"] = agreement(gold, vectors)
                assert row["min_cos"] > 0.98, row
                rows.append(row)
            valid = (all(r["memory_window_valid"] for r in rows) and
                     all(t == 0 for r in rows for t in r["thermal"]))
            for row in rows:
                record(dict(pair=pair, eligible=bool(pair and valid), **row))
                print(pair, row["preference"], row["short_ms"], row["long_ms"], flush=True)


if __name__ == "__main__":
    main()
