"""Compare Nemotron-H rollback, parking and sampling with aligned fresh prefill."""
from pathlib import Path
import sys

from prefix_reuse_test import Engine


def check(model, kv):
    def open_engine(budget):
        return Engine("build/stream_cli", model, "build/stages.metallib", 256, 32,
                      park=1, park_bytes=budget, kv_cache=kv)

    a = list(range(1000, 1033))
    b = list(range(240, 269))
    sample = dict(temperature=1.1, top_k=32, top_p=.95, min_p=.01, presence=.6, seed=42)
    other = dict(sample, seed=19)
    budget = 1 << 30
    e = open_engine(budget)
    try:
        initial = e.run(a, 12, True, sampling=sample)
        retry = e.run(a, 12, True, sampling=sample)
        assert retry["source"] == 3 and retry["out"] == initial["out"], retry
        changed = e.run(a, 12, True, sampling=other)
        assert changed["out"] != initial["out"], changed
        cold = e.run(b, 8, True, stop_after=3)
        assert cold["generated"] == 3 and cold["parked"] == 1, cold
        assert 0 < cold["parked_bytes"] <= budget, cold
        extended = a + changed["out"] + [90, 91]
        parked = e.run(extended, 8, True)
        assert parked["source"] == 4 and parked["reused"] == len(a) + 11, parked
        cont = b + cold["out"] + [122]
        cancelled = e.run(cont, 8, True)
        assert cancelled["source"] == 4 and cancelled["reused"] == len(b) + 2, cancelled
        live = e.run(cont + cancelled["out"], 8, True)
        assert live["source"] == 2 and live["reused"] == len(cont) + 7, live
        e.run(a, 8, True)
        fork = e.run(a + [99, 100], 6, True)
        assert fork["source"] == 1 and fork["reused"] == len(a), fork
        miss = e.run(a[:-1] + [987], 6, True)
        assert miss["reused"] == 0, miss
    finally:
        e.close()

    e = open_engine(1)
    try:
        for ids, want, splits, sampler in [
                (a, initial, [], sample), (a, changed, [], other),
                (extended, parked, range(len(a), len(a) + 12), None),
                (cont, cancelled, range(len(b), len(b) + 3), None),
                (cont + cancelled["out"], live,
                 [*range(len(b), len(b) + 3), *range(len(cont), len(cont) + 8)], None),
                (a + [99, 100], fork, [len(a)], None), (a[:-1] + [987], miss, [], None)]:
            fresh = e.run(ids, want["generated"], False, splits, sampling=sampler)
            assert fresh["reused"] == 0 and fresh["out"] == want["out"], (fresh, want)
        e.run(a, 4, True)
        assert e.run(b, 4, True)["parked_bytes"] == 0
        assert e.run(a, 4, True)["reused"] == 0
    finally:
        e.close()
    print(kv, "matched fresh IDs, retries, cancellation, live, fork and parking",
          cold["parked_bytes"], "parked bytes", flush=True)


if __name__ == "__main__":
    for mode in ("bf16", "nvfp4"):
        check(Path(sys.argv[1]), mode)
