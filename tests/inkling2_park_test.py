"""One-slot Inkling parking must preserve both conversations across eviction."""
import sys
from pathlib import Path

from prefix_reuse_test import Engine


def check(model, no_dspark):
    def open_engine():
        return Engine("build/stream_cli", model, "build/stages.metallib", 2048, 1024,
                      park=1, park_bytes=2 << 30, kv_cache="nvfp4", no_dspark=no_dspark)

    a = list(range(1024, 2061))
    b = list(range(3050, 4150))
    e = open_engine()
    try:
        first = e.run(a, 12, True)
        retry = e.run(a, 12, True)
        assert retry["source"] == 3 and retry["out"] == first["out"], retry
        second = e.run(b, 9, True)
        assert second["parked"] == 1 and second["parked_bytes"] > 0, second
        turns = []
        for ids, prior in ((a, first), (b, second)):
            prompt = ids + prior["out"] + [521, 522, 523]
            restored = e.run(prompt, 16, True)
            assert restored["source"] == 4 and restored["reused"] == len(prompt) - 4, restored
            assert restored["parked"] == 1, restored
            turns.append((ids, prior, prompt, restored))
    finally:
        e.close()
    for ids, prior, prompt, restored in turns:
        e = open_engine()
        try:
            original = e.run(ids, prior["generated"], True)
            assert original["out"] == prior["out"]
            live = e.run(prompt, 16, True)
            assert live["source"] == 2
            for k in ("out", "proposed", "accepted"):
                assert live[k] == restored[k], (k, live, restored)
        finally:
            e.close()
    print("copy" if no_dspark else "sidecar", "both restored turns matched live IDs and draft stats")


if __name__ == "__main__":
    for disabled in (False, True):
        check(Path(sys.argv[1]), disabled)
