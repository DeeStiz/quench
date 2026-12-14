"""Check Inkling parking and branches sharing the same global KV buffers."""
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


def check_branches(model, no_dspark, kv_cache):
    # Align the suffix to whole chunks so a rebuild uses the same row groups
    # as the original prefill. Only the first 67 IDs survive a branch change.
    root = list(range(1024, 1091))
    left = root + list(range(2100, 2612))
    right = root + list(range(8100, 8612))
    followup = left + [1628, 2102, 777, 457, 1205, 211, 602, 675, 1209]
    e = Engine("build/stream_cli", model, "build/stages.metallib", 2048, 256,
               park=1, park_bytes=2 << 30, kv_cache=kv_cache, no_dspark=no_dspark)
    try:
        def same(got, expected, source, reused):
            assert (got["source"], got["reused"]) == (source, reused), got
            for key in ("out", "proposed", "accepted"):
                assert got[key] == expected[key], (key, got, expected)

        e.run(root, 4, True)
        original = e.run(left, 20, True)
        same(e.run(left, 20, True), original, 3, len(left))
        e.run(right, 7, True)
        same(e.run(left, 20, True), original, 1, len(root))
        follow = e.run(followup, 20, True)
        assert follow["reused"] == len(left), follow
        # Cancelling decode does not undo the writes made during prefill.
        e.run(right, 7, True, stop_after=3)
        same(e.run(followup, 20, True), follow, 1, len(root))
        same(e.run(followup, 20, True), follow, 3, len(followup))
        # Returning to the exact root can also decode over the longer branch.
        e.run(root, 8, True)
        same(e.run(left, 20, True), original, 1, len(root))
    finally:
        e.close()
    print(kv_cache, "copy" if no_dspark else "sidecar",
          "branch replies matched the original IDs and draft stats")


if __name__ == "__main__":
    for disabled in (False, True):
        check(Path(sys.argv[1]), disabled)
        for kv in ("nvfp4", "bf16"):
            check_branches(Path(sys.argv[1]), disabled, kv)
