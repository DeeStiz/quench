"""Qwen4 host page sharing across branches, restores and eviction (exclusive GPU)."""

import random
import sys

from prefix_reuse_test import Engine


def exact_retries(cli, model, lib, draft, prompt, other):
    # One parked slot. Restore an unaligned prompt, resample it with a
    # different budget and seed, then continue the newly generated branch.
    engine = Engine(cli, model, lib, 16384, 2048, park=1, park_bytes=1 << 30,
                    dflash=draft[0] if draft else None)
    try:
        def request(ids, n, **settings):
            result = engine.send(dict(ids=ids, reuse=True, max_tokens=n, **settings))
            assert "error" not in result and len(result["out"]) == n, result
            assert result["parked"] <= 1 and result["parked_bytes"] <= 1 << 30
            return result

        def equal(x, y):
            for key in ("out", "proposed", "accepted"):
                assert x[key] == y[key], (key, x, y)

        greedy = request(prompt, 17)
        sampling = dict(temperature=0.9, top_k=20, top_p=0.95, seed=47)
        sampled = request(prompt, 23, sampling=sampling)
        assert sampled["source"] == 3
        continuation = prompt + sampled["out"] + [91, 92]
        expected = request(continuation, 12)
        request(other, 8)
        # Resume the conversation before replaying its original prompt.
        restored = request(continuation, 12)
        assert restored["source"] == 4 and restored["reused"] == len(continuation)
        equal(restored, expected)

        # Use a fresh prefill of the shorter prompt, then move its scores
        # through the parked slot repeatedly. Never replay an old answer.
        first = request(prompt, 17)
        equal(first, greedy)
        request(other, 8)
        # The short switch left three pages of the parked prompt on the
        # device. Both APIs can overwrite more of them without reusing IDs.
        for fixed, repeats in ((False, 2), (True, 3)):
            probe = engine.send(dict(ids=other * repeats, reuse=False, fixed=fixed, max_tokens=9))
            assert len(probe["out"]) == 9 and probe["reused"] == 0, probe
        retry = request(prompt, 17)
        assert retry["source"] == 4 and retry["reused"] == len(prompt), retry
        equal(retry, greedy)
        request(other, 8)
        answer = request(prompt, 23, sampling=sampling)
        assert answer["source"] == 4 and answer["reused"] == len(prompt), answer
        equal(answer, sampled)
        follow = request(continuation, 12)
        assert follow["source"] == 2 and follow["reused"] == len(continuation) - 3
        equal(follow, expected)
    finally:
        engine.close()


def main():
    model, cli, lib, *draft = sys.argv[1:]
    rng = random.Random(73)
    common = [rng.randrange(256, 50000) for _ in range(8192)]
    prompts = [common + [1000 + i] * 37 for i in range(4)]
    other = [42] * len(prompts[0])

    def exercise(limit, budget):
        engine = Engine(cli, model, lib, 16384, 2048, park=limit, park_bytes=budget,
                        kv_cache="nvfp4", dflash=draft[0] if draft else None)
        try:
            def run(ids):
                result = engine.send(dict(ids=ids, reuse=True, max_tokens=8))
                assert "error" not in result and len(result["out"]) == 8, result
                assert result["parked"] <= limit and result["parked_bytes"] <= budget
                return result

            first = [run(p) for p in prompts]
            one, two = first[1:3]
            assert one["parked"] == 1 and two["parked"] == 2
            # The second branch adds private state but shares complete KV pages.
            assert one["parked_bytes"] < two["parked_bytes"] < 2 * one["parked_bytes"]
            # Evict the first owner and then replace the live sequence entirely.
            unrelated = run(other)
            assert unrelated["reused"] == 0
            saved = prompts[-1] + first[-1]["out"]
            resumed = run(saved + [91, 92])
            assert resumed["source"] == 4 and resumed["reused"] == len(saved) - 1, resumed
            return first, resumed
        finally:
            engine.close()

    wide, a = exercise(4, 4 << 30)
    tight, b = exercise(2, wide[2]["parked_bytes"])
    assert tight[3]["parked"] == 2
    for x, y in zip(wide + [a], tight + [b], strict=True):
        for key in ("out", "accepted", "proposed"):
            assert x[key] == y[key], (key, x, y)
    exact_retries(cli, model, lib, draft, prompts[0], other[:1501])
    print("shared pages, byte limit, eviction, continuation and exact retries passed")


if __name__ == "__main__":
    main()
