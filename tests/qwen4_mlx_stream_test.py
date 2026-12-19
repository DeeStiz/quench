"""Plain Qwen4 streaming with a headless mlx-lm checkpoint, in a GPU window.

python tests/qwen4_mlx_stream_test.py MODEL build/stream_cli build/stages.metallib
"""
import sys

from prefix_reuse_test import Engine


def main():
    model, cli, lib = sys.argv[1:]
    # Greedy counting gives a stable continuation across single-row calls.
    # Rendered without thinking for "Print integers 1 through 50, separated
    # by commas. No code or commentary."
    ids = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13,
           248046, 198, 248045, 846, 198, 8723, 24959, 220, 16, 1472, 220,
           20, 15, 11, 18101, 539, 73982, 13, 2233, 1970, 466, 29611, 13,
           248046, 198, 248045, 74455, 198, 248068, 248069]
    n = 40
    engine = Engine(cli, model, lib, len(ids) + n - 1, 64)
    try:
        def run(prompt, count, **kwargs):
            result = engine.send(dict(ids=prompt, max_tokens=count, reuse=True, **kwargs))
            assert "error" not in result, result
            assert result["generated"] == len(result["out"]) > 0, result
            assert result["proposed"] == result["accepted"] == 0, result
            return result

        expected = run(ids, n, fixed=True)["out"]
        assert len(expected) == n
        assert run(ids, n)["out"] == expected
        one = run(ids, 1)
        assert one["out"] == expected[:1] and one["reused"] == len(ids), one
        assert run(ids, n, stops=[expected[0]])["out"] == expected[:1]
        assert run(ids, n, stops=[expected[1]])["out"] == expected[:expected.index(expected[1]) + 1]
        assert run(ids, n, stop_after=5)["out"] == expected[:5]
        # The fifth ID was returned but never fed. Its PLE lookup has to
        # use exactly the same two-token history as uninterrupted decoding.
        live = run(ids + expected[:5], n - 5)
        assert live["reused"] == len(ids) + 4 and live["source"] == 2, live
        assert live["out"] == expected[5:], live

        sample = dict(temperature=0.8, top_p=0.93, top_k=100, presence=1.0, seed=113)
        retry = run(ids, n, sampling=sample)
        assert retry["reused"] == len(ids) and retry["source"] == 3, retry
        fresh = engine.send(dict(ids=ids, max_tokens=n, reuse=False, sampling=sample))
        assert fresh["out"] == retry["out"], (fresh, retry)
        assert run(ids, n)["out"] == expected
        print("Plain Qwen4 matched fixed IDs, stops, cancellation, live reuse and seeded replay")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
