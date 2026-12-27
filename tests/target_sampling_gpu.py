"""Check Qwen4 and Inkling-2 sampling against a stable full sort of real logits.

Use --dry-run with build/chat_cli to check the prompts and math without Metal.
For the GPU test, run inside quench-build gpu --consumers-paused --.
"""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from turn_state_parity_gpu import make_prompt_ids, run_session


def cases(build, model, repetition=False):
    prompts = (
        "Name ten rivers and describe one landmark along each river.",
        "Write a Python generator for all unique permutations of a word. Show two examples.",
    )
    settings = (
        # name, temperature, top_p, top_k, min_p, presence
        ("penalty", .7, .95, 0, 0, 1.5),
        ("negative", .8, .90, 0, 0, -.6),
        ("min-p", .9, .97, 0, .02, .75),
        ("all", 1, 1, 0, 0, .75),
        ("top-k-512", .7, .95, 512, 0, 1.5),
        ("top-p", .7, .95, 0, 0, 0),
        ("top-k-20", .7, .8, 20, 0, 1.5),
        ("top-k-64", .8, .95, 64, .03, 0),
        ("full", 1, 1, 0, 0, 0),
    )
    for i, text in enumerate(prompts):
        ids = make_prompt_ids(build, model, text)
        for name, t, p, k, m, penalty in settings:
            yield f"{i}-{name}", dict(
                ids=ids, max_tokens=48, reuse=False, measure=True,
                sampling=dict(temperature=t, top_p=p, top_k=k,
                              min_p=m, presence=penalty, seed=173 + 29 * i),
            )
        if repetition:
            for name, k, p, m, presence in (
                ("first", 1, 1, 0, 0), ("short", 20, .95, 0, 1.5),
                ("wide", 0, .9, .01, -.5), ("full", 0, 1, 0, 0),
            ):
                yield f"{i}-repeat-{name}", dict(
                    ids=ids, max_tokens=48, reuse=False, measure=True,
                    sampling=dict(temperature=.7, top_p=p, top_k=k, min_p=m,
                                  presence=presence, repetition=1.2, seed=173 + 29 * i),
                )


def mix64(z):
    mask = 2**64 - 1
    z = (z + 0x9e3779b97f4a7c15) & mask
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9 & mask
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb & mask
    return z ^ (z >> 31)


def draw(row, emitted, params, u, prompt=None):
    scores = (row.astype(np.uint32) << 16).view(np.float32)
    assert np.isfinite(scores).all()
    factor = np.float32(params.get("repetition", 1))
    if factor > 1:
        repeated = prompt | emitted
        values = scores[repeated]
        scores[repeated] = np.where(values < 0, values * factor, values / factor)
    scores[emitted] -= np.float32(params["presence"])
    order = np.argsort(-scores, kind="stable")[:params["top_k"] or len(scores)]
    diffs = scores[order] - scores[order[0]]
    w = np.exp(diffs.astype(np.float64) / float(np.float32(params["temperature"])))
    top_p = float(np.float32(params["top_p"]))
    if 0 < top_p < 1:
        mass = np.cumsum(w)
        w = w[:np.searchsorted(mass, top_p * mass[-1]) + 1]
    if params["min_p"]:
        w = w[w >= np.float32(params["min_p"])]
    # Independent inverse CDF, without grouping scores or using a GPU shortlist.
    cdf = np.cumsum(w)
    i = np.searchsorted(cdf, u * cdf[-1], side="right")
    return int(order[min(i, len(w) - 1)])


def check(inkling, request, ids, path):
    vocab = 200058 if inkling else 248320
    rows = np.memmap(path, np.uint16, "r")
    assert len(ids) == request["max_tokens"] and rows.size == len(ids) * vocab
    prompt = np.zeros(vocab, dtype=bool)
    prompt[request["ids"]] = True
    emitted = np.zeros(vocab, dtype=bool)
    params = request["sampling"]
    for i, (row, actual) in enumerate(zip(rows.reshape(-1, vocab), ids, strict=True)):
        # Inkling uses the tag-zero lane of an eight-way counter even without drafts.
        index = i << 3 if inkling else i
        u = (mix64(params["seed"] ^ mix64(index)) >> 11) / 2**53
        expected = draw(row, emitted, params, u, prompt)
        assert actual == expected, (path.name, i, actual, expected)
        emitted[actual] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--inkling", action="store_true")
    parser.add_argument("--repetition", action="store_true", help="include prompt and reply penalties")
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    inputs = dict(cases(args.build, args.model, args.repetition))
    cli = args.build / "stream_cli"
    metal = args.build / "stages.metallib"
    assert cli.is_file() and metal.is_file()
    # Tie at the cutoff and a positive penalty on the first ID.
    test = np.array([0x3f80, 0x3f80, 0x3f80], dtype=np.uint16)
    params = inputs["0-penalty"]["sampling"] | dict(top_k=2, top_p=.5)
    assert draw(test, [True, False, False], params, .9) == 1
    assert draw(test, np.zeros(3, bool), params | dict(repetition=2), .9,
                np.array([True, True, False])) == 2
    if args.dry_run:
        print(f"{len(inputs)} requests ready, prompt lengths", sorted({len(r["ids"]) for r in inputs.values()}))
        return
    if os.getenv("QUENCH_SLOT") != "exclusive":
        parser.error("requires an exclusive GPU window")
    config = dict(model=str(args.model), metallib=str(metal), plain=True, capacity=2048,
                  chunk=512, kv_cache="bf16", park=0, park_bytes=0)
    with tempfile.TemporaryDirectory() as directory:
        for name, req in inputs.items():
            req["dump"] = str(Path(directory) / name)
        results = run_session(cli, config, list(inputs.values()))
        for req, out in zip(inputs.values(), results, strict=True):
            assert not out["proposed"] and not out["reused"]
            check(args.inkling, req, out["out"], Path(req["dump"]))
        print(sum(len(out["out"]) for out in results), "seeded draws matched")


if __name__ == "__main__":
    main()
