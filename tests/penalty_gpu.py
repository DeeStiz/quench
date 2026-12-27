"""Replay Qwen3 stream draws with a full NumPy sort of each real BF16 row.

Run from the project root with build/chat_cli, build/stream_cli and
build/stages.metallib. --dry-run checks the prompts and oracle without Metal.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from turn_state_parity_gpu import make_prompt_ids, run_session


def cases(full=False):
    logs = [f"Tank Delta day {i}: nitrate {12 + i % 3}, temperature 24, water clear."
            for i in range(1, 49)]
    prompts = [
        ("short", "Name six rivers in Europe and give one fact about each."),
        ("long", "\n".join(logs + ["Describe the nitrate trend in two sentences."])),
    ]
    settings = (
        ("mixed", .7, .95, 0, 0, 1, 1.1),
        ("negative", .6, .9, 0, 0, -.5, 1.2),
        ("min-p", .8, .98, 0, .02, .5, 1.1),
        ("all", 1, 1, 0, 0, 1, 1.1),
        ("top-k", .7, .95, 20, 0, 1, 1.1),
        ("repeat", .7, .95, 0, 0, 0, 1.1),
        ("plain", .7, .95, 0, 0, 0, 1),
    )
    if full:
        settings = (
            ("all", 1, 1, 0, 0, 0, 1),
            ("mixed", 1, 1, 0, 0, 1, 1.1),
            ("repeat", .7, 1, 0, 0, 0, 1.1),
            ("min-p", .8, 1, 0, .02, 1, 1),
            ("negative", .6, 1, 0, 0, -.5, 1.2),
            ("top-k", 1, .95, 64, 0, 0, 1),
            ("k-min-p", 1, .95, 64, .05, 0, 1),
            ("k-bonus", .6, .95, 64, 0, -.5, 1),
        )
    for i, (label, text) in enumerate(prompts):
        for mode, temp, p, k, minimum, presence, repetition in settings:
            yield label, mode, dict(
                messages=[dict(role="user", content=text)], enable_thinking=False,
                max_tokens=80, temperature=temp, top_p=p, top_k=k, min_p=minimum,
                presence_penalty=presence, repetition_penalty=repetition, seed=8 + i * 100,
            )


def uniforms(seed):
    mask = 2**64 - 1
    while True:
        seed = (seed + 0x9e3779b97f4a7c15) & mask
        z = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9 & mask
        z = (z ^ (z >> 27)) * 0x94d049bb133111eb & mask
        yield ((z ^ (z >> 31)) >> 11) / 2**53


def draw(row, known, emitted, params, u):
    # Operate on IDs in ascending order. Stable sorts break ties by ID.
    scores = (row.astype(np.uint32) << 16).view(np.float32)
    ids = np.flatnonzero(np.isfinite(scores))
    scores = scores[ids]
    repeat = np.float32(params["repetition"])
    known, emitted = known[ids], emitted[ids]
    seen = scores[known]
    scores[known] = np.where(seen < 0, seen * repeat, seen / repeat)
    scores[emitted] -= np.float32(params["presence"])
    scores /= np.float32(params["temperature"])
    assert np.isfinite(scores).all()
    if params["top_k"]:
        assert params["top_p"] < 1  # No heap-order reference for k alone.
        top = np.argsort(-scores, kind="stable")[:params["top_k"]]
        ids, scores = ids[top], scores[top]
    mass = np.exp(scores.astype(np.float64) - scores.max())
    keep = mass >= np.float32(params["min_p"])
    ids, mass = ids[keep], mass[keep]
    p = np.float32(params["top_p"])
    if p < 1:
        order = np.argsort(-mass, kind="stable")
        ids, mass = ids[order], mass[order]
    prefix = np.cumsum(mass)
    if p < 1:
        cutoff = np.searchsorted(prefix, float(p) * prefix[-1], side="left")
        prefix = prefix[:cutoff + 1]
    index = np.searchsorted(prefix, u * prefix[-1], side="right")
    return int(ids[min(index, len(prefix) - 1)])


def verify(path, request, reply):
    params = request["sampling"]
    out = reply["out"]
    assert len(out) == request["max_tokens"] and not reply["reused"]
    rows = np.fromfile(path, dtype="<u2").reshape(len(out), -1)
    known = np.zeros(rows.shape[1], dtype=bool)
    known[request["ids"]] = True
    emitted = np.zeros_like(known)
    for i, (row, actual, u) in enumerate(zip(rows, out, uniforms(params["seed"]))):
        expected = draw(row, known, emitted, params, u)
        assert actual == expected, (path.name, i, actual, expected)
        known[actual] = emitted[actual] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full", action="store_true", help="check ID-order sampling and top-k controls")
    args = parser.parse_args()
    build = Path("build")
    config = dict(model=str(args.model), metallib=str(build / "stages.metallib"),
                  capacity=4096, chunk=512, park=0, park_bytes=0, plain=True)
    requests, draws, pauses, prompts = [], [], [], {}
    with tempfile.TemporaryDirectory(dir=build) as directory:
        for label, mode, body in cases(args.full):
            if label not in prompts:
                ids = make_prompt_ids(build, args.model, body["messages"][0]["content"])
                assert 0 < len(ids) <= config["capacity"] - body["max_tokens"]
                assert (len(ids) >= config["chunk"]) == (label == "long")
                prompts[label] = ids
            sampling = {k.removesuffix("_penalty"): v for k, v in body.items()
                        if k not in ("messages", "enable_thinking", "max_tokens")}
            request = dict(ids=prompts[label], sampling=sampling, reuse=False,
                           max_tokens=body["max_tokens"], measure=True)
            path = Path(directory) / f"{label}-{mode}"
            draws.append((len(requests), path))
            requests.append(dict(request, dump=str(path)))
            if mode == "mixed":
                pauses.append(len(requests) - 1)
                requests.extend([
                    dict(request, preempt_at=17),
                    dict(ids=prompts["short"][:20], max_tokens=8, reuse=False),
                    dict(ids=[], max_tokens=body["max_tokens"], reuse=False, resume_turn=True),
                ])
        print("prompt lengths", {k: len(v) for k, v in prompts.items()})
        if args.dry_run:
            row = np.array([0x4080, 0x4000, 0x3f80, 0x7f80, 0x7fc1], dtype=np.uint16)
            a = np.array([True, True, False, False, False])
            b = np.array([True, False, False, False, False])
            p = dict(sampling, top_k=0, top_p=.5, repetition=2, presence=1)
            # 4 / 2 - 1, 2 / 2 and 1 tie. The nucleus cuts after two.
            assert [draw(row, a, b, p, u) for u in (0, .499, .5, .99)] == [0, 0, 1, 1]
            assert next(uniforms(0)) == 0.8833108082136426
            print("full-sort reference ready")
            return

        sys.path.insert(0, "tools")
        from competitive_bench import isolated
        isolated()
        replies = run_session(build / "stream_cli", config, requests)
        for i, path in draws:
            verify(path, requests[i], replies[i])
            print(path.name, json.dumps(replies[i]))
        for i in pauses:
            paused, resumed = replies[i + 1], replies[i + 3]
            assert paused["paused"] and paused["turn_bytes"] > 0
            assert paused["out"] + resumed["out"] == replies[i]["out"]
        print(sum(len(replies[i]["out"]) for i, _ in draws), "matched draws,",
              len(pauses), "matched pause/resumes")


if __name__ == "__main__":
    main()
