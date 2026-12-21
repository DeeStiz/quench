"""Opt-in deterministic turn-state preemption parity test across adapters.

Runs inside an exclusive GPU window and verifies ID-for-ID parity between:
  1. uninterrupted greedy stream
  2. greedy stream preempted at --preempt-at, interrupted by an unrelated
     request, then resumed (must match uninterrupted IDs identically)
  3. greedy stream with turn_max_bytes=1 (must report pause_skipped=true and
     complete uninterrupted)
  4. uninterrupted seeded stream
  5. seeded stream preempted at --preempt-at, interrupted by an unrelated
     request, then resumed (must match uninterrupted seeded IDs identically)

Optionally checks double preemption (--repreempt-at) when supplied.

Usage:
  quench-build gpu --consumers-paused -- python3.15 tests/turn_state_parity_gpu.py \
      MODEL --chunk 512 --capacity 8192 [--copy-gram 8] [--dflash DIR]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def make_prompt_ids(build_dir, model, text):
    for opts in ({"enable_thinking": False}, {"reasoning_effort": "low"}):
        payload = json.dumps(
            {"messages": [{"role": "user", "content": text}], **opts}
        ) + "\n"
        out = subprocess.check_output(
            [str(build_dir / "chat_cli"), str(model)], input=payload, text=True
        ).strip()
        parsed = json.loads(out)
        if "ids" in parsed:
            return parsed["ids"]
    raise RuntimeError(f"chat_cli failed for {model}: {parsed}")


def run_session(exe, open_cfg, requests):
    lines = [json.dumps({"open": open_cfg})]
    lines.extend(json.dumps(r) for r in requests)
    lines.append(json.dumps({"close": True}))
    payload = "\n".join(lines) + "\n"
    proc = subprocess.run([str(exe)], input=payload, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"stream_cli exited {proc.returncode}: {proc.stderr[-800:]}")
    out = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if len(out) != len(requests) + 2 or not out[0].get("opened"):
        raise RuntimeError(f"unexpected output: {out} stderr={proc.stderr[-800:]}")
    for i, r in enumerate(out[1:-1]):
        if "error" in r:
            raise RuntimeError(f"request {i} failed: {r} stderr={proc.stderr[-800:]}")
    return out[1:-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--preempt-at", type=int, default=12)
    p.add_argument("--repreempt-at", type=int, default=0)
    p.add_argument("--copy-gram", type=int, default=0)
    p.add_argument("--dflash", type=Path)
    p.add_argument("--no-dspark", action="store_true")
    p.add_argument("--kv-cache", choices=["bf16", "nvfp4"], default="bf16")
    args = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")

    exe = args.build / "stream_cli"
    metallib = args.build / "stages.metallib"
    prompt_a = make_prompt_ids(
        args.build,
        args.model,
        "Repeat this sequence and continue the pattern cleanly:\n"
        "alpha 01 beta 02 gamma 03 delta 04\n"
        "alpha 01 beta 02 gamma 03 delta 04\n"
        "alpha 01 beta 02 gamma 03 delta 04\n",
    )
    prompt_b = make_prompt_ids(
        args.build,
        args.model,
        "List three distinct prime numbers greater than twenty.",
    )
    open_cfg = {
        "model": str(args.model),
        "metallib": str(metallib),
        "capacity": args.capacity,
        "chunk": args.chunk,
        "park": 0,
        "park_bytes": 0,
        "kv_cache": args.kv_cache,
    }
    if args.copy_gram:
        open_cfg["copy_gram"] = args.copy_gram
    if args.dflash:
        open_cfg["dflash"] = str(args.dflash)
    if args.no_dspark:
        open_cfg["no_dspark"] = True

    sampling = {
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 40,
        "min_p": 0.05,
        "presence": 0.3,
        "seed": 123456789,
    }

    reqs = [
        {"ids": prompt_a, "max_tokens": args.max_tokens, "reuse": False},
        {
            "ids": prompt_a,
            "max_tokens": args.max_tokens,
            "reuse": False,
            "preempt_at": args.preempt_at,
        },
        {"ids": prompt_b, "max_tokens": 12, "reuse": False},
        {"ids": [], "max_tokens": args.max_tokens, "reuse": False, "resume_turn": True},
        {
            "ids": prompt_a,
            "max_tokens": args.max_tokens,
            "reuse": False,
            "preempt_at": args.preempt_at,
            "turn_max_bytes": 1,
        },
        {
            "ids": prompt_a,
            "max_tokens": args.max_tokens,
            "reuse": False,
            "sampling": sampling,
        },
        {
            "ids": prompt_a,
            "max_tokens": args.max_tokens,
            "reuse": False,
            "sampling": sampling,
            "preempt_at": args.preempt_at,
        },
        {"ids": prompt_b, "max_tokens": 12, "reuse": False},
        {
            "ids": [],
            "max_tokens": args.max_tokens,
            "reuse": False,
            "resume_turn": True,
        },
    ]
    if args.repreempt_at:
        reqs[3]["preempt_at"] = args.repreempt_at
        reqs.insert(4, {"ids": prompt_b, "max_tokens": 8, "reuse": False})
        reqs.insert(
            5,
            {
                "ids": [],
                "max_tokens": args.max_tokens,
                "reuse": False,
                "resume_turn": True,
            },
        )

    res = run_session(exe, open_cfg, reqs)
    idx = 0
    g_base = res[idx]; idx += 1
    g_pause = res[idx]; idx += 1
    _g_mid = res[idx]; idx += 1
    g_res = res[idx]; idx += 1
    if args.repreempt_at:
        assert g_res.get("paused"), g_res
        _g_mid2 = res[idx]; idx += 1
        g_res2 = res[idx]; idx += 1
        g_combined = g_pause["out"] + g_res["out"] + g_res2["out"]
    else:
        g_combined = g_pause["out"] + g_res["out"]
    g_skip = res[idx]; idx += 1
    s_base = res[idx]; idx += 1
    s_pause = res[idx]; idx += 1
    _s_mid = res[idx]; idx += 1
    s_res = res[idx]; idx += 1
    s_combined = s_pause["out"] + s_res["out"]

    assert g_pause.get("paused") and g_pause["turn_bytes"] > 0, g_pause
    assert g_combined == g_base["out"], (
        f"greedy mismatch: base={g_base['out']} got={g_combined}"
    )
    assert g_skip.get("pause_skipped") and not g_skip.get("paused"), g_skip
    assert g_skip["out"] == g_base["out"], "turn_max_bytes skip changed greedy output"
    assert s_pause.get("paused") and s_pause["turn_bytes"] > 0, s_pause
    assert s_combined == s_base["out"], (
        f"seeded mismatch: base={s_base['out']} got={s_combined}"
    )

    mode = (
        f"dflash={args.dflash.name}"
        if args.dflash
        else f"copy={args.copy_gram}"
        if args.copy_gram
        else "default"
    )
    print(
        f"PASS turn_state ({args.model.name}, {mode}, kv={args.kv_cache}): "
        f"greedy={len(g_base['out'])} paused_at={len(g_pause['out'])} "
        f"bytes={g_pause['turn_bytes']} seeded={len(s_base['out'])}"
    )


if __name__ == "__main__":
    main()
