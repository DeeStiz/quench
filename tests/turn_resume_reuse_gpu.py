"""Opt-in check of what a paused and resumed reply leaves behind.

Runs inside an exclusive GPU window. For each model:
  1. a reply is paused, another request runs, and the reply resumes: its IDs
     equal the uninterrupted reply's
  2. the client's next turn reuses the whole conversation (the original
     prompt on NemoChonk) and matches the uninterrupted run ID for ID
  3. Gemma 4: a turn that branches off inside the resumed reply does not reuse
     sliding rows that the pause did not keep
  4. Qwen4: a conversation parked while a reply was paused still answers from
     its own text after that reply resumed over its pages
  5. Qwen4, Qwen3.5 and the shared row engine: the intervening client's next
     request still reuses its completed reply after the paused client resumes

--snapshot-only checks rewrites, exact retries, two pauses and the byte cap.
Usage (--dry-run checks the files and prompts without touching the GPU):
  python3.15 tests/turn_resume_reuse_gpu.py --dry-run MODEL...
  quench-build gpu --consumers-paused -- python3.15 \\
      tests/turn_resume_reuse_gpu.py MODEL...
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from turn_state_parity_gpu import make_prompt_ids, run_session

GIB = 1 << 30
SNAPSHOT, LIVE, EXACT, PARKED = 1, 2, 3, 4  # QD_REUSE_*
HEADER_MARKS = {"qwen3_5", "lfm3", "qwen3", "llama", "glm", "gpt_oss",
                "mistral4", "qwen4_exp", "dory2"}


def model_type(build, model):
    # Use the engine family name, including GGUFs with no config.json.
    result = subprocess.check_output([build / "chat_cli", model],
                                     input='{"thinking":true}\n', text=True)
    return json.loads(result)["family"]


def numbered(name, count):
    return "\n".join(f"{name} {i}: the code is {(i * 7919) % 9000 + 1000}." for i in range(count))


def next_turn(ids, reply, suffix):
    """The conversation so far plus new IDs. The reply's last ID was never
    consumed, so everything before it is what can be reused."""
    return ids + reply + suffix, len(ids) + len(reply) - 1


def check_snapshot(exe, config, prompts, arch, baseline):
    """A changed reply must see the same prompt state as an uninterrupted one.
    Sliding caches already branch at individual rows, so test their exact retry.
    """
    first, other, suffix = prompts
    exact = arch in {"gemma4", "muse_glimmer"}
    header = arch in HEADER_MARKS
    talk = {"ids": first, "max_tokens": 24, "reuse": True}
    if header:
        talk["turn_mark"] = len(first) - 8
    follow = {"ids": first if exact else first + suffix, "max_tokens": 8, "reuse": True}
    interrupt = {"ids": other, "max_tokens": 4, "reuse": True}
    resume = {"ids": [], "max_tokens": 24, "reuse": True, "resume_turn": True}
    reset = interrupt | {"reuse": False}
    pause = [talk | {"preempt_at": 8}, interrupt, resume]
    requests = [talk, follow, reset, *pause, follow]
    if header:
        branch = {"ids": first[:-8] + suffix, "max_tokens": 8, "reuse": True}
        requests += [reset, talk, branch, reset, *pause, branch]
    whole, after, _, paused, _, resumed, again, *rest = run_session(exe, config, requests)
    assert paused.get("paused") and paused["out"] + resumed["out"] == whole["out"], paused
    assert after["reused"] == len(first) and after["source"] == (EXACT if exact else SNAPSHOT), after
    if not baseline:
        assert again["reused"] == len(first) and again["source"] == after["source"], again
        assert again["out"] == after["out"], (again, after)
        assert paused["prompt_snapshot_bytes"] > 0, paused
    if header:
        _, reference, before, _, saved, _, finished, changed = rest
        assert saved.get("paused") and saved["out"] + finished["out"] == reference["out"], saved
        assert before["reused"] == talk["turn_mark"], before
        if not baseline:
            assert saved["turn_mark_bytes"] > 0, saved
            assert changed["reused"] == before["reused"] and changed["out"] == before["out"], changed
    print(f'{Path(config["model"]).name} copies={config.get("copy_gram", 0)} '
          f'paused={paused["turn_bytes"]} prompt={paused.get("prompt_snapshot_bytes", 0)} '
          f'header={paused.get("turn_mark_bytes", 0)} reused={again["reused"]}/{len(first)} '
          f'first_ms={again["first_id_s"] * 1000:.2f} uninterrupted_ms={after["first_id_s"] * 1000:.2f} '
          f'follow_ids={again["out"]}', flush=True)
    if baseline:
        return
    # First constrain the pause to exactly the bytes required to resume.
    # Then check that the restored checkpoint can itself cross another pause.
    cap = paused["turn_bytes"] - paused["prompt_snapshot_bytes"] - paused["turn_mark_bytes"]
    limited, _, done, _, once, _, twice, _, end, retry = run_session(exe, config, [
        pause[0] | {"turn_max_bytes": cap}, interrupt, resume, reset,
        pause[0], interrupt, resume | {"preempt_at": paused["generated"] + 1},
        interrupt, resume, follow,
    ])
    assert limited.get("paused") and limited["turn_bytes"] == cap, limited
    assert not limited["prompt_snapshot_bytes"] and not limited["turn_mark_bytes"], limited
    assert limited["out"] + done["out"] == whole["out"], (limited, done, whole)
    assert once.get("paused") and twice.get("paused") and twice["prompt_snapshot_bytes"], twice
    assert once["out"] + twice["out"] + end["out"] == whole["out"], (once, twice, end)
    assert retry["reused"] == len(first) and retry["out"] == after["out"], retry


def check_reuse(exe, config, prompts, tokens, arch):
    first, other, suffix = prompts
    talk = {"ids": first, "max_tokens": tokens, "reuse": True}
    base = run_session(exe, config, [talk])[0]["out"]
    ids, held = next_turn(first, base, suffix)
    follow = {"ids": ids, "max_tokens": 16, "reuse": True}
    pause = [
        {"ids": other, "max_tokens": 2, "reuse": False},  # leaves nothing to reuse
        talk | {"preempt_at": tokens - 8},
        {"ids": other, "max_tokens": 12, "reuse": True},
        {"ids": [], "max_tokens": tokens, "reuse": True, "resume_turn": True},
    ]
    requests = [talk, follow, *pause, follow]
    gemma = arch == "gemma4"
    nemo = arch == "mistral_large5"
    if nemo:
        held = len(first)  # the generated reply must be replayed as prefill
    if gemma:
        branch = first + base[: tokens - 20] + suffix
        requests += [*pause, {"ids": branch, "max_tokens": 4, "reuse": True}]
    whole, after, _, paused, _, resumed, again, *rest = run_session(exe, config, requests)
    assert whole["out"] == base, "the uninterrupted reply is not repeatable"
    assert after["reused"] == held, after
    assert paused.get("paused"), paused
    assert paused["out"] + resumed["out"] == base, (paused["out"], resumed["out"], base)
    assert again["reused"] == held and again["source"] == (SNAPSHOT if nemo else LIVE), again
    assert again["out"] == after["out"], (again["out"], after["out"])
    if gemma:
        assert rest[3]["out"] == resumed["out"], rest[3]
        assert rest[4]["reused"] == 0, rest[4]
    return held


def check_intervening(exe, config, prompts):
    first, other, suffix = prompts
    config = config | {"park": 1, "park_bytes": GIB}
    talk = {"ids": first, "max_tokens": 32, "reuse": True}
    second = {"ids": other, "max_tokens": 12, "reuse": True}
    base, reply = run_session(exe, config, [talk, second])
    ids, held = next_turn(other, reply["out"], suffix)
    follow = {"ids": ids, "max_tokens": 16, "reuse": True}
    want = run_session(exe, config, [second, follow])[1]
    paused, done, resumed, after = run_session(exe, config, [
        talk | {"preempt_at": 12}, second,
        {"ids": [], "max_tokens": 32, "reuse": True, "resume_turn": True}, follow,
    ])
    assert paused.get("paused") and paused["out"] + resumed["out"] == base["out"], resumed
    assert done["out"] == reply["out"], done
    assert want["reused"] == held and after["reused"] == held and after["source"] == PARKED, after
    assert after["out"] == want["out"], (after["out"], want["out"])
    return held


def check_parked(exe, config, prompts):
    """The parked conversation is longer than the short request that parks it,
    so its later pages stay on the device until the resumed reply needs them."""
    long, paused_ids, other, suffix = prompts
    config = config | {"park": 4, "park_bytes": 8 * GIB}
    first = run_session(exe, config, [{"ids": long, "max_tokens": 16, "reuse": True}])[0]["out"]
    ids, held = next_turn(long, first, suffix)
    ask = {"ids": ids, "max_tokens": 24, "reuse": True}
    talk = {"ids": long, "max_tokens": 16, "reuse": True}
    want = run_session(exe, config, [talk, ask])[1]
    got = run_session(exe, config, [
        {"ids": paused_ids, "max_tokens": 32, "reuse": True, "preempt_at": 12},
        talk,
        {"ids": other, "max_tokens": 12, "reuse": True},
        {"ids": [], "max_tokens": 32, "reuse": True, "resume_turn": True},
        ask,
    ])
    assert got[0].get("paused"), got[0]
    assert want["reused"] == held and got[4]["reused"] == held, (want, got[4])
    assert got[4]["source"] == PARKED, got[4]
    assert got[4]["out"] == want["out"], (got[4]["out"], want["out"])
    return held


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path, nargs="+", metavar="MODEL")
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--snapshot-only", action="store_true",
                   help="check prompt snapshots and a tight preemption budget")
    p.add_argument("--baseline", action="store_true",
                   help="measure --snapshot-only on an older build without retained snapshots")
    args = p.parse_args()
    if args.baseline and not args.snapshot_only:
        p.error("--baseline requires --snapshot-only")
    if not args.dry_run and os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")
    exe, metallib = args.build / "stream_cli", args.build / "stages.metallib"
    for path in (exe, metallib, args.build / "chat_cli"):
        assert path.is_file(), f"missing {path}"

    for model in args.models:
        started = time.monotonic()
        arch = model_type(args.build, model)
        qwen4 = arch == "qwen4"
        ask = lambda text: make_prompt_ids(args.build, model, text)
        # Longer than Gemma's sliding window, so its rings have wrapped.
        first = ask(numbered("Box", 60) + "\nList the boxes and their codes in order.")
        other = ask("List three distinct prime numbers greater than twenty.")
        suffix = ask("What is the code of item 150? Answer with the number.")
        config = {"model": str(model), "metallib": str(metallib), "capacity": 8192,
                  "chunk": 512, "park": 0, "park_bytes": 0, "kv_cache": "bf16"}
        # These two have a decode loop with copied drafts and one without.
        grams = [0, 8] if arch.startswith(("qwen3_5", "nemotron_h")) else [0]
        parked = None
        if args.snapshot_only:
            # Stay inside Gemma's sliding window for its exact retry.
            assert len(first) >= 512
            first = first[-256:] if arch == "gemma4" else first[-512:]
            assert first[:8] != other[:8]
            if arch == "mistral_large5":
                grams = [0, 8]
        elif qwen4:
            parked = (ask(numbered("Item", 300) + "\nReply with OK."),
                      ask(numbered("Crate", 200) + "\nList the crates and their codes."),
                      other, suffix)
            pages = [len(parked[0]) // 2048, len(parked[1]) // 2048]
            assert min(pages) >= 1 and len(parked[0]) < 7900 and len(parked[1]) < 7900, pages
        assert max(map(len, (first, other, suffix))) < 2400
        lengths = [len(first), len(other), len(suffix)] + [len(x) for x in (parked or ())[:2]]
        if args.dry_run:
            print(f"{model.name}: {arch}, prompts of {lengths} IDs, copies {grams}"
                  f"{', parked pages' if parked else ''}")
            continue
        if args.snapshot_only:
            for gram in grams:
                check_snapshot(exe, config | {"copy_gram": gram}, (first, other, suffix),
                               arch, args.baseline)
            continue
        for gram in grams:
            held = check_reuse(exe, config | {"copy_gram": gram} if gram else config,
                               (first, other, suffix), args.max_tokens, arch)
            print(f"PASS {model.name}: {held} positions reused after a resumed reply, "
                  f"copies {gram}", flush=True)
        if qwen4 or arch in HEADER_MARKS:
            held = check_intervening(exe, config, (first, other, suffix))
            print(f"PASS {model.name}: second client reused {held} parked positions", flush=True)
        if parked:
            held = check_parked(exe, config, parked)
            print(f"PASS {model.name}: {held} parked positions intact", flush=True)
        print(f"{model.name}: {time.monotonic() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
