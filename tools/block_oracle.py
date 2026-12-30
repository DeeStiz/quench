"""Qwen4 block probes and unforced replay on synthetic prompts. See docs/benchmarks.md."""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from adapter_bench import CASES, digest
from block_path import blocks, plans
from coding_bench import WRITE
from competitive_bench import isolated, thermal, weights
from memory_probe import footprint_ok, host_state, limit_bytes

PROMPTS = {
    "module": WRITE,
    "sort": CASES["code"] + " Include a main function with ten different tests, including duplicate keys.",
    "prose": "Explain how a bicycle stays upright in a 600-word letter to a friend learning to ride.",
    "reason": "A shop sells boxes of 6, 9 and 20 items. Find the largest number of items that cannot "
              "be bought exactly. Give a detailed proof and an independent way to check it with Python.",
    "copy": CASES["copy"],
}
STOCK = Path("build/quench-generate")
PROBE = Path("build/block-probe")
LIB = Path("build/stages.metallib")


def prepare(model, draft):
    def pin(folder):
        return dict(weights=weights(folder, "mlx"), config=digest(folder / "config.json"))

    payload = "".join(json.dumps(dict(messages=[dict(role="user", content=text)],
                                      enable_thinking=False)) + "\n" for text in PROMPTS.values())
    lines = subprocess.check_output(["build/chat_cli", model], text=True, input=payload).splitlines()
    prompts = {k: json.loads(line)["ids"] for k, line in zip(PROMPTS, lines, strict=True)}
    if not all(prompts.values()):
        raise ValueError("empty prompt")
    return dict(model=pin(model), draft=pin(draft), prompts=prompts,
                files={str(p): digest(p) for p in (STOCK, PROBE, LIB, Path("build/chat_cli"))})


def capture(args, prepared, log, path):
    deadline = time.monotonic() + 540
    tokens = args.tokens
    env = {k: v for k, v in os.environ.items() if not k.startswith("QUENCH_") or k == "QUENCH_SLOT"}
    common = [args.model, "--ids-stdin", "--tokens", str(tokens), "--no-autotune",
              "--chunk", "2048", "--kv-cache", "bf16"]
    dflash = ["--dflash", args.draft, "--copy-drafts", "8", "--copy-limit", "7", "--bulk-copy"]
    mtp = ["--mtp", "2", "--experimental-batch-verify", "--experimental-draft-vocab", "32768"]

    def save(**values):
        print(json.dumps(values), file=log, flush=True)

    def run(arm, mode=None, schedule=None):
        isolated()
        # Cool between processes even if macOS has yet to report pressure.
        time.sleep(2)
        while thermal() and deadline - time.monotonic() > 35:
            time.sleep(2)
        if deadline - time.monotonic() < 30:
            raise TimeoutError("exclusive window limit")
        cmd = [PROBE if mode else STOCK, *common]
        cmd.extend(mtp if mode == "m" else ["--mtp", "0"] if mode == "p" else dflash)
        child = env.copy()
        if mode:
            # Replays check the prefill ID and get only decisions after it.
            feed = reference if mode != "r" else [reference[0]] + [0] * (tokens - 1)
            kinds = schedule["plan"] if schedule else "a" * tokens
            widths = schedule["widths"] if schedule else [0] * tokens
            steps = zip(feed, kinds, widths, strict=True)
            path.write_text(mode + "\n" + "".join(f"{i} {k} {w}\n" for i, k, w in steps))
            child["QUENCH_TEST_BLOCKS"] = str(path)
        limit = limit_bytes()
        pressure, swaps = host_state()
        start = time.monotonic()
        proc = subprocess.run(cmd, env=child, input=json.dumps(prompt), text=True, capture_output=True,
                              timeout=min(60, deadline - start))
        wall = time.monotonic() - start
        level, after = host_state()
        if proc.returncode:
            raise RuntimeError(f"{name} {arm} failed: {proc.stderr[-1000:]}")
        data = json.loads(proc.stdout)
        ids = data["generated_ids"]
        trace = blocks(proc.stderr.splitlines(), tokens, mode in ("d", "m", "p", "c")) if mode else []
        if (len(ids) != tokens or data["prompt_ids"] != len(prompt) or data["kv_cache"] != "bf16"
                or data["chunk"] != min(len(prompt), 2048) or data["prefill"] != "bf16"
                or data["mtp_depth"] !=
                (2 if mode == "m" else 0 if mode == "p" else 7)):
            raise ValueError("unexpected generation configuration")
        diff = next((i for i, (a, b) in enumerate(zip(ids, reference)) if a != b), None)
        clean = (pressure == level == 1 and swaps == after and data["thermal"] == [0, 0]
                 and footprint_ok(data["peak_process_bytes"], limit))
        followed = None
        if schedule:
            # The child has no continuation IDs. Check the actual output
            # here, and do not credit a later block on a divergent prefix.
            trace = [(i, k, w, span, diff is None or i + span <= diff, elapsed)
                     for i, k, w, span, _, elapsed in trace]
            followed = ([row[:3] for row in trace] ==
                        [(i, k, widths[i]) for i, k in enumerate(kinds) if k != "a"])
        save(case=name, arm=arm, trace=trace, result=data, process_s=wall, clean=clean,
             forced=mode in ("d", "m", "p", "c"), followed=followed,
             footprint_limit_bytes=limit, pressure=[pressure, level], swapouts=after - swaps, first_difference=diff)
        print(name, arm, f"{wall:.2f}s", "clean" if clean else "check conditions",
              f"{data['decode_tokens_s']:.1f} tok/s, diff={diff}" if mode in (None, "t", "r")
              else f"{sum(x[4] for x in trace)} exact blocks", flush=True)
        return ids, trace

    save(tokens=tokens, **prepared)
    for index, (name, prompt) in enumerate(prepared["prompts"].items()):
        reference = []
        reference, _ = run("reference")
        generated, stock = run("trace", "t")
        if generated != reference:
            raise ValueError("instrumentation changed the reference")
        order = "dmpc" if index % 2 == 0 else "cpmd"
        traces = [stock] + [run(mode, mode)[1] for mode in order]
        oracle = plans(tokens, traces)
        save(case=name, oracle=oracle)
        # Alternate fresh stock / scheduled pairs, with no forced tokens.
        for trial, order in enumerate(("AB", "BA"), 1):
            for variant in order:
                if variant == "A":
                    run(f"stock{trial}")
                else:
                    run(f"replay{trial}", "r", oracle["resident"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=257)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.tokens <= 4096:
        parser.error("expected 2 to 4096 fixed output IDs")
    if not args.dry_run:
        isolated()
    prepared = prepare(args.model, args.draft)
    if args.dry_run:
        for exe in (STOCK, PROBE):
            help_text = subprocess.check_output([exe, "--help"], text=True)
            if not all(flag in help_text for flag in ("--dflash", "--bulk-copy", "--experimental-batch-verify")):
                parser.error("incompatible generator")
        print({name: len(p) for name, p in prepared["prompts"].items()}, host_state(), thermal())
        return
    with args.output.open("x") as log:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            capture(args, prepared, log, Path(directory) / "plan")
        if prepared != prepare(args.model, args.draft):
            raise RuntimeError("inputs changed")
        print(json.dumps({"complete": True}), file=log)


if __name__ == "__main__":
    main()
