"""Run private OpenCode requests through chat_cli and stream_cli, without executing tools.

Input is JSON Lines, one {"request": {...}, "generated": N, "seed": S} per turn.
By default only the generated length comes from the recorded response. Use
--follow-output and add "output_ids": [...] to each row for teacher forcing.
The engine still draws from xhigh at each step. It consumes the recorded ID for
the next step, keeping tool calls and the next turn's shared history intact.
--dump DIR keeps the logits behind every ID for tools/logit_score.py (400 KB per
ID, plain decoding only).
Output includes generated token IDs. Keep inputs and output local.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from memory_probe import host_state, wait_for_idle_memory


def call(proc, command):
    proc.stdin.write(json.dumps(command) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"{proc.args[0]} exited early")
    result = json.loads(line)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def prepare(item, renderer, compact, follow=False):
    req = item["request"]
    if (req.get("reasoning_effort") != "xhigh" or req.get("chat_template_kwargs")
            or req.get("enable_thinking") is False
            or any(m.get("role") == "user" and not isinstance(m.get("content"), str)
                   for m in req.get("messages", []))):
        raise ValueError("expected a text-only OpenCode xhigh request without template overrides")
    if req.get("tool_choice", "auto") != "auto":
        raise ValueError("only default tool selection supported")
    for key, expected in (("temperature", 1), ("top_p", 0.95), ("top_k", 64),
                          ("presence_penalty", 0), ("min_p", 0)):
        if req.get(key, expected) != expected:
            raise ValueError(f"unexpected {key}, use the measured Glimmer settings")
    opts = dict(messages=req["messages"], tools=req.get("tools"), reasoning_effort="xhigh",
                preserve_thinking=True, quench_compact_tools=compact)
    prompt = call(renderer, opts)
    if "Reasoning strength: 512." not in prompt["text"]:
        raise ValueError("expected Glimmer xhigh renderer")
    if type(item["generated"]) is not int or not 0 < item["generated"] <= 131072:
        raise ValueError("invalid recorded length")
    if type(item["seed"]) is not int or not 0 <= item["seed"] < 2**63:
        raise ValueError("invalid seed")
    row = dict(ids=prompt["ids"], max_tokens=item["generated"], reuse=True, measure=True,
               sampling=dict(temperature=1, top_p=0.95, top_k=64, seed=item["seed"]))
    if follow:
        path = item.get("output_ids")
        if (not isinstance(path, list) or len(path) != row["max_tokens"] or
                any(type(i) is not int or not 0 <= i < 202048 for i in path)):
            raise ValueError("expected one Glimmer output ID per generated position")
        row["follow_ids"] = path
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--capacity", type=int, default=65536)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--park", type=int, default=8)
    parser.add_argument("--park-gib", type=int, default=2)
    parser.add_argument("--dflash", type=Path)
    parser.add_argument("--dflash-max-rows", type=int, choices=range(2, 17))
    parser.add_argument("--early-mark", action="store_true")
    parser.add_argument("--compact-tools", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--follow-output", action="store_true",
                        help="feed recorded output_ids back after each target draw")
    parser.add_argument("--prefill", choices=("auto", "bf16", "int8"), default="bf16",
                        help="prompt precision (bf16)")
    parser.add_argument("--dump", type=Path, help="write each turn's logits to this new folder")
    args = parser.parse_args()
    if args.dump:
        if args.dflash or not args.follow_output:
            parser.error("--dump needs --follow-output and no --dflash")
        args.dump.mkdir(mode=0o700)
    if not args.render_only and os.environ.get("QUENCH_SLOT") != "exclusive":
        parser.error("GPU replay requires an exclusive quench-build benchmark window")
    if not (1 <= args.chunk <= 2048 and args.chunk <= args.capacity <= 131072 and
            0 <= args.park <= 64 and 0 <= args.park_gib <= 64):
        parser.error("invalid capacity, chunk or parking limits")
    with subprocess.Popen([args.build / "chat_cli", args.model], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as renderer:
        with args.trace.open() as f:
            rows = [prepare(json.loads(line), renderer, args.compact_tools, args.follow_output)
                    for line in f]
        renderer.stdin.close()
        if renderer.wait() or not rows:
            raise RuntimeError("renderer failed or trace empty")
    for i, row in enumerate(rows):
        if len(row["ids"]) + row["max_tokens"] > args.capacity:
            raise ValueError(f"request {i} exceeds capacity")
        row["early_mark"] = args.early_mark
        if args.greedy:
            del row["sampling"]
        digest = hashlib.sha256(json.dumps(row["ids"]).encode()).hexdigest()
        meta = dict(turn=i, count=len(row["ids"]), sha256=digest,
                    length=row["max_tokens"], sampling=row.get("sampling"))
        if args.follow_output:
            meta["output_sha256"] = hashlib.sha256(json.dumps(row["follow_ids"]).encode()).hexdigest()
        print(json.dumps(meta), flush=True)
    if args.render_only:
        return
    opts = dict(model=str(args.model), metallib=str(args.build / "stages.metallib"),
                capacity=args.capacity, chunk=args.chunk, park=args.park,
                park_bytes=args.park_gib * 2**30, prefill=args.prefill)
    if args.dflash_max_rows and not args.dflash:
        parser.error("--dflash-max-rows requires --dflash")
    if args.dflash:
        opts.update(dflash=str(args.dflash), dflash_max_rows=args.dflash_max_rows or 8)
    wait_for_idle_memory()
    with subprocess.Popen([args.build / "stream_cli"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as engine:
        start = time.monotonic()
        opened = call(engine, {"open": opts})
        if not opened["opened"]:
            raise RuntimeError("could not open model")
        # Asking for int8 on a Mac without the kernels runs BF16.
        if args.prefill != "auto" and opened["prefill"] != args.prefill:
            raise RuntimeError(f"asked for {args.prefill}, got {opened['prefill']}")
        print(json.dumps(dict(open_s=time.monotonic()-start, options=opts,
                              prefill=opened["prefill"])), flush=True)
        for i, row in enumerate(rows):
            if args.dump:
                row["dump"] = str(args.dump.resolve() / f"turn{i}.bf16")
            before = host_state()
            start = time.monotonic()
            result = call(engine, row)
            elapsed = time.monotonic() - start
            if len(result["out"]) != row["max_tokens"]:
                raise RuntimeError(f"short generation at turn {i}")
            if args.follow_output and (result["out"] != row["follow_ids"] or
                                       len(result.get("steps", [])) != row["max_tokens"]):
                raise RuntimeError(f"engine did not follow the recorded output at turn {i}")
            if args.dump:
                result["dump"] = row["dump"]
            print(json.dumps(dict(turn=i, elapsed_s=elapsed, before=before,
                                  after=host_state(), **result)), flush=True)
        engine.stdin.close()
        if engine.wait():
            raise RuntimeError("engine failed")


if __name__ == "__main__":
    main()
