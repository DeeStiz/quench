"""Opt-in persistent prefix checkpoint restart test across adapters.

For each model, opens four fresh stream_cli processes inside an exclusive GPU
window:
  1. cold baseline (no disk prefix cache)
  2. cold miss with --park-dir (must match baseline IDs and create 0600 *.qpk)
  3. cold restart with --park-dir (must hit QD_REUSE_PREFIX_DISK = 5 and match)
  4. cold control (no disk prefix cache; confirms identical baseline)

Usage:
  quench-build gpu --consumers-paused -- python3.15 tests/park_disk_restart_gpu.py \
      MODEL --subdir qwen4-v1 --chunk 512 --capacity 8192 [--copy-gram 8] [--mtp 3] [--dflash DIR]

Qwen4 comparison, in four fresh processes per round:
  python3.15 tests/park_disk_restart_gpu.py MODEL --subdir qwen4-v1 --chunk 2048 \
      --capacity 65536 --prompt-tokens 33024 --qwen4-park-tokens 32768 --dry-run
  Remove --dry-run inside the exclusive benchmark window.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

SOURCE_DISK = 5  # QD_REUSE_PREFIX_DISK


def run_once(exe, open_cfg, req_cfg, previous=None):
    requests = [req_cfg] if previous is None else [previous, req_cfg]
    payload = "".join(json.dumps(row) + "\n" for row in [{"open": open_cfg}, *requests, {"close": True}])
    proc = subprocess.run([str(exe)], input=payload, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"stream_cli exited {proc.returncode}: {proc.stderr[-600:]}")
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if (len(lines) != len(requests) + 2 or not lines[0].get("opened") or
            any("error" in row for row in lines[1:-1])):
        raise RuntimeError(f"unexpected output: {lines} stderr={proc.stderr[-600:]}")
    return lines[-2]


def make_prompt_ids(build_dir, model, count):
    text = "Read this numbered log carefully." + "".join(
        f" entry {i:04d} alpha beta gamma delta" for i in range(count // 6 + 64)
    ) + "\nRepeat the first entry number."
    for opts in ({"enable_thinking": False}, {"reasoning_effort": "low"}):
        payload = json.dumps({"messages": [{"role": "user", "content": text}], **opts}) + "\n"
        out = subprocess.check_output([str(build_dir / "chat_cli"), str(model)], input=payload, text=True).strip()
        parsed = json.loads(out)
        if "ids" in parsed:
            ids = parsed["ids"]
            return ids[:count] if len(ids) > count else ids
    raise RuntimeError(f"chat_cli failed for {model}: {parsed}")


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def compare_qwen4(args, exe, base_open, req, default_mark):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from memory_probe import host_state

    cap = args.qwen4_park_tokens
    arms = [("default", 0, default_mark), ("incremental", cap, cap)]
    reference = None
    print(json.dumps(dict(model=args.model.name, draft=args.dflash.name if args.dflash else None,
                          prompt_sha256=digest(req["ids"]), prompt_tokens=len(req["ids"]),
                          chunk=args.chunk, capacity=args.capacity, kv=args.kv_cache,
                          max_tokens=args.max_tokens)), flush=True)
    for r in range(args.rounds):
        with tempfile.TemporaryDirectory(dir=args.build) as tmp:
            for restart in (False, True):
                for name, tokens, mark in arms:
                    root = Path(tmp).resolve() / name
                    config = dict(base_open, prefix_dir=str(root), prefix_bytes=8 << 30,
                                  qwen4_park_tokens=tokens)
                    pressure, swaps = host_state()
                    begin = time.monotonic()
                    row = run_once(exe, config, dict(req, measure=True))
                    wall = time.monotonic() - begin
                    final, after = host_state()
                    files = list((root / args.subdir).glob("*.qpk"))
                    assert len(files) == (mark // 8192 if tokens else 1), files
                    assert all((f.stat().st_mode & 0o077) == 0 for f in files)
                    assert row["source"] == (SOURCE_DISK if restart else 0), row
                    assert row["reused"] == (mark if restart else 0), row
                    if reference is None:
                        reference = row["out"]
                    assert reference and row["out"] == reference, (row["out"], reference)
                    # Qwen4 starts the first_id_s clock after reset, which
                    # includes disk reads. Writes are already in first_id_s.
                    row.update(arm=name, round=r, restart=restart, process_s=wall,
                               reset_to_id_s=row["reset_s"] + row["first_id_s"],
                               pressure=[pressure, final], swapout_delta=after - swaps,
                               disk_bytes=sum(f.stat().st_size for f in files),
                               output_sha256=digest(row.pop("out")))
                    print(json.dumps(row), flush=True)
        arms.reverse()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--subdir", required=True)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--prompt-tokens", type=int, default=2600)
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--copy-gram", type=int, default=0)
    p.add_argument("--mtp", type=int, default=0, help="drafts per step from NemoChonk's MTP head")
    p.add_argument("--dflash", type=Path)
    p.add_argument("--kv-cache", choices=["bf16", "nvfp4"], default="bf16")
    p.add_argument("--qwen4-park-tokens", type=int, default=0)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run and os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")

    exe = args.build / "stream_cli"
    metallib = args.build / "stages.metallib"
    if not (exe.is_file() and metallib.is_file() and args.model.is_dir() and
            (not args.dflash or args.dflash.is_dir())):
        p.error("check stream_cli, stages.metallib and model directories")
    if args.qwen4_park_tokens and (
        args.subdir != "qwen4-v1" or not 16384 <= args.qwen4_park_tokens <= 131072 or
        args.qwen4_park_tokens % 8192 or args.prompt_tokens <= args.qwen4_park_tokens or
        args.prompt_tokens + args.max_tokens - 1 > args.capacity or args.rounds < 1 or
        args.chunk <= 0 or args.chunk > 2048 or 4096 % args.chunk
    ):
        p.error("use a Qwen4 mark in 8192-token steps, a longer prompt and a chunk dividing 4096")
    ids = make_prompt_ids(args.build, args.model, args.prompt_tokens)
    if args.qwen4_park_tokens and len(ids) != args.prompt_tokens:
        p.error("chat_cli returned too few IDs for the comparison")
    expected_mark = (min(len(ids) - 1, 12288) // args.chunk) * args.chunk
    assert expected_mark > 0 and expected_mark < len(ids), (len(ids), args.chunk)

    base_open = {
        "model": str(args.model),
        "metallib": str(metallib),
        "capacity": args.capacity,
        "chunk": args.chunk,
        "park": 2,
        "park_bytes": 1 << 30,
        "kv_cache": args.kv_cache,
    }
    if args.copy_gram:
        base_open["copy_gram"] = args.copy_gram
    if args.mtp:
        base_open["mtp"] = args.mtp
    if args.dflash:
        base_open["dflash"] = str(args.dflash)

    req = {
        "ids": ids,
        "max_tokens": args.max_tokens,
        "reuse": True,
        "early_mark": True,
    }

    if args.dry_run:
        print(f"dry run: {len(ids)} prompt IDs ({digest(ids)}), default mark {expected_mark}, "
              f"incremental cap {args.qwen4_park_tokens}")
        return
    if args.qwen4_park_tokens:
        compare_qwen4(args, exe, base_open, req, expected_mark)
        return
    with tempfile.TemporaryDirectory(dir=args.build) as tmp:
        root = Path(tmp).resolve() / "private"
        disk_open = dict(base_open, prefix_dir=str(root), prefix_bytes=1 << 30)

        baseline = run_once(exe, base_open, req)
        assert not root.exists()
        assert baseline["reused"] == 0 and baseline["source"] == 0

        miss = run_once(exe, disk_open, req)
        assert miss["out"] == baseline["out"], (miss["out"], baseline["out"])
        assert miss["reused"] == 0 and miss["source"] == 0
        files = list((root / args.subdir).glob("*.qpk"))
        assert files, f"no .qpk files created under {root / args.subdir}"
        assert all((f.stat().st_mode & 0o077) == 0 for f in files)

        hit = run_once(exe, disk_open, req)
        assert hit["out"] == baseline["out"], (hit["out"], baseline["out"])
        assert hit["source"] == SOURCE_DISK, hit
        assert hit["accepted"] == miss["accepted"], (hit["accepted"], miss["accepted"])
        assert hit["reused"] == expected_mark, (hit["reused"], expected_mark)

        ctrl = run_once(exe, base_open, req)
        assert ctrl["out"] == baseline["out"]
        assert ctrl["reused"] == 0

        if args.subdir == "qwen35-v1" and expected_mark >= 2 * args.chunk:
            # Both siblings fork within the second chunk, before the normal
            # checkpoint. The second request teaches the store the boundary.
            split = args.chunk + args.chunk // 2
            siblings = []
            for delta in (1, 2):
                branch = ids.copy()
                branch[split] = (ids[split] + delta) % 100
                siblings.append(dict(req, ids=branch))
            first, second = siblings
            learned = run_once(exe, disk_open, first, previous=req)
            assert learned["shared"] == split and learned["reused"] == 0, learned
            assert learned["out"] == run_once(exe, base_open, first)["out"]
            restored = run_once(exe, disk_open, second)
            assert restored["source"] == SOURCE_DISK and restored["reused"] == args.chunk, restored
            assert restored["out"] and restored["out"] == run_once(exe, base_open, second)["out"]
            print(f"PASS sibling branches: shared={split}, restored={restored['reused']}")

    print(
        f"PASS {args.subdir} ({args.model.name}): "
        f"prompt={len(ids)} mark={expected_mark} tokens={len(baseline['out'])} "
        f"cold={baseline['first_id_s']:.3f}s miss={miss['first_id_s']:.3f}s "
        f"disk_hit={hit['first_id_s']:.3f}s accepted={hit['accepted']}"
    )


if __name__ == "__main__":
    main()
