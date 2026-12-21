"""Opt-in persistent prefix checkpoint restart test across adapters.

For each model, opens four fresh stream_cli processes inside an exclusive GPU
window:
  1. cold baseline (no disk prefix cache)
  2. cold miss with --park-dir (must match baseline IDs and create 0600 *.qpk)
  3. cold restart with --park-dir (must hit QD_REUSE_PREFIX_DISK = 5 and match)
  4. cold control (no disk prefix cache; confirms identical baseline)

Usage:
  quench-build gpu --consumers-paused -- python3.15 tests/park_disk_restart_gpu.py \
      MODEL --chunk 512 --capacity 8192 [--copy-gram 8] [--dflash DIR]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

SOURCE_DISK = 5  # QD_REUSE_PREFIX_DISK


def run_once(exe, open_cfg, req_cfg):
    payload = json.dumps({"open": open_cfg}) + "\n" + json.dumps(req_cfg) + "\n" + json.dumps({"close": True}) + "\n"
    proc = subprocess.run([str(exe)], input=payload, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"stream_cli exited {proc.returncode}: {proc.stderr[-600:]}")
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 3 or not lines[0].get("opened") or "error" in lines[1]:
        raise RuntimeError(f"unexpected output: {lines} stderr={proc.stderr[-600:]}")
    return lines[1]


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
    p.add_argument("--dflash", type=Path)
    p.add_argument("--kv-cache", choices=["bf16", "nvfp4"], default="bf16")
    args = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")

    exe = args.build / "stream_cli"
    metallib = args.build / "stages.metallib"
    ids = make_prompt_ids(args.build, args.model, args.prompt_tokens)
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
    if args.dflash:
        base_open["dflash"] = str(args.dflash)

    req = {
        "ids": ids,
        "max_tokens": args.max_tokens,
        "reuse": True,
        "early_mark": True,
    }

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
        assert hit["reused"] == expected_mark, (hit["reused"], expected_mark)

        ctrl = run_once(exe, base_open, req)
        assert ctrl["out"] == baseline["out"]
        assert ctrl["reused"] == 0

    print(
        f"PASS {args.subdir} ({args.model.name}): "
        f"prompt={len(ids)} mark={expected_mark} tokens={len(baseline['out'])} "
        f"cold={baseline['first_id_s']:.3f}s miss={miss['first_id_s']:.3f}s "
        f"disk_hit={hit['first_id_s']:.3f}s"
    )


if __name__ == "__main__":
    main()
