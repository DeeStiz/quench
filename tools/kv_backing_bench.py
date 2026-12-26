"""Fresh-process Qwen4 cache comparison. Run --dry-run before an exclusive window."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from competitive_bench import isolated, weights
from memory_probe import host_state
from mlx_lm_compare import prompt

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
ARMS = {
    "bf16": [],
    "nvfp4": ["--kv-cache", "nvfp4"],
    "int8": ["--kv-backing", "int8"],
    "ssd-bf16": ["--kv-backing", "ssd-bf16"],
    "ssd-hot": ["--kv-backing", "ssd-bf16", "--kv-hot-blocks", "512"],
    "ssd-int8": ["--kv-backing", "ssd-int8", "--kv-hot-blocks", "512"],
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--prompt", type=int, default=8192)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--rounds", type=int, default=2)
    a = p.parse_args()
    if min(a.rounds, a.prompt) < 1 or a.tokens < 2:
        p.error("need a prompt, two output tokens and at least one round")
    if not a.dry_run:
        isolated()
    model = a.model.resolve()
    exe = BUILD / "quench-generate"
    library = BUILD / "stages.metallib"
    shards = weights(model, "mlx")
    ids = prompt(model, BUILD / "chat_cli", a.prompt, ROOT / "src/tokenizer.c")
    if len(ids) < 2052:
        p.error("use a sparse prompt with at least 2052 tokens")
    payload = json.dumps(ids).encode()
    print(json.dumps(dict(model=model.name, weights=shards, input_sha256=digest(payload),
                          prompt=len(ids), tokens=a.tokens, config=digest((model / "config.json").read_bytes()),
                          binary=digest(exe.read_bytes()), library=digest(library.read_bytes()))), flush=True)
    cmd = [exe, model, "--ids-stdin", "--tokens", str(a.tokens), "--chunk", "2048",
           "--mtp", "0", "--no-autotune"]
    if a.dry_run:
        host_state()
        help_text = subprocess.check_output([exe, "--help"], text=True)
        if not all(flag in help_text for flag in ("--kv-backing", "--kv-hot-blocks")):
            p.error("rebuild the generator")
        return
    reference = {}
    for r in range(a.rounds):
        for name in (reversed(ARMS) if r % 2 else ARMS):
            isolated()
            pre, swaps = host_state()
            start = time.monotonic()
            precision = "nvfp4" if name == "nvfp4" else "bf16"
            flags = ARMS[name] if name == "nvfp4" else ["--kv-cache", "bf16", *ARMS[name]]
            result = json.loads(subprocess.check_output(cmd + flags, input=payload))
            wall = time.monotonic() - start
            post, after = host_state()
            out = result.pop("generated_ids")
            if (len(out) != a.tokens or result["prompt_ids"] != len(ids) or
                    result["kv_cache"] != precision or result["mtp"] is not None or
                    result["chunk"] != 2048):
                raise RuntimeError(f"unexpected settings for {name}")
            family = {"ssd-bf16": "bf16", "ssd-hot": "bf16", "ssd-int8": "int8"}.get(name, name)
            gold = reference.setdefault(family, out)
            base = reference.get("bf16", [])
            prefix = next((i for i, (x, y) in enumerate(zip(base, out)) if x != y), len(base))
            print(json.dumps(dict(arm=name, round=r + 1, wall_s=wall, pressure=[pre, post],
                                  swapouts=after - swaps, output_sha256=digest(json.dumps(out).encode()),
                                  matches_precision=out == gold, bf16_prefix=prefix, **result)), flush=True)
            if out != gold:
                raise RuntimeError(f"{name} changed IDs at fixed precision")
    if weights(model, "mlx") != shards:
        raise RuntimeError("checkpoint changed during the run")


if __name__ == "__main__":
    main()
