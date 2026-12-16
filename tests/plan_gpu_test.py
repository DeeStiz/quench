"""Hold quench check's plans to measured Metal allocations (needs the GPU).

Each case opens the engine in a fresh build/plan_probe process with the
options quench-server uses, prefills a prompt long enough to reach the full
chunk, and compares MTLDevice.currentAllocatedSize with the plan. A plan may
not be more than 0.5% low (it would admit a model that does not fit) or more
than 3% high (Qwen4's long-context scratch bound is not reached by the probe).

  plan_gpu_test.py QUENCH PROBE METALLIB [MODEL[:capacity:chunk:kv[:dflash]] ...]

Without models, every family checkpoint found under ~/models in the default
list below is tested at two capacities.
"""

import json
from pathlib import Path
import subprocess
import sys

QUENCH, PROBE, METALLIB = (str(Path(p).resolve()) for p in sys.argv[1:4])
HOME = Path.home() / "models"
DEFAULTS = [
    "Qwen4-35B-A3B-abliterated-oQ4-mtp:65536:2048:bf16",
    "Qwen4-35B-A3B-abliterated-oQ4-mtp:131072:2048:nvfp4",
    "lmstudio-community/Inkling-2-Mini-MLX-4bit:65536:1024:nvfp4",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit:65536:2048:nvfp4",
    "mlx-community/Qwen3.5-4B-4bit:65536:2048:bf16",
    "gemma-4-12B-it-4bit:65536:2048:bf16",
    "gemma-4-26b-a4b-it-4bit:8192:512:bf16",
]


def case(spec):
    parts = spec.split(":")
    parts += ["", "65536", "2048", "bf16", ""][len(parts):]
    model, capacity, chunk, kv, dflash = parts[:5]
    path = Path(model) if Path(model).is_absolute() else HOME / model
    return path, int(capacity), int(chunk), kv, dflash or None


def main():
    specs = sys.argv[4:] or [s for s in DEFAULTS if (HOME / s.split(":")[0]).is_dir()]
    failures = 0
    for spec in specs:
        model, capacity, chunk, kv, dflash = case(spec)
        args = ["--capacity", str(capacity), "--chunk", str(chunk), "--kv-cache", kv]
        if dflash:
            args += ["--dflash", dflash]
        plan = json.loads(subprocess.run([QUENCH, "check", str(model), *args, "--json"],
                                         capture_output=True, text=True).stdout)
        tokens = 64
        prompt = min(2 * chunk + 4, capacity - tokens)
        probe = [PROBE, str(model), METALLIB, str(capacity), str(chunk), kv, str(prompt),
                 str(tokens)]
        run = subprocess.run(probe + ([dflash] if dflash else []), capture_output=True, text=True)
        if run.returncode:
            print(f"FAIL {spec}: probe: {run.stderr.strip()}")
            failures += 1
            continue
        measured = json.loads(run.stdout)["run_bytes"]
        error = (plan["total"] - measured) / measured
        ok = -0.005 <= error <= 0.03
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {spec}: plan {plan['total'] / 2**30:.3f} GiB, "
              f"measured {measured / 2**30:.3f} GiB ({error:+.2%})", flush=True)
    sys.exit(1 if failures or not specs else 0)


if __name__ == "__main__":
    main()
