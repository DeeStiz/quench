"""Graph scratch of a pool family stays at its whole chunk's bytes (GPU).

Nemotron-H, Qwen3.5 and Inkling-2 build their whole chunk's graph when they
open, and every later graph runs in its buffers (src/scratch_pool.h). This
opens one engine through build/stream_cli and sends it requests of many
lengths without prefix reuse: two chunks and an odd remainder, short
prompts, half a chunk plus 37, then prompts of 100 to 6,000 IDs. After every
request the engine's scratch_bytes must equal the planner's bytes for the
same options (quench check). The first four requests also run on newly
opened engines, and their output IDs must match: the shared buffers hold
other graphs' bytes, which must change nothing.

    $PY tests/pool_scratch_test.py MODEL build/stream_cli build/stages.metallib build/quench \
        [requests] [chunk] [bf16|nvfp4]

IDs are drawn at random below the vocabulary size, so no tokenizer is needed.
"""

import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_reuse_test import Engine  # noqa: E402

CAPACITY = 8192
TOKENS = 16


def vocabulary(model: Path) -> int:
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    return int(text.get("unpadded_vocab_size") or text["vocab_size"])


def main() -> int:
    model, cli, metallib, quench = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    requests = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    chunk = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
    kv = sys.argv[7] if len(sys.argv) > 7 else "bf16"
    run = subprocess.run([quench, "check", str(model), "--capacity", str(CAPACITY), "--chunk",
                          str(chunk), "--kv-cache", kv, "--json"], capture_output=True,
                         text=True)
    plan = json.loads(run.stdout)
    if plan.get("family") not in ("nemotron_h", "qwen3_5", "inkling2_loop"):
        print(f"FAIL {model}: not a pool family ({plan.get('family')})")
        return 1
    rng = random.Random(7)
    top = min(vocabulary(model), 100000)
    lengths = [2 * chunk + 452, 8, chunk // 2 + 37, 8]
    lengths += [rng.randint(100, min(6000, CAPACITY - TOKENS)) for _ in range(requests)]
    prompts = [[rng.randrange(1000, top) for _ in range(n)] for n in lengths]

    e = Engine(cli, model, metallib, CAPACITY, chunk, kv_cache=kv)
    outs, failures = [], 0
    for i, ids in enumerate(prompts):
        r = e.run(ids, TOKENS, False)
        outs.append(r["out"])
        ok = r["scratch"] == plan["scratch"]
        failures += not ok
        if not ok or i < 4 or i % 10 == 0:
            print(f"{'ok  ' if ok else 'FAIL'} request {i:3d}: {len(ids):5d} IDs, scratch "
                  f"{r['scratch']} (plan {plan['scratch']})", flush=True)
    e.close()
    for i in range(4):
        fresh = Engine(cli, model, metallib, CAPACITY, chunk, kv_cache=kv)
        out = fresh.run(prompts[i], TOKENS, False)["out"]
        fresh.close()
        ok = out == outs[i]
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} request {i} ({len(prompts[i])} IDs) on a new engine: "
              f"{'same output IDs' if ok else f'{out} != {outs[i]}'}", flush=True)
    print("ok  " if not failures else "FAIL",
          f"{model.name}: {len(prompts)} requests, chunk {chunk}, {kv}, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
