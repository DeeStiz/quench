"""Compare build/quench-generate with pinned oMLX in alternating fresh processes.

Each pair runs both engines on the same prompt IDs, in alternating order. The oMLX arm runs
tools/mtp_reference.py under --omlx-python (the Python inside the oMLX 0.8.6rc1 app, so its
compiled kernels load). An arm stopped by the reference's memory guard is retried. Rows with a thermal state above nominal or new swap are kept but marked.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MEMORY_EXCLUSIONS = ("invalid measurement window", "host memory did not settle")


def read_ids(path):
    return [int(t) for t in path.read_text().replace("[", " ").replace("]", " ").replace(",", " ").split()]


def run(command, log, env=None):
    with log.open("x") as out:
        proc = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    if proc.returncode:
        raise RuntimeError(f"exit {proc.returncode}, see {log}")
    return json.loads(log.read_text().splitlines()[-1])


def arm(engine, ids, mode, a, log):
    depth = a.depth if mode == "mtp" else 0
    if engine == "quench":
        command = [str(ROOT / "build/quench-generate"), str(a.model), "--ids", *map(str, ids),
                   "--tokens", str(a.tokens), "--chunk", str(a.chunk)]
        command += ["--mtp", str(depth), *(a.quench_mtp_flags.split() if depth else ())]
        return run(command, log)
    env = dict(os.environ, PYTHONPATH=a.omlx_pythonpath)
    command = [a.omlx_python, "-u", str(ROOT / "tools/mtp_reference.py"), str(a.model), "--ids", *map(str, ids),
               "--tokens", str(a.tokens), "--chunk", str(a.chunk), "--mtp", str(depth), *a.omlx_flags.split()]
    return run(command, log, env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prompt", type=Path, nargs="+", required=True, help="files of prompt IDs")
    p.add_argument("--mode", choices=("plain", "mtp"), nargs="+", default=["plain", "mtp"])
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--retries", type=int, default=2, help="repeat an arm stopped by the memory guard")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--quench-mtp-flags", default="--experimental-batch-verify --experimental-draft-vocab 32768 --copy-drafts")
    p.add_argument("--omlx-python", required=True)
    p.add_argument("--omlx-flags", default="", help="extra tools/mtp_reference.py flags, such as --no-context-copy")
    p.add_argument("--omlx-pythonpath", required=True)
    p.add_argument("--engines", nargs="+", choices=("quench", "omlx"), default=["quench", "omlx"])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for prompt in a.prompt:
        ids = read_ids(prompt)
        for mode in a.mode:
            rows = {e: [] for e in a.engines}
            for pair in range(a.pairs):
                order = a.engines if pair % 2 == 0 else a.engines[::-1]
                for engine in order:
                    for attempt in range(a.retries + 1):
                        log = a.output / f"{prompt.stem}-{mode}-{pair + 1}-{engine}-{attempt + 1}.log"
                        try:
                            r = arm(engine, ids, mode, a, log)
                            break
                        except RuntimeError:
                            # The reference's memory guard stops a run under host memory pressure.
                            if attempt == a.retries or not any(m in log.read_text() for m in MEMORY_EXCLUSIONS):
                                raise
                            time.sleep(30)
                    r["eligible"] = r.get("thermal", [0, 0]) == [0, 0] and r.get("swapout_delta", 0) == 0
                    rows[engine].append(r)
            line = dict(prompt=prompt.stem, ids=len(ids), mode=mode, tokens=a.tokens, chunk=a.chunk)
            for engine, rs in rows.items():
                line[engine] = dict(
                    decode_tokens_s=median(r["decode_tokens_s"] for r in rs),
                    first_id_s=median(r["first_id_s"] for r in rs),
                    peak_gib=max(r["peak_process_bytes"] for r in rs) / 2**30,
                    runs=[round(r["decode_tokens_s"], 1) for r in rs],
                    eligible=[r["eligible"] for r in rs],
                    distinct_outputs=len({tuple(r["generated_ids"]) for r in rs}))
            if len(rows) == 2:
                q, o = rows["quench"][0]["generated_ids"], rows["omlx"][0]["generated_ids"]
                line["first_difference"] = next((i for i, (x, y) in enumerate(zip(q, o)) if x != y), None)
            summary.append(line)
            print(json.dumps(line), flush=True)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
