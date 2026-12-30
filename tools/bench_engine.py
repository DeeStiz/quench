"""Compare build/quench-generate with pinned oMLX in alternating fresh processes.

Each pair runs both engines on the same prompt IDs, in alternating order. The oMLX arm runs
tools/mtp_reference.py under --omlx-python (the Python inside the oMLX 0.8.6rc1 app, so its
compiled kernels load). Rows with invalid memory or non-nominal thermal samples
are retained, but their pairs do not contribute to timing medians.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

from memory_probe import footprint_ok, host_state, limit_bytes, wait_for_idle_memory
from prompt_chunks import prompt_chunks

ROOT = Path(__file__).resolve().parents[1]
MEMORY_EXCLUSIONS = ("invalid measurement window", "host memory did not settle")


def read_ids(path):
    return [int(t) for t in path.read_text().replace("[", " ").replace("]", " ").replace(",", " ").split()]


def run(command, log, ids, env=None, *, native=False):
    # The reference has its own MemoryProbe. The CLI reports a peak footprint
    # and thermal endpoints, but no host pressure or swap counters.
    with log.open("x") as out, tempfile.TemporaryFile(dir=log.parent) as prompt:
        prompt.write(json.dumps(ids).encode())
        prompt.seek(0)
        if native:
            wait_for_idle_memory()
            limit = limit_bytes()
            level, initial = host_state()
            normal = level == 1
        with subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT,
                              stdin=prompt, env=env) as proc:
            while True:
                try:
                    proc.wait(timeout=0.5 if native else None)
                    break
                except subprocess.TimeoutExpired:
                    normal &= host_state()[0] == 1
    if proc.returncode:
        raise RuntimeError(f"exit {proc.returncode}, see {log}")
    row = json.loads(log.read_text().splitlines()[-1])
    if native:
        level, swaps = host_state()
        normal &= level == 1
        row.update(normal_pressure=normal, host_swapout_delta=swaps - initial, footprint_limit_bytes=limit,
                   memory_window_valid=normal and swaps == initial and footprint_ok(row["peak_process_bytes"], limit))
    return row


def arm(engine, ids, mode, a, log):
    depth = a.depth if mode == "mtp" else 0
    common = ["--ids-stdin", "--tokens", str(a.tokens), "--chunk", str(a.chunk), "--mtp", str(depth)]
    if engine == "quench":
        command = [str(ROOT / "build/quench-generate"), str(a.model), *common,
                   "--omlx-prefill-schedule", "--no-autotune", "--kv-cache", "bf16"]
        if depth:
            command.extend(a.quench_mtp_flags.split())
        return run(command, log, ids, native=True)
    env = dict(os.environ, PYTHONPATH=a.omlx_pythonpath)
    command = [a.omlx_python, "-u", str(ROOT / "tools/mtp_reference.py"), str(a.model), *common, *a.omlx_flags.split()]
    return run(command, log, ids, env)


def validate(engine, row, ids, widths, depth, chunk, tokens):
    if engine == "quench":
        matched = (row["prompt_ids"] == len(ids) and row["chunk"] == min(chunk, len(ids))
                   and row["prefill_chunks"] == len(widths))
    else:
        matched = row["input_ids"] == ids and row["chunk"] == chunk and row["prefill_rows"] == widths
    if not matched or row["mtp_depth"] != depth:
        raise ValueError(f"{engine}: unexpected prefill schedule or MTP depth")
    if len(row["generated_ids"]) != tokens:
        raise ValueError(f"{engine}: incomplete or excess output IDs")
    row["eligible"] = (row.get("thermal") == [0, 0] and row.get("normal_pressure") is True
                       and row.get("host_swapout_delta") == 0 and row.get("memory_window_valid") is True
                       and footprint_ok(row["peak_process_bytes"], row.get("footprint_limit_bytes")))


def summarize(rows):
    eligible = [all(r["eligible"] for r in pair) for pair in zip(*rows.values(), strict=True)]
    line = dict(pair_eligible=eligible)
    for engine, runs in rows.items():
        kept = [r for ok, r in zip(eligible, runs) if ok]
        rates = [r["decode_tokens_s"] for r in kept if r["decode_tokens_s"] is not None]
        line[engine] = dict(
            decode_tokens_s=median(rates) if rates else None,
            first_id_s=median(r["first_id_s"] for r in kept) if kept else None,
            footprint_limit_bytes=[r.get("footprint_limit_bytes") for r in runs],
            peak_gib=max(r["peak_process_bytes"] for r in runs) / 2**30,
            runs=[round(r["decode_tokens_s"], 1) if r["decode_tokens_s"] is not None else None for r in runs],
            eligible=[r["eligible"] for r in runs],
            thermal=[r["thermal"] for r in runs],
            normal_pressure=[r["normal_pressure"] for r in runs],
            host_swapout_delta=[r["host_swapout_delta"] for r in runs],
            distinct_outputs=len({tuple(r["generated_ids"]) for r in runs}))
    if len(rows) == 2:
        differences = []
        for q, o in zip(rows["quench"], rows["omlx"], strict=True):
            pair = zip(q["generated_ids"], o["generated_ids"], strict=True)
            differences.append(next((i for i, (x, y) in enumerate(pair) if x != y), None))
        line["first_differences"] = differences
        line["first_difference"] = min((i for i in differences if i is not None), default=None)
    return line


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
    if min(a.pairs, a.tokens, a.chunk) < 1 or a.retries < 0:
        p.error("pairs, tokens and chunk must be positive, retries nonnegative")
    for values in (a.engines, a.mode, [path.stem for path in a.prompt]):
        if len(values) != len(set(values)):
            p.error("engines, modes and prompt stems must be unique")
    reserved = {"--kv-cache", "--ids", "--ids-stdin", "--chunk", "--tokens", "--mtp"}
    if reserved.intersection(a.quench_mtp_flags.split()):
        p.error("MTP extras cannot override the fixed comparison settings")
    a.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for prompt in a.prompt:
        ids = read_ids(prompt)
        if not ids or any(not 0 <= t < 248320 for t in ids):
            p.error(f"expected valid Qwen4 IDs in {prompt}")
        widths = [len(group) for group in prompt_chunks(ids, a.chunk, reserve_last=True)]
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
                        except RuntimeError as exc:
                            # The reference's memory guard stops a run under host memory pressure.
                            detail = str(exc) + log.read_text()
                            if attempt == a.retries or not any(m in detail for m in MEMORY_EXCLUSIONS):
                                raise
                            time.sleep(30)
                    validate(engine, r, ids, widths, a.depth if mode == "mtp" else 0, a.chunk, a.tokens)
                    rows[engine].append(r)
            line = dict(prompt=prompt.stem, ids=len(ids), mode=mode, tokens=a.tokens, chunk=a.chunk,
                        prefill_rows=widths, **summarize(rows))
            summary.append(line)
            print(json.dumps(line), flush=True)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
