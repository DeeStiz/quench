"""Compare two native stream_cli builds with the same greedy prompts and settings.

Use --dry-run before booking the GPU. Each run starts a new process. The JSONL
records full output IDs, hashes of final score rows and untimed host evidence.
Input is a JSON object mapping case names to nonempty lists of token IDs.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import signal
from pathlib import Path
import subprocess
import tempfile
import time

from adapter_bench import digest
from competitive_bench import weights
from memory_probe import MemoryProbe, isolated, thermal
from reasoning_bench import process_sample


def pins(model, builds):
    result = dict(weights=weights(model, "llama" if any(model.glob("*.gguf")) else "mlx"),
                  settings={p.name: digest(p) for p in model.glob("*.json")})
    for label, root in builds.items():
        library = root / "stages.metallib"
        # stage_device resolves symlinks before looking for a peer library.
        peers = library.resolve().parent
        if peers.name in ("metal41", "metal273"):
            peers = peers.parent
        files = [root / "stream_cli", library, *peers.glob("stages-*.metallib")]
        result[label] = {p.name: digest(p) for p in files}
    if result["before"] == result["after"]:
        raise ValueError("identical executables and libraries")
    return result


def requests(cases, capacity, tokens):
    if not 2 <= tokens < capacity <= 1048576:
        raise ValueError("invalid output length or context capacity")
    if not isinstance(cases, dict) or not cases:
        raise ValueError("expected a nonempty object of named ID arrays")
    result = {}
    for key, ids in cases.items():
        if (not key or not isinstance(ids, list) or not ids or len(ids) + tokens > capacity
                or not all(type(i) is int and 0 <= i < 2**32 for i in ids)):
            raise ValueError(f"bad IDs or capacity exceeded for {key}")
        result[key] = dict(ids=ids, max_tokens=tokens, reuse=False, measure=True, logits=True)
    return result


def exchange(proc, request):
    proc.stdin.write(json.dumps(request).encode() + b"\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("stream_cli closed the pipe")
    reply = json.loads(line)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply


def check(result, n):
    out = result["out"]
    if (not isinstance(out, list) or len(out) != n or result["generated"] != n
            or not result.get("logits") or len(result["logits"]) % 4
            or not all(type(i) is int and 0 <= i < len(result["logits"]) // 4 for i in out)
            or result["reused"] or result.get("proposed") or result.get("accepted")
            or result.get("paused")
            or not all(c in "0123456789abcdefABCDEF" for c in result["logits"])
            or any(not math.isfinite(result[k]) or result[k] <= 0
                   for k in ("first_id_s", "decode_s", "peak_bytes", "metal_bytes"))):
        raise ValueError("unexpected prompt reuse, token count, score row or timing")
    result["logits"] = hashlib.sha256(bytes.fromhex(result["logits"])).hexdigest()
    return result


def score_rows(path, result):
    """Hash the BF16 rows in order. Keep the log small and timing separate."""
    vocab = len(result["logits"]) // 4
    if not vocab or path.stat().st_size != 2 * vocab * len(result["out"]):
        raise ValueError("incomplete score trace")
    rows = []
    with path.open("rb") as scores:
        for token in result["out"]:
            data = scores.read(2 * vocab)
            if len(data) != 2 * vocab or not 0 <= token < vocab:
                raise ValueError("invalid score trace or emitted ID")
            rows.append(hashlib.sha256(data).hexdigest())
    return rows


def measure(proc, request, directory):
    if directory is None:
        result = exchange(proc, request)
    else:
        with tempfile.TemporaryDirectory(dir=directory) as folder:
            path = Path(folder).resolve() / "scores"
            result = exchange(proc, request | {"dump": str(path)})
            result["score_rows"] = score_rows(path, result)
    return check(result, request["max_tokens"])


def cases_by_name(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate case name")
    return result


def hardware():
    def read(*args):
        return subprocess.check_output(args, text=True).strip()

    return dict(chip=read("sysctl", "-n", "machdep.cpu.brand_string"),
                memory=int(read("sysctl", "-n", "hw.memsize")),
                macos=read("sw_vers", "-productVersion"), build=read("sw_vers", "-buildVersion"))


def io_sample(pid):
    # Darwin rusage_info_v6, including the 16-byte UUID, as in process_sample.
    data = (ctypes.c_uint64 * 64)()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if lib.proc_pid_rusage(pid, 6, ctypes.byref(data)):
        raise OSError(ctypes.get_errno(), f"cannot measure stream_cli PID {pid}")
    return data[18], data[19], data[7]


def on_ac():
    return "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True)


def launch(root, config, cases, home, trace_dir):
    isolated()
    env = {k: v for k, v in os.environ.items() if k == "QUENCH_SLOT"
           or not k.startswith(("QUENCH_", "MTL_", "STREAM_CLI_"))}
    env["HOME"] = str(Path(home).resolve())
    if thermal() or not on_ac():
        raise RuntimeError("expected nominal temperature and AC power")
    begin = thermal()
    start = time.monotonic()
    with subprocess.Popen([root / "stream_cli"], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            with MemoryProbe(lambda: process_sample(proc.pid)[0]) as probe:
                opened = exchange(proc, {"open": dict(config, metallib=str(root / "stages.metallib"))})
                if not opened.get("opened"):
                    raise RuntimeError("cannot open model")
                startup = time.monotonic() - start
                rows = {}
                for name, request in cases.items():
                    probe.check()
                    read, written, _ = io_sample(proc.pid)
                    row = measure(proc, request, trace_dir)
                    after, end, wired = io_sample(proc.pid)
                    row.update(disk_read_bytes=after - read, disk_write_bytes=end - written,
                               process_wired_bytes=wired)
                    rows[name] = row
            if not exchange(proc, {"close": True}).get("closed"):
                raise RuntimeError("cannot close engine")
            proc.stdin.close()
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            if proc.returncode:
                raise RuntimeError(f"stream_cli exited {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()
    wall = time.monotonic() - start
    host = probe.report()
    peak = max(probe.peak, *(row["peak_bytes"] for row in rows.values()))
    end = thermal()
    clean = (host["memory_window_valid"] and peak <= host["footprint_limit_bytes"]
             and begin == end == 0 and on_ac() and all(r["thermal"] == [0, 0] for r in rows.values()))
    return dict(results=rows, prefill=opened["prefill"], process_s=wall, startup_s=startup,
                cpu_s=usage.ru_utime + usage.ru_stime, peak_bytes=peak,
                thermal=[begin, end], clean=clean, **host)


def parity(reference, trial):
    if reference["prefill"] != trial["prefill"] or reference["results"].keys() != trial["results"].keys():
        raise ValueError("different settings or missing cases")
    return {k: [field for field in ("out", "logits", "score_rows")
                if ref.get(field) != trial["results"][k].get(field)]
            for k, ref in reference["results"].items()}


def stop(*_):
    raise TimeoutError("incomplete comparison, GPU window ended")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("before", type=Path, help="directory with stream_cli and its Metal libraries")
    p.add_argument("ids", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--after", type=Path, default=Path("build"))
    p.add_argument("--capacity", type=int, required=True)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--kv-cache", choices=["bf16", "q8", "k8v4", "nvfp4"], default="bf16")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--expert-gib", type=float, default=0)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--trace-scores", action="store_true",
                   help="check the scores behind every output ID in a separate, untimed run")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if (min(args.rounds, args.tokens) < 2 or not 1 <= args.chunk <= 2048
            or not 0 <= args.expert_gib < 16384):
        p.error("need >=2 alternating rounds, >=2 tokens, chunk 1..2048 and a valid expert budget")
    data = args.ids.read_bytes()
    cases = requests(json.loads(data, object_pairs_hook=cases_by_name), args.capacity, args.tokens)
    model = args.model.resolve()
    builds = dict(before=args.before.resolve(), after=args.after.resolve())
    config = dict(model=str(model), capacity=args.capacity, chunk=args.chunk, plain=True,
                  kv_cache=args.kv_cache, expert_gib=args.expert_gib)
    identity = pins(model, builds)
    meta = dict(hardware=hardware(), mode="score_parity" if args.trace_scores else "timing",
                config=config, tokens=args.tokens, rounds=args.rounds, pins=identity,
                inputs=hashlib.sha256(data).hexdigest(),
                lengths={k: len(v["ids"]) for k, v in cases.items()})
    if args.dry_run:
        print(json.dumps(meta))
        return
    isolated()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(535)
    reference = None
    failed = False
    with (tempfile.TemporaryDirectory(dir=args.output.parent) as home,
          args.output.open("x") as output):
        print(json.dumps(meta), file=output, flush=True)
        for r in range(args.rounds):
            for arm in reversed(builds) if r % 2 else builds:
                if pins(model, builds) != identity:
                    raise RuntimeError("build or model changed")
                sample = launch(builds[arm], config, cases, home, home if args.trace_scores else None)
                if reference is None:
                    reference = sample
                diff = parity(reference, sample)
                print(json.dumps(dict(round=r, arm=arm, diff=diff, **sample)), file=output, flush=True)
                print(r, arm, "clean" if sample["clean"] else "invalid", diff, flush=True)
                failed |= not sample["clean"] or any(diff.values())
    signal.alarm(0)
    if pins(model, builds) != identity or failed:
        raise SystemExit("reject this comparison, see the JSONL for details")


if __name__ == "__main__":
    main()
