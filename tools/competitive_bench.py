"""Compare two native builds and one reference on identical greedy prompts.

Prepare on the CPU. Run the sealed plan in one exclusive benchmark window.
Replay a completed record offline with 'report'. See docs/benchmarks.md.
"""
import argparse
import ctypes
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import llama_cpp_compare
import mlx_lm_compare
from adapter_bench import digest
from bench_prefill import sha
from competitive_report import order_for, report
from memory_probe import host_state

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/tokenizer.c"


def weights(model, competitor):
    """Keep large mapped files out of the file cache before timing."""
    suffix = ".gguf" if competitor == "llama" else ".safetensors"
    paths = sorted(model.glob("*" + suffix))
    # Quench gives native checkpoint selectors precedence over GGUF.
    selectors = {"model.safetensors.index.json", "consolidated.safetensors.index.json",
                 "quench_nemochonk.json"}
    if (suffix == ".gguf" and any(p.name in selectors or p.suffix == ".safetensors"
                                  for p in model.iterdir())) or (
            suffix != ".gguf" and any(model.glob("*.gguf"))):
        raise ValueError("use a checkpoint folder containing only one weight format")
    if not paths or (suffix == ".gguf" and len(paths) != 1):
        raise ValueError(f"expected one GGUF or MLX weights in {model}")
    index = model / "model.safetensors.index.json"
    if suffix == ".safetensors" and index.exists():
        expected = set(json.loads(index.read_text())["weight_map"].values())
        if expected != {p.name for p in paths}:
            raise ValueError("MLX shards disagree with index")
    result = {}
    for path in paths:
        st = path.stat()
        if not st.st_size:
            raise ValueError(f"empty checkpoint {path}")
        hf = model / ".cache/huggingface/download" / (path.name + ".metadata")
        result[path.name] = dict(size=st.st_size, inode=st.st_ino, mtime_ns=st.st_mtime_ns,
                                 ctime_ns=st.st_ctime_ns,
                                 hf_revision_etag=hf.read_text().splitlines()[:2] if hf.exists() else None)
    return result


def fingerprint(plan):
    model = Path(plan["model"])
    files = [SOURCE, Path(__file__), Path(mlx_lm_compare.__file__), Path(sys.executable)]
    files += [Path(__file__).with_name(name + ".py") for name in
              ("competitive_report", "llama_cpp_compare", "memory_probe", "adapter_bench", "bench_prefill")]
    files += [p for p in model.iterdir() if p.suffix in (".json", ".jinja", ".model")]
    executables = [Path(plan["candidate"]) / "chat_cli"]
    for name in ("candidate", "baseline"):
        folder = Path(plan[name])
        executables.append(folder / "quench-generate")
        files.append(folder / "stages.metallib")
    packages = {}
    if plan["competitor"] == "mlx":
        for name in ("mlx", "mlx-lm", "mlx-metal"):
            try:
                dist = metadata.distribution(name)
            except metadata.PackageNotFoundError:
                if name == "mlx-metal":
                    continue
                raise
            packages[name] = dist.version
            files += [dist.locate_file(p) for p in dist.files or ()
                      if p.suffix in (".py", ".so", ".dylib", ".metallib")]
    else:
        server = Path(plan["server"])
        executables.append(server)
        # A Homebrew llama.cpp can load a separately upgraded GGML keg.
        prefix = server.parent.parent
        roots = [server.parent, prefix / "lib", prefix / "libexec"]
        if prefix.parent.parent.name == "Cellar":
            ggml = prefix.parent.parent.parent / "opt/ggml"
            roots.extend([ggml / "lib", ggml / "libexec"])
        files += sorted({p.resolve() for root in roots for pattern in ("libllama*", "libggml*", "libmtmd*")
                         for p in root.glob(pattern) if p.suffix in (".dylib", ".so")})
    for exe in executables:
        if not exe.is_file() or not os.access(exe, os.X_OK):
            raise ValueError(f"missing executable {exe}")
    return dict(weights=weights(model, plan["competitor"]), packages=packages, python=sys.version,
                sha256={str(p): digest(p) for p in files + executables},
                os=subprocess.check_output(["sw_vers"], text=True),
                chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip())


def prepare(args):
    if args.rounds < 3 or args.prompt < 1 or args.tokens < 2 or not 0 <= args.max_slowdown < 1:
        raise ValueError("need >=3 rounds, positive prompt, >=2 tokens and a fractional limit in [0,1)")
    model = args.model.resolve(strict=True)
    if args.baseline.samefile(args.candidate):
        raise ValueError("select two different build directories")
    plan = dict(model=str(model), candidate=str(args.candidate.resolve()), baseline=str(args.baseline.resolve()),
                server=str(args.llama_server.resolve()) if args.llama_server else None,
                competitor="llama" if args.llama_server else "mlx", tokens=args.tokens, rounds=args.rounds,
                require_match=args.require_match, max_slowdown=args.max_slowdown)
    plan["inputs"] = fingerprint(plan)
    plan["local_sha256"] = {name: digest(model / name) for name, info in plan["inputs"]["weights"].items()
                            if not info["hf_revision_etag"]}
    ids = mlx_lm_compare.prompt(model, args.candidate / "chat_cli", args.prompt, SOURCE)
    if len(ids) != args.prompt or any(type(i) != int or i < 0 for i in ids):
        raise ValueError(f"could not render exactly {args.prompt} prompt IDs")
    plan.update(ids=ids, prompt_sha256=sha(ids))
    with args.plan.open("x") as f:
        json.dump(plan, f, indent=2)
    print(digest(args.plan))


def isolated():
    pid = os.getenv("BUILD_ROUTER_PID", "")
    if os.getenv("QUENCH_SLOT") != "exclusive" or not pid.isdecimal() or not int(pid):
        raise RuntimeError("use quench-build benchmark --consumers-paused --")
    os.kill(int(pid), 0)
    if subprocess.run(["pgrep", "-x", "quench-server"], stdout=subprocess.DEVNULL).returncode != 1:
        raise RuntimeError("cannot confirm that quench-server stopped")


def thermal():
    # NSProcessInfo.thermalState without opening a GPU device.
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ctypes.c_void_p
    lib.objc_getClass.argtypes, lib.objc_getClass.restype = [ctypes.c_char_p], ptr
    lib.sel_registerName.argtypes, lib.sel_registerName.restype = [ctypes.c_char_p], ptr
    send = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", lib))
    state = ctypes.CFUNCTYPE(ctypes.c_long, ptr, ptr)(("objc_msgSend", lib))
    info = send(lib.objc_getClass(b"NSProcessInfo"), lib.sel_registerName(b"processInfo"))
    if not info:
        raise RuntimeError("NSProcessInfo unavailable")
    return state(info, lib.sel_registerName(b"thermalState"))


def native_settings(result, prompt):
    if (result["prompt_ids"] != prompt or result["mtp"] is not None or
            result["kv_cache"] != "bf16" or result["prefill"] != "bf16" or
            result["chunk"] != min(2048, prompt) or not result["prefill_chunk_s"] or
            not all(math.isfinite(x) and x > 0 for x in result["prefill_chunk_s"])):
        raise ValueError("unexpected native configuration or prompt timing")


def launch(plan, engine, deadline):
    ids, tokens, model = plan["ids"], plan["tokens"], plan["model"]
    if engine == "llama":
        gguf = Path(model) / next(iter(plan["inputs"]["weights"]))
        return [llama_cpp_compare.measure(Path(plan["server"]), gguf, ids, tokens, deadline)]
    if engine == "mlx":
        cmd = [sys.executable, "-P", "-B", mlx_lm_compare.__file__, "--mlx-child", model]
        request = dict(ids=ids, tokens=tokens)
    else:
        folder = Path(plan[engine])
        cmd = [folder / "quench-generate", model, "--ids-stdin", "--tokens", str(tokens),
               "--repeat", "2", "--mtp", "0", "--chunk", "2048", "--no-autotune", "--kv-cache", "bf16",
               "--prefill", "bf16", "--metallib", folder / "stages.metallib"]
        request = ids
    # The tool measures the selected build's defaults without ambient tuning overrides.
    env = {k: v for k, v in os.environ.items() if not k.startswith("QUENCH_") or k == "QUENCH_SLOT"}
    raw = subprocess.check_output(cmd, input=json.dumps(request), text=True, env=env,
                                  timeout=deadline - time.monotonic())
    results = [json.loads(line) for line in raw.splitlines()]
    if len(results) != (1 if engine == "mlx" else 2):
        raise ValueError(f"{engine} returned {len(results)} results")
    return results


def measure(plan, engine, deadline):
    isolated()
    before, swaps = host_state()
    t0 = thermal()
    # A warm start disqualifies all three measurements. Give the host
    # time to cool inside the original budget, outside the timed region.
    while before == 1 and t0 == 1 and time.monotonic() < deadline:
        time.sleep(min(2, max(0, deadline - time.monotonic())))
        isolated()
        before, swaps = host_state()
        t0 = thermal()
    if before != 1 or t0 != 0 or time.monotonic() >= deadline:
        raise RuntimeError(f"cannot start {engine}, pressure {before}, thermal {t0}, check deadline")
    start = time.monotonic()
    results = launch(plan, engine, deadline)
    elapsed = time.monotonic() - start
    t1 = thermal()
    after, last = host_state()
    row = dict(engine=engine, prompt_sha256=plan["prompt_sha256"], process_s=elapsed,
               thermal=[t0, t1], pressure=[before, after], swapout_delta=last-swaps, result=results[-1])
    if len(results) == 2:
        row["cold_result"] = results[0]
    return row


def verdict(plan, rows):
    for row in rows:
        if row["engine"] in ("baseline", "candidate"):
            for key in ("cold_result", "result"):
                native_settings(row[key], len(plan["ids"]))
    result = report(plan, rows)
    print(json.dumps(result, indent=2, allow_nan=False))
    return {"passed": 0, "failed": 1, "insufficient": 2}[result["status"]]


def run(args):
    isolated()
    if not 0 < args.seconds <= 570:
        raise ValueError("allow 1 to 570 seconds, within the exclusive window")
    deadline = time.monotonic() + args.seconds
    raw = args.plan.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError("plan changed after preparation")
    plan = json.loads(raw)
    if fingerprint(plan) != plan["inputs"] or sha(plan["ids"]) != plan["prompt_sha256"]:
        raise ValueError("inputs changed after preparation")
    rows = []
    with args.output.open("x") as f:
        def record(value):
            print(json.dumps(value, allow_nan=False), file=f, flush=True)
        record(dict(plan=plan))
        for n in range(1, plan["rounds"] + 1):
            for order, engine in enumerate(order_for(n, plan["competitor"]), 1):
                row = dict(measure(plan, engine, deadline), round=n, order=order)
                record(row)
                rows.append(row)
        isolated()
        if fingerprint(plan) != plan["inputs"]:
            raise ValueError("inputs changed during benchmark")
        record({"complete": sha([plan, rows])})
    return verdict(plan, rows)


def replay(args):
    with args.output.open() as f:
        plan = json.loads(next(f))["plan"]
        rows = list(map(json.loads, f))
    if not rows or rows.pop() != {"complete": sha([plan, rows])}:
        raise ValueError("incomplete or changed benchmark")
    return verdict(plan, rows)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("plan", type=Path)
    prep.add_argument("model", type=Path)
    prep.add_argument("--baseline", required=True, type=Path)
    prep.add_argument("--candidate", default=ROOT / "build", type=Path)
    prep.add_argument("--llama-server", type=Path, help="use a single GGUF and llama.cpp instead of MLX")
    prep.add_argument("--rounds", type=int, default=4)
    prep.add_argument("--prompt", type=int, default=2048)
    prep.add_argument("--tokens", type=int, default=128)
    prep.add_argument("--max-slowdown", type=float, default=0.05)
    prep.add_argument("--require-match", action="store_true", help="also require exact competitor output")
    prep.set_defaults(action=prepare)
    live = commands.add_parser("run")
    live.add_argument("plan", type=Path)
    live.add_argument("output", type=Path)
    live.add_argument("--seconds", type=int, default=180)
    live.add_argument("--sha256", required=True, help="digest printed by prepare")
    live.set_defaults(action=run)
    offline = commands.add_parser("report")
    offline.add_argument("output", type=Path)
    offline.set_defaults(action=replay)
    args = parser.parse_args()
    return args.action(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"benchmark aborted: {error}")
