"""Matched native Qwen4 comparison. Run only under quench-build benchmark."""
import argparse
import hashlib
import json
import os
import socket
import statistics
import struct
import subprocess as sp
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

import adapter_bench
import reasoning_bench
import memory_probe

MODELS = ("abliterated-oQ4", "oQ4h", "oQ3h")
ROOT = Path.home() / "models"
DRAFT = ROOT / "Qwen4-35B-A3B-Dflash2"
COMMON = ["--no-autotune", "--chunk", "2048", "--kv-cache", "bf16"]
DF = ["--dflash", str(DRAFT), "--dflash-max-rows", "6"]


def model(key):
    return ROOT / f"Qwen4-35B-A3B-{key}-mtp"


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def prepare(directory):
    directory.mkdir(exist_ok=False)
    inputs = adapter_bench.prompts(model(MODELS[0]))
    metadata = {}
    for name in (*MODELS, "draft"):
        path = DRAFT if name == "draft" else model(name)
        if path != DRAFT:
            assert adapter_bench.prompts(path) == inputs, name
        meta = adapter_bench.identity(path)
        metadata[name] = dict(files=meta, sha256=hashlib.sha256(
            json.dumps(meta, sort_keys=True).encode()).hexdigest())
        print(name, metadata[name]["sha256"], flush=True)
    (directory/"manifest.json").write_text(json.dumps(dict(models=metadata, inputs=inputs)))


def host():
    level, swaps = memory_probe.host_state()
    return dict(pressure=level, swapouts=swaps, footprint_limit_bytes=memory_probe.limit_bytes(),
                **adapter_bench.host())


def fixed(directory, rounds):
    memory_probe.wait_for_idle_memory()
    data = json.loads((directory/"manifest.json").read_text())
    modes = {
        "plain": ["--mtp", "0"],
        "dflash2": DF + ["--copy-drafts", "8"],
        "experimental_batch": ["--mtp", "2", "--experimental-batch-verify",
                               "--experimental-draft-vocab", "32768", "--copy-drafts", "8"],
    }
    exe = "build/quench-generate"
    controls = {}
    speeds = {}
    ok = True
    with (directory/"fixed.jsonl").open("x") as out:
        print(json.dumps(dict(binary=adapter_bench.digest(Path(exe)),
                              metal=adapter_bench.digest(Path("build/stages.metallib")),
                              power=sp.check_output(["pmset","-g","batt"],text=True))), file=out)
        for task in ("code", "reason"):
            ids = data["inputs"][task]
            schedule = ["plain"] + ["dflash2"] * rounds + ["experimental_batch"]
            for r, mode in enumerate(schedule):
                start_index = r % len(MODELS)
                order = MODELS[start_index:] + MODELS[:start_index]
                for name in order:
                    cmd = [exe, str(model(name)), *COMMON, *modes[mode],
                           "--tokens", "128", "--ids-stdin"]
                    before = host()
                    start = time.monotonic()
                    res = json.loads(sp.check_output(cmd, text=True, input=json.dumps(ids), timeout=180))
                    wall = time.monotonic()-start
                    after = host()
                    got = res["generated_ids"]
                    assert len(got) == 128 and len(ids) == res["prompt_ids"]
                    assert (res["mtp"] or {}).get("verifier", "plain") == mode
                    ref = controls.setdefault((task,name), got)
                    diff = next((j for j in range(len(got)) if got[j] != ref[j]), None)
                    ok &= diff is None
                    print(json.dumps(dict(task=task, model=name, mode=mode, round=r, cmd=cmd,
                          prompt_hash=digest(ids), output_hash=digest(got), result=res,
                          before=before, after=after, wall=wall, first_difference=diff)),
                          file=out, flush=True)
                    speed = res["decode_tokens_s"]
                    if (before["pressure"] == after["pressure"] == 1 and
                            before["swapouts"] == after["swapouts"] and
                            not any(res["thermal"]) and
                            memory_probe.footprint_ok(res["peak_process_bytes"], before["footprint_limit_bytes"])):
                        speeds.setdefault((task, name, mode), []).append(speed)
                    else:
                        print("check host conditions for entire round", task, r, name, flush=True)
                    print(task,r,name,mode,speed,"diff",diff,res["thermal"],flush=True)
                    time.sleep(1)
    if ok and sum(map(len, speeds.values())) == 2 * len(MODELS) * (rounds + 2):
        for key, values in speeds.items():
            print(*key, statistics.median(values))
    return ok


def lookup_prompt():
    lines = [f"Depot {j:04d} has {(j*73+19)%10000:04d} units." for j in range(384)]
    return "\n".join(lines) + "\nHow many units does depot 0105 have? Return only the integer."


def tasks(directory):
    # Separate fresh servers, identical DFlash settings. Never execute model output.
    with (directory/"server.json").open("x") as info:
        json.dump(dict(binary=adapter_bench.digest(Path("build/quench-server")),
                       metal=adapter_bench.digest(Path("build/stages.metallib"))), info)
    for name in MODELS:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        path = model(name)
        base = f"http://127.0.0.1:{port}/v1"
        with (directory/f"{name}.log").open("x") as log, (directory/f"{name}.jsonl").open("x") as out:
            server = sp.Popen(["build/quench-server", path, "--port", str(port),
                               "--strict-model", "--capacity", "131072", "--park-gib", "2",
                               *COMMON, *DF], env=dict(os.environ, QUENCH_PROFILE_DRAFT="1"),
                              stdout=log, stderr=log)
            try:
                for _ in range(400):
                    assert server.poll() is None, name
                    try:
                        with urlopen(base+"/models",timeout=2) as res:
                            entry, = json.load(res)["data"]
                        break
                    except URLError:
                        time.sleep(.2)
                else:
                    raise RuntimeError("server timeout")
                assert entry["id"] == path.name and entry["quench"]["dflash_max_rows"] == 6
                for effort, limit in (("none", 256), ("low", 4096)):
                    for task in [*reasoning_bench.CASES, "tool", *reasoning_bench.CODE]:
                        before = memory_probe.host_state()
                        row = reasoning_bench.trial(base, path.name, task, 117, effort, 0, limit, True)
                        row.update(effort=effort, before=before, after=memory_probe.host_state())
                        print(name, effort, task, row["passed"], row["tokens"], flush=True)
                        print(json.dumps(row), file=out, flush=True)
                # Trigger the full index, a second chunk and a nontrivial exact retry.
                question = lookup_prompt()
                req = dict(model=path.name, messages=[dict(role="user", content=question)],
                           temperature=0, enable_thinking=False, max_tokens=24)
                for attempt in range(2):
                    before = memory_probe.host_state()
                    started = time.monotonic()
                    with urlopen(Request(base+"/chat/completions",data=json.dumps(req).encode(),
                                         headers={"Content-Type":"application/json"}),timeout=240) as res:
                        reply = json.load(res)
                    seconds = time.monotonic() - started
                    answer = reply["choices"][0]["message"]["content"]
                    cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
                    count = reply["usage"]["prompt_tokens"]
                    assert count > 2048
                    passed = answer.strip() == str((105*73+19)%10000)
                    print(name,"lookup",count,cached,answer,passed,flush=True)
                    row = dict(case="lookup", passed=passed, response=reply, seconds=seconds,
                               before=before, after=memory_probe.host_state())
                    print(json.dumps(row), file=out, flush=True)
                    if attempt:
                        assert answer == first and cached == count
                    first = answer
            finally:
                server.terminate()
                try:
                    server.wait(timeout=8)
                except sp.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","fixed","tasks"))
    parser.add_argument("directory",type=Path)
    parser.add_argument("--rounds",type=int,default=3)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to keep verification enabled")
    if args.action == "prepare":
        prepare(args.directory)
    elif args.action == "fixed":
        if args.rounds < 1 or not fixed(args.directory,args.rounds):
            raise SystemExit("check recorded output mismatches")
    else:
        tasks(args.directory)
