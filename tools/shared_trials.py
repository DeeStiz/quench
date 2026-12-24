"""Matched shared-engine trials. Prepare inputs with --prepare before the exclusive window."""
import ctypes as ct
import itertools
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time

from adapter_bench import host, identity

MODELS = ["Qwen3-0.6B-4bit", "Llama-3.2-1B-Instruct-4bit"]
LIBS = ["build/base.metallib", "build/stages.metallib", "build/metal273/stages.metallib"]
ROOT = Path("build/shared-input.json")
ISOLATE = os.getenv("QUENCH_TRIAL") == "isolate"
CONFIRM = ISOLATE or os.getenv("QUENCH_TRIAL") == "confirm"
TOKENS = 256 if CONFIRM else 128


def prepare():
    for name in LIBS + ["build/base-generate", "build/quench-generate", "build/stage_device.dylib"]:
        assert Path(name).stat().st_size
    cases = {}
    for model in MODELS + (["gemma-4-e2b-it-4bit"] if CONFIRM else []):
        path = Path.home() / "models" / model
        text = "".join(f"item {i:04d} quantity {7*i:05d}\n" for i in range(176))
        prompts = [text + "\nImplement an efficient parser in C. Include error checking.",
                   text + "\nRepeat the table exactly starting with item 0000. Output only the table."]
        payload = "".join(json.dumps(dict(messages=[dict(role="user", content=p)],
                                          enable_thinking=False)) + "\n" for p in prompts)
        out = subprocess.check_output(["build/chat_cli", str(path)], input=payload, text=True)
        ids = [json.loads(row)["ids"] for row in out.splitlines()]
        assert len(ids) == 2 and all(len(i) > 512 for i in ids)
        if CONFIRM:
            # Fixed IDs for an 8K stress test. Retain the task and generation suffix.
            ids.append((ids[0][32:544] * 16 + ids[0])[-8192:])
        cases[model] = dict(identity=identity(path), prompts=ids)
        print(model, list(map(len, ids)))
    ROOT.write_text(json.dumps(cases))


def attention(lib):
    # Exercise a tail, a reused prefix and both host packing widths.
    api = ct.CDLL("build/stage_device.dylib")
    api.stage_data.restype = ct.c_void_p
    api.stage_run.restype = ct.c_double
    result = []
    for rows, past, heads, kv in [(16, 0, 4, 1), (33, 17, 6, 2), (127, 257, 4, 2),
                                  (512, 0, 8, 2)]:
        assert api.stage_open(os.fsencode(lib)) >= 0
        rng = random.Random(rows)
        handles = []
        size = rows * heads * 64 * 2
        cache = (rows + past) * kv * 64 * 2
        for n in [size, cache, cache, size]:
            h = api.stage_buffer(n)
            assert h >= 0
            data = b"".join(struct.pack("<f", rng.uniform(-2, 2))[2:] for _ in range(n//2))
            ct.memmove(api.stage_data(h), data, n)
            handles.append(h)
        pack = 4 if heads % 4 == 0 else 1
        rc = api.stage_op(b"decoder_prefill_64", (ct.c_uint32 * 4)(*handles), 4,
                          (ct.c_uint32 * 16)(past, rows, heads, kv),
                          heads//pack, (rows+15)//16, 1, pack*32)
        assert rc >= 0 and api.stage_run() >= 0
        result.append(ct.string_at(api.stage_data(handles[-1]), size))
        api.stage_close()
    return result


def logits(lib, simds, shared):
    """Check every BF16 result for single, partial and full verify projections."""
    api = ct.CDLL("build/stage_device.dylib")
    api.stage_data.restype = ct.c_void_p
    api.stage_run.restype = ct.c_double
    outputs = []
    for rows in (1, 3, 8):
        assert api.stage_open(os.fsencode(lib)) >= 0
        k, n = 1024, 514
        rng = random.Random(rows)
        ids = []
        for data in (b"".join(struct.pack("<f", rng.uniform(-1, 1))[2:] for _ in range(k*rows)),
                     b"".join(struct.pack("<f", rng.uniform(1, 12)) for _ in range(k*rows//16)),
                     rng.randbytes(k*n//2), struct.pack("<H", 0x3c80)*(k*n//64),
                     struct.pack("<H", 0xbe00)*(k*n//64), bytes(n*rows*2)):
            h = api.stage_buffer(len(data))
            assert h >= 0
            ct.memmove(api.stage_data(h), data, len(data))
            ids.append(h)
        eps = struct.unpack("<I", struct.pack("<f", 1e-6))[0]
        params = ct.c_uint32 * 8
        handles = (ct.c_uint32 * 6)(*ids)
        if shared:
            assert api.stage_op(b"q35_step_inverse", (ct.c_uint32 * 1)(ids[1]), 1,
                                params(k, eps), 1, rows, 1, 32) == 0
        name = (b"q35_step_head_q4" if shared else b"q35_step_project_q4")
        name += b"_rows" if rows > 1 else b""
        width = simds * (4 if rows > 1 else 2)
        p = params(k, n, rows, 64, eps)
        assert api.stage_op(name, handles, 6, p, (n+width-1)//width, 1, 1, simds*32) == 0
        assert api.stage_run() >= 0
        out = ct.string_at(api.stage_data(ids[-1]), n*rows*2)
        assert any(out)
        outputs.append(out)
        api.stage_close()
    return outputs


def run():
    if os.getenv("QUENCH_SLOT") != "exclusive" or subprocess.call(
            ["pgrep", "-x", "quench-server"]) != 1:
        raise SystemExit("requires a stopped service and an exclusive slot")
    label = os.getenv("QUENCH_SERVICE_LABEL")
    if not label:
        raise SystemExit("set QUENCH_SERVICE_LABEL to the label of the server's LaunchAgent")
    for _ in range(20):
        job = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{label}"], capture_output=True)
        port = subprocess.run(["lsof", "-nP", "-iTCP:8090", "-sTCP:LISTEN"], capture_output=True)
        if job.returncode and port.returncode == 1 and subprocess.call(["pgrep", "-x", "quench-server"]) == 1:
            break
        print(job.returncode, port.stdout, flush=True)
        time.sleep(.25)
    else:
        raise SystemExit("production service still present")
    print("exclusive, no server process, port 8090 closed", flush=True)
    if any(k in os.environ for k in ("QUENCH_GRAPH_SHAPES", "QUENCH_HEAD_RMS",
                                     "QUENCH_PROJECT_SIMDS", "QUENCH_FUSE_KV", "QUENCH_COPY_COST")):
        raise SystemExit("unset experimental controls before testing")
    start = time.monotonic()
    cases = json.loads(ROOT.read_text())
    if set(cases) != set(MODELS + (["gemma-4-e2b-it-4bit"] if CONFIRM else [])):
        raise SystemExit("rerun --prepare in the same trial mode")
    with open(sys.argv[1], "x") as log:
        ref = logits(LIBS[0], 4, False)
        for simds, shared in itertools.product((2, 4, 8), (False, True)):
            if logits(LIBS[1], simds, shared) != ref:
                raise SystemExit(f"logit mismatch {simds=} {shared=}")
        print("six head variants match all reference logits", flush=True)
        a, b = attention(LIBS[0]), attention(LIBS[2])
        diffs = [sum(x != y for x, y in zip(i, j, strict=True)) for i, j in zip(a, b, strict=True)]
        print("attention different bytes", diffs, flush=True)
        print(json.dumps(dict(attention_diffs=diffs, inputs=cases)), file=log)
        passed = not any(diffs)
        for name in sorted(cases, key=lambda m: (not m.startswith("gemma"), m)) if ISOLATE else cases:
            case = cases[name]
            model = Path.home() / "models" / name
            work = dict(zip(("code", "copy"), case["prompts"][:2], strict=True))
            work["mixed"] = work["code"]
            if CONFIRM:
                work["long"] = case["prompts"][2]
                # Trace outside timing. A saved graph contains no prompt or output text.
                trace = subprocess.run(["build/quench-generate", str(model), "--ids-stdin",
                                        "--tokens", "8", "--mtp", "0"], check=True,
                                       input=json.dumps(work["code"]), text=True, capture_output=True,
                                       env=dict(os.environ, QUENCH_GRAPH_SHAPES="1"), timeout=30)
                print(name, "automatic KV", "decoder_kv_heads" in trace.stderr,
                      "RMS", "q35_step_inverse" in trace.stderr, flush=True)
                print(json.dumps(dict(model=name, shapes=[s for s in trace.stderr.splitlines()
                                                         if s.startswith("quench-shape")])),
                      file=log, flush=True)
            for workload, ids in work.items():
                reference = None
                variants = ["base", "2000"] + ["".join(x) for x in itertools.product(
                    "48", "01", "01", "01" if name.startswith("Llama") else "0")]
                if ISOLATE:
                    variants = ["base", "auto"]
                elif CONFIRM:
                    variants = ["base", "auto"]
                    if workload == "long" and name.startswith("Llama"):
                        variants.append("41011")
                    if workload == "mixed":
                        variants.append("backoff")
                elif os.getenv("QUENCH_TRIAL") == "fusion":
                    variants = ["base", "40000", "40001", "41001", "80001", "81001"]
                    if workload == "mixed":
                        variants = ["base", "40001", "40101", "41101", "81101"]
                    elif name.startswith("Llama"):
                        variants += ["40011", "81011"]
                elif workload == "mixed":
                    continue
                for r in range(4):
                    order = variants.copy()
                    if r >= 2:
                        random.Random(81).shuffle(order)
                    if r % 2:
                        order.reverse()
                    for variant in order:
                        left = 510 - (time.monotonic() - start)
                        if left < 10:
                            raise SystemExit("time budget")
                        base = variant == "base"
                        width, rms, cost, linear = "4000" if base or variant in ("auto", "backoff") else variant[:4]
                        exe = "build/base-generate" if base else "build/quench-generate"
                        lib = LIBS[0 if base else 1+int(linear)]
                        cmd = [exe, str(model), "--ids-stdin", "--tokens", str(TOKENS),
                               "--chunk", "1024", "--kv-cache", "bf16", "--metallib", lib,
                               "--copy-drafts", "1" if workload == "mixed" else "8"]
                        env = dict(os.environ, QUENCH_PROJECT_SIMDS=width,
                                   QUENCH_FUSE_KV=variant[4:] or "0",
                                   QUENCH_HEAD_RMS=rms, QUENCH_COPY_COST=cost)
                        if variant in ("auto", "backoff"):
                            for key in ("QUENCH_PROJECT_SIMDS", "QUENCH_FUSE_KV",
                                        "QUENCH_HEAD_RMS", "QUENCH_COPY_COST"):
                                env.pop(key, None)
                            if variant == "backoff":
                                env["QUENCH_COPY_COST"] = "2"
                        before = host()
                        t = time.monotonic()
                        out = subprocess.check_output(cmd, text=True, input=json.dumps(ids),
                                                      env=env, timeout=min(left, 25))
                        elapsed = time.monotonic() - t
                        obj = json.loads(out)
                        if reference is None:
                            reference = obj["generated_ids"]
                        match = obj["generated_ids"] == reference and len(reference) == TOKENS
                        passed &= match and obj["prompt_ids"] == len(ids)
                        print(json.dumps(dict(model=name, workload=workload, variant=variant,
                                              round=r, match=match, elapsed=elapsed, before=before,
                                              after=host(), result=obj)), file=log, flush=True)
                        print(name[:5], workload, r, variant, match, obj["first_id_s"],
                              obj["decode_tokens_s"], obj["thermal"], flush=True)


    if not passed:
        raise SystemExit("output mismatch")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: shared_trials.py --prepare | OUTPUT.jsonl")
    if sys.argv[1] == "--prepare":
        prepare()
    else:
        if not __debug__:
            raise SystemExit("run with assertions enabled")
        run()
