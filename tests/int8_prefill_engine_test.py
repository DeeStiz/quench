"""Force every prompt-precision fallback on a real Muse Glimmer checkpoint (GPU).

    python tests/int8_prefill_engine_test.py MODEL [--build build]

Needs an M5 or newer on macOS 27 or later and an exclusive GPU window. Each case
simulates an older GPU or macOS, asks for a precision and checks the one the
engine reports. A fallback must give the BF16 run's IDs. The server must name
the precision in its log and in /v1/models, and the reason for a fallback.
quench hardware must report the same choices.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OLD_GPU, OLD_MACOS = {"QUENCH_GPU_FAMILY": "9"}, {"QUENCH_MACOS": "26.2"}
# environment, --prefill (None: the option left out), precision used
CASES = [({}, None, "bf16"), ({}, "bf16", "bf16"), ({}, "auto", "int8"), ({}, "int8", "int8"),
         (OLD_GPU, "auto", "bf16"), (OLD_GPU, "int8", "bf16"),
         (OLD_MACOS, "auto", "bf16"), (OLD_MACOS, "int8", "int8")]


def generate(build, model, ids, env, choice):
    command = [build / "quench-generate", model, "--ids-stdin", "--tokens", "8", "--chunk", "2048"]
    run = subprocess.run(command + (["--prefill", choice] if choice else []), text=True, check=True,
                         input=json.dumps(ids), stdout=subprocess.PIPE, env=dict(os.environ, **env))
    return json.loads(run.stdout)


def serve(build, model, port, env, choice, expected):
    base = f"http://127.0.0.1:{port}/v1"
    command = [build / "quench-server", model, "--metallib", build / "stages.metallib", "--port",
               str(port), "--capacity", "16384", "--prefill", choice]
    with tempfile.TemporaryFile("w+") as log:
        server = subprocess.Popen(command, stderr=log, env=dict(os.environ, **env))
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise SystemExit("the server stopped while starting")
                try:
                    with urlopen(base + "/models", timeout=2) as r:
                        models = json.load(r)["data"]
                    break
                except OSError:
                    time.sleep(0.2)
            entry, = [m for m in models if m["quench"].get("active")]
            assert entry["quench"]["prefill"] == expected, entry["quench"]
            text = "Item 7 is a red kite. " + "Item 8 is a plain grey stone. " * 500
            body = dict(model=entry["id"], reasoning_effort="low", max_tokens=3000, seed=7, messages=[
                dict(role="user", content=text + "What is item 7? Answer in three words.")])
            request = Request(base + "/chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=300) as r:
                reply = json.load(r)
            assert "red kite" in reply["choices"][0]["message"]["content"].lower(), reply
        finally:
            server.terminate()
            server.wait(timeout=60)
        log.seek(0)
        lines = [x.strip() for x in log if "serving " in x or "prompts run in BF16" in x]
        print("server:", *(x[:200] for x in lines), sep="\n  ")
        assert f"prefill {expected}" in lines[-1], lines
        assert len(lines) == (1 if expected == choice else 2), lines
        return lines[0]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--port", type=int, default=18199)
    a = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("run in a Quench GPU window")
    for env, auto, why in (({}, "int8", "an M5"), (OLD_GPU, "bf16", "start with the M5"),
                           (OLD_MACOS, "bf16", "not been tested on this macOS")):
        report = json.loads(subprocess.run([a.build / "quench", "hardware"], text=True, check=True,
                                           stdout=subprocess.PIPE, env=dict(os.environ, **env)).stdout)
        assert report["prefill"]["auto"] == auto and why in report["prefill"]["auto_reason"], report
    text = (ROOT / "docs/hardware.md").read_text() * 4
    ids = json.loads(subprocess.run([a.build / "tokenizer_cli", a.model], text=True, check=True,
                                    input=json.dumps({"text": text, "special": False}) + "\n",
                                    stdout=subprocess.PIPE).stdout)[:3000]
    assert len(ids) == 3000
    plain = {}
    for env, choice, expected in CASES:
        r = generate(a.build, a.model, ids, env, choice)
        name = f"{env or 'this Mac'}, --prefill {choice}"
        assert r["prefill"] == expected, (name, r["prefill"])
        gpu = env.get("QUENCH_GPU_FAMILY")
        if expected == "bf16":
            if gpu and gpu not in plain:
                plain[gpu] = generate(a.build, a.model, ids, env, "bf16")["generated_ids"]
            assert plain.setdefault(gpu, r["generated_ids"]) == r["generated_ids"], name
        print(f"{name}: {r['prefill']}, first ID {r['first_id_s']:.3f} s")
    serve(a.build, a.model, a.port, {}, "int8", "int8")
    assert "start with the M5" in serve(a.build, a.model, a.port, OLD_GPU, "int8", "bf16")
    assert "not been tested on this macOS" in serve(a.build, a.model, a.port, OLD_MACOS, "auto", "bf16")
    print("every fallback held")


if __name__ == "__main__":
    main()
