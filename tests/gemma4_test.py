"""Isolated native, MLX-LM and HTTP checks for Gemma 4 Unified. Run from repo root."""
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer


if os.environ.get("QUENCH_SLOT") != "exclusive":
    sys.exit("requires quench-build gpu --consumers-paused in a drained window")
model = Path(sys.argv[1]).resolve()
stops = [1, 106, 50]
question = "What is 2+2? Reply with only the number."
tok = Tokenizer.from_file(str(model / "tokenizer.json"))


def prompt(text):
    return tok.encode("<bos><|turn>user\n" + text +
                      "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
                      add_special_tokens=False).ids


cases = [prompt(question), prompt("What is the capital of France? Just the city name."),
         prompt("Copy these words exactly: red green blue orange pink yellow"),
         prompt(" oak" * 1160 + "\n" + question)]


def reference(output):
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from importlib.metadata import version
    print("reference", version("mlx-lm"), mx.__version__, flush=True)
    net, _ = load_model(model)
    rows = {}
    for i, ids in enumerate(cases):
        cache = net.make_cache()
        x = mx.array([ids])
        out = []
        for j in range(8):
            logits = net(x, cache=cache)[0, -1]
            if not j:
                rows[str(i)] = np.array(logits.astype(mx.float32))
            token = mx.argmax(logits).item()
            out.append(token)
            if token in stops:
                break
            x = mx.array([[token]])
        rows[f"ids{i}"] = out
        print("MLX", len(ids), out, tok.decode(out), flush=True)
    np.savez(output, **rows)


def native():
    opts = dict(model=str(model), metallib="build/stages.metallib", capacity=1536, chunk=128)
    req = dict(ids=cases[0], max_tokens=8, stops=stops)
    commands = [dict(open=dict(opts, kv_cache="nvfp4")), dict(open=opts)]
    for ids in cases:
        commands.extend([dict(req, ids=ids, max_tokens=1, logits=True),
                         dict(req, ids=ids)])
    sample = dict(req, sampling=dict(temperature=1, top_p=.95, top_k=64, seed=17))
    commands += [dict(req, ids=cases[-1], splits=[1023, 1025, 1129]),
                 dict(req, fixed=True, max_tokens=32), dict(req, stop_after=1),
                 dict(req, ids=[262144]), dict(req, max_tokens=1536),
                 sample, sample, dict(req, reuse=True),
                 dict(req, sampling=dict(temperature=1, top_p=1, top_k=1)), dict(close=True)]
    proc = sp.run(["build/stream_cli"], input="".join(json.dumps(c) + "\n" for c in commands),
                  text=True, stdout=sp.PIPE, timeout=180, check=True)
    results = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(results) == len(commands) and results[:2] == [{"opened": False}, {"opened": True}], results[:2]
    rows, predictions = [], []
    for i, ids in enumerate(cases):
        first, full = results[2+i*2:4+i*2]
        assert "error" not in first, first
        print("native", len(ids), full, tok.decode(full.get("out", [])), flush=True)
        assert first["out"] == full["out"][:1]
        predictions.append(full["out"])
        words = np.frombuffer(bytes.fromhex(first["logits"]), dtype=">u2")
        rows.append((words.astype(np.uint32) << 16).view(np.float32))
    split, fixed, cancel, invalid, capacity, a, b, retry, top, closed = results[-10:]
    assert split["out"] == predictions[-1], split
    assert len(predictions[2]) >= 6, predictions[2]
    assert len(fixed["out"]) == 32 and fixed["out"][:len(predictions[0])] == predictions[0]
    assert cancel["out"] == predictions[0][:1]
    assert "error" in invalid and "error" in capacity
    assert a["out"] == b["out"] and top["out"] == retry["out"] == predictions[0]
    assert retry["reused"] == retry["proposed"] == 0 and closed["closed"]
    cli = json.loads(sp.check_output(
        ["build/quench-generate", str(model), "--tokens", "32", "--ids", *map(str, cases[0])],
        timeout=45))
    assert cli["mtp_depth"] == 0 and cli["generated_ids"] == fixed["out"]
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        config = json.loads((model / "config.json").read_text())
        config["text_config"]["sliding_window"] = 4096
        (Path(tmp) / "config.json").write_text(json.dumps(config))
        bad = sp.run(["build/quench-generate", tmp, "--ids", "2"], capture_output=True,
                     text=True, timeout=10)
        assert bad.returncode and "expected Gemma 4 Unified" in bad.stderr, bad
    return rows, predictions


def http():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    server = sp.Popen(["build/quench-server", str(model), "--host", "127.0.0.1", "--port",
                       str(port), "--capacity", "2048", "--strict-model"])
    try:
        for _ in range(300):
            assert server.poll() is None, server.returncode
            try:
                with urlopen(base + "/v1/models", timeout=5) as response:
                    info = json.load(response)["data"][0]
                break
            except URLError:
                time.sleep(.1)
        else:
            raise RuntimeError("server did not start")
        print(info, flush=True)
        assert info["id"] == model.name and info["quench"]["kv_cache"] == "bf16"
        assert info["quench"]["capabilities"] == ["chat", "sampling"]

        def request(**extras):
            body = dict(model=model.name, messages=[dict(role="user", content=question)],
                        temperature=0, max_tokens=8)
            body.update(extras)
            return urlopen(base + "/v1/chat/completions", json.dumps(body).encode(), timeout=30)

        with request() as response:
            choice = json.load(response)["choices"][0]
            assert choice["finish_reason"] == "stop" and choice["message"]["content"].strip() == "4", choice
        with request(stream=True) as response:
            events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
            assert events[-1] == b"[DONE]"
            pieces = [json.loads(line)["choices"][0]["delta"] for line in events[:-1]]
            assert "".join(p.get("content", "") for p in pieces).strip() == "4", pieces
        with request(enable_thinking=True, max_tokens=24) as response:
            message = json.load(response)["choices"][0]["message"]
            assert message.get("reasoning_content") and "<|channel>" not in message["reasoning_content"], message
        for params in [dict(tools=[{"type": "function", "function": {"name": "test"}}]),
                       dict(messages=[dict(role="user", content=[dict(type="image_url")])])]:
            try:
                with request(**params):
                    raise AssertionError("unsupported feature accepted")
            except HTTPError as e:
                assert e.code == 400, e.code
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except sp.TimeoutExpired:
            server.kill()
            server.wait()


if len(sys.argv) == 3:
    reference(sys.argv[2])
else:
    rows, generated = native()
    with tempfile.TemporaryDirectory(dir="build") as d:
        output = Path(d) / "reference.npz"
        sp.run([sys.executable, __file__, str(model), output], timeout=180, check=True)
        with np.load(output) as data:
            for i, row in enumerate(rows):
                ref = data[str(i)]
                cosine = row @ ref / (np.linalg.norm(row) * np.linalg.norm(ref))
                print("prompt", i, "cosine", cosine, "max error", abs(row-ref).max(), flush=True)
                assert cosine > .99 and generated[i] == data[f"ids{i}"].tolist()
    http()
    print("Gemma 4 native generation, MLX-LM parity fixtures and HTTP checks passed")
