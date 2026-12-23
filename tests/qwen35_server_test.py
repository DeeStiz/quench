"""Probe plain Qwen3.5 chat using a synthetic fixture or a plain checkpoint."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from server_test import post


def vision_tower(checkpoint):
    """Whether the checkpoint ships a vision config and tower tensors.

    A compatible tower adds image_input (docs/server.md#image-input); a
    text-only export, or a fixture, does not."""
    config = json.loads((checkpoint / "config.json").read_text())
    if "vision_config" not in config or config.get("language_model_only"):
        return False
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        names = json.loads(index.read_text())["weight_map"]
    else:
        with open(checkpoint / "model.safetensors", "rb") as f:
            names = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    return any(".visual." in n or n.startswith(("visual.", "vision_tower.")) for n in names)


def check(base, checkpoint):
    with urlopen(base + "/models", timeout=5) as response:
        info = json.load(response)["data"][0]["quench"]
    assert info["architecture"] == "qwen3_5" and info["kv_cache"] == "bf16", info
    caps = set(info["capabilities"])
    # image_input needs a tower the connector accepts; the engine reuses and
    # parks conversations on every plain checkpoint, and copies drafts.
    assert caps - {"image_input"} == {"chat", "tools", "sampling", "prefix_reuse", "parking",
                                      "copies", "nvfp4", "repetition_penalty"}, info
    assert info["kv_cache"] == "bf16", info  # NVFP4 KV is opt-in
    assert "image_input" not in caps or vision_tower(checkpoint), info
    assert info["draft_mode"] == "copy", info
    body = dict(messages=[dict(role="user", content="Say hello")], max_tokens=5, temperature=0)
    for request in (body, dict(body, enable_thinking=True, stream=True),
                    dict(body, seed=123, temperature=0.7)):
        status, raw = post(base, request, timeout=10)
        assert status == 200, raw
        if request.get("stream"):
            assert "[DONE]" in raw, raw
        else:
            assert json.loads(raw)["usage"]["completion_tokens"] > 0, raw
    if "--trained" in sys.argv:
        question = "What is 2 + 2? Reply with the number only."
        status, raw = post(base, dict(body, messages=[dict(role="user", content=question)],
                                      max_tokens=16), timeout=20)
        assert status == 200, raw
        reply = json.loads(raw)["choices"][0]["message"]["content"]
        print("Qwen3.5 arithmetic reply", repr(reply))
        assert reply and "4" in reply, raw
        # The next turn resumes the conversation (at least its first prompt).
        turn = [dict(role="user", content=question), dict(role="assistant", content=reply),
                dict(role="user", content="And 3 + 3? Reply with the number only.")]
        status, raw = post(base, dict(body, messages=turn, max_tokens=16), timeout=20)
        assert status == 200, raw
        usage = json.loads(raw)["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        print("Qwen3.5 second turn", usage)
        assert 0 < cached < usage["prompt_tokens"], raw
    assert post(base, dict(body, tools=[{"type": "function"}]))[0] == 400


def run(root, fixture, tokenizer):
    # Allow a synthetic fixture to borrow a compatible tokenizer.
    files = ["config.json"]
    index = fixture / "model.safetensors.index.json"
    if index.is_file():
        files.append(index.name)
        files.extend(sorted(set(json.loads(index.read_text())["weight_map"].values())))
    else:
        files.append("model.safetensors")
    if (fixture / "loopres_adapter").is_dir():
        files.append("loopres_adapter")
    for name in files:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("invalid checkpoint file name")
        (root / name).symlink_to((fixture / name).resolve())
    (root / "tokenizer.json").symlink_to((tokenizer / "tokenizer.json").resolve())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url = "http://127.0.0.1:" + port
    proc = subprocess.Popen(["build/quench-server", root, "--model-name", "q35",
                             "--capacity", "512", "--port", port])
    try:
        for _ in range(120):
            assert proc.poll() is None, "Qwen3.5 server exited"
            try:
                urlopen(url + "/health", timeout=2).close()
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError("Qwen3.5 server did not start")
        check(url + "/v1", fixture)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


with tempfile.TemporaryDirectory(dir="build") as tmp:
    run(Path(tmp), Path(sys.argv[1]), Path(sys.argv[2]))
