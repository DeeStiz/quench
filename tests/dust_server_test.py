"""Run under qwen35_gpu_guard.sh with a Dust checkpoint and one test PNG."""
import base64
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from server_test import post

model, png = sys.argv[1:]
uri = "data:image/png;base64," + base64.b64encode(Path(png).read_bytes()).decode()
image = dict(type="image_url", image_url=dict(url=uri))
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
url = "http://127.0.0.1:" + port
# Exercise the ninth slot without loading a second model.
args = ["build/quench-server", model, "--capacity", "16384", "--port", port]
for i in range(8):
    args.extend(["--alt-model", f"alias{i}={model}"])
proc = subprocess.Popen(args)
try:
    for _ in range(240):
        assert proc.poll() is None, "Dust server exited"
        try:
            with urlopen(url + "/v1/models", timeout=3) as r:
                catalog = json.load(r)["data"]
            break
        except OSError:
            time.sleep(0.25)
    else:
        raise TimeoutError("Dust server did not start")
    assert len(catalog) == 9
    for entry in catalog:
        info = entry["quench"]
        assert info["architecture"] == "qwen3_5" and info["kv_cache"] == "bf16", info
        assert set(info["capabilities"]) == {"chat", "sampling", "prefix_reuse", "parking",
                                             "image_input", "copies", "structured_outputs"}, info
    for content in ["A simple cylindrical drinking glass.", [image]]:
        body = dict(messages=[dict(role="user", content=content)], max_tokens=64, temperature=0)
        status, raw = post(url + "/v1", body, timeout=90)
        assert status == 200, raw
        result = json.loads(raw)
        msg = result["choices"][0]["message"]
        print(result["usage"], repr(msg.get("content", "")[:140]), flush=True)
        assert not msg.get("reasoning_content")
        assert "sand3d" in msg["content"].lower(), msg
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
