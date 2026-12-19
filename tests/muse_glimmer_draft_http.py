"""Compare xhigh SSE tools and answers across plain and assisted Glimmer registrations."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.request import urlopen

from adapter_switch_test import load
from server_test import stream


def conversation(base, model):
    tool = dict(type="function", function=dict(
        name="inventory", description="Check stock for a product by its code.",
        parameters=dict(type="object", properties={"code": {"type": "string"}},
                        required=["code"], additionalProperties=False)))
    messages = [
        dict(role="system", content="Use inventory to check stock. Never guess the quantity."),
        dict(role="user", content="How many of product AX are in stock? Check and reply with the number."),
    ]
    body = dict(model=model, messages=messages, tools=[tool], temperature=1.0, top_p=0.95,
                top_k=64, seed=20261219, reasoning_effort="xhigh", max_tokens=512)
    results = []
    for expected in ("tool_calls", "stop"):
        reason, text, calls, finish, usage, first = stream(base, body)
        assert first is not None and finish == expected, (model, finish, expected)
        assert usage["completion_tokens"] > 0
        functions = [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                     for c in calls]
        results.append((reason, text, functions, finish, usage["prompt_tokens"],
                        usage["completion_tokens"],
                        usage["completion_tokens_details"]["reasoning_tokens"]))
        if expected == "tool_calls":
            assert functions == [("inventory", {"code": "AX"})], functions
            call = {k: v for k, v in calls[0].items() if k != "index"}
            messages.extend([
                dict(role="assistant", content=text, reasoning_content=reason, tool_calls=[call]),
                dict(role="tool", tool_call_id=call["id"], content='{"quantity":17}'),
            ])
        else:
            assert not calls and "17" in text, (functions, text)
    assert any(row[0] and row[-1] for row in results)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("assistant", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--port", type=int, default=18198)
    args = p.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        p.error("requires an exclusive GPU window")
    cmd = [args.build / "quench-server", args.model, "--model-name", "plain",
           "--metallib", args.build / "stages.metallib", "--port", str(args.port),
           "--strict-model", "--kv-cache", "bf16", "--capacity", "8192", "--chunk", "256",
           "--alt-model", f"assisted={args.model}", "--alt-dflash", f"assisted={args.assistant}",
           "--dflash-max-rows", "assisted=5"]
    base = f"http://127.0.0.1:{args.port}/v1"
    with tempfile.TemporaryFile(mode="w+") as log:
        server = subprocess.Popen(cmd, stderr=log)
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError("server exited during startup")
                try:
                    with urlopen(base + "/models", timeout=2):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise TimeoutError("loading Glimmer")
            results = []
            for name, mode, limit in (("plain", "plain", None), ("assisted", "dflash2", 5)):
                result, _ = load(base, {"model": name})
                info = result["model"]["quench"]
                assert info["draft_mode"] == mode and info["kv_cache"] == "bf16", info
                assert info.get("dflash_max_rows") == limit, info
                results.append(conversation(base, name))
            assert results[0] == results[1], "xhigh stream or usage changed"
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.seek(0)
            output = log.read()
            print(output[-2000:], flush=True)
    counts = [(int(hit), int(total)) for hit, total in re.findall(r"drafts (\d+)/(\d+)", output)]
    assert len(counts) == 4 and counts[:2] == [(0, 0)] * 2 and sum(h for h, _ in counts) > 0, counts
    print("Glimmer plain and DFlash-2 xhigh SSE, tool round trip and usage matched")


if __name__ == "__main__":
    main()
