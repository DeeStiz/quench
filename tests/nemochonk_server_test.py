"""NemoChonk as an alternate LLM in a private quench-server, on the GPU.

    quench-build gpu --consumers-paused -- build/venv/bin/python -I tests/nemochonk_server_test.py \
        [--primary DIR] [--nemochonk DIR] [--tts DIR --tts-voice WAV]

Starts build/quench-server on a spare port with the primary Qwen4 checkpoint
and the converted NemoChonk folder as --alt-model (and, with --tts, a
Qwen3-TTS lane), then checks, at temperature 0 unless noted:
  - a chat completion, a streamed one, a two-turn conversation and a tool
    call round trip on NemoChonk, with reasoning and finish reasons;
  - an unrelated prompt starts cold (0 cached IDs), and the first request's
    prompt comes back from parking with every ID cached;
  - seeded sampling (temperature 0.7) gives the same reply on a cached retry;
  - with --tts: Qwen3-TTS answers beside the primary, the switch to NemoChonk
    unloads it, it answers 503 while NemoChonk is active and 200 again after
    switching back;
  - the LaunchAgent's global flags (--kv-cache nvfp4 among them) leave
    NemoChonk on BF16 KV;
  - switching back to the primary, and /health.
Prints time to first token and decode rates from the server's own log lines.
The live service must be stopped (quench-build gpu does that); logs go to
build/nemochonk-server/. Test tooling only.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from server_test import post, stream  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
HOME = Path.home()
NAME = "nemochonk"
COLOR = [{"type": "function", "function": {"name": "lookup_color",
          "description": "Look up the display color for an item by its integer ID.",
          "parameters": {"type": "object", "properties": {"item_id": {"type": "integer"}},
                         "required": ["item_id"]}}}]
failures = 0
LINE = re.compile(r"prompt (\d+) \(reused (\d+), \w+\) first token ([\d.]+) s, (\d+) tokens at ([\d.]+)/s")


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", name, "" if ok else str(detail)[:2000], flush=True)


def get(url, timeout=20):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--primary", default=str(HOME / ".quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"))
    ap.add_argument("--nemochonk", default=str(HOME / ".quench/models/NemoChonk-95B-A7B-KS33mg-quench"))
    ap.add_argument("--tts", help="a Qwen3-TTS checkpoint, to check its 503 beside NemoChonk")
    ap.add_argument("--tts-voice", default=str(HOME / ".quench/voices/default.wav"))
    a = ap.parse_args()
    out = REPO / "build" / "nemochonk-server"
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    args = [str(REPO / "build/quench-server"), a.primary, "--host", "127.0.0.1", "--port", str(port),
            "--model-name", "primary", "--alt-model", f"{NAME}={a.nemochonk}"]
    # The LaunchAgent's global flags, so the deploy arguments are what is tested.
    args += ["--kv-cache", "nvfp4", "--chunk", "2048", "--cache-tokenizers", "--early-prefix-mark",
             "--compact-opencode-tools"]
    if a.tts:
        args += ["--tts-model", f"qwen3-tts={a.tts}", "--tts-voice", a.tts_voice]
    log_path = out / f"server-{port}.log"
    log = log_path.open("w")
    proc = subprocess.Popen(args, cwd=REPO, stdout=log, stderr=log)
    t0 = time.time()
    try:
        for _ in range(1200):
            if proc.poll() is not None:
                raise SystemExit("quench-server exited:\n" + log_path.read_text())
            try:
                status, models = get(base + "/v1/models", 3)
                if status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.25)
        else:
            raise SystemExit("quench-server did not start")
        print(f"server up in {time.time() - t0:.1f} s (log {log_path})", flush=True)
        run(base, a, log_path)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()
    lines = [m.groups() for m in LINE.finditer(log_path.read_text())]
    print("server log (prompt, reused, first token s, tokens, decode tok/s):")
    for g in lines:
        print("  " + " ".join(g))
    print("nemochonk_server_test: " + ("all checks passed" if not failures else f"{failures} FAILED"))
    return 1 if failures else 0


def speech(v1):
    req = urllib.request.Request(v1 + "/audio/speech", data=json.dumps(
        {"model": "qwen3-tts", "input": "Hello there.", "response_format": "b64_json"}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.read()[:200]
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:600]


def run(base, a, log_path):
    v1 = base + "/v1"
    if a.tts:
        code, text = speech(v1)
        check("Qwen3-TTS beside the primary: 200", code == 200, (code, text))
    status, health = get(base + "/health")
    check("/health before", status == 200 and health.get("status") == "ok", health)
    _, models = get(v1 + "/models")
    entry = next((m for m in models["data"] if m["id"] == NAME), {})
    check("/v1/models lists NemoChonk (chat, tools, reuse)", {"chat", "tools", "prefix_reuse"} <= set(entry.get("quench", {}).get("capabilities", [])),
          entry)

    body = {"model": NAME, "temperature": 0, "reasoning_effort": "low", "max_tokens": 2048,
            "messages": [{"role": "user", "content": "Reply with exactly: pong"}]}
    t = time.time()
    status, text = post(v1, body, timeout=900)
    first_s = time.time() - t
    reply = json.loads(text) if status == 200 else {}
    c = reply.get("choices", [{}])[0]
    m = c.get("message", {})
    check(f"chat completion (switch + load + reply {first_s:.1f} s)",
          status == 200 and "pong" in (m.get("content") or "").lower() and c.get("finish_reason") == "stop"
          and reply.get("model") == NAME, text)
    if a.tts:
        check("the switch to NemoChonk unloaded Qwen3-TTS", "unloaded qwen3-tts for a GPU lane" in log_path.read_text())
    _, models = get(v1 + "/models")
    entry = next((m for m in models["data"] if m["id"] == NAME), {})
    check("NemoChonk loaded with BF16 KV despite the global --kv-cache nvfp4",
          entry.get("quench", {}).get("kv_cache") == "bf16", entry)
    print("  reasoning:", repr((m.get("reasoning_content") or "")[:200]), "content:", repr(m.get("content")), flush=True)

    reasoning, content, calls, finish, usage, ttft = stream(v1, dict(body, messages=[
        {"role": "user", "content": "What is 17 times 24? Answer with the number."}]))
    check(f"streamed (first delta {ttft:.2f} s, {usage and usage['completion_tokens']} tokens)",
          "408" in content and finish == "stop" and reasoning.strip() and not calls, (reasoning[-300:], content, finish))

    turn1 = [{"role": "system", "content": "You are terse."},
             {"role": "user", "content": "My favorite color is teal. Reply only: noted."}]
    status, text = post(v1, dict(body, messages=turn1), timeout=900)
    r1 = json.loads(text)["choices"][0]["message"] if status == 200 else {}
    turn2 = turn1 + [{"role": "assistant", "content": r1.get("content"), "reasoning_content": r1.get("reasoning_content")},
                     {"role": "user", "content": "What is my favorite color? One word."}]
    reasoning, content, calls, finish, usage, ttft2 = stream(v1, dict(body, messages=turn2))
    cached = (usage or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    check(f"two turns (turn 2 first delta {ttft2:.2f} s, reused {cached} IDs)",
          status == 200 and "teal" in content.lower() and finish == "stop"
          and 0 < cached < usage["prompt_tokens"], (r1, content, usage))

    msgs = [{"role": "user", "content": "Use lookup_color for item ID 17. After the tool replies, say only the color."}]
    tool_body = dict(body, tools=COLOR, messages=msgs)
    reasoning, content, calls, finish, _, _ = stream(v1, tool_body)
    ok = len(calls) == 1 and finish == "tool_calls" and calls[0]["function"]["name"] == "lookup_color"
    args = {}
    try:
        args = json.loads(calls[0]["function"]["arguments"]) if ok else {}
    except ValueError:
        ok = False
    check("tool call", ok and args == {"item_id": 17}, (content, calls, finish))
    if ok:
        call = calls[0]
        history = msgs + [{"role": "assistant", "content": content or None, "reasoning_content": reasoning,
                           "tool_calls": [{k: call[k] for k in ("id", "type", "function")}]},
                          {"role": "tool", "tool_call_id": call["id"], "content": "teal"}]
        status, text = post(v1, dict(tool_body, messages=history), timeout=900)
        c = json.loads(text)["choices"][0] if status == 200 else {}
        check("tool round trip -> teal", "teal" in ((c.get("message") or {}).get("content") or "").lower()
              and c.get("finish_reason") == "stop", text)

    # A prompt that leaves every held conversation inside its prompt.
    status, text = post(v1, dict(body, messages=[
        {"role": "user", "content": "Name one prime number between 10 and 20. Digits only."}]), timeout=900)
    u = json.loads(text).get("usage", {}) if status == 200 else {}
    check("unrelated prompt starts cold",
          status == 200 and u.get("prompt_tokens_details", {}).get("cached_tokens") == 0, u)

    # The seeded request renders the first request's prompt ("pong"), which
    # was parked when the next request shared nothing with it (--park
    # defaults to 8): it comes back from host memory, then is reused live.
    sampled = dict(body, temperature=0.7, top_p=0.95, seed=321)
    replies = []
    for retry in range(2):
        status, text = post(v1, sampled, timeout=900)
        data = json.loads(text) if status == 200 else {}
        u = data.get("usage", {})
        hit = u.get("prompt_tokens_details", {}).get("cached_tokens")
        check("seeded request reuses exactly its prompt" if retry
              else "seeded request restores the parked pong prompt",
              status == 200 and hit == u["prompt_tokens"], u)
        replies.append(data["choices"][0] if status == 200 else text)
    check("seeded sampling (t 0.7) repeats and answers", replies[0] == replies[1]
          and "pong" in ((replies[0].get("message") or {}).get("content") or "").lower(), replies)

    if a.tts:
        code, text = speech(v1)
        check("Qwen3-TTS beside NemoChonk: 503", code == 503, (code, text))
        print("  tts:", code, text[:300], flush=True)

    body_p = {"model": "primary", "temperature": 0, "enable_thinking": False, "max_tokens": 32,
              "messages": [{"role": "user", "content": "Reply with exactly: pong"}]}
    t = time.time()
    status, text = post(v1, body_p, timeout=900)
    c = json.loads(text)["choices"][0] if status == 200 else {}
    check(f"switch back to the primary ({time.time() - t:.1f} s)",
          status == 200 and "pong" in ((c.get("message") or {}).get("content") or "").lower(), text)
    if a.tts:
        code, text = speech(v1)
        check("Qwen3-TTS beside the primary again: 200", code == 200, (code, text))
    status, health = get(base + "/health")
    check("/health after", status == 200 and health.get("status") == "ok", health)


if __name__ == "__main__":
    sys.exit(main())
