"""What strangers can do to a running quench-server, with no model and no GPU.

    make server-security-http-test
    python3.15 tests/server_security_http_test.py build/quench-server-stub build/planted_lane.dylib

Web pages of other sites, clients without the key, clients that say nothing,
model output that is not UTF-8 and a downloaded folder that brings libraries.
"""
import contextlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import server_queue_http_test as base
from server_queue_http_test import Server, chat, check, events, read_all, stream_text, write_model

PAGE, STRANGER = "http://localhost:3000", "https://evil.example"


def ask(server, method, path, body=b"", timeout=10, **headers):
    """Sends one request and returns (status, header lines, body, seconds)."""
    start = time.monotonic()
    fields = {"Host": f"localhost:{server.port}", "Content_Length": len(body), **headers}
    head = "".join(f"{k.replace('_', '-')}: {v}\r\n" for k, v in fields.items() if v is not None)
    with contextlib.closing(socket.create_connection(("127.0.0.1", server.port), timeout=timeout)) as sock:
        sock.sendall(f"{method} {path} HTTP/1.1\r\n{head}\r\n".encode() + body)
        try:
            reply = read_all(sock, timeout)
        except (TimeoutError, ConnectionResetError) as error:
            return type(error).__name__, [], b"", time.monotonic() - start
    head, _, rest = reply.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    return int(lines[0].split()[1]), lines[1:], rest, time.monotonic() - start


def cors(lines):
    return [line for line in lines if line.lower().startswith("access-control-allow-origin")]


def code(body):
    return json.loads(body)["error"].get("code")


def web_pages(binary, model):
    question = json.dumps(chat("hi", 3)).encode()
    everywhere = [("GET", "/health", b""), ("GET", "/v1/models", b""), ("GET", "/v1/quench/queue", b""),
                  ("POST", "/v1/chat/completions", question), ("POST", "/v1/messages", question),
                  ("OPTIONS", "/v1/chat/completions", b"")]
    with Server(binary, model) as server:
        # Tools send no Origin. Nothing changes for them.
        for host in f"localhost:{server.port}", f"127.0.0.1:{server.port}", f"[::1]:{server.port}", "localhost", None:
            status, lines, body, _ = ask(server, "POST", "/v1/chat/completions", question, Host=host)
            check(f"a tool that asks for {host}", status == 200 and not cors(lines)
                  and json.loads(body)["choices"][0]["message"]["content"] == "abc", (status, lines, body))
        served = server.queue()["served"]
        for method, path, body in everywhere:
            for origin in STRANGER, "null", PAGE, f"http://localhost:{server.port}.evil.example":
                status, lines, reply, _ = ask(server, method, path, body, Origin=origin)
                check(f"{method} {path} from the page {origin}", status == 403 and not cors(lines),
                      (status, lines, reply))
            for host in "evil.example", f"evil.example:{server.port}", f"127.0.0.1.evil.example:{server.port}":
                status, lines, reply, _ = ask(server, method, path, body, Host=host)
                check(f"{method} {path} addressed to {host}", status == 403 and not cors(lines),
                      (status, lines, reply))
        status, _, reply, _ = ask(server, "GET", "/v1/models", Origin=STRANGER)
        check("the refusal names the option", code(reply) == "origin_not_allowed" and b"--allow-origin" in reply, reply)
        status, _, reply, _ = ask(server, "GET", "/v1/models", Host="evil.example")
        check("so does the one for a host name", code(reply) == "host_not_allowed" and b"--allow-origin" in reply,
              reply)
        status, _, reply, _ = ask(server, "POST", "/v1/messages", question, Origin=STRANGER)
        check("Anthropic clients read their own error type",
              json.loads(reply)["error"]["type"] == "permission_error", reply)
        check("and the log", "--allow-origin" in server.log(), server.log())
        check("no refused question was generated", server.queue()["served"] == served, server.queue())

    with Server(binary, model, "--allow-origin", PAGE, "--allow-origin", "https://chat.example") as server:
        want = [f"Access-Control-Allow-Origin: {PAGE}"]
        for method, path, body in everywhere:
            status, lines, reply, _ = ask(server, method, path, body, Origin=PAGE)
            check(f"{method} {path} from an allowed page",
                  status == (204 if method == "OPTIONS" else 200) and cors(lines) == want and "Vary: Origin" in lines,
                  (status, lines, reply))
        status, lines, reply, _ = ask(server, "POST", "/v1/chat/completions",
                                      json.dumps(chat("hi", 3, stream=True)).encode(), Origin=PAGE)
        check("a stream to an allowed page", status == 200 and cors(lines) == want
              and stream_text(events(reply)[0]) == "abc", (status, lines, reply))
        status, lines, _, _ = ask(server, "GET", "/v1/models", Host="chat.example", Origin="https://chat.example")
        check("a page behind a proxy", status == 200 and cors(lines) == ["Access-Control-Allow-Origin: "
                                                                        "https://chat.example"], (status, lines))
        status, lines, _, _ = ask(server, "GET", "/v1/models", Origin=STRANGER)
        check("other pages stay refused", status == 403 and not cors(lines), (status, lines))
    for bad in "*", "null", "localhost:3000", f"{PAGE}/":
        out = subprocess.run([binary, str(model), "--allow-origin", bad], capture_output=True, text=True, timeout=30)
        check(f"--allow-origin {bad} is no origin", out.returncode == 2 and "--allow-origin" in out.stderr,
              (out.returncode, out.stderr))


def without_the_key(binary, model):
    with Server(binary, model, "--api-key", "right") as server:
        right, wrong = "Bearer right", "Bearer wrong"
        for key in None, wrong:
            status, _, reply, seconds = ask(server, "POST", "/v1/chat/completions", Content_Length=100_000_000,
                                            Authorization=key)
            check(f"key {key}: refused before the body", status == 401 and seconds < 5, (status, reply, seconds))
            status, _, reply, seconds = ask(server, "POST", "/v1/chat/completions", Content_Length=100_000_000,
                                            Authorization=key, Expect="100-continue")
            check(f"key {key}: not told to send the body", status == 401 and seconds < 5, (status, reply, seconds))
        status, _, reply, _ = ask(server, "POST", "/v1/chat/completions", b" " * (4 << 20), Authorization=wrong)
        check("a client that sends it anyway still reads why", status == 401 and code(reply) == "invalid_api_key",
              (status, reply))
        question = json.dumps(chat("hi", 3)).encode()
        status, _, reply, _ = ask(server, "POST", "/v1/chat/completions", question, Authorization=right,
                                  Expect="100-continue")
        check("the right key is told to go on", status == 100 and b"HTTP/1.1 200 OK\r\n" in reply, (status, reply))
        status, _, _, _ = ask(server, "GET", "/health")
        check("health needs no key", status == 200, status)


def silent_clients(binary, model):
    part = b"POST %s HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\n{"
    for kind, sent in {"silent clients": (b"", part % b"/v1/chat/completions"),
                       "answered clients that owe a body": (part % b"/health",)}.items():
        with Server(binary, model, "--queue-depth", "1", token_ms=5) as server, contextlib.ExitStack() as silent:
            holder = server.hold()
            for i in range(100):  # more than the server has threads
                sock = silent.enter_context(contextlib.closing(
                    socket.create_connection(("127.0.0.1", server.port), timeout=10)))
                sock.sendall(sent[i % len(sent)])
            for path in "/health", "/v1/models", "/v1/quench/queue":
                status, _, _, seconds = ask(server, "GET", path, timeout=20)
                check(f"{path} beside 100 {kind}", status == 200 and seconds < 1, (status, seconds))
            check("the reply being written goes on", server.queue()["running"], server.queue())
            server.release(holder)
            status, _, body, _ = ask(server, "POST", "/v1/chat/completions", json.dumps(chat("hi", 3)).encode(),
                                     timeout=20)
            check("a question beside them", status == 200, (status, body))


def broken_output(binary, model, tmp):
    # A surrogate, an overlong form and a code point past U+10FFFF, one byte
    # per token, then <|im_end|>.
    bad = b"a\xed\xa0\x80b\xe0\x80\x80c\xf4\x90\x80\x80d"
    script = tmp / "script"
    script.write_text((",".join(map(str, bad)) + ",258\n") * 3)
    os.environ["QUENCH_STUB_SCRIPT"] = str(script)
    try:
        with Server(binary, model) as server:
            want = bad.decode(errors="replace")
            status, _, reply, _ = ask(server, "POST", "/v1/chat/completions",
                                      json.dumps(chat("hi", 50, stream=True)).encode())
            check("a stream of invalid UTF-8", status == 200 and stream_text(events(reply)[0]) == want
                  and reply.endswith(b"data: [DONE]\n\n"), (status, reply))
            time.sleep(0.2)
            check("the server is still there", server.proc.poll() is None, server.log()[-2000:])
            if server.proc.poll() is None:
                status, _, reply, _ = ask(server, "POST", "/v1/chat/completions", json.dumps(chat("hi", 50)).encode())
                check("the same in one piece", status == 200
                      and json.loads(reply)["choices"][0]["message"]["content"] == want, (status, reply))
                status, _, reply, _ = ask(server, "POST", "/v1/messages", json.dumps(chat("hi", 50)).encode())
                check("and for Anthropic clients", status == 200 and json.loads(reply)["content"][0]["text"] == want,
                      (status, reply))
    finally:
        del os.environ["QUENCH_STUB_SCRIPT"]


def downloaded_folder(binary, model, planted, tmp):
    """The server is installed in one folder and started inside another."""
    install, here = tmp / "install", tmp / "downloaded"
    (here / "build").mkdir(parents=True)
    install.mkdir()
    server = shutil.copy(binary, install / "quench-server")
    for name, flag in (("quench_image_lane.dylib", "--image-model"), ("quench_voice_lane.dylib", "--tts-model")):
        for place in here / "build", here:
            shutil.copy(planted, place / name)
        # An unusable library ends the start, or disables its lane.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        proc = subprocess.Popen([server, str(model), "--port", str(port), flag, f"planted={model}"], cwd=here,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        log = ""
        for line in proc.stderr:
            log += line
            if "serving " in line:
                proc.kill()
        proc.wait()
        check(f"{name} of the current folder is not loaded", "planted code ran" not in log
              and f"cannot load {name}" in log, log)


def main():
    binary, planted = (str(Path(arg).resolve()) for arg in sys.argv[1:3])
    Path("build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="build", prefix="security-http-") as folder:
        tmp = Path(folder).resolve()
        model = tmp / "stub-model"
        model.mkdir()
        write_model(model)
        web_pages(binary, model)
        without_the_key(binary, model)
        silent_clients(binary, model)
        broken_output(binary, model, tmp)
        downloaded_folder(binary, model, planted, tmp)
    if base.failures:
        raise SystemExit(f"{base.failures} check(s) failed")
    print("server security over HTTP: passed")


if __name__ == "__main__":
    main()
