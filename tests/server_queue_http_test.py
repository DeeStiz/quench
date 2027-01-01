"""quench-server's generation queue through the real HTTP path, with no model
and no GPU.

    make server-queue-http-test
    python3.15 tests/server_queue_http_test.py build/quench-server-stub

build/quench-server-stub is src/server_main.c over a scripted engine
(tests/server_stub_engine.c). The checkpoint here is a config.json and a
256-byte ByteLevel tokenizer written to a temporary folder.
"""
import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
         r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
STREAM_HEAD = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
               b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n")
failures = 0
overhead = 0  # prompt IDs around the user's text, measured on the first reply


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", name, "" if ok else detail, flush=True)


def write_model(root, kind="qwen3_5_text"):
    """A text checkpoint with no weights. Every byte is a token."""
    plain = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    names, extra = {}, 0
    for byte in range(256):
        if byte in plain:
            names[chr(byte)] = byte
        else:
            names[chr(256 + extra)] = byte
            extra += 1
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    if kind == "muse_glimmer_text":
        specials = ["<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>",
                    "<|eot|>", "<|eom|>"]
    tokenizer = {
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}]},
        "model": {"type": "BPE", "vocab": names, "merges": []},
        "added_tokens": [{"id": 256 + i, "content": text, "special": True, "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": False}
                         for i, text in enumerate(specials)],
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    (root / "config.json").write_text(json.dumps({"model_type": kind}))


class Server:
    def __init__(self, binary, model, *flags, token_ms=20, log_dir=None, capacity=8192, **env):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.records = False
        self.log_path = Path(log_dir or model.parent, f"server-{self.port}.log")
        self.log_file = self.log_path.open("w")
        if token_ms is not None:
            env.setdefault("QUENCH_OTHER_APPS_GIB", "0")
            env["QUENCH_STUB_TOKEN_MS"] = str(token_ms)
        self.proc = subprocess.Popen(
            [binary, str(model), "--host", "127.0.0.1", "--port", str(self.port),
             "--model-name", "stub", "--keep-warm", "0", "--capacity", str(capacity), *flags],
            stdout=self.log_file, stderr=self.log_file,
            env={**os.environ, **env})
        deadline = time.monotonic() + 60
        while "serving " not in self.log():
            if self.proc.poll() is not None or time.monotonic() > deadline:
                self.__exit__()
                raise SystemExit("the server did not start:\n" + self.log())
            time.sleep(0.02)
        self.records = "--record" in flags and "--api-key" not in flags

    def log(self):
        return self.log_path.read_text(errors="replace")

    def __enter__(self):
        return self

    def __exit__(self, kind=None, *_):
        # A reply leaves before its turn is recorded.
        if not kind and self.records and self.proc.poll() is None:
            self.until("the last turn's record", lambda q: not q["running"])
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.log_file.close()

    # ---- plain requests ----------------------------------------------------
    def get(self, path, timeout=10):
        start = time.monotonic()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            return response.status, json.loads(response.read()), time.monotonic() - start
        finally:
            conn.close()

    def post(self, path, body, agent="tool-a", timeout=60):
        """Returns (status, headers, parsed body, seconds)."""
        start = time.monotonic()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("POST", path, json.dumps(body),
                         {"Content-Type": "application/json", "User-Agent": agent})
            response = conn.getresponse()
            return (response.status, dict(response.getheaders()), json.loads(response.read()),
                    time.monotonic() - start)
        finally:
            conn.close()

    def queue(self):
        return self.get("/v1/quench/queue")[1]

    def until(self, what, test, seconds=20):
        deadline = time.monotonic() + seconds
        while True:
            state = self.queue()
            if test(state):
                return state
            if time.monotonic() > deadline:
                raise SystemExit(f"timed out waiting for {what}: {state}\n{self.log()}")
            time.sleep(0.01)

    # ---- raw sockets, for control over the connection ------------------------
    def send(self, body, agent="tool-a", half_close=False, path="/v1/chat/completions"):
        data = json.dumps(body).encode()
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=30)
        sock.sendall(f"POST {path} HTTP/1.1\r\nHost: localhost\r\nUser-Agent: {agent}\r\n"
                     f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
                     .encode() + data)
        if half_close:
            sock.shutdown(socket.SHUT_WR)
        return sock

    def hold(self):
        """A long streaming generation that holds the lane until its socket closes."""
        before = self.queue()["served"]
        sock = self.send(chat("hold", 6000, stream=True), agent="holder")
        self.until("the holder to run", lambda q: q["running"] and q["served"] == before + 1)
        return sock

    def release(self, sock):
        sock.close()
        # The engine notices the closed stream at its next token.


def chat(content, tokens, stream=False, **extra):
    return dict(model="stub", messages=[dict(role="user", content=content)], max_tokens=tokens,
                stream=stream, **extra)


def read_all(sock, timeout=30):
    sock.settimeout(timeout)
    data = b""
    while True:
        part = sock.recv(65536)
        if not part:
            return data
        data += part


def read_some(sock, seconds):
    """Whatever arrives within the time, without waiting for the end."""
    data, deadline = b"", time.monotonic() + seconds
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return data
        sock.settimeout(left)
        try:
            part = sock.recv(65536)
        except TimeoutError:
            return data
        if not part:
            return data
        data += part


def alphabet(count):
    return "".join(chr(97 + i % 26) for i in range(count))


def events(raw):
    """(data payloads, comment lines) of a server-sent event body."""
    lines = raw.decode().split("\n")
    return ([line[6:] for line in lines if line.startswith("data: ")],
            [line for line in lines if line.startswith(":")])


def stream_text(payloads):
    text = ""
    for payload in payloads:
        if payload != "[DONE]":
            for choice in json.loads(payload).get("choices", []):
                text += choice["delta"].get("content") or ""
    return text


class Request(threading.Thread):
    """One client request on its own thread; done_at orders the replies."""

    def __init__(self, server, body, agent):
        super().__init__(daemon=True)
        self.server, self.body, self.agent = server, body, agent
        self.result = self.done_at = None
        self.start()

    def run(self):
        self.result = self.server.post("/v1/chat/completions", self.body, self.agent)
        self.done_at = time.monotonic()


def single_client(server):
    """One client at a time sees what it saw before the queue existed."""
    status, headers, reply, _ = server.post("/v1/chat/completions", chat("hi", 5))
    global overhead
    overhead = reply["usage"]["prompt_tokens"] - 2
    choice = reply["choices"][0]
    check("plain reply", status == 200 and choice["message"]["content"] == "abcde"
          and choice["finish_reason"] == "length" and reply["usage"]["completion_tokens"] == 5,
          reply)
    check("no retry header, no queue fields", "Retry-After" not in headers
          and set(reply["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens",
                                      "prompt_tokens_details", "completion_tokens_details"},
          (headers, reply["usage"]))
    raw = read_all(server.send(chat("hi", 5, stream=True)))
    payloads, comments = events(raw[len(STREAM_HEAD):])
    check("stream head unchanged", raw.startswith(STREAM_HEAD), raw[:200])
    check("stream body unchanged", not comments and payloads[-1] == "[DONE]"
          and stream_text(payloads) == "abcde"
          and json.loads(payloads[0])["choices"][0]["delta"] == {"role": "assistant", "content": ""}
          and json.loads(payloads[-2])["choices"][0]["finish_reason"] == "length", raw)
    log = server.log()
    check("an unqueued request is not logged as queued",
          "queued" not in log and log.count("tokens at") == 2, log)
    state = server.queue()
    check("queue status when idle", state["object"] == "quench.queue" and not state["running"]
          and state["waiting"] == 0 and state["served"] == 2 and state["max_waiting"] == 64
          and state["last_wait_s"] == 0 and state["rejected"] == state["cancelled"] == 0, state)


def fair_order(server):
    """A burst from one tool, then two other clients: round-robin, and the
    cheap endpoints answer while seven requests wait behind a generation."""
    holder = server.hold()
    arrivals = [("a2", "tool-a", {}), ("a3", "tool-a", {}), ("a4", "tool-a", {}),
                ("b1", "tool-b", {}), ("c1", "tool-a", {"user": "carol"}),
                ("b2", "tool-b", {}), ("h1", "holder", {})]
    requests = {}
    for index, (name, agent, extra) in enumerate(arrivals):
        # A distinct prompt length names each request in the log.
        requests[name] = Request(server, chat("x" * (index + 1), 2, **extra), agent)
        server.until(f"{name} to queue", lambda q: q["waiting"] == index + 1)
    state = server.queue()
    check("queue status while busy", state["running"] and state["waiting"] == 7
          and state["waiting_clients"] == 4 and "holder" in state["running_client"]
          and state["running_s"] > 0, state)
    slow = []
    health_body = None
    for path in ("/health", "/v1/models", "/v1/quench/queue", "/v1/models/stub"):
        status, body, seconds = server.get(path)
        if path == "/health":
            health_body = body
        if status != 200 or seconds > 1:
            slow.append((path, status, seconds))
    check("health, catalog and status answer during a generation", not slow, slow)
    expected_version = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    check("health reports version",
          health_body == {"status": "ok", "version": expected_version}, health_body)
    status, _, reply, seconds = server.post("/v1/chat/completions", chat("x", 0))
    check("an invalid request is refused without waiting", status == 400 and seconds < 1,
          (status, reply, seconds))
    results = []
    probes = [threading.Thread(target=lambda: results.append(server.get("/health")), daemon=True)
              for _ in range(40)]
    for thread in probes:
        thread.start()
    for thread in probes:
        thread.join(30)
    check("40 simultaneous health checks during a generation",
          len(results) == 40 and all(r[0] == 200 and r[2] < 5 for r in results),
          [r[2] for r in results])
    server.release(holder)
    for request in requests.values():
        request.join(60)
    served = sorted(requests, key=lambda name: requests[name].done_at or 0)
    # One request per client per round, clients in the order they joined; the
    # holder's client was running, so it joined last. Within a client, arrival
    # order.
    expected = ["a2", "b1", "c1", "h1", "a3", "b2", "a4"]
    check("round-robin across clients, first come first served within one",
          served == expected and all(r.result and r.result[0] == 200 for r in requests.values()),
          served)
    check("every reply is whole",
          all(r.result[2]["choices"][0]["message"]["content"] == "ab" for r in requests.values()))
    log = server.log()
    engine = [line.split()[2:4] for line in log.splitlines() if line.startswith("stub: a ")]
    lengths = [int(size.split("-")[0]) - overhead for size, word in engine if word == "prompt"]
    # Prompt lengths name the requests: two from single_client, the holder,
    # then a2 b1 c1 h1 a3 b2 a4. Each starts only after the one before ended.
    check("the engine ran one request at a time, in that order",
          lengths[6::2] == [1, 4, 5, 7, 2, 6, 3] and len(lengths) == 20
          and all(a == b for a, b in zip(lengths[::2], lengths[1::2])), engine)
    check("queued requests are logged on arrival and with their wait",
          log.count("] queued ") == 7 and log.count(", queued ") == 7
          and "] queued user:carol: 2 ahead, the running request (127.0.0.1 holder) is " in log, log)
    state = server.until("the queue to drain", lambda q: not q["running"] and not q["waiting"])
    check("queue totals", state["served"] == 10 and state["longest_wait_s"] > 0
          and state["rejected"] == state["timed_out"] == state["cancelled"] == 0, state)


def model_load_queues(server):
    holder = server.hold()
    done = []
    loader = threading.Thread(
        target=lambda: done.append(server.post("/v1/models/load", {"model": "stub"})), daemon=True)
    loader.start()
    server.until("the load to queue", lambda q: q["waiting"] == 1)
    time.sleep(0.3)
    check("a model load waits its turn", not done)
    server.release(holder)
    loader.join(30)
    check("a model load runs after the generation", done and done[0][0] == 200
          and done[0][2]["changed"] is False, done)


def client_leaves(server):
    """A queued request whose client disconnects never reaches the engine; one
    that only closed its write side keeps its place and gets its reply."""
    for stream in (False, True):
        holder = server.hold()
        before = server.queue()
        gone = server.send(chat("y" * 40, 3, stream=stream), agent="leaver")
        server.until("the leaver to queue", lambda q: q["waiting"] == 1)
        gone.close()
        state = server.until("the leaver to be dropped",
                             lambda q: q["waiting"] == 0 and q["cancelled"] == before["cancelled"] + 1,
                             seconds=10)
        check(f"a queued request is dropped when its client leaves (stream={stream})",
              state["running"] and state["served"] == before["served"], state)
        half = server.send(chat("z" * 50, 3, stream=stream), agent="half", half_close=True)
        server.until("the half-closed client to queue", lambda q: q["waiting"] == 1)
        time.sleep(0.6)  # several checks of the waiting connection
        state = server.queue()
        check(f"a half-closed client keeps its place (stream={stream})",
              state["waiting"] == 1 and state["cancelled"] == before["cancelled"] + 1, state)
        server.release(holder)
        raw = read_all(half)
        interim = raw.startswith(b"HTTP/1.1 100 Continue\r\n\r\n")
        final = raw[25:] if interim else raw
        if stream:
            payloads, _ = events(final[len(STREAM_HEAD):])
            whole = final.startswith(STREAM_HEAD) and payloads[-1] == "[DONE]" \
                and stream_text(payloads) == "abc"
        else:
            head, _, body = final.partition(b"\r\n\r\n")
            whole = head.startswith(b"HTTP/1.1 200 OK") \
                and json.loads(body)["choices"][0]["message"]["content"] == "abc"
        check(f"a half-closed client gets its reply after one interim response (stream={stream})",
              interim and whole, raw[:300])
        server.until("the queue to drain", lambda q: not q["running"] and not q["waiting"])
    # A stock HTTP client that half-closes reads the same reply.
    holder = server.hold()
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    conn.request("POST", "/v1/chat/completions", json.dumps(chat("w" * 60, 4)),
                 {"Content-Type": "application/json"})
    conn.sock.shutdown(socket.SHUT_WR)
    server.until("http.client to queue", lambda q: q["waiting"] == 1)
    time.sleep(0.3)
    server.release(holder)
    with conn.getresponse() as response:
        reply = json.load(response)
        check("http.client reads a half-closed queued reply", response.status == 200
              and reply["choices"][0]["message"]["content"] == "abcd", reply)
    conn.close()
    log = server.log()
    check("only the client that left was dropped, and its prompt never ran",
          log.count("the client left") == 2 and "] queued 127.0.0.1 leaver: " in log
          and f"stub: a {overhead + 40}-ID prompt" not in log
          and log.count(f"stub: a {overhead + 50}-ID prompt starts") == 2
          and log.count(f"stub: a {overhead + 60}-ID prompt starts") == 1, log)


def abandoned(server):
    """A running request whose client left stops, whatever kind of reply it
    asked for; one that only closed its write side gets its reply."""
    for name, path, body in (
            ("chat", "/v1/chat/completions", chat("q", 6000)),
            ("messages", "/v1/messages", chat("q", 6000)),
            ("responses", "/v1/responses", {"model": "stub", "input": "q", "max_output_tokens": 6000})):
        before = server.queue()["served"]
        sock = server.send(body, agent="leaver", path=path)
        server.until("the request to run", lambda q: q["running"] and q["served"] == before + 1)
        time.sleep(0.1)
        sock.close()
        server.until(f"the abandoned {name} request to stop", lambda q: not q["running"], seconds=5)
        check(f"an abandoned {name} request stops", True)
    check("the log says why", server.log().count("(client left)") >= 3, server.log()[-2000:])
    raw = read_all(server.send(chat("q", 30), agent="half", half_close=True))
    parts = raw.split(b"HTTP/1.1 ")
    check("a half-closed client gets one interim response, then its reply",
          len(parts) == 3 and parts[1] == b"100 Continue\r\n\r\n" and parts[2].startswith(b"200 OK")
          and json.loads(parts[2].partition(b"\r\n\r\n")[2])["choices"][0]["message"]["content"]
          == alphabet(30), raw)
    data = json.dumps(chat("q", 30)).encode()
    with socket.create_connection(("127.0.0.1", server.port), timeout=30) as old:
        old.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
        old.shutdown(socket.SHUT_WR)
        raw = read_all(old)
    check("an HTTP/1.0 client gets no interim response", raw.startswith(b"HTTP/1.1 200 OK")
          and raw.count(b"HTTP/1.1") == 1 and alphabet(30).encode() in raw, raw)


def abandoned_prompt(binary, model):
    os.environ["QUENCH_STUB_PREFILL_MS"] = "50"
    try:
        with Server(binary, model) as server:
            sock = server.send(chat("q", 5), agent="leaver")
            server.until("the prompt to run", lambda q: q["running"])
            time.sleep(0.2)
            sock.close()
            server.until("the abandoned prompt to stop", lambda q: not q["running"], seconds=3)
            check("an abandoned prompt stops between chunks", "prompt cancelled at chunk" in server.log(),
                  server.log())
    finally:
        del os.environ["QUENCH_STUB_PREFILL_MS"]


def slow_reader(binary, model):
    """A client that stops reading its stream holds the engine for seconds only."""
    with Server(binary, model, token_ms=0) as server:
        data = json.dumps(chat("q", 8000, stream=True)).encode()
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            sock.connect(("127.0.0.1", server.port))
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n"
                         % len(data) + data)
            server.until("the stream to run", lambda q: q["served"] == 1)
            time.sleep(0.5)
            check("the stream waits for its reader", server.queue()["running"], server.log())
            status, _, _, seconds = server.post("/v1/chat/completions", chat("x", 2), "tool-b")
            check("the next client is served within seconds", status == 200 and seconds < 12, (status, seconds))
            check("the log says why", "(client stopped reading)" in server.log(), server.log())


def port_in_use(binary, model):
    """The port is settled before a model opens, and serves only afterwards."""
    with Server(binary, model) as server:
        run = subprocess.run([binary, str(model), "--port", str(server.port), "--keep-warm", "0"],
                             capture_output=True, text=True, timeout=60)
        check("a second server stops before it opens a model", run.returncode == 1
              and f"port {server.port} " in run.stderr and "--port" in run.stderr
              and "stub: open" not in run.stderr, (run.returncode, run.stderr))
        check("the first one still answers", server.get("/health")[0] == 200)
    run = subprocess.run([binary, str(model), "--host", "nowhere"], capture_output=True, text=True, timeout=60)
    check("a host that is no address", run.returncode == 1 and "--host" in run.stderr
          and "stub: open" not in run.stderr, run.stderr)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    proc = subprocess.Popen([binary, str(model), "--port", str(port), "--keep-warm", "0"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            env=dict(os.environ, QUENCH_STUB_OPEN_MS="1500"))
    try:
        for line in proc.stderr:
            if "stub: opening" in line:
                break
        refused = False
        try:
            socket.create_connection(("127.0.0.1", port), timeout=5).close()
        except ConnectionRefusedError:
            refused = True
        check("a client is refused while the model opens", refused)
        for line in proc.stderr:
            if "serving " in line:
                break
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            check("and served afterwards", read_all(sock).startswith(b"HTTP/1.1 200 OK"))
    finally:
        proc.kill()
        proc.wait()
        proc.stderr.close()


def depth_limit(binary, model):
    with Server(binary, model, "--queue-depth", "2") as server:
        holder = server.hold()
        waiting = []
        for index in range(2):
            waiting.append(Request(server, chat("x" * (index + 1), 2), f"tool-{index}"))
            server.until("a request to queue", lambda q: q["waiting"] == index + 1)
        status, headers, reply, seconds = server.post("/v1/chat/completions", chat("x", 2), "tool-9")
        check("a full queue answers 429 at once with Retry-After",
              status == 429 and reply["error"]["code"] == "queue_full" and seconds < 1
              and 1 <= int(headers.get("Retry-After", 0)) <= 60, (status, headers, reply, seconds))
        raw = read_all(server.send(chat("x", 2, stream=True), agent="tool-9"))
        check("a refused streaming request gets the same HTTP error",
              raw.startswith(b"HTTP/1.1 429 Too Many Requests\r\n") and b"Retry-After: " in raw
              and b"queue_full" in raw, raw)
        status, _, seconds = server.get("/health")
        check("health answers with the queue full", status == 200 and seconds < 1)
        server.release(holder)
        for request in waiting:
            request.join(30)
        check("the queued requests still ran", all(r.result[0] == 200 for r in waiting))
        state = server.queue()
        check("refusals are counted", state["rejected"] == 2 and state["max_waiting"] == 2, state)
        status, _, reply, _ = server.post("/v1/chat/completions", chat("x", 2), "tool-9")
        check("the client is served on retry", status == 200, reply)
    with Server(binary, model, "--queue-depth", "0") as server:
        holder = server.hold()
        status, headers, reply, _ = server.post("/v1/chat/completions", chat("x", 2), "tool-9")
        check("depth 0 refuses whenever a request runs",
              status == 429 and "Retry-After" in headers, (status, reply))
        server.release(holder)
        server.until("the lane to clear", lambda q: not q["running"])
        check("depth 0 serves an idle lane",
              server.post("/v1/chat/completions", chat("x", 2), "tool-9")[0] == 200)


def wait_limit(binary, model):
    with Server(binary, model, "--queue-wait", "0.4") as server:
        holder = server.hold()
        status, headers, reply, seconds = server.post("/v1/chat/completions", chat("x", 2), "tool-b")
        check("a request that waits too long gets 503 with Retry-After",
              status == 503 and reply["error"]["code"] == "queue_timeout" and 0.4 <= seconds < 5
              and int(headers.get("Retry-After", 0)) >= 1, (status, headers, reply, seconds))
        state = server.queue()
        check("the timeout is counted and the generation goes on",
              state["timed_out"] == 1 and state["running"] and state["max_wait_s"] == 0.4, state)
        server.release(holder)
        server.until("the lane to clear", lambda q: not q["running"])
        check("an unqueued request is not timed", "dropped" in server.log()
              and server.post("/v1/chat/completions", chat("x", 30), "tool-b")[0] == 200)


def keep_alive(binary, model):
    with Server(binary, model, "--queue-keepalive", "0.2") as server:
        raw = read_all(server.send(chat("hi", 3, stream=True)))
        check("no keep-alive for a request that does not wait",
              raw.startswith(STREAM_HEAD) and not events(raw)[1], raw)
        holder = server.hold()
        plain = server.send(chat("p" * 20, 3), agent="plain")
        server.until("the plain request to queue", lambda q: q["waiting"] == 1)
        queued = server.send(chat("s" * 30, 3, stream=True), agent="streamer")
        server.until("the stream to queue", lambda q: q["waiting"] == 2)
        early = read_some(queued, 1.0)
        check("a queued streaming client gets the head and comments",
              early.startswith(STREAM_HEAD + b": queued 1\n\n") and early.count(b": queued") >= 3
              and b"data:" not in early, early)
        check("a queued ordinary request gets nothing early", read_some(plain, 0.3) == b"")
        server.release(holder)
        rest = early + read_all(queued)
        payloads, comments = events(rest[len(STREAM_HEAD):])
        check("the queued stream then completes", payloads[-1] == "[DONE]"
              and stream_text(payloads) == "abc" and rest.count(STREAM_HEAD) == 1, rest)
        head, _, body = read_all(plain).partition(b"\r\n\r\n")
        check("the queued ordinary reply is whole", head.startswith(b"HTTP/1.1 200 OK")
              and json.loads(body)["choices"][0]["message"]["content"] == "abc", head)
    with Server(binary, model, "--queue-keepalive", "0.2", "--queue-wait", "0.7") as server:
        holder = server.hold()
        raw = read_all(server.send(chat("s" * 30, 3, stream=True), agent="streamer"))
        payloads, comments = events(raw[len(STREAM_HEAD):])
        check("after the head, a timeout arrives as an error event",
              raw.startswith(STREAM_HEAD) and comments and len(payloads) == 1
              and json.loads(payloads[0])["error"]["code"] == "queue_timeout", raw)
        gone = server.send(chat("s" * 31, 3, stream=True), agent="streamer")
        time.sleep(0.35)
        gone.close()
        server.until("the stream that left to be dropped", lambda q: q["cancelled"] == 1, seconds=5)
        server.release(holder)


def background_priority(binary, model):
    """Hold the engine until both requests from the same client are queued."""
    prefix = "You name conversations so the user can find them later"
    end = '"hey" -> Greeting'
    title = chat("Here is the first message of the conversation:\n\n<message>\n"
                 "Hello\n</message>\n\nReply with only the title.", 3)
    title["messages"].insert(0, dict(role="system", content=prefix.ljust(1806 - len(end)) + end))
    for kind, enabled, deferred in (("qwen3_5_text", True, False),
                                    ("muse_glimmer_text", False, False),
                                    ("muse_glimmer_text", True, True)):
        write_model(model, kind)
        flags = ["--defer-opencode-background"] if enabled else []
        with Server(binary, model, *flags) as server:
            holder = server.hold()
            bg = Request(server, title, "opencode")
            server.until("the title to queue", lambda q: q["waiting"] == 1)
            fg = Request(server, chat("main", 3), "opencode")
            server.until("both to queue", lambda q: q["waiting"] == 2)
            server.release(holder)
            bg.join(10)
            fg.join(10)
            lengths = [int(line.split()[2].split("-")[0]) for line in server.log().splitlines()
                       if line.startswith("stub: a ") and "prompt starts" in line]
            check(f"title priority for {kind}, flag {enabled}",
                  all(r.result and r.result[0] == 200 for r in (bg, fg))
                  and len(lengths) == 3 and lengths[1] != lengths[2]
                  and (lengths[1] < lengths[2]) == deferred, server.log())


def preemption(binary, model):
    """A long foreground request yields to a waiting short request from another
    client after --preempt-slice-s and resumes seamlessly to its full output."""
    write_model(model)
    with Server(binary, model, "--preempt", "--preempt-slice-s", "0.05") as server:
        # 24 tokens * 20 ms = 480 ms (well past 50 ms slice).
        long_req = Request(server, chat("L" * 10, 24), "long-client")
        server.until("long request to run", lambda q: q["running"])
        time.sleep(0.08)
        short_req = Request(server, chat("S" * 10, 2), "short-client")
        short_req.join(10)
        long_req.join(10)
        check("short request finishes before preempted long request",
              short_req.done_at and long_req.done_at and short_req.done_at < long_req.done_at,
              (short_req.done_at, long_req.done_at))
        check("both replies are complete and exact",
              short_req.result and short_req.result[0] == 200
              and short_req.result[2]["choices"][0]["message"]["content"] == "ab"
              and long_req.result and long_req.result[0] == 200
              and long_req.result[2]["choices"][0]["message"]["content"] == "abcdefghijklmnopqrstuvwx",
              (short_req.result, long_req.result))
        state = server.until("queue to drain after preemption", lambda q: not q["running"] and not q["waiting"])
        check("queue reports preemption with exact served count",
              state["preemptions"] >= 1 and state["paused"] == 0 and state["served"] == 2,
              state)
        log = server.log()
        check("stub logged pause and resume",
              "paused after " in log and "resumes at " in log, log)

        # Streaming long request preempted mid-stream delivers exact concatenation.
        s_long = server.send(chat("T" * 10, 24, stream=True), agent="long-stream")
        server.until("streaming long request to run", lambda q: q["running"])
        time.sleep(0.08)
        s_short = Request(server, chat("U" * 10, 2), "short-client-2")
        s_short.join(10)
        raw = read_all(s_long)
        payloads, _ = events(raw[len(STREAM_HEAD):])
        check("streaming reply resumes intact after preemption",
              s_short.result and s_short.result[0] == 200
              and raw.startswith(STREAM_HEAD)
              and payloads[-1] == "[DONE]"
              and stream_text(payloads) == "abcdefghijklmnopqrstuvwx",
              (s_short.result, raw[-200:]))

        # Waiter disconnects while paused request is running -> harmlessly completes.
        # Paused request disconnects while short request holds lane -> dropped cleanly.
        before = server.queue()
        d_long = server.send(chat("V" * 10, 30, stream=True), agent="drop-long")
        server.until("drop-long to run", lambda q: q["running"])
        time.sleep(0.08)
        d_short = Request(server, chat("W" * 10, 12), "hold-short")
        server.until("drop-long to pause", lambda q: q["paused"] == 1, seconds=5)
        d_long.close()
        d_short.join(10)
        state = server.until("queue drained after paused disconnect",
                             lambda q: not q["running"] and not q["waiting"], seconds=5)
        check("disconnecting while paused drops cleanly without stalling",
              d_short.result and d_short.result[0] == 200
              and state["paused"] == 0 and state["preemptions"] > before["preemptions"],
              state)


def main():
    binary = sys.argv[1]
    Path("build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="build", prefix="queue-http-") as tmp:
        model = Path(tmp, "stub-model")
        model.mkdir()
        write_model(model)
        with Server(binary, model) as server:
            single_client(server)
            fair_order(server)
            model_load_queues(server)
            client_leaves(server)
            abandoned(server)
        abandoned_prompt(binary, model)
        slow_reader(binary, model)
        port_in_use(binary, model)
        depth_limit(binary, model)
        wait_limit(binary, model)
        keep_alive(binary, model)
        background_priority(binary, model)
        preemption(binary, model)
    if failures:
        raise SystemExit(f"{failures} check(s) failed")
    print("server queue over HTTP: passed")


if __name__ == "__main__":
    main()
