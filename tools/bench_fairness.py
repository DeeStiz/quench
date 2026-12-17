"""Measure how quench-server shares the generation lane between clients.

Run against an isolated server (never the live one), started the same way
before and after a change, and compare the JSON each mode prints:

  replies OUT.json   one client, one request at a time: a fixed set of greedy,
                     seeded, streamed and follow-up requests. Everything that
                     depends on the generated IDs is written to OUT.json.
                     --compare OTHER.json fails if any reply differs.
  fairness           client A sends --long-count long requests at once, then
                     client B sends one short one. Reports how long B waited
                     and how many of A's requests finished first, and the
                     latency of GET /health sampled throughout.
  limits             for a server started with --queue-depth N: fills the
                     queue and reports the status and Retry-After of the
                     request that no longer fits.

Times are client wall time. The modes need no GPU of their own, so they also
run against build/quench-server-stub (see tests/server_queue_http_test.py).
"""
import argparse
import http.client
import json
import statistics
import threading
import time
from urllib.parse import urlparse

LONG = "Write a detailed essay on the history of lighthouses, from antiquity to automation."
SHORT = "Name one prime number."
REPLIES = (
    dict(name="greedy", messages=[dict(role="user", content="Implement stable merge sort in C.")],
         temperature=0),
    dict(name="greedy-repeat", messages=[dict(role="user", content="Implement stable merge sort in C.")],
         temperature=0),
    dict(name="seeded", messages=[dict(role="user", content="Write a short story about a lighthouse.")],
         temperature=0.8, top_p=0.95, seed=1234),
    dict(name="streamed", messages=[dict(role="user", content="Explain why the sky is blue.")],
         temperature=0, stream=True),
    dict(name="other-conversation", messages=[dict(role="user", content="List five uses of a brick.")],
         temperature=0),
)


class Client:
    def __init__(self, url, model, timeout):
        parts = urlparse(url)
        self.host, self.port = parts.hostname, parts.port or 80
        self.base = parts.path.rstrip("/")
        self.model, self.timeout = model, timeout

    def get(self, path):
        """(status, parsed body or None, seconds); /health is outside /v1."""
        start = time.monotonic()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("GET", path if path == "/health" else self.base + path)
            response = conn.getresponse()
            raw = response.read()
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
            return response.status, body, time.monotonic() - start
        finally:
            conn.close()

    def chat(self, messages, tokens, agent, stream=False, **fields):
        """One chat completion. Returns the reply and its client timings."""
        body = dict(model=self.model, messages=messages, max_tokens=tokens, stream=stream, **fields)
        if stream:
            body["stream_options"] = dict(include_usage=True)
        start = time.monotonic()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST", self.base + "/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json", "User-Agent": agent})
            response = conn.getresponse()
            out = dict(status=response.status, retry_after=response.getheader("Retry-After"))
            if response.status != 200:
                out["error"] = json.loads(response.read()).get("error")
            elif not stream:
                reply = json.loads(response.read())
                choice = reply["choices"][0]
                out.update(message=choice["message"], finish_reason=choice["finish_reason"],
                           usage=reply.get("usage"))
            else:
                message, first = {}, None
                for raw in response:
                    line = raw.decode().rstrip("\n")
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if "error" in event:
                        out["error"] = event["error"]
                        continue
                    if event.get("usage"):
                        out["usage"] = event["usage"]
                    for choice in event.get("choices", []):
                        for key, value in choice.get("delta", {}).items():
                            if key == "tool_calls":
                                message.setdefault(key, []).extend(value)
                            elif isinstance(value, str):
                                if value and first is None and key != "role":
                                    first = time.monotonic() - start
                                message[key] = message.get(key, "") + value
                        if choice.get("finish_reason"):
                            out["finish_reason"] = choice["finish_reason"]
                out.update(message=message, first_s=first)
            out["seconds"] = time.monotonic() - start
            return out
        finally:
            conn.close()

    def queue(self):
        status, body, _ = self.get("/quench/queue")
        return body if status == 200 else None


def replies(client, args):
    rows = []
    for spec in REPLIES:
        fields = {k: v for k, v in spec.items() if k not in ("name", "messages")}
        got = client.chat(spec["messages"], args.tokens, "bench-replies", **fields)
        if got["status"] != 200 or "error" in got:
            raise SystemExit(f"{spec['name']}: {got}")
        rows.append(dict(name=spec["name"], message=got["message"],
                         finish_reason=got["finish_reason"], usage=got["usage"]))
    # A second turn continues the first reply, through the conversation cache.
    first = rows[0]["message"]
    follow = [REPLIES[0]["messages"][0], dict(role="assistant", content=first.get("content") or ""),
              dict(role="user", content="Now explain its time complexity in two sentences.")]
    got = client.chat(follow, args.tokens, "bench-replies", temperature=0)
    if got["status"] != 200:
        raise SystemExit(f"follow-up: {got}")
    rows.append(dict(name="follow-up", message=got["message"], finish_reason=got["finish_reason"],
                     usage=got["usage"]))
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1, sort_keys=True)
    summary = dict(mode="replies", requests=len(rows), out=args.out,
                   completion_tokens=[row["usage"]["completion_tokens"] for row in rows])
    if args.compare:
        with open(args.compare) as f:
            other = json.load(f)
        differing = [row["name"] for row, old in zip(rows, other, strict=True) if row != old]
        summary.update(compared_with=args.compare, differing=differing)
    print(json.dumps(summary))
    if args.compare and differing:
        raise SystemExit("replies differ: " + ", ".join(differing))


class HealthProbe(threading.Thread):
    """GET /health every interval until stopped; a late answer is the finding."""

    def __init__(self, client, interval):
        super().__init__(daemon=True)
        self.client, self.interval = client, interval
        self.latencies, self.failures, self.done = [], 0, threading.Event()
        self.start()

    def run(self):
        while not self.done.is_set():
            try:
                status, _, seconds = self.client.get("/health")
                self.latencies.append(seconds)
                self.failures += status != 200
            except OSError:
                self.failures += 1
            self.done.wait(self.interval)

    def stop(self):
        self.done.set()
        self.join()
        ordered = sorted(self.latencies) or [0.0]
        return dict(samples=len(self.latencies), failures=self.failures,
                    median_ms=1e3 * statistics.median(ordered),
                    p95_ms=1e3 * ordered[int(0.95 * (len(ordered) - 1))], max_ms=1e3 * ordered[-1])


def fairness(client, args):
    client.chat([dict(role="user", content=SHORT)], 8, "bench-warm", temperature=0)  # warm up
    probe = HealthProbe(client, args.health_interval)
    start = time.monotonic()
    results, finished = [None] * args.long_count, []

    def long_request(index):
        # Distinct prompts, so no request is answered from another's cache.
        prompt = f"{LONG} Essay number {index + 1}."
        results[index] = client.chat([dict(role="user", content=prompt)], args.long_tokens,
                                     "bench-client-a", temperature=0)
        finished.append((time.monotonic(), index))

    threads = [threading.Thread(target=long_request, args=(i,), daemon=True)
               for i in range(args.long_count)]
    for thread in threads:
        thread.start()
        time.sleep(0.05)  # arrival order a1, a2, ...
    time.sleep(args.delay)
    # Asked on the side: a server without free workers answers it late, and
    # that must not delay B.
    snapshot = []
    status = threading.Thread(target=lambda: snapshot.append(client.queue()), daemon=True)
    status.start()
    sent = time.monotonic()
    short = client.chat([dict(role="user", content=SHORT)], args.short_tokens, "bench-client-b",
                        stream=True, temperature=0)
    done = time.monotonic()
    ahead = sum(1 for when, _ in finished if when < done)
    for thread in threads:
        thread.join()
    status.join()
    queue_at_b = snapshot[0] if snapshot else None
    health = probe.stop()
    print(json.dumps(dict(
        mode="fairness", long_count=args.long_count, long_tokens=args.long_tokens,
        b_status=short["status"], b_first_token_s=short.get("first_s"), b_total_s=short["seconds"],
        a_finished_before_b=ahead, a_seconds=[r["seconds"] for r in results],
        a_statuses=[r["status"] for r in results],
        a_completion_tokens=[(r.get("usage") or {}).get("completion_tokens") for r in results],
        all_done_s=time.monotonic() - start, b_sent_at_s=sent - start, health=health,
        queue_when_b_arrived=queue_at_b, queue_after=client.queue())))
    if short["status"] != 200 or any(r["status"] != 200 for r in results):
        raise SystemExit("a request failed")


def limits(client, args):
    state = client.queue()
    if not state:
        raise SystemExit("this server has no /v1/quench/queue")
    depth = state["max_waiting"]
    results = []

    def request(index, tokens):
        results.append((index, client.chat([dict(role="user", content=f"{LONG} Part {index}.")],
                                           tokens, f"bench-limit-{index}", temperature=0)))

    threads = [threading.Thread(target=request, args=(0, args.long_tokens), daemon=True)]
    threads[0].start()
    deadline = time.monotonic() + 60
    while not client.queue()["running"]:
        if time.monotonic() > deadline:
            raise SystemExit("the first request never started")
        time.sleep(0.02)
    for index in range(1, depth + 1):
        threads.append(threading.Thread(target=request, args=(index, 8), daemon=True))
        threads[-1].start()
        while client.queue()["waiting"] < index:
            if time.monotonic() > deadline:
                raise SystemExit("a request never queued")
            time.sleep(0.02)
    extra = client.chat([dict(role="user", content=SHORT)], 8, "bench-limit-extra", temperature=0)
    _, _, health_s = client.get("/health")
    full = client.queue()
    for thread in threads:
        thread.join()
    statuses = [got["status"] for _, got in sorted(results)]
    print(json.dumps(dict(
        mode="limits", depth=depth, extra_status=extra["status"],
        extra_code=(extra.get("error") or {}).get("code"), extra_retry_after=extra["retry_after"],
        extra_seconds=extra["seconds"], health_ms_while_full=1e3 * health_s,
        queued_statuses=statuses, queue_when_full=full, queue_after=client.queue())))
    if extra["status"] != 429 or not extra["retry_after"] or any(s != 200 for s in statuses):
        raise SystemExit("the queue limit did not behave as documented")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("replies", "fairness", "limits"))
    parser.add_argument("out", nargs="?", help="replies: where to write the replies")
    parser.add_argument("--url", required=True, help="for example http://127.0.0.1:8091/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--compare", help="replies: an earlier OUT.json to compare with")
    parser.add_argument("--tokens", type=int, default=128, help="replies: max_tokens")
    parser.add_argument("--long-count", type=int, default=6)
    parser.add_argument("--long-tokens", type=int, default=512)
    parser.add_argument("--short-tokens", type=int, default=16)
    parser.add_argument("--delay", type=float, default=1.0,
                        help="fairness: seconds between A's burst and B's request")
    parser.add_argument("--health-interval", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    if args.mode == "replies" and not args.out:
        parser.error("replies needs OUT.json")
    client = Client(args.url, args.model, args.timeout)
    dict(replies=replies, fairness=fairness, limits=limits)[args.mode](client, args)


if __name__ == "__main__":
    main()
