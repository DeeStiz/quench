"""Check four simultaneous local chat requests against their solo responses.

Run with an isolated Quench server started with --no-reuse. Measures client
wall time including queueing, prompt processing and response delivery.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from urllib.request import Request, urlopen


PROMPTS = (
    "Implement stable merge sort in C.",
    "Explain why the sky is blue to a ten year old.",
    "Explain how to find the least common multiple of 1 through 12.",
    "Write a short story about a lighthouse.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def run(prompt, barrier=None):
        data = dict(model=args.model, temperature=0, max_tokens=args.tokens,
                    messages=[dict(role="user", content=prompt)])
        req = Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
        if barrier:
            barrier.wait(timeout=10)
        start = time.monotonic()
        with urlopen(req, timeout=180) as response:
            result = json.load(response)
        choice = result["choices"][0]
        return (choice["message"], choice["finish_reason"],
                result["usage"]["completion_tokens"], time.monotonic() - start)

    run(PROMPTS[0])  # warm up
    solo = [run(prompt) for prompt in PROMPTS]
    with ThreadPoolExecutor(len(PROMPTS)) as pool:
        gate = threading.Barrier(len(PROMPTS) + 1)
        futures = [pool.submit(run, prompt, gate) for prompt in PROMPTS]
        start = time.monotonic()
        gate.wait(timeout=10)
        parallel = [future.result() for future in futures]
        elapsed = time.monotonic() - start
    matches = [a[:3] == b[:3] for a, b in zip(solo, parallel, strict=True)]
    print(json.dumps(dict(matches=matches, solo_seconds=sum(x[3] for x in solo),
                          concurrent_seconds=elapsed, latencies=[x[3] for x in parallel],
                          aggregate_tokens_s=sum(x[2] for x in parallel) / elapsed)))
    if not all(matches):
        raise SystemExit("concurrent replies differ from solo replies")


if __name__ == "__main__":
    main()
