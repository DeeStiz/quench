"""Exclusive Qwen4 128K HTTP retrieval, replay and overflow checks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

from server_test import stream

BASE = "http://127.0.0.1:18296"


def request(route, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(BASE + "/" + route, data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def prompt(model, target):
    # Distinct records and labels at three positions keep the replay test
    # separate from the duplicated-ID fixture in qwen4_long_test.py.
    records = [f"Item {i}: shelf {i * 37 % 997}, stock {i * 17 % 283}.\n"
               for i in range(10000)]
    expected = (["JUNIPER", "COBALT", "MARBLE"] if target == 114688
                else ["VIOLET", "ALPINE", "COPPER"])
    for i, word in enumerate(expected[:2]):
        records[200 + i * 2650] += f"Priority checkpoint {i+1}: {word}\n"
    text = "".join(records)
    ask = ("\nWhat are the three priority checkpoint words, in numerical order? "
           "Return only those three words separated by spaces.")
    body = dict(model=model.name, temperature=0, max_tokens=128,
                chat_template_kwargs={"enable_thinking": False},
                messages=[dict(role="user", content=text+ask)])

    def count():
        line = json.dumps(dict(messages=body["messages"], enable_thinking=False))
        raw = subprocess.check_output(["build/chat_cli", model], input=line+"\n", text=True)
        return len(json.loads(raw)["ids"])

    n = count()
    text = text[:int(len(text) * (target - 700) / n)]
    text += f"\nPriority checkpoint 3: {expected[2]}."
    assert all(word in text for word in expected)
    body["messages"][0]["content"] = text+ask
    pad = target - count()
    assert 0 <= pad <= 5000, pad
    body["messages"][0]["content"] = text + " brass" * pad + ask
    assert count() == target
    return body, expected


def main():
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        raise SystemExit("Use quench-build benchmark with consumers paused")
    model = Path(sys.argv[1])
    models = request("v1/models")["data"]
    print([(m["id"], m["context_length"]) for m in models], flush=True)
    assert models[0]["context_length"] == 131072
    for target in (130944, 114688):
        body, words = prompt(model, target)
        for repeat in range(2):
            start = time.monotonic()
            result = request("v1/chat/completions", body)
            choice = result["choices"][0]
            output = choice["message"]["content"]
            usage = result["usage"]
            print(target, repeat, round(time.monotonic()-start, 2), output, usage, flush=True)
            assert usage["prompt_tokens"] == target
            assert choice["finish_reason"] == "stop"
            # Score retrieval independently of Markdown emphasis. Replay
            # below must still match the complete output byte for byte.
            answer = output.strip()
            if answer.startswith("**") and answer.endswith("**"):
                answer = answer[2:-2]
            assert answer.upper().split() == words
            if repeat:
                assert output == first
                assert usage["prompt_tokens_details"]["cached_tokens"] == target
            first = output
    # The last generated ID still counts against the public token budget,
    # even though the decoder never needs to store it in the KV cache.
    capacity = models[0]["context_length"]
    edge, _ = prompt(model, capacity - 1)
    result = request("v1/chat/completions", edge)
    _, _, _, finish, streamed, _ = stream(BASE + "/v1", dict(edge, max_completion_tokens=16))
    for reason, usage in ((result["choices"][0]["finish_reason"], result["usage"]),
                          (finish, streamed)):
        assert reason == "length", usage
        assert usage["prompt_tokens"] == capacity - 1, usage
        assert usage["completion_tokens"] == 1 and usage["total_tokens"] == capacity, usage
        print("Last available output token", usage, flush=True)

    full, _ = prompt(model, capacity)
    body["messages"][0]["content"] += " brass" * (capacity - target + 256)
    for rejected in (full, body):
        try:
            request("v1/chat/completions", rejected)
        except urllib.error.HTTPError as e:
            assert e.code == 400 and b"context_length_exceeded" in e.read()
        else:
            raise AssertionError("full or oversized context accepted")
    assert request("health")["status"] == "ok"
    print("128K context checks passed")


if __name__ == "__main__":
    main()
