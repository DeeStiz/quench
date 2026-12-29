"""Compare baseline and adaptive Qwen4 on an isolated --adaptive-reasoning server.

Tool calls are graded, never executed. No prompts or raw reasoning are logged.
"""
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request


def ask(messages, **options):
    body = dict(model=sys.argv[1], messages=messages, temperature=0, max_tokens=4096)
    body.update(options)
    if options.get("stream"):
        body["stream_options"] = {"include_usage": True}
    request = urllib.request.Request("http://127.0.0.1:18296/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=180) as response:
        if not options.get("stream"):
            result = json.load(response)
            choice = result["choices"][0]
            message, finish, usage = choice["message"], choice["finish_reason"], result["usage"]
        else:
            message = {"content": "", "reasoning_content": ""}
            finish = usage = None
            for line in response:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                part = json.loads(line[6:])
                if part.get("usage"):
                    usage = part["usage"]
                for choice in part["choices"]:
                    for key in message:
                        message[key] += choice["delta"].get(key) or ""
                    finish = choice["finish_reason"] or finish
    elapsed = time.monotonic() - start
    budget = usage["quench_reasoning"]
    stats = dict(seconds=round(elapsed, 3), reasoning=usage["completion_tokens_details"]["reasoning_tokens"],
                 output=usage["completion_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"],
                 finish=finish, **budget)
    return message, stats


def user(s):
    return [{"role": "user", "content": s}]


def grade(expected, message):
    if expected.startswith("read:"):
        calls = message.get("tool_calls", [])
        if len(calls) != 1:
            return False
        f = calls[0]["function"]
        return f["name"] == "read" and json.loads(f["arguments"]) == {"path": expected[5:]}
    return (message.get("content") or "").strip() == expected


def main():
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("reserve the GPU first")
    tools = [{"type": "function", "function": {"name": "read", "description": "Read a file",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                             "required": ["path"]}}}]
    cases = [
        ("literal", user("Reply only with READY_7"), "READY_7", 16, {}),
        ("addition", user("What is 387 plus 496? Return just the number."), "883", 32, {}),
        ("lookup", user("Read file src/chat.c"), "read:src/chat.c", 96, {"tools": tools}),
        ("kernel", user("In a C11 kernel spinlock, acquisition uses atomic_exchange_explicit with "
                        "memory_order_acquire. Unlock stores zero using memory_order_relaxed. "
                        "What is the weakest store ordering that synchronizes the critical "
                        "section with the next successful acquire? Return only its exact C11 name."),
         "memory_order_release", 0, {}),
        ("bounds", user("A kernel checks unsigned 32-bit offset + size <= length with modular "
                        "arithmetic. offset=4294967292, size=12, length=16. Return only "
                        "UNSAFE if an invalid range passes, otherwise SAFE."), "UNSAFE", 0, {}),
        ("followup", user("Review my kernel locking.") +
         [{"role": "assistant", "content": "Which file?"}, *user("Read file kernel/lock.c")],
         "read:kernel/lock.c", 0, {"tools": tools}),
        ("lost-wakeup", user(
            "Review a scheduler wait protocol. Producer and waiter share lock L. "
            "The waiter checks ready under L, unlocks L, enqueues itself, then sleeps. "
            "The producer takes L, sets ready, wakes any queued waiter and releases L. "
            "Choose the fix that eliminates the lost wakeup: A insert a fence after unlock, "
            "B enqueue and publish the sleeping state under L before releasing L and use "
            "a scheduler handshake that honors a wake before sleep, C make ready volatile. "
            "Return only the letter."), "B", 0, {}),
        ("mmu", user(
            "A kernel uses a 16 KiB translation granule. It maps the half-open byte range "
            "[0x3fff, 0x10001) using all covering pages. How many distinct pages are "
            "required? Return only the decimal number."), "5", 0, {}),
    ]
    failures = []
    for name, messages, expected, auto, options in cases:
        for run in range(2):
            pair = {}
            for mode in (["unlimited", "auto"] if not run else ["auto", "unlimited"]):
                response, stats = ask(messages, reasoning_budget=mode, **options)
                ok = grade(expected, response) and stats["finish"] != "length"
                assert stats["budget"] == (auto if mode == "auto" else 0)
                print(json.dumps(dict(case=name, run=run, mode=mode, ok=ok, **stats)), flush=True)
                if not ok:
                    failures.append((name, run, mode))
                pair[mode] = response
            if not auto:
                for key in ("reasoning_content", "content"):
                    assert pair["unlimited"].get(key) == pair["auto"].get(key), name

    # A separate sampled check uses the local client's temperature. Never
    # execute generated calls. Keep the exact-greedy gate above independent.
    for name, messages, expected, auto, options in cases[:3]:
        for seed in (5, 17, 33):
            for mode in (["auto", "unlimited"] if seed == 17 else ["unlimited", "auto"]):
                response, stats = ask(messages, reasoning_budget=mode, temperature=0.6,
                                      seed=seed, **options)
                ok = grade(expected, response) and stats["finish"] != "length"
                print(json.dumps(dict(case=name, seed=seed, mode=mode, ok=ok, **stats)), flush=True)
                if not ok:
                    failures.append((name, seed, mode))

    # Balance which mode pays for prefill within both sampling regimes.
    rng = random.Random(1212)
    for idx in range(36):
        x, y = rng.randrange(100, 1000), rng.randrange(100, 1000)
        if idx % 3 == 0:
            x, y = 999, rng.randrange(1, 999)
        messages = user(f"What is {x} plus {y}? Return just the number.")
        for mode in (["unlimited", "auto"] if idx % 4 < 2 else ["auto", "unlimited"]):
            response, stats = ask(messages, reasoning_budget=mode,
                                  temperature=0.6 if idx % 2 else 0, seed=500 + idx)
            ok = grade(str(x + y), response) and stats["finish"] == "stop"
            print(json.dumps(dict(case="carry", run=idx, mode=mode, ok=ok, **stats)), flush=True)
            if not ok:
                failures.append(("carry", idx, mode))

    # Negative control. A fixed budget is deliberately outside automatic
    # selection and should never change the subsequent default.
    for name, messages, expected, auto, options in cases[3:5] + cases[6:]:
        response, stats = ask(messages, reasoning_budget=128, **options)
        print(json.dumps(dict(case=name, mode="fixed128", ok=grade(expected, response),
                              answer_chars=len(response.get("content") or ""), **stats)), flush=True)
    prompt = user("Reply only with READY_7")
    for value in (0, -1, 2.5, True, "unrecognized", 1048577):
        try:
            ask(prompt, reasoning_budget=value)
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError(value)
    for kw in (dict(reasoning_effort="high"), dict(enable_thinking=False),
               dict(chat_template_kwargs={"reasoning_effort": "low"})):
        _, stats = ask(prompt, **kw)
        assert stats["budget"] == 0
    for stream in (False, True):
        message, stats = ask(prompt, reasoning_budget=1, stream=stream)
        assert stats["closed"] and 1 <= stats["reasoning"] <= 8
        assert stats["finish"] == "stop" and message["content"]
    _, default = ask(prompt)
    assert default["budget"] == 16
    assert not failures, failures
    print("Reasoning checks passed")


if __name__ == "__main__":
    main()
