"""Smoke-test a running Nemotron-H Quench server. Pass its /v1 URL and model ID."""
import argparse
import json
from urllib.parse import quote
from urllib.request import urlopen

from server_test import post, stream


TOOLS = [{"type": "function", "function": {"name": "lookup_color",
          "description": "Look up the display color for an item by its integer ID.",
          "parameters": {"type": "object", "properties": {"item_id": {"type": "integer"}},
                         "required": ["item_id"]}}}]


def plain_reply(base, model):
    body = {"model": model, "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
            "enable_thinking": False, "temperature": 0, "max_tokens": 32}
    status, text = post(base, body, timeout=30)
    assert status == 200, (status, text)
    reply = json.loads(text)
    choice = reply["choices"][0]
    assert reply["model"] == model, reply["model"]
    assert choice["message"]["content"].strip() == "pong" and choice["finish_reason"] == "stop", choice
    assert not choice["message"].get("reasoning_content"), choice
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("model")
    parser.add_argument("--return-to", help="Check a successful switch back to this model")
    parser.add_argument("--broken-model", action="append", default=[],
                        help="Check HTTP 500 and recovery after requesting this misconfigured alternate")
    args = parser.parse_args()
    base, model = args.base.rstrip("/"), args.model
    with urlopen(base + "/models/" + quote(model, safe=""), timeout=20) as r:
        assert json.load(r)["id"] == model

    body = plain_reply(base, model)
    body.pop("temperature")  # Also exercise Nemotron's default greedy settings.
    print("Plain completion: pong (stop)", flush=True)

    reasoning, content, calls, finish, usage, _ = stream(base, dict(body,
        messages=[{"role": "user", "content": "What is 17 times 24? Show your reasoning."}],
        enable_thinking=True, max_tokens=1024))
    assert reasoning.strip() and "408" in content and not calls and finish == "stop", (reasoning, content, calls, finish)
    assert usage["completion_tokens"] > 0, usage
    print(f"Streamed reasoning and answer: 408 ({usage['completion_tokens']} tokens)", flush=True)

    messages = [{"role": "user", "content": "Use lookup_color for item ID 17. "
                                           "After the tool replies, say only the color."}]
    tool_body = dict(body, tools=TOOLS, max_tokens=256, messages=messages)
    reasoning, content, calls, finish, _, _ = stream(base, tool_body)
    assert len(calls) == 1 and finish == "tool_calls", (content, calls, finish)
    call = calls[0]
    assert call["function"]["name"] == "lookup_color", call
    assert json.loads(call["function"]["arguments"]) == {"item_id": 17}, call
    history = messages + [
        {"role": "assistant", "content": content or None, "reasoning_content": reasoning,
         "tool_calls": [{k: call[k] for k in ("id", "type", "function")}]},
        {"role": "tool", "tool_call_id": call["id"], "content": "teal"},
    ]
    status, text = post(base, dict(tool_body, messages=history), timeout=30)
    assert status == 200, (status, text)
    choice = json.loads(text)["choices"][0]
    assert (choice["message"]["content"] or "").strip().lower().rstrip(".") == "teal" and choice["finish_reason"] == "stop", choice
    print("Tool round trip: lookup_color({item_id: 17}) → teal (stop)", flush=True)

    sampled = dict(body, temperature=0.8, top_k=20, top_p=0.95, seed=321)
    replies = []
    for _ in range(2):
        status, text = post(base, sampled, timeout=30)
        assert status == 200, (status, text)
        replies.append(json.loads(text))
    assert replies[0]["choices"] == replies[1]["choices"]
    usage = replies[-1]["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]
    print("Seeded sampling and exact prompt reuse passed", flush=True)

    for broken_model in args.broken_model:
        for _ in range(2):
            status, text = post(base, dict(body, model=broken_model), timeout=30)
            assert status == 500 and json.loads(text)["error"]["message"], (status, text)
        plain_reply(base, model)
        print(f"Recovered after failing twice to open {broken_model}", flush=True)
    if args.return_to:
        plain_reply(base, args.return_to)
        print(f"Switched back to {args.return_to}", flush=True)


if __name__ == "__main__":
    main()
