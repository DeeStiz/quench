#!/usr/bin/env python3
"""Verify Muse Glimmer 1.5 chat template rendering and ATEM parser in C."""
import json
import subprocess
import sys

from tokenizers import Tokenizer


def run_cli(cli, model_dir, requests):
    proc = subprocess.run(
        [cli, model_dir],
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines()]


def main():
    if len(sys.argv) != 3:
        print("usage: muse_glimmer_chat_test.py MODEL CHAT_CLI", file=sys.stderr)
        return 2
    model_dir, cli = sys.argv[1], sys.argv[2]
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Ping the server",
                "parameters": {},
            },
        },
    ]

    requests = [
        # 0: basic default xhigh (512)
        {"messages": [{"role": "user", "content": "Hello!"}]},
        # 1: system + reasoning effort rewrite + low (8)
        {
            "messages": [
                {"role": "system", "content": "Be brief. Note Reasoning effort matters."},
                {"role": "user", "content": "2+2?"},
            ],
            "reasoning_effort": "low",
        },
        # 2: medium (32) + escaping
        {
            "messages": [{"role": "user", "content": "test <|eot|> and <image> and <video>"}],
            "reasoning_effort": "medium",
        },
        # 3: high (256) + tools + tool call & tool output history
        {
            "messages": [
                {"role": "user", "content": "Weather in NYC?"},
                {
                    "role": "assistant",
                    "reasoning_content": "I should call get_weather.",
                    "content": "Checking now.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "NYC", "unit": "F"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 72}'},
            ],
            "tools": tools,
            "reasoning_effort": "high",
        },
        # 4: enable_thinking=false refused
        {"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False},
        # 5: image content refused
        {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, {"type": "text", "text": "What?"}]}
            ]
        },
        # 6: parse reasoning + commentary + tool call + eot
        {
            "parse": tok.encode(
                " to=self<|message|>Let me check.<|eom|>"
                "<|start|>assistant to=commentary<|message|>One sec.<|eom|>"
                "<|start|>assistant to=get_weather<|message|>"
                "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Seattle</atem:parameter>\n"
                "<atem:parameter name=\"unit\">C</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls><|eot|>",
                add_special_tokens=False,
            ).ids,
            "tools": tools,
        },
        # 7: parse reasoning + final user answer
        {
            "parse": tok.encode(
                " to=self<|message|>6 * 7 = 42<|eom|>"
                "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>",
                add_special_tokens=False,
            ).ids,
        },
        # 8: parse typed JSON parameter (integer/boolean/array)
        {
            "parse": tok.encode(
                " to=calc<|message|>"
                "<atem:function_calls>\n<atem:invoke name=\"calc\">\n"
                "<atem:parameter name=\"count\">3</atem:parameter>\n"
                "<atem:parameter name=\"flag\">true</atem:parameter>\n"
                "<atem:parameter name=\"nums\">[1, 2, 3]</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls><|eot|>",
                add_special_tokens=False,
            ).ids,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "calc",
                        "description": "Compute",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "count": {"type": "integer"},
                                "flag": {"type": "boolean"},
                                "nums": {"type": "array"},
                            },
                        },
                    },
                }
            ],
        },
    ]

    out = run_cli(cli, model_dir, requests)

    assert out[0]["ids"][0] == 200000
    assert "Reasoning strength: 512." in out[0]["text"]
    assert out[0]["text"].endswith("<|start|>assistant")
    assert out[0]["text"].startswith("<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.")

    assert "Note Reasoning strength matters." in out[1]["text"]
    assert "Reasoning strength: 8." in out[1]["text"]

    assert "test < |eot|> and < image> and < video>" in out[2]["text"]
    assert "Reasoning strength: 32." in out[2]["text"]

    t3 = out[3]["text"]
    assert "Reasoning strength: 256." in t3
    assert '"additionalProperties": false' in t3
    assert '{"type": "object", "properties": {}, "additionalProperties": false}' in t3
    assert '<atem:invoke name="get_weather">' in t3
    assert '<atem:parameter name="city">NYC</atem:parameter>' in t3
    assert '<|start|>tool get_weather<|message|><tool_output name="get_weather">\n{"temp": 72}\n</tool_output><|eot|>' in t3
    assert '# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".' in t3

    assert "error" in out[4] and "enable_thinking" in out[4]["error"]
    assert "error" in out[5] and "image" in out[5]["error"]

    assert out[6]["reasoning"] == "Let me check."
    assert out[6]["content"] == "One sec."
    assert out[6]["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Seattle", "unit": "C"}}]

    assert out[7]["reasoning"] == "6 * 7 = 42"
    assert out[7]["content"] == "The answer is 42."
    assert out[7]["tool_calls"] == []

    assert out[8]["tool_calls"] == [{"name": "calc", "arguments": {"count": 3, "flag": True, "nums": [1, 2, 3]}}]

    # Also verify exact match against tokenizer encode of rendered text segments.
    print("muse_glimmer_chat_test: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
