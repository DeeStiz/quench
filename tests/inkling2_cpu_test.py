"""CPU-only verification for the Phase 2 adapter boundary and Inkling-2-Loop
checkpoint inspector, tokenizer, chat renderer, and streaming response parser.

Safe to run while a live server occupies the GPU.

    $PY tests/inkling2_cpu_test.py INKLING_MODEL [QWEN4_MODEL]
"""

import ctypes as ct
import json
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def check_inspect_and_arch(inkling_model: Path, qwen_model: Path | None) -> None:
    out = subprocess.check_output([str(ROOT / "build/quench"), "inspect", str(inkling_model)])
    info = json.loads(out)
    assert info["shards"] == 4 and info["tensors"] == 1627, info

    lib = ct.CDLL(str(ROOT / "build/stage_device.dylib"))
    lib.qd_detect_arch.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_size_t]
    lib.qd_detect_arch.restype = ct.c_int
    lib.qd_arch_name.argtypes = [ct.c_int]
    lib.qd_arch_name.restype = ct.c_char_p
    err = ct.create_string_buffer(256)

    a_ink = lib.qd_detect_arch(str(inkling_model).encode(), err, 256)
    assert a_ink == 2 and lib.qd_arch_name(a_ink) == b"inkling2_loop", (a_ink, err.value)
    if qwen_model and qwen_model.exists():
        a_qw = lib.qd_detect_arch(str(qwen_model).encode(), err, 256)
        assert a_qw == 1 and lib.qd_arch_name(a_qw) == b"qwen4", (a_qw, err.value)


def check_tokenizer(inkling_model: Path, tok) -> int:
    samples = [
        "",
        "Hello, world!",
        "   \n\t  multiple   spaces \r\n\r\n",
        "Don't stop! We're testing contractions: I've, you'll, they'd, it's, can't.",
        "Numbers: 0 1 12 123 1234 12345 123456 3.1415926535 1e-6 0xDEADBEEF",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "CamelCaseIdentifier HTTPServerResponse JSONParser2HTML _private_var __dunder__",
        "Unicode: café naïve résumé — 中文测试 日本語 한국어 العربية Привет мир 🚀😀👍🏽",
        "<|message_user|><|content_text|>Hello<|end_message|><|content_model_end_sampling|>",
        (ROOT / "src/adapter.c").read_text(),
    ]
    cli = str(ROOT / "build/tokenizer_cli")
    lines = []
    for s in samples:
        lines.append(json.dumps({"text": s, "special": False}))
        lines.append(json.dumps({"text": s, "special": True}))
    out = subprocess.run(
        [cli, str(inkling_model)],
        input=("\n".join(lines) + "\n").encode(),
        capture_output=True,
        check=True,
    )
    got = [json.loads(line) for line in out.stdout.decode().splitlines()]
    mismatches = 0
    for i, s in enumerate(samples):
        # Special=True matches HF default tokenizer.encode(..., add_special_tokens=False)
        # (HF still splits on added special tokens when split_special_tokens=False).
        want_sp = tok.encode(s, add_special_tokens=False)
        have_sp = got[2 * i + 1]
        if have_sp != want_sp:
            mismatches += 1
            print(f"TOK MISMATCH (special=True) sample {i}: len {len(have_sp)} vs {len(want_sp)}")
        # Round-trip decode check for ordinary encode.
        have_ord = got[2 * i]
        if "<|" not in s and have_ord != want_sp:
            mismatches += 1
            print(f"TOK MISMATCH (ordinary) sample {i}: len {len(have_ord)} vs {len(want_sp)}")
    return mismatches


def check_chat(inkling_model: Path, tok) -> int:
    bash = {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command with <xml> & café 中文.",
            "parameters": {
                "type": "object",
                "properties": {
                    "z_timeout": {"type": "integer"},
                    "a_cmd": {"type": "string"},
                },
                "required": ["a_cmd"],
            },
        },
    }
    write = {
        "name": "write",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    }

    cases = [
        {"messages": [{"role": "user", "content": "Hello"}]},
        {"messages": [{"role": "system", "content": "You are concise."}, {"role": "user", "content": "Hi"}], "tools": [bash, write]},
        {"messages": [{"role": "system", "content": "Only system."}]},
        {"messages": [{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}, {"role": "user", "content": "U"}]},
        *({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": e}
          for e in ("none", "minimal", "low", "medium", "high", "xhigh", "max")),
        {
            "messages": [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Run ls and read ok.json"},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me run bash and write.",
                    "content": "Sure!",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"z_timeout": 30, "a_cmd": "ls -la", "nested": {"b": 2, "a": 1}}}},
                        {"id": "c2", "type": "function", "function": {"name": "write", "arguments": {"path": "ok.json"}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"},
                {"role": "tool", "name": "write", "tool_call_id": "c2", "content": "done"},
                {"role": "assistant", "reasoning_content": "All good.", "content": ""},
                {"role": "user", "content": [{"type": "text", "text": "Look:"}, {"type": "image_url", "image_url": {"url": "x"}}, " end"]},
            ],
            "tools": [bash, write],
        },
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}]},
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "bash", "arguments": {"a_cmd": "pwd"}}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "/tmp"},
            ]
        },
    ]

    string_arg_case = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"z":1,"a":"hi"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
    }
    string_arg_hf = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"z": 1, "a": "hi"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
    }

    def enc_seq(pieces):
        ids = []
        for p in pieces:
            tid = tok.convert_tokens_to_ids(p)
            if tid is not None and p.startswith("<|") and p.endswith("|>"):
                ids.append(tid)
            else:
                ids.extend(tok.encode(p, add_special_tokens=False))
        return ids

    parse_cases = [
        (
            enc_seq(["<|message_model|>", "<|content_thinking|>", "Step 1. Café 😀", "<|end_message|>",
                     "<|message_model|>", "<|content_text|>", "Hello world!", "<|end_message|>",
                     "<|content_model_end_sampling|>"]),
            {"reasoning": "Step 1. Café 😀", "content": "Hello world!", "tool_calls": []},
        ),
        (
            enc_seq(["<|message_model|>", "<|content_thinking|>", "Call bash", "<|end_message|>",
                     "<|message_model|>", "bash", "<|content_invoke_tool_json|>", '{"name":"bash","args":{"a_cmd":"ls","z_timeout":5}}', "<|end_message|>",
                     "<|message_model|>", "write", "<|content_invoke_tool_json|>", '{"name":"write","args":{"path":"a.txt"}}', "<|end_message|>",
                     "<|content_model_end_sampling|>"]),
            {
                "reasoning": "Call bash",
                "content": "",
                "tool_calls": [
                    {"name": "bash", "arguments": {"a_cmd": "ls", "z_timeout": 5}},
                    {"name": "write", "arguments": {"path": "a.txt"}},
                ],
            },
        ),
        (
            enc_seq(["<|message_model|>", "<|content_thinking|>", "P1", "<|end_message|>",
                     "<|message_model|>", "<|content_text|>", "T1", "<|end_message|>",
                     "<|message_model|>", "<|content_thinking|>", "P2", "<|end_message|>",
                     "<|message_model|>", "<|content_text|>", "T2", "<|end_message|>",
                     "<|content_model_end_sampling|>"]),
            {"reasoning": "P1P2", "content": "T1T2", "tool_calls": []},
        ),
    ]

    lines = [json.dumps(c) for c in cases]
    lines.append(json.dumps(string_arg_case))
    for ids, _ in parse_cases:
        lines.append(json.dumps({"parse": ids, "tools": [bash, write], "reasoning": True}))

    out = subprocess.run(
        [str(ROOT / "build/chat_cli"), str(inkling_model)],
        input=("\n".join(lines) + "\n").encode(),
        capture_output=True,
        check=True,
    )
    got = [json.loads(line) for line in out.stdout.decode().splitlines()]

    failures = 0
    for i, c in enumerate(cases):
        kw = {}
        if "tools" in c:
            kw["tools"] = c["tools"]
        if "reasoning_effort" in c:
            kw["reasoning_effort"] = c["reasoning_effort"]
        want_text = tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True, **kw)
        want_ids = tok.apply_chat_template(c["messages"], tokenize=True, add_generation_prompt=True, **kw)["input_ids"]
        if got[i] != {"ids": want_ids, "text": want_text}:
            failures += 1
            print(f"CHAT RENDER MISMATCH {i}")

    want_text = tok.apply_chat_template(string_arg_hf["messages"], tokenize=False, add_generation_prompt=True)
    want_ids = tok.apply_chat_template(string_arg_hf["messages"], tokenize=True, add_generation_prompt=True)["input_ids"]
    if got[len(cases)] != {"ids": want_ids, "text": want_text}:
        failures += 1
        print("CHAT STRING_ARG MISMATCH")

    for j, (_, want) in enumerate(parse_cases):
        if got[len(cases) + 1 + j] != want:
            failures += 1
            print(f"CHAT PARSE MISMATCH {j}")
    return failures


def main() -> int:
    inkling_model = Path(sys.argv[1])
    qwen_model = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    check_inspect_and_arch(inkling_model, qwen_model)
    tok = AutoTokenizer.from_pretrained(str(inkling_model))
    t_fail = check_tokenizer(inkling_model, tok)
    c_fail = check_chat(inkling_model, tok)
    print(f"inkling2 CPU suite: tokenizer mismatches={t_fail}, chat mismatches={c_fail}")
    return 1 if (t_fail or c_fail) else 0


if __name__ == "__main__":
    sys.exit(main())
