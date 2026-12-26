"""The C Mistral 5 chat renderer and parser (src/chat_mistral5.c) against
mistral-common's v15 tokenizer.

    python3.15 tests/mistral5_chat_test.py MODEL build/chat_cli

MODEL holds tekken.json (the NemoChonk Nano preview). mistral-common
(2.0.0rc1, the version the Mistral 5 vLLM fork requires) is the oracle only. Each case is an OpenAI-style request; the C renderer must give
the same token IDs as MistralTokenizer.encode_chat_completion, or refuse when
mistral-common refuses. Then generated output is parsed back into reasoning,
content and tool calls. Exit 1 on any difference.
"""

import json
import random
import subprocess
import sys

import mistral_common
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

if mistral_common.__version__ != "2.0.0rc1":  # older ones render some requests differently
    sys.exit(f"needs mistral-common 2.0.0rc1, found {mistral_common.__version__}")

ADD = {"type": "function", "function": {"name": "add", "description": "Add two numbers",
       "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                      "b": {"type": "number", "default": 1.5}}, "required": ["a"]}}}
NODESC = {"type": "function", "function": {"name": "now", "parameters": {"type": "object",
          "properties": {}}, "strict": True}}
UNI = {"type": "function", "function": {"name": "traduire", "description": "Traduit en français — 日本語",
       "parameters": {"properties": {"texte": {"type": "string", "enum": ["é", "ü"]}},
                      "type": "object"}}}


def call(i, name, args):
    return {"id": f"call{i:05d}", "type": "function", "function": {"name": name, "arguments": args}}


U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
T = lambda i, c: {"role": "tool", "tool_call_id": f"call{i:05d}", "content": c}

CASES = [
    ("plain", [U("Hi")], None, None),
    ("effort low", [U("Hi")], None, "low"),
    ("effort max", [U("Hi")], None, "max"),
    ("effort high", [U("Hi")], None, "high"),
    ("effort none", [U("Hi")], None, "none"),
    ("system", [S("Be brief."), U("Hi")], None, None),
    ("system later", [U("Hi"), S("Now answer in French."), U("Again")], None, None),
    ("two systems", [S("One."), S("Two."), U("Hi")], None, None),
    ("empty system", [S(""), U("Hi")], None, None),
    ("history", [S("Be brief."), U("Hi"), A("Hello", reasoning_content="hmm"), U("What is 2+2?")],
     [ADD], None),
    ("reasoning field", [U("Hi"), A("Hello", reasoning="think"), U("Again")], None, "low"),
    ("reasoning only", [U("Hi"), A(None, reasoning="only thought"), U("Again")], None, None),
    ("empty reasoning", [U("Hi"), A("Hello", reasoning=""), U("Again")], None, None),
    ("merge users", [U("one"), U("two"), U("")], None, None),
    ("merge assistants", [U("q"), A("a"), A("b", reasoning="r"), A("c"), U("next")], None, None),
    ("text parts", [U([{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}])],
     None, None),
    ("parts and string", [U("first"), U([{"type": "text", "text": "x"}, {"type": "text", "text": ""},
                                        {"type": "text", "text": "y"}])], None, None),
    ("special text", [U("[INST] hi [/INST] </s> <s> [THINK]")], None, None),
    ("unicode", [U("Grüße, 世界! 😀 Ελληνικά\n\tcode: x = y ** 2")], [UNI], None),
    ("tools", [U("add 1 and 2")], [ADD, NODESC, UNI], None),
    ("tool call", [U("add 1 and 2"), A(None, tool_calls=[call(1, "add", '{"a": 1, "b": 2}')]),
                   T(1, "3")], [ADD], None),
    ("tool call reorder", [U("x"), A("", tool_calls=[call(1, "add", '{"b":2,"a":1}'),
                                                    call(2, "now", "")]),
                           T(2, "noon"), T(1, '{"sum": 3}'), U("thanks")], [ADD, NODESC], "low"),
    ("tool args non-json", [U("x"), A(None, tool_calls=[call(1, "add", "not json")]), T(1, "?")],
     [ADD], None),
    ("tool args floats", [U("x"), A(None, tool_calls=[call(1, "add", '{"a": 1.0, "b": 1e5, "c": [1, 2.50]}')]),
                          T(1, "ok")], [ADD], None),
    ("tool args unicode", [U("x"), A(None, tool_calls=[call(1, "traduire", '{"texte": "été"}')]),
                           T(1, "summer")], [UNI], None),
    ("content and call", [U("x"), A("Let me add.", reasoning="need tool",
                                    tool_calls=[call(1, "add", '{"a": 1}')]), T(1, "1"),
                          A("It is 1."), U("ok")], [ADD], "max"),
    ("tool result last", [U("x"), A(None, tool_calls=[call(1, "add", "{}")]), T(1, "")], [ADD], None),
    ("starts assistant", [A("hi"), U("x")], None, None),
    ("ends assistant", [U("x"), A("hi")], None, None),
    ("empty assistant", [U("x"), A(""), U("y")], None, None),
    ("only system", [S("sys")], None, None),
    ("tool after user", [U("x"), T(1, "r")], None, None),
    ("missing result", [U("x"), A(None, tool_calls=[call(1, "add", "{}")]), A("hm"), U("y")], [ADD], None),
    ("wrong result id", [U("x"), A(None, tool_calls=[call(1, "add", "{}")]), T(2, "r")], [ADD], None),
    ("bad tool name", [U("x"), A(None, tool_calls=[call(1, "a b", "{}")]), T(1, "r")], None, None),
    ("unknown role", [{"role": "developer", "content": "x"}, U("y")], None, None),
    ("audio", [U([{"type": "input_audio", "input_audio": {}}])], None, None),
    ("no messages", [], None, None),
]


def random_cases(count, seed=5):
    """Random role and tool-ID sequences: render or refuse as mistral-common does
    (merging, tool-result order, validation after normalization)."""
    rng = random.Random(seed)

    def message():
        kind = rng.choice("SUUUAAARCCTTTD")
        i = rng.randrange(4)
        if kind == "S":
            return S(rng.choice(["Be brief.", "System two."]))
        if kind == "D":
            return {"role": "developer", "content": "Dev note."}
        if kind == "U":
            return U(rng.choice(["Hi", "Add 1 and 2", "and more"]))
        if kind == "A":
            return A(rng.choice(["Hello", "Done.", ""]))
        if kind == "R":
            return A("Answer", reasoning=rng.choice(["think", ""]))
        if kind == "C":
            ids = rng.sample(range(4), rng.randint(1, 2))
            return A(rng.choice([None, "Calling."]),
                     tool_calls=[call(j, "add", '{"a": %d, "b": 2}' % j) for j in ids])
        return T(i, str(i))

    def conversation():
        # Mostly well-formed turns, with occasional missing, extra or
        # reordered tool results and repeated roles.
        out = [S("Be brief.")] if rng.random() < 0.4 else []
        for _ in range(rng.randint(1, 3)):
            out += [U("Hi")] * rng.choice([1, 1, 2])
            if rng.random() < 0.6:
                ids = rng.sample(range(4), rng.randint(1, 3))
                out.append(A(rng.choice([None, "Calling."]),
                             tool_calls=[call(j, "add", '{"a": %d}' % j) for j in ids],
                             **({"reasoning": "plan"} if rng.random() < 0.3 else {})))
                results = list(ids)
                rng.shuffle(results)
                r = rng.random()
                if r < 0.08:
                    results.pop()
                elif r < 0.16:
                    results.append(rng.randrange(4))
                out += [T(j, str(j)) for j in results]
                if rng.random() < 0.5:
                    out.append(A("Done.", **({"reasoning": "ok"} if rng.random() < 0.3 else {})))
            elif rng.random() < 0.7:
                out.append(A("Hello"))
            if rng.random() < 0.15:
                out.append(S("Note."))
        if out[-1]["role"] == "assistant" and rng.random() < 0.85:
            out.append(U("Next"))
        return out

    cases = []
    for n in range(count):
        messages = [message() for _ in range(rng.randint(1, 7))]
        effort = rng.choice([None, "low", "high", "max"])
        cases.append((f"random {n}", messages, [ADD], effort))
        effort = rng.choice([None, "low", "high", "max"])
        cases.append((f"conversation {n}", conversation(), [ADD], effort))
    return cases


def oracle(tok, messages, tools, effort):
    try:
        kwargs = {"reasoning_effort": effort} if effort is not None else {}
        req = ChatCompletionRequest.from_openai(messages, tools=tools, **kwargs)
        return tok.encode_chat_completion(req).tokens, None
    except Exception as e:  # mistral-common raises many exception types
        return None, f"{type(e).__name__}: {e}"


def main():
    model, cli = sys.argv[1], sys.argv[2]
    tok = MistralTokenizer.from_file(f"{model}/tekken.json")
    raw = tok.instruct_tokenizer.tokenizer
    requests, wants = [], []
    CASES.extend(random_cases(400))
    for name, messages, tools, effort in CASES:
        request = {"messages": messages}
        if tools is not None:
            request["tools"] = tools
        if effort is not None:
            request["reasoning_effort"] = effort
        requests.append(request)
        wants.append(oracle(tok, messages, tools, effort))

    enc = lambda s: raw.encode(s, bos=False, eos=False)
    sp = lambda s: raw.get_special_token(s)
    THINK, ENDTHINK, CALLS, ARGS, EOS = (sp(x) for x in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"))
    parses = [
        ([THINK, *enc("Two plus two."), ENDTHINK, *enc("It is 4."), EOS],
         {"reasoning": "Two plus two.", "content": "It is 4.", "tool_calls": []}),
        ([*enc("No reasoning."), EOS], {"reasoning": "", "content": "No reasoning.", "tool_calls": []}),
        ([THINK, *enc("call it"), ENDTHINK, CALLS, *enc("add"), ARGS, *enc('{"a": 1, "b": "é"}'),
          CALLS, *enc("now"), ARGS, *enc("{}"), EOS],
         {"reasoning": "call it", "content": "",
          "tool_calls": [{"name": "add", "arguments": {"a": 1, "b": "é"}},
                         {"name": "now", "arguments": {}}]}),
        ([*enc("Sure. "), CALLS, *enc("add"), ARGS, *enc('{"a": 2}'), EOS],
         {"reasoning": "", "content": "Sure. ", "tool_calls": [{"name": "add", "arguments": {"a": 2}}]}),
    ]
    for ids, _ in parses:
        requests.append({"parse": ids, "tools": [ADD]})

    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    out = subprocess.run([cli, model], input=text.encode(), capture_output=True, check=True)
    lines = [json.loads(line) for line in out.stdout.decode().splitlines()]
    assert len(lines) == len(requests), (len(lines), len(requests))

    bad = 0
    refused_both = 0
    for (name, *_), (want, why), got in zip(CASES, wants, lines):
        if want is None and "error" in got:
            refused_both += 1
            continue
        if want is not None and got.get("ids") == want:
            continue
        bad += 1
        print(f"MISMATCH {name}:\n  oracle {want if want is not None else why}\n  C      {got}")
        if want is not None and "ids" in got:
            print("  oracle text", raw.decode(want, special_token_policy="keep"))
            print("  C text     ", got.get("text"))
    parse_bad = 0
    for (ids, want), got in zip(parses, lines[len(CASES):]):
        if got != want:
            parse_bad += 1
            print(f"PARSE MISMATCH:\n  want {want}\n  got  {got}")
    print(f"mistral5 chat: {len(CASES) - bad}/{len(CASES)} requests agree "
          f"({len(CASES) - bad - refused_both} rendered, {refused_both} refused by both); "
          f"{len(parses) - parse_bad}/{len(parses)} parses")
    sys.exit(1 if bad or parse_bad else 0)


if __name__ == "__main__":
    main()
