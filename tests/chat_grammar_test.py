"""Random replies from the reply grammars, read back with each family's reader,
and replies as the family's template writes them, which the grammar must take.

    python tests/chat_grammar_test.py build/chat_grammar_cli build/chat_cli [MODEL ...]

It makes a small tokenizer for every family (for Gemma 4 a made-up one of the
real size, which its loader insists on), and then checks the MODELs given.
"""

import base64
import itertools
import json
import random
import re
import string
import subprocess
import sys
import tempfile
from pathlib import Path

from json_grammar_test import untidy_schema, valid

ROOT = Path(__file__).resolve().parent.parent
SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CHATML = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
          "<tool_response>", "</tool_response>"]
# model_type and added tokens
FAMILIES = {
    "qwen4": (None, CHATML),
    "qwen4_exp": (None, CHATML),
    "qwen3_5": ("qwen3_5_text", CHATML),
    "nemotron_h": ("nemotron_h", CHATML + ["</s>"]),
    "dory2": ("dory2", CHATML + ["</s>"]),
    "lfm3": ("lfm3", CHATML + ["<function=", "</function>", "<parameter=", "</parameter>"]),
    "qwen3": ("qwen3", CHATML),
    "qwen3, prompts open <think>": ("qwen3", CHATML),
    "llama": ("llama", ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
                        "<|eom_id|>", "<|eot_id|>", "<|python_tag|>"]),
    "glm": ("glm4_moe_lite", ["<|endoftext|>", "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>",
                              "<|observation|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
                              "</tool_response>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]),
    "gpt_oss": ("gpt_oss", ["<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|constrain|>",
                            "<|return|>", "<|endoftext|>", "<|call|>"]),
    "muse_glimmer": ("muse_glimmer_text", ["<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>",
                                          "<|eot|>", "<|eom|>"]),
    "inkling2": ("inkling2_loop", ["<|endoftext|>", "<|message_system|>", "<|message_user|>", "<|message_model|>",
                                  "<|message_tool|>", "<|content_text|>", "<|content_thinking|>",
                                  "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
                                  "<|content_tool_error|>", "<|content_xml|>", "<|end_message|>",
                                  "<|content_model_end_sampling|>"]),
    "mistral5": (None, ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
                        "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]),
    "mistral4": (None, ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
                        "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]),
    "gemma4": ("gemma4_text", None),
    "gemma4, E2B and E4B": ("gemma4_text", None),
}
# The IDs that src/tokenizer_hf.c checks.
GEMMA = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<|tool>": 46, "<tool|>": 47, "<|tool_call>": 48,
         "<tool_call|>": 49, "<|tool_response>": 50, "<tool_response|>": 51, '<|"|>': 52, "<|think|>": 98,
         "<|channel>": 100, "<channel|>": 101, "<|turn>": 105, "<turn|>": 106, "<|image>": 255999, "<|audio>": 256000,
         "<|image|>": 258880, "<|audio|>": 258881, "<image|>": 258882, "<audio|>": 258883, "<|video|>": 258884}
GEMMA_VOCAB, GEMMA_MERGES = 262144, 514906
# With thinking off, replies held to a form still may start with reasoning here:
# two families cannot turn it off, and Gemma 4's larger models get an empty thought.
MAY_THINK = {"gemma4", "mistral5", "muse_glimmer"}
# In the form of Qwen3's own template.
TEMPLATE = (
    "{% if tools %}<|im_start|>system\n{% for t in tools %}{{ t|tojson }}\n{% endfor %}<|im_end|>\n{% endif %}"
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}{% for c in m.tool_calls or [] %}"
    "{% if not loop.first %}\n{% endif %}<tool_call>\n{\"name\": \"{{ c.function.name }}\", \"arguments\": "
    "{% if c.function.arguments is string %}{{ c.function.arguments }}{% else %}{{ c.function.arguments|tojson }}"
    "{% endif %}}\n</tool_call>{% endfor %}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
)
# In the form of Llama 3's, whose own template takes one call at a time.
LLAMA = (
    "{% if tools %}<|start_header_id|>system<|end_header_id|>\n\n{% for t in tools %}{{ t|tojson }}\n{% endfor %}"
    "<|eot_id|>{% endif %}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}"
    "{% for c in m.tool_calls or [] %}{% if not loop.first %}; {% endif %}{\"name\": \"{{ c.function.name }}\", "
    "\"parameters\": {% if c.function.arguments is string %}{{ c.function.arguments }}{% else %}"
    "{{ c.function.arguments|tojson }}{% endif %}}{% endfor %}<|eot_id|>{% endfor %}"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)
# In the form of GLM-4.7-Flash's.
GLM = (
    "[gMASK]<sop>{% if tools %}<|system|>\n{% for t in tools %}{{ t|tojson }}\n{% endfor %}{% endif %}"
    "{% for m in messages %}{% if m.role == 'tool' %}{% if loop.first or messages[loop.index0 - 1].role != 'tool' %}"
    "<|observation|>{% endif %}<tool_response>{{ m.content }}</tool_response>{% else %}<|{{ m.role }}|>"
    "{% if m.role == 'assistant' %}</think>{% endif %}{{ m.content }}{% for c in m.tool_calls or [] %}"
    "<tool_call>{{ c.function.name }}{% for k, v in c.function.arguments.items() %}<arg_key>{{ k }}</arg_key>"
    "<arg_value>{{ v if v is string else v|tojson }}</arg_value>{% endfor %}</tool_call>{% endfor %}{% endif %}"
    "{% endfor %}<|assistant|>{{ '</think>' if enable_thinking is false else '<think>' }}"
)
HARMONY = (
    "<|start|>system<|message|>Reasoning: {{ reasoning_effort }}<|end|>"
    "{% for m in messages %}<|start|>{{ m.role }}{% if m.role == 'assistant' %}<|channel|>final{% endif %}"
    "<|message|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}"
)
STOPS = ["<|observation|>", "<|eot_id|>", "<|im_end|>", "</s>", "<|eot|>", "<|content_model_end_sampling|>", "<|tool_response>", "<turn|>"]
# Tokens that cross the seams of a reply's structure.
PIECES = ['{"', '":', '": ', '", "', '"}', '"]', "}}", '{"a', "\n\n", ">\n", "\n<", "</", "=\"", "\n</", "</parameter",
          ">\n<", "true", "null", "false", '"\n', "\r\n", "&lt;", "é", "日本", "\U0001f600", " to", "=self", "=user",
          "assistant", 'name="', '">', "Paris", "12", "-1", ".5", "call:",
          '"name"', '"parameters"', '"arguments"', ': {}', "</atem:parameter>", "</atem:invoke>", "\n</parameter>\n", "</function>", "</tool_call>", '<|"|', "</arg", "_value>", "</arg_value"]


def byte_names():
    plain = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    names, extra = {}, 0
    for byte in range(256):
        names[byte] = chr(byte) if byte in plain else chr(256 + extra)
        extra += byte not in plain
    return names


def write_gemma(root, small):
    """Gemma 4's control IDs and byte tokens, and otherwise made-up words. No merges, so text becomes single letters."""
    taken = set(GEMMA.values())
    free = (i for i in range(GEMMA_VOCAB) if i not in taken)
    words = [f"<0x{b:02X}>" for b in range(256)] + [chr(b) for b in range(33, 127)] + ["\n", "▁"]
    words += [w.replace(" ", "▁") for w in PIECES]
    words += map("".join, itertools.product(string.ascii_lowercase + '"\\{}[]:,\n▁>=_', repeat=4))
    vocab = GEMMA | dict(zip(dict.fromkeys(words), free))
    split = {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False}
    (root / "tokenizer.json").write_text(json.dumps({
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": split,
        "model": {"type": "BPE", "byte_fallback": True, "vocab": vocab, "merges": [0] * GEMMA_MERGES},
        "added_tokens": [{"id": i, "content": s, "special": True} for s, i in GEMMA.items()],
    }))
    (root / "config.json").write_text(json.dumps({"model_type": "gemma4_text"}))
    # The part of the templates by which src/tokenizer.c tells them apart.
    (root / "chat_template.jinja").write_text("" if small else "{{- '<|channel>thought\\n<channel|>' -}}")


def write_tokenizer(root, family):
    model_type, specials = FAMILIES[family]
    if model_type == "gemma4_text":
        return write_gemma(root, family != "gemma4")
    letters = string.ascii_lowercase + '"\\{}[]:,\n </>=_'
    pick = random.Random(5)
    words = list(PIECES)
    while len(words) < 700:
        word = "".join(pick.choice(letters) for _ in range(pick.randint(2, 4)))
        if word not in words:
            words.append(word)
    pieces = [bytes([b]) for b in range(256)] + [w.encode() for w in words]
    if family in ("mistral5", "mistral4"):
        source = (ROOT / "src/tokenizer_tekken.c").read_text()
        key = "k_pattern_single[] =" if family == "mistral4" else "k_pattern[] ="
        pattern = "".join(re.findall(r'^\s*"((?:[^"\\]|\\.)*)"', source.split(key)[1].split(";")[0], re.M))
        tekken = {
            "config": {"pattern": pattern.replace("\\\\", "\\"), "version": "v15",
                       "default_vocab_size": len(pieces) + 32, "default_num_special_tokens": 32},
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(p).decode()} for i, p in enumerate(pieces)],
            "special_tokens": [{"rank": i, "token_str": s} for i, s in enumerate(specials)],
        }
        if family == "mistral4":
            tekken["model_settings_builder"] = {"reasoning_effort": {
                "type": "enum", "values": ["none", "high"], "default": "none"}}
            (root / "config.json").write_text(json.dumps({
                "model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"],
                "text_config": {"model_type": "mistral4"}}))
        else:
            (root / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "M", "gdp": {"x": 1}}))
        (root / "tekken.json").write_text(json.dumps(tekken))
    elif family in ("qwen4", "qwen4_exp"):
        lines = [f"{base64.b64encode(p).decode()} {i}\n" for i, p in enumerate(pieces)]
        (root / "tiktoken.model").write_text("".join(lines))
        (root / "tokenizer_config.json").write_text(json.dumps(
            {"added_tokens_decoder": {str(len(pieces) + i): {"content": s} for i, s in enumerate(specials)}}))
        mt = "qwen4_exp" if family == "qwen4_exp" else "qwen4_moe"
        (root / "config.json").write_text(json.dumps({"model_type": mt}))
    else:
        names = byte_names()
        vocab = {"".join(names[b] for b in p): i for i, p in enumerate(pieces)}
        config = {"model_type": model_type}
        if family == "lfm3":
            config = {"model_type": "lfm3_vl", "text_config": {"model_type": "lfm3"}}
        if model_type == "qwen3":
            config |= {"architectures": ["Qwen3ForCausalLM"], "eos_token_id": len(pieces) + CHATML.index("<|im_end|>")}
            opens = "{% if enable_thinking %}<think>\n{% endif %}" if "open" in family else ""
            (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE + opens}))
        if model_type == "llama":
            config |= {"architectures": ["LlamaForCausalLM"], "eos_token_id": len(pieces) + specials.index("<|eot_id|>")}
            (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": LLAMA}))
        if family == "glm":
            config |= {"architectures": ["Glm4MoeLiteForCausalLM"], "eos_token_id": [
                len(pieces) + specials.index(s) for s in ("<|endoftext|>", "<|user|>", "<|observation|>")]}
            (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": GLM}))
        if family == "gpt_oss":
            config |= {"architectures": ["GptOssForCausalLM"], "eos_token_id": len(pieces) + specials.index("<|return|>")}
            (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": HARMONY}))
        (root / "tokenizer.json").write_text(json.dumps({
            "normalizer": None if family in ("lfm3", "glm", "gpt_oss") else {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [{"id": len(pieces) + i, "content": s, "special": True, "single_word": False,
                              "lstrip": False, "rstrip": False, "normalized": False}
                             for i, s in enumerate(specials)],
        }))
        (root / "config.json").write_text(json.dumps(config))


def tool(name, parameters=None, **more):
    function = {"name": name, "description": "d", **more}
    if parameters is not None:
        function["parameters"] = parameters
    return {"type": "function", "function": function}


WEATHER = tool("get_weather", {
    "type": "object",
    "properties": {
        "location": {"type": "string"},
        "days": {"type": ["integer", "null"]},
        "unit": {"enum": ["c", "f", None]},
    },
    "required": ["location"],
})
PLAN = tool("plan", {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 2, "maxLength": 9},
        "ok": {"type": "boolean"},
        "steps": {"type": "array", "items": {"type": "object", "properties": {"do": {"type": "string"}},
                                             "required": ["do"], "additionalProperties": False}, "maxItems": 3},
        "note": {"anyOf": [{"type": "string", "pattern": "^[a-z]+$"}, {"type": "null"}]},
        "size": {"type": "number", "minimum": 0},
        "ref": {"$ref": "#/$defs/color"},
    },
    "required": ["title", "steps", "ref"],
    "additionalProperties": False,
    "$defs": {"color": {"enum": ["red", "blue"]}},
}, strict=True)
FREE = tool("get", {"type": "object"})
BARE = tool("ping")
TOOLS = [WEATHER, PLAN, FREE, BARE]
# The same two functions for templates that want a type name in every property.
PLAIN = [
    tool("get_weather", {"type": "object", "properties": {"location": {"type": "string"}, "days": {"type": "integer"}}}),
    tool("plan", {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "steps": {"type": "array", "items": {"type": "object", "properties": {"do": {"type": "string"}}}},
            "ref": {"type": "string", "enum": ["red", "blue"]},
        },
        "required": ["title"],
    }, strict=True),
]
ANSWER = {
    "type": "object",
    "properties": {"city": {"type": "string", "maxLength": 12}, "n": {"type": "integer"},
                   "tags": {"type": "array", "items": {"enum": ["x", "y"]}, "maxItems": 2}},
    "required": ["city", "n"],
    "additionalProperties": False,
}
REQUESTS = [
    {"calls": "none", "schema": ANSWER},
    {"calls": "none", "schema": {"type": "object"}},
    {"calls": "none", "schema": {"type": ["integer", "string"], "maxLength": 3}},
    {"calls": "auto", "schema": ANSWER, "tools": TOOLS},
    {"calls": "auto", "tools": TOOLS},
    {"calls": "some", "tools": TOOLS},
    {"calls": "some", "tools": [PLAN]},
    {"calls": "auto", "one_call": True, "tools": TOOLS},
    {"calls": "some", "one_call": True, "tools": TOOLS},
    {"calls": "some", "one_call": True, "tools": TOOLS, "function": "plan"},
    {"calls": "some", "one_call": True, "tools": TOOLS, "function": "get", "schema": ANSWER},
    {"calls": "some", "one_call": True, "tools": TOOLS, "function": "ping"},
]


def call_like(rng):
    """A schema for content that can look like a call where calls are bare JSON."""
    if rng.random() < 0.2:
        return rng.choice([{}, {"type": "object"}, {"type": ["string", "object"]}])
    names = rng.sample(["name", "parameters", "arguments", "a"], rng.randrange(1, 5))
    values = [{}, {"type": "object"}, {"type": "string"}, {"type": "array", "items": {"type": "integer"}},
              {"const": {"name": "get", "parameters": {}}}, {"enum": ["get", "ping"]}]
    made = {"type": "object", "properties": {n: rng.choice(values) for n in names},
            "required": rng.sample(names, rng.randrange(len(names) + 1))}
    if rng.random() < 0.4:
        made["additionalProperties"] = rng.choice([True, {"type": "object"}, {"type": "string"}, False])
    if rng.random() < 0.3:
        made = {"anyOf": [made, {"const": {"name": "ping", "parameters": {}}}, {"type": "array", "items": made}]}
    return {"$ref": "#/$defs/x", "$defs": {"x": made}} if rng.random() < 0.2 else made


def untidy_parameters(rng):
    """An object schema whose members use keywords in any combination."""
    made = {"type": "object", "properties": {n: untidy_schema(rng, 1) for n in rng.sample("abc", rng.randrange(1, 4))}}
    if rng.random() < 0.6:
        made["required"] = rng.sample("abc", rng.randrange(1, 3))
    if rng.random() < 0.3:
        made["additionalProperties"] = untidy_schema(rng, 0)
    if rng.random() < 0.2:
        made = {"$ref": "#/$defs/all", "$defs": {"all": made}}
        if rng.random() < 0.3:
            made["required"] = ["a"]
    return made


class Tool:
    """A line-by-line JSON process."""

    def __init__(self, *command):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __call__(self, request):
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise SystemExit(f"{self.proc.args[0]} stopped on {json.dumps(request)[:300]}")
        return json.loads(line)

    def close(self):
        self.proc.stdin.close()
        return self.proc.wait()


def wrong_with(request, reply):
    """What a reply breaks of its request, or None."""
    if "bad" in reply:
        return reply["bad"]
    if not reply["stopped"]:
        return "the reader did not see the end"
    calls, mode = reply["tool_calls"], request["calls"]
    functions = {t["function"]["name"]: t["function"] for t in request.get("tools", [])}
    if mode == "none" and calls:
        return "a call without tools"
    if mode == "some" and (not calls or reply["content"].strip()):
        return "no call, or content beside it"
    if request.get("one_call") and len(calls) > 1:
        return f"{len(calls)} calls"
    if request.get("function") and calls[0]["name"] != request["function"]:
        return "another function"
    for call in calls:
        function = functions.get(call["name"])
        if not function:
            return "an unknown function"
        schema = function.get("parameters", {"properties": {}, "additionalProperties": False})
        if not isinstance(call["arguments"], dict) or not valid(schema, call["arguments"], schema):
            return "arguments that break the schema"
        if "parameters" not in function and call["arguments"]:
            return "arguments for a function without any"
    if request.get("schema") and mode in ("none", "auto"):
        if calls:
            return "content beside a call" if reply["content"].strip() else None
        try:
            value = json.loads(reply["content"])
        except ValueError:
            return "content that is not JSON"
        if not valid(request["schema"], value, request["schema"]):
            return "content that breaks the schema"
    return None


def gemma_properties(chat, grammar, fail):
    """A declaration can lack a single type while the grammar still restricts calls."""
    def tools(value, **extra):
        return [tool("get", {"type": "object", "properties": {"x": value},
                             "required": ["x"], "additionalProperties": False, **extra}, strict=True)]

    def render(spec):
        return chat({"messages": [{"role": "user", "content": "Use get."}], "tools": spec})

    for value, field in [
        ({}, "properties:{x:{}}"),
        ({"enum": ["A", "B"]}, 'enum:[<|"|>A<|"|>,<|"|>B<|"|>]'),
        ({"type": ["string", "null"]}, 'type:[<|"|>STRING<|"|>,<|"|>NULL<|"|>]'),
        ({"const": None}, 'const:null'),
        ({"oneOf": [{"const": 1}, {"const": 2}]}, 'oneOf:[{const:1},{const:2}]'),
        ({"const": {"type": "Aaa"}}, 'const:{type:<|"|>Aaa<|"|>}'),
        ({"type": "array", "items": {"type": "object", "properties": {"type": {"enum": ["A"]}}}},
         'properties:{type:{enum:[<|"|>A<|"|>]}}'),
    ]:
        got = render(tools(value))
        if field not in got.get("text", ""):
            fail("lost Gemma schema field", (value, got.get("error", got.get("text"))))

    ref = {"$ref": "#/$defs/tag"}
    spec = tools(ref, **{"$defs": {"tag": {"enum": ["A", "B"]}}})
    text = render(spec).get("text", "")
    if '$ref:<|"|>#/$defs/tag<|"|>' not in text or text.count('$defs:{tag:{enum:') != 1:
        fail("Gemma declaration needs one definition", text)
    for tag in ("A", "B", "C"):
        call = '<|tool_call>call:get{x:<|"|>' + tag + '<|"|>}<tool_call|><|tool_response>'
        out = grammar({"tools": spec, "calls": "some", "one_call": True, "text": call})
        if "error" in out or bool(out.get("complete") and out["accepted"] == out["count"]) != (tag in "AB"):
            fail("Gemma reference changed the legal values", (tag, out))
    spec = tools({"type": "array", "items": {"$ref": "#/definitions/tag"}},
                 definitions={"tag": {"type": "integer"}})
    if 'definitions:{tag:{type:<|"|>INTEGER<|"|>}}' not in render(spec).get("text", ""):
        fail("lost Gemma array item definition", spec)
    tree = {"type": "object", "properties": {"next": ref}}
    recursive = render(tools(ref, **{"$defs": {"tag": tree}})).get("text", "")
    if recursive.count("$ref:") != 2 or recursive.count("$defs:") != 1:
        fail("repeated Gemma definition", recursive)
    for bad in ([], [1], ["integer", "integer"], ["bad"], ["string", None], 1, "", None):
        if "error" not in render(tools({"type": bad})):
            fail("accepted malformed Gemma type", bad)
    for bad in ({"enum": ['a<|"|>b']}, {"$ref": 1}, {"properties": {"x,other": {}}},
                {"properties": {"$ref": {}}}, {"properties": []}, {"$defs": []}):
        if "error" not in render(tools(bad)):
            fail("accepted malformed Gemma declaration", bad)


def template_calls(chat, tools, count=2):
    """How the family's template writes two calls, up to the end of the reply, or None."""
    made = [("get_weather", {"location": "Paris <b>\"x\"</b>", "days": 3}),
            ("plan", {"title": "Go", "steps": [{"do": "a\nb"}, {"do": ""}], "ref": "red"})]
    calls = [{"id": f"call{i}abcd", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
             for i, (n, a) in enumerate(made[:count])]
    results = [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": "ok"} for c in calls]
    out = chat({"messages": [{"role": "user", "content": "Weather?"},
                             {"role": "assistant", "content": "", "tool_calls": calls}, *results],
                "tools": tools})
    text = out.get("text", "")
    # The last place that opens a call of the first function.
    starts = [text.rfind(o) for o in ("<|message_model|>get_weather", " to=get_weather<|message|>",
                                      "<|tool_call>call:get_weather{", "<tool_call>\n<function=get_weather>",
                                      '<tool_call>\n{"name": "get_weather"', '{"name": "get_weather", "parameters"',
                                      "[TOOL_CALLS]get_weather",
                                      "<tool_call>get_weather<arg_key>")]
    if max(starts) < 0: # Llama's own template takes only one
        return template_calls(chat, tools, 1) if count == 2 else None
    said = text[max(starts):]
    ends = [said.find(s) + len(s) for s in STOPS if s in said]
    return said[:min(ends)] if ends else None


def check_harmony(name, directory, cli, samples):
    # Harmony currently handles text and JSON content only.
    grammar = Tool(cli, str(directory))
    failures, replies = [], 0
    thought = "<|channel|>analysis<|message|>check<|end|><|start|>assistant"
    final = '<|channel|>final<|message|>{"ok":true}<|return|>'
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"], "additionalProperties": False}
    for reasoning in (False, True):
        for form in ({}, {"schema": schema}):
            request = {"calls": "none", "reasoning": reasoning, **form}
            out = grammar({**request, "samples": samples})
            if not out.get("replies"):
                failures.append(out)
            for reply in out.get("replies", []):
                replies += 1
                problem = wrong_with(request, reply)
                if problem:
                    failures.append(problem)
            for text, valid_reply in ((final, True), (thought + final, reasoning),
                                      (final.replace("final", "commentary"), False),
                                      (final.replace("<|return|>", "<|call|>"), False),
                                      (final.replace("true", "1"), not form),
                                      (thought + "<|return|>", False)):
                out = grammar({**request, "text": text})
                if "error" in out or (out["accepted"] == out["count"] and out["complete"]) != valid_reply:
                    failures.append((text, request, out))
    for calls in ("some", "auto"):
        if "error" not in grammar({"calls": calls, "tools": TOOLS, "samples": 1}):
            failures.append("accepted tools")
    if grammar.close():
        failures.append("bad exit status")
    print(f"{name}: {replies} replies, {len(failures)} failures")
    for failure in failures[:6]:
        print(f"FAIL {name}: {failure}"[:1500])
    return len(failures)


def check(name, directory, cli, chat_cli, samples, untidy, may_think):
    config = directory / "config.json"
    if config.exists() and json.loads(config.read_text()).get("model_type") == "gpt_oss":
        return check_harmony(name, directory, cli, samples)
    grammar, chat = Tool(cli, str(directory)), Tool(chat_cli, str(directory))
    failures = replies = 0

    def fail(what, detail):
        nonlocal failures
        failures += 1
        if failures <= 6:
            print(f"FAIL {name}: {what}: {detail}"[:1500])

    for request in REQUESTS:
        for reasoning in (False, True):
            out = grammar({**request, "reasoning": reasoning, "samples": samples})
            if "error" in out:
                fail(json.dumps(request)[:120], out["error"])
                continue
            if not out["replies"]:
                fail("no reply came to an end", json.dumps(request)[:150])
            held = request.get("schema") or request["calls"] == "some"
            thoughts = sum(bool(reply.get("reasoning")) for reply in out["replies"])
            if held and thoughts and not reasoning and not may_think:
                fail("reasoning with thinking off", f"{thoughts} of {len(out['replies'])}: {json.dumps(request)[:150]}")
            if held and not thoughts and reasoning and not name.startswith("llama"):
                fail("no reasoning with thinking on", json.dumps(request)[:150])
            for reply in out["replies"]:
                replies += 1
                problem = wrong_with(request, reply)
                if problem:
                    reply.pop("ids", None)
                    fail(problem, f"{json.dumps(request)[:200]}\n  {json.dumps(reply)}")

    # A string that looks like another value: written so that it reads back, or refused.
    for value in ({"type": ["string", "null"], "const": "null"}, {"type": ["integer", "string"], "enum": ["12"]},
                  {"type": ["string", "integer"], "minimum": 5}, {"type": "string", "const": "a\r\nb"},
                  {"type": "string", "enum": ["a\r\nb", "a\nb", "\r"]}):
        request = {"calls": "some", "one_call": True, "tools": [tool("get", {
            "type": "object", "properties": {"a": value}, "required": ["a"]}, strict=True)]}
        for reply in grammar({**request, "samples": 20}).get("replies", []):
            replies += 1
            if wrong_with(request, reply):
                fail("a string read as another type", f"{value} {reply['tool_calls']}")

    rng, taken = random.Random(name), 0
    for _ in range(untidy):
        request = {"calls": "some", "one_call": True, "tools": [tool("get", untidy_parameters(rng), strict=True)]}
        out = grammar({**request, "samples": 4})
        taken += "error" not in out
        for reply in out.get("replies", []):
            replies += 1
            problem = wrong_with(request, reply)
            if problem:
                fail(problem, f"{json.dumps(request['tools'][0]['function']['parameters'])}\n"
                              f"  {json.dumps(reply)[:600]}")
    for _ in range(untidy // 2):
        request = {"calls": "auto", "tools": TOOLS, "schema": call_like(rng)}
        for reply in grammar({**request, "samples": 6}).get("replies", []):
            replies += 1
            problem = wrong_with(request, reply)
            if problem:
                fail(problem, f"{json.dumps(request['schema'])}\n  {json.dumps(reply)[:600]}")
    if untidy and taken < untidy // 10:
        fail("too few untidy schemas taken", taken)

    # What the template writes must be accepted as it stands.
    tools, said = TOOLS, template_calls(chat, TOOLS)
    if not said:
        tools, said = PLAIN, template_calls(chat, PLAIN)
    if not said:
        fail("no call in the rendered history", "")
    else:
        for mode in ("some", "auto"):
            out = grammar({"calls": mode, "tools": tools, "text": said})
            if out.get("error") or out["accepted"] != out["count"] or not out["complete"]:
                fail(f"refuses the template's own calls ({mode})", f"{out}\n  {said!r}")
    if name.lower().startswith("gemma"):
        gemma_properties(chat, grammar, fail)
    # Inkling-2 writes each thought as a message. With a form to keep, one is all
    # it gets, or it could think again whenever it would rather write text.
    if name.lower().startswith("inkling"):
        thought = "<|message_model|><|content_thinking|>a<|end_message|>"
        for request, most in (({"calls": "some", "tools": tools}, 1), ({"calls": "auto", "tools": tools}, 3),
                              ({"calls": "auto", "tools": tools, "schema": ANSWER}, 1)):
            for reasoning, count in itertools.product((False, True), range(4)):
                out = grammar({**request, "reasoning": reasoning, "text": thought * count + said})
                fits = out.get("complete") and out["accepted"] == out["count"]
                if fits != (count <= (most if reasoning or most > 1 else 0)):
                    fail(f"{count} thoughts, thinking {'on' if reasoning else 'off'}", f"{out} {json.dumps(request)[:80]}")
    refused = [
        ({"calls": "some", "one_call": True, "tools": TOOLS, "function": "nope"}, '"tools" has no function named "nope"'),
        ({"calls": "some", "tools": []}, '"tools" has no function to call'),
        ({"calls": "none", "schema": {"type": "string", "not": {}}},
         'response_format: "not" is not supported (at #)'),
        ({"calls": "some", "tools": [tool("a", {"type": "object", "properties": {"b": {"not": {}}}}, strict=True)]},
         'function "a": "not" is not supported (at #/properties/b)'),
        ({"calls": "some", "tools": [tool("a", {"$ref": "#/$defs/b", "required": ["x"], "$defs": {"b": {
            "type": "object", "properties": {"x": {"type": "integer"}}}}}, strict=True)]},
         'function "a": "required" next to "$ref" is not supported (at #)'),
        ({"calls": "some", "tools": [tool("a b")]}, 'function "a b": a call with this name cannot be enforced'),
    ]
    for request, error in refused:
        out = grammar({**request, "samples": 1})
        if out.get("error") != error:
            fail("wrong error", f"{out} for {request}")
    both = {"type": "object", "properties": {"name": {"type": "string"}, "parameters": {"type": "object"}},
            "required": ["name", "parameters"]}
    llama = config.exists() and json.loads(config.read_text())["model_type"] == "llama"
    out = grammar({"calls": "auto", "tools": TOOLS, "schema": both, "samples": 1})
    if out.get("error", "") != ('response_format: with "tools", this model cannot tell an object with "name" and '
                                '"parameters" from a tool call' if llama else ""):
        fail("content that could be a call", out)
    out = grammar({"calls": "some", "tools": [tool("a", {"type": "object", "properties": {"b": {"not": {}}}})],
                   "samples": 2})
    if "error" in out:
        fail("a schema that need not be strict", out["error"])
    status = grammar.close() | chat.close()
    if status:
        fail("exit status", status)
    print(f"{name}: {replies} replies, {failures} failures")
    return failures


def main():
    cli, chat_cli, models = sys.argv[1], sys.argv[2], sys.argv[3:]
    failures = 0
    for family in FAMILIES:
        with tempfile.TemporaryDirectory() as folder:
            write_tokenizer(Path(folder), family)
            failures += check(family, Path(folder), cli, chat_cli, 25, 400, family in MAY_THINK)
    for model in models:
        failures += check(Path(model).name, Path(model), cli, chat_cli, 12, 60, True)
    print(f"chat_grammar_test.py: {failures} failures")
    return failures != 0


if __name__ == "__main__":
    raise SystemExit(main())
