"""Model output that is not UTF-8, through the chat parsers, on synthetic models.

Byte tokens can spell any bytes, and JSON takes only UTF-8. Every invalid byte
in the text or in a tool call becomes U+FFFD, and the rest of the reply
survives.

    $PY tests/chat_utf8_test.py build/chat_cli
"""
import base64
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from qwen4_tokenizer_json_test import PRE_TOKENIZER

CLI = sys.argv.pop(1)
# A surrogate, overlong forms, a code point past U+10FFFF and stray bytes.
INVALID = (b"\xed\xa0\x80", b"\xed\xbf\xbf", b"\xe0\x80\x80", b"\xf0\x80\x80\x80", b"\xf4\x90\x80\x80",
           b"\xf7\xbf\xbf\xbf", b"\xc0\x80", b"\xc1\xbf", b"\x80", b"\xff")
TEKKEN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
          r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
          r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*"
          r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def byte_symbols():
    """GPT-2's printable stand-in for each byte."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = itertools.count(256)
    return [chr(b) if b in keep else chr(next(extra)) for b in range(256)]


def text(data):
    return data.decode(errors="replace")


class Replies(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def model(self, model_type, *specials):
        """One token per byte, and the family's special tokens."""
        self.first, self.special = 0, {s: 256 + i for i, s in enumerate(specials)}
        self.write("config.json", {"model_type": model_type})
        self.write("tokenizer.json", {
            "added_tokens": [{"id": i, "content": s} for s, i in self.special.items()],
            "pre_tokenizer": PRE_TOKENIZER,
            "model": {"type": "BPE", "vocab": {s: b for b, s in enumerate(byte_symbols())}, "merges": []}})

    def mistral(self, *specials):
        self.first, self.special = len(specials), {s: i for i, s in enumerate(specials)}
        self.write("params.json", {"hybrid_layer_pattern": "g", "gdp": {"n": 1}})
        self.write("tekken.json", {
            "config": {"pattern": TEKKEN, "version": "v15", "default_vocab_size": 256 + len(specials),
                       "default_num_special_tokens": len(specials)},
            "special_tokens": [{"rank": i, "token_str": s, "is_control": True} for s, i in self.special.items()],
            "vocab": [{"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode()} for b in range(256)]})

    def parse(self, *replies, reasoning=False):
        """What each reply, a list of special tokens and bytes, is read as."""
        lines = []
        for reply in replies:
            ids = []
            for part in reply:
                ids += [self.special[part]] if isinstance(part, str) else [self.first + b for b in part]
            lines.append(json.dumps({"parse": ids, "reasoning": reasoning}) + "\n")
        out = subprocess.run([CLI, str(self.root)], input="".join(lines), text=True, capture_output=True,
                             timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return [json.loads(line) for line in out.stdout.splitlines()]

    def test_text(self):
        self.model("qwen3_5", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")
        # Each first byte with second bytes on both sides of every limit.
        cases = list(INVALID)
        for lead in range(0x80, 0x100):
            rest = b"\x80" * (lead >= 0xE0) + b"\x80" * (lead >= 0xF0)
            cases += [bytes([lead, second]) + rest
                      for second in (0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0)]
        for reasoning in False, True:
            got = self.parse(*([b"a" + c + b"z"] for c in cases), reasoning=reasoning)
            self.assertEqual([r["reasoning" if reasoning else "content"] for r in got],
                             ["a" + text(c) + "z" for c in cases])

    def check_calls(self, call, *empty):
        """call(name, value) spells a tool call with one argument, empty one with nothing in it."""
        replies, want = [empty], [[]]
        for bad in INVALID:
            for name, value in ((b"say", b"a" + bad + b"z"), (b"s" + bad + b"y", b"ok")):
                replies.append(call(name, value))
                want.append([{"name": text(name), "arguments": {"text": text(value)}}])
        self.assertEqual([r["tool_calls"] for r in self.parse(*replies)], want)

    def test_qwen_call(self):
        self.model("qwen3_5", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")
        self.check_calls(lambda name, value: [
            "<tool_call>", b"\n<function=" + name + b">\n<parameter=text>\n" + value +
            b"\n</parameter>\n</function>\n", "</tool_call>", "<|im_end|>"],
            "<tool_call>", "</tool_call>", "<|im_end|>")

    def test_inkling_call(self):
        self.model("inkling2_loop", "<|message_model|>", "<|content_invoke_tool_json|>", "<|end_message|>")
        self.check_calls(lambda name, value: [
            "<|content_invoke_tool_json|>", b'{"name": "' + name + b'", "args": {"text": "' + value + b'"}}',
            "<|end_message|>"], "<|content_invoke_tool_json|>", "<|end_message|>")

    def test_glimmer_call(self):
        self.model("muse_glimmer_text", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>")
        for end in "<|eom|>", "<|eot|>":
            self.check_calls(lambda name, value: [
                b"assistant to=functions", "<|message|>", b'<atem:invoke name="' + name +
                b'"><atem:parameter name="text">' + value + b"</atem:parameter></atem:invoke>", end],
                b"assistant to=functions", "<|message|>", end)

    def test_mistral_call(self):
        # The name's length changes, and with it where the arguments start.
        self.mistral("<unk>", "<s>", "</s>", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]")
        self.check_calls(lambda name, value: [
            "[TOOL_CALLS]", name, "[ARGS]", b'{"text": "' + value + b'"}', "</s>"],
            "[TOOL_CALLS]", "[ARGS]", "</s>")


if __name__ == "__main__":
    unittest.main(verbosity=2)
