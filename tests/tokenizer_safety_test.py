"""Crafted tokenizer files and long unbroken text, on synthetic models.

A tokenizer comes with a downloaded checkpoint, so a wrong file must be refused
with a message or read correctly: never write past an array, spin on a full
hash table or hand the engine an ID that does not exist. The command line under
test is built with AddressSanitizer and UBSan (mk/sanitize.mk).

    $PY tests/tokenizer_safety_test.py build/sanitized/tokenizer_cli
"""
import base64
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from qwen4_tokenizer_json_test import PRE_TOKENIZER

CLI = sys.argv.pop(1)
# Loading and encoding take well under a second. A full table never returns.
LIMIT = 60
# src/tokenizer_internal.h: the smallest hash tables.
TABLE, MERGES = 1 << 19, 1 << 20
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def byte_symbols():
    """GPT-2's printable stand-in for each byte."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = itertools.count(256)
    return [chr(b) if b in keep else chr(next(extra)) for b in range(256)]


SYMBOLS = byte_symbols()


def triples(count):
    """Distinct three-byte strings."""
    return (n.to_bytes(3, "big") for n in range(count))


def bpe(text, vocab, merges):
    """The IDs of text: always the lowest-ranked pair, the leftmost first."""
    ranks = {pair: rank for rank, pair in enumerate(merges)}
    parts = list(text)
    while True:
        best = min(((ranks[pair], i) for i, pair in enumerate(zip(parts, parts[1:])) if pair in ranks),
                   default=None)
        if best is None:
            return [vocab[p] for p in parts]
        i = best[1]
        parts[i:i + 2] = [parts[i] + parts[i + 1]]


class Tokenizers(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def run_cli(self, *texts):
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0", UBSAN_OPTIONS="print_stacktrace=1")
        lines = "".join(json.dumps({"text": t}) + "\n" for t in texts)
        try:
            return subprocess.run([CLI, str(self.root)], input=lines, env=env, text=True,
                                  capture_output=True, timeout=LIMIT)
        except subprocess.TimeoutExpired:
            self.fail(f"no answer after {LIMIT} s")

    def encode(self, *texts):
        out = self.run_cli(*texts)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        ids = [json.loads(line) for line in out.stdout.splitlines()]
        return ids[0] if len(texts) == 1 else ids

    def refused(self, why):
        out = self.run_cli("a")
        self.assertEqual(out.returncode, 1, (out.stdout[:200], out.stderr[-2000:]))
        self.assertIn(why, out.stderr)

    # ---- tiktoken.model ----

    def tiktoken(self, tokens, newline="\n", last="\n"):
        lines = (f"{base64.b64encode(t).decode()} {i}" for i, t in enumerate(tokens))
        (self.root / "tiktoken.model").write_bytes((newline.join(lines) + last).encode())
        (self.root / "tokenizer_config.json").write_text('{"added_tokens_decoder": {}}')

    def test_tiktoken_line_endings(self):
        tokens = [bytes([b]) for b in range(256)] + list(triples(100_000))
        want = [*b"ab", 256 + int.from_bytes(b"\0\1\2", "big")]
        for newline in "\n", "\r\n", "\r":
            for last in "", newline:
                with self.subTest(newline=newline, last=last):
                    self.tiktoken(tokens, newline, last)
                    self.assertEqual(self.encode("ab\0\1\2")[:2], want[:2])
                    self.assertEqual(self.encode("\0\1\2"), want[2:])

    def test_tiktoken_ranks_without_a_separator(self):
        self.tiktoken(triples(100_000), newline="")
        self.refused("invalid line")

    def test_tiktoken_larger_than_the_smallest_table(self):
        self.tiktoken([bytes([b]) for b in range(256)] + list(triples(TABLE)))
        self.assertEqual(self.encode("\0\1\2"), [256 + 0x000102])

    def test_tiktoken_without_every_byte(self):
        self.tiktoken([bytes([b]) for b in range(256) if b != ord("b")])
        self.refused("byte 98 has no rank")

    # ---- tokenizer.json ----

    def write_json(self, vocab, merges=(), added=()):
        (self.root / "tokenizer.json").write_text(json.dumps({
            "added_tokens": list(added), "pre_tokenizer": PRE_TOKENIZER,
            "model": {"type": "BPE", "vocab": vocab, "merges": [" ".join(m) for m in merges]}}))
        (self.root / "config.json").write_text("{}")

    def test_ids_out_of_range(self):
        for bad in -1, 2**32 - 1, 2**31, 2**32, 2**63 - 1, 4_000_000_000, 1.5, "7", True, None:
            vocab = {s: b for b, s in enumerate(SYMBOLS)}
            with self.subTest(vocab=bad):
                self.write_json({**vocab, "ab": bad})
                self.refused("token ID")
            with self.subTest(added=bad):
                self.write_json(vocab, added=[{"id": bad, "content": "<|end|>"}])
                self.refused("token ID")
        self.write_json(vocab, added=[{"content": "<|end|>"}])
        self.refused("token ID")

    def test_sparse_ids(self):
        vocab = {s: b for b, s in enumerate(SYMBOLS)}
        self.write_json({**vocab, "ab": 4_000_000}, [("a", "b")], [{"id": 4_100_000, "content": "<|end|>"}])
        self.assertEqual(self.encode("cab"), [ord("c"), 4_000_000])

    def test_empty_vocabulary(self):
        self.write_json({})
        self.refused("model.vocab")

    def test_vocabulary_larger_than_the_smallest_table(self):
        words = map("".join, itertools.product(LETTERS + LETTERS.upper(), repeat=4))
        vocab = {s: b for b, s in enumerate(SYMBOLS)}
        for word in itertools.islice(words, TABLE):
            vocab[word] = len(vocab)
        self.write_json(vocab, [("a", "b")])
        self.assertEqual(self.encode("ab"), list(b"ab"))

    def test_more_merges_than_the_smallest_table(self):
        words = ["".join(w) for n in range(1, 5) for w in itertools.product(LETTERS, repeat=n)]
        vocab = {s: b for b, s in enumerate(SYMBOLS)}
        for word in words:
            vocab.setdefault(word, len(vocab))
        merges = [(w[:i], w[i:]) for w in words for i in range(1, len(w))]
        self.assertGreater(len(merges), MERGES)
        self.write_json(vocab, merges)
        self.assertEqual(self.encode("abcd"), [vocab["abcd"]])

    def test_a_byte_without_a_token(self):
        # As the reference library does without an unknown token: leave it out.
        self.write_json({s: b for b, s in enumerate(SYMBOLS) if b != ord("b")}, [("a", "c")])
        self.assertEqual(self.encode("abba", "b"), [[ord("a")] * 2, []])

    def test_added_tokens_beside_vocab_json(self):
        vocab = {s: b for b, s in enumerate(SYMBOLS)}
        (self.root / "vocab.json").write_text(json.dumps(vocab))
        (self.root / "merges.txt").write_text("#version: 0.2\n")
        for bad in "-1", "4294967295", "99999999999999999999", "x", "", "7x":
            with self.subTest(id=bad):
                (self.root / "tokenizer_config.json").write_text(json.dumps(
                    {"added_tokens_decoder": {bad: {"content": "<|end|>"}}}))
                self.refused("token")

    # ---- Merging ----

    def test_merges_match_the_reference(self):
        rng = random.Random(4)
        for trial in range(12):
            # Any two known strings may merge, so one token can come from
            # several pairs and a later pair can outrank an earlier one.
            alphabet, vocab = LETTERS[:3 + trial % 3], {s: b for b, s in enumerate(SYMBOLS)}
            words, merges = list(alphabet), []
            for _ in range(200):
                left, right = rng.choice(words), rng.choice(words)
                if len(left + right) > 12 or (left, right) in merges:
                    continue
                merges.append((left, right))
                if left + right not in vocab:
                    vocab[left + right] = len(vocab)
                    words.append(left + right)
            rng.shuffle(merges)
            self.write_json(vocab, merges)
            texts = ["".join(rng.choices(alphabet, k=n))
                     for n in [*range(1, 40), 63, 64, 65, 66, 127, 128, 129, 130, 300, 700]]
            for text, got in zip(texts, self.encode(*texts)):
                self.assertEqual(got, bpe(text, vocab, merges), (trial, text))

    def test_long_unbroken_text(self):
        # Every pair and triple of letters merges. Text 1,000 times longer
        # may take a little over 1,000 times as long, not 1,000,000 times.
        words = ["".join(w) for n in (2, 3) for w in itertools.product(LETTERS, repeat=n)]
        random.Random(8).shuffle(words)
        words.sort(key=len)
        vocab = {s: b for b, s in enumerate(SYMBOLS)}
        for word in words:
            vocab[word] = len(vocab)
        self.write_json(vocab, [(w[:-1], w[-1]) for w in words])
        text = "".join(random.Random(9).choices(LETTERS, k=1_000_000))
        ids = self.encode(text)
        names = {i: w for w, i in vocab.items()}
        self.assertEqual("".join(names[i] for i in ids), text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
