"""The C tekken tokenizer (src/tokenizer_tekken.c) against mistral-common.

    python3.15 tests/mistral5_tokenizer_test.py MODEL build/tokenizer_cli

MODEL is a Mistral consolidated checkpoint directory with tekken.json (the
NemoChonk Nano preview). Needs mistral-common in the Python environment; it is
the oracle only and never runs in the engine. Compares token IDs on a fixed
corpus (Unicode, code, special-token text, digit runs), on every Unicode code
point in several contexts (blocks of 64 code points, bisected to one code point
on a mismatch), and the byte round trip of every ID. Prints a summary line;
exit 1 on any mismatch.
"""

import json
import random
import subprocess
import sys
import unicodedata

from mistral_common.tokens.tokenizers.tekken import Tekkenizer

CORPUS = [
    "", "Hello, world!", "hello world", "HELLO WORLD", "HelloWorld", "helloWorld",
    "  leading spaces", "trailing spaces   ", "tabs\tand\ttabs", "line\nbreaks\r\nand\rreturns",
    "\n\n\n", "   \n   \n", " \u00a0\u2003x", "a\u0301e\u0301 cafe\u0301 caf\u00e9",
    "\u01c5ungla \u01c8 \u01cb \u01f2 \u1f88 \u1fbc", "\u02b0\u02b2\u02b7 \u02c8stress",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3067\u3059\u3002", "\u4e2d\u6587\uff0c\u3002",
    "\ud55c\uad6d\uc5b4", "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac", "\u0440\u0443\u0441 \u0422\u0415\u041a\u0421\u0422 \u0422\u0435\u043a",
    "\u05e2\u05d1\u05e8\u05d9\u05ea", "\u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0661\u0662\u0663\u0664\u0665", "\u0939\u093f\u0928\u094d\u0926\u0940", "\u0e44\u0e17\u0e22",
    "emoji \U0001F600\U0001F44D\U0001F3FD\U0001F468\u200d\U0001F469\u200d\U0001F467 flags \U0001F1EB\U0001F1F7",
    "math \u2211\u222b\u221a\u221e \u2260 \u2264", "1", "12", "123", "1234", "12345", "123456",
    "1234567", "12345678", "123456789", "1234567890", "3.14159 2,718 1e-10 0x1F",
    "\u0663\u0664\u0665\u0666\u0667 \u2460\u2461\u2462 \u216b \u00bd\u00be", "[INST] not a control token [/INST]", "<s></s><unk>", "[THINK]x[/THINK]",
    "[TOOL_CALLS]f[ARGS]{}", "[SYSTEM_PROMPT]", "<SPECIAL_20>",
    "def f(x):\n    return x ** 2  # square\n", "if (a && b) { c->d[i] = e / 2; }\n",
    "for i in range(10):\n\tprint(f\"{i:>3}\")\n", "path/to/file.txt\n/usr/bin/env\n",
    "http://example.com/a/b?c=d&e=f", "!!!???...", " !!! ", "a/b/c//d", "--option=value",
    "\"quoted\" 'single' backtick", "x'y 's 'S 'll 've 're", "ALLCAPS123abc", "abcDEFghi",
    "\u200b\u200c\u200d zero width", "\ufeffbom", "\x00\x01\x7f control", "\u2028\u2029\u0085",
    "mixed\u3000ideographic space", "a" * 300, " " * 50 + "x", "ab" * 200, "9" * 31,
    "!\n/x", "?\r\n//y", " \u0301x",
]


def run_cli(cli, model, requests):
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    out = subprocess.run([cli, model], input=text.encode(), capture_output=True, check=True)
    return out.stdout.decode().splitlines()


def encode_c(cli, model, strings):
    lines = run_cli(cli, model, [{"text": s} for s in strings])
    assert len(lines) == len(strings), (len(lines), len(strings))
    return [json.loads(line) for line in lines]


def chars():
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        yield chr(cp)


def main():
    model, cli = sys.argv[1], sys.argv[2]
    tok = Tekkenizer.from_file(f"{model}/tekken.json")
    ref = lambda s: tok.encode(s, bos=False, eos=False)
    failures = []

    # 1. Fixed corpus and random mixes of it.
    rng = random.Random(0)
    strings = list(CORPUS)
    for _ in range(500):
        strings.append("".join(rng.choice(CORPUS) for _ in range(rng.randint(2, 6))))
    # Long numbers (grouped by three from the right; encoding must stay linear)
    # and runs mixing ASCII with multibyte digits.
    strings += ["7" * 100000, "1" * 100001 + "x", "x" + "2" * 99999 + " y",
                "12" + chr(0x663) * 4 + "5" + chr(0x2462) * 2 + "678"]
    # Tekken also merges raw byte spans, after its own pre-tokenization.
    for n in (63, 64, 65, 127, 128, 129, 255, 256, 257, 8193):
        strings.extend(["x" * n, ("banana" * n)[:n], "漢字" * n,
                        "".join(rng.choices("abcde", k=n))])
    for s, got in zip(strings, encode_c(cli, model, strings)):
        want = ref(s)
        if got != want:
            failures.append(("corpus", s, want, got))
    corpus_count = len(strings)

    # 2. Every code point, 64 at a time, in four contexts.
    every = list(chars())
    contexts = [lambda b: "".join(b), lambda b: " ".join(b), lambda b: "a".join(b) + "A",
                lambda b: "".join(c + "1x" for c in b)]
    blocks = []
    for ctx in contexts:
        for k in range(0, len(every), 64):
            blocks.append((ctx, every[k:k + 64]))
    got_all = encode_c(cli, model, [ctx(b) for ctx, b in blocks])
    bad_points = set()
    for (ctx, block), got in zip(blocks, got_all):
        if got == ref(ctx(block)):
            continue
        singles = encode_c(cli, model, [ctx([c]) for c in block])
        for c, g in zip(block, singles):
            if g != ref(ctx([c])):
                bad_points.add(ord(c))
    sweep_count = len(blocks)

    # 3. Byte round trip of every ID (specials decode to their names).
    n_special = tok.num_special_tokens
    ids = list(range(tok.n_words))
    lines = run_cli(cli, model, [{"decode": [i]} for i in ids])
    round_trip = 0
    for i, line in zip(ids, lines):
        if i < n_special:
            want = tok.id_to_piece(i).encode()
        else:
            want = tok._model.decode_single_token_bytes(i - n_special)
        if bytes.fromhex(line) != want:
            round_trip += 1
            if len(failures) < 20:
                failures.append(("decode", i, want, line))

    for kind, s, want, got in failures[:10]:
        print(f"MISMATCH {kind}: {s!r}\n  want {want}\n  got  {got}")
    if bad_points:
        cats = {}
        for cp in sorted(bad_points):
            cats.setdefault(unicodedata.category(chr(cp)), []).append(cp)
        print(f"code points that differ: {len(bad_points)} "
              f"(Python unicodedata {unicodedata.unidata_version}); by category:",
              {k: [hex(x) for x in v[:8]] + (["..."] if len(v) > 8 else []) for k, v in cats.items()})
    corpus_bad = sum(1 for f in failures if f[0] == "corpus")
    print(f"tekken tokenizer: {corpus_count - corpus_bad}/{corpus_count} corpus strings, "
          f"{sweep_count} code-point blocks ({len(every)} code points x {len(contexts)} contexts, "
          f"{len(bad_points)} code points differ), {tok.n_words - round_trip}/{tok.n_words} IDs "
          f"round-trip")
    sys.exit(1 if failures or bad_points else 0)


if __name__ == "__main__":
    main()
