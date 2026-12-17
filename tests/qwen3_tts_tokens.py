#!/usr/bin/env python3.15
"""Writes the Qwen3-TTS tokenizer expectations that build/qwen3_tts_cpu_test
checks src/tokenizer.c against (tests/qwen3_tts_tokens.json).

Tooling only: transformers' Qwen2TokenizerFast built from the checkpoint's
vocab.json and merges.txt, as upstream and tools/qwen3_tts_reference.py do.

  build/venv/bin/python tests/qwen3_tts_tokens.py ~/models/Qwen3-TTS-12Hz-1.7B-Base \
      tests/qwen3_tts_tokens.json
"""
import json
import os
import sys

TEXTS = [
    "Hello from Quench. This voice runs natively on the Mac.",
    "It's 3:45 p.m. -- don't you think we'd've left by now?",
    "I'm sure they'll say \"no\"; we've got 1,234,567.89 reasons (or $12.50/hr).",
    "Numbers: 0 1 22 333 4444 55555, version 2.0.1-rc3, 2026-12-17T08:30Z.",
    "Café, naïve, façade, coöperate, résumé; Ångström and Øresund.",
    "Cafe" + chr(0x301) + " vs Caf" + chr(0xe9) + ": combining marks normalise to NFC.",
    "Mixed   spacing\tand tabs\n\nnew lines\r\nand CRLF  ",
    "  leading and trailing spaces  ",
    "你好，世界！今天天气很好。我们用 Quench 在 Mac 上合成语音。",
    "日本語のテキストも読めますか？はい、読めます。",
    "한국어 문장도 토큰화합니다.",
    "Привет, мир! Это проверка кириллицы.",
    "مرحبا بالعالم",
    "Emoji: 👋🏽 🎉🎉 🇺🇸 👨‍👩‍👧‍👦 ❤️ — and an em dash…",
    "URL https://example.com/a?b=c&d=e#f and email someone@example.org",
    "CAPS LOCK SHOUTING, MiXeD CaSe, O'Neill's and ALL'S WELL.",
    "Math: x^2 + y^2 = z^2, 3 × 4 = 12, π ≈ 3.14159, ∑∞.",
    "",
    "a",
    "!!!???...,,,;;;",
]


def main():
    model, out = sys.argv[1], sys.argv[2]
    from transformers import Qwen2TokenizerFast
    tok = Qwen2TokenizerFast(vocab_file=os.path.join(model, "vocab.json"),
                             merges_file=os.path.join(model, "merges.txt"))
    cases = [{"text": t, "ids": tok(t, add_special_tokens=False)["input_ids"]} for t in TEXTS]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
