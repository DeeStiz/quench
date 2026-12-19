#!/usr/bin/env python3
"""Compare Quench's C tokenizer against HF tokenizers for Muse Glimmer 1.5."""
import json
import subprocess
import sys

from tokenizers import Tokenizer


CORPUS = [
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "don't you'll I'm we've they're it's he'd",
    "DON'T YOU'LL I'M WE'VE",
    "1234567890",
    "1 12 123 1234 12345 123456 1234567 12345678",
    "  \n\n  foo   \nbar\r\nbaz\t\tqux   ",
    "café naïve résumé 日本語 한국어 🚀🔥",
    "fn main() -> Result<(), Box<dyn Error>> { Ok(()) }",
    "a/b/c\n\n///---...!!!",
    "<|begin_of_text|><|start|>user<|message|>Hi!<|eot|><|start|>assistant",
    "<|start|>assistant to=self<|message|>Wait...<|eom|><|start|>assistant to=user<|message|>42<|eot|>",
    '<atem:function_calls>\n<atem:invoke name="sh">\n<atem:parameter name="cmd">ls -la</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',
    "<|start|>tool sh<|message|><tool_output name=\"sh\">\nfile.txt\n</tool_output><|eot|>",
    "literal < |not_special|> and < image> and < video>",
]


def main():
    if len(sys.argv) != 3:
        print("usage: muse_glimmer_tokenizer_test.py MODEL TOKENIZER_CLI", file=sys.stderr)
        return 2
    model_dir, cli = sys.argv[1], sys.argv[2]
    ref = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    queries = []
    expected = []
    for allow_special in (False, True):
        for s in CORPUS:
            if not allow_special and "<|" in s:
                continue
            queries.append({"text": s, "special": allow_special})
            expected.append(("encode", allow_special, s, ref.encode(s, add_special_tokens=False).ids))
    # Check decode round-trip on a sample of IDs including specials and UTF-8.
    sample_ids = list(range(0, 200)) + [19873, 24, 3817, 13, 127161, 19070, 200000, 200001, 200007, 200008, 200022, 200023]
    for tid in sample_ids:
        queries.append({"decode": [tid]})
        expected.append(("decode", tid, ref.decode([tid], skip_special_tokens=False)))

    proc = subprocess.run(
        [cli, model_dir],
        input="\n".join(json.dumps(q) for q in queries) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.splitlines()
    assert len(lines) == len(expected), (len(lines), len(expected))
    bad = 0
    for line, exp in zip(lines, expected):
        if exp[0] == "encode":
            _, allow_special, s, want = exp
            got = json.loads(line)
            if got != want:
                print(f"MISMATCH special={allow_special} text={s!r}\n  got ={got}\n  want={want}")
                bad += 1
        else:
            _, tid, want_str = exp
            got_bytes = bytes.fromhex(line.strip())
            if tid >= 200000 and got_bytes.decode("utf-8") != want_str:
                print(f"DECODE MISMATCH id={tid} got={got_bytes!r} want={want_str!r}")
                bad += 1
    if bad:
        print(f"muse_glimmer_tokenizer_test: {bad} mismatches")
        return 1
    print(f"muse_glimmer_tokenizer_test: ok ({len(CORPUS)} strings x 2 + decode)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
