"""Compare src/tokenizer.c with the checkpoint's own tiktoken encoder.

Needs tiktoken (the oMLX Python has it). Builds the encoder exactly as
tokenization_qwen4.py does: tiktoken.model ranks, its pat_str (read from the
file with ast, without importing transformers) and 276 special tokens.

    $PY tests/tokenizer_test.py MODEL build/tokenizer_cli [--quick]
"""

import ast
import json
import random
import subprocess
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe


def reference(model: Path) -> tiktoken.Encoding:
    tree = ast.parse((model / "tokenization_qwen4.py").read_text())
    pat = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pat_str" for t in node.targets
        ):
            pat = ast.literal_eval(node.value)
    ranks = load_tiktoken_bpe(str(model / "tiktoken.model"))
    config = json.loads((model / "tokenizer_config.json").read_text())
    names = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
    first = len(ranks)
    specials = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + 276)}
    return tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=ranks,
                             special_tokens=specials)


# Whitespace, contraction letters, marks, digits, CJK, emoji and punctuation.
CODES = [0x20, 0x09, 0x0A, 0x0D, 0x0B, 0x0C, 0x1C, 0x85, 0xA0, 0x2003, 0x3000,
         0x27, 0x17F, 0x61, 0x5A, 0x30, 0x39, 0x661, 0xE9, 0x301, 0x300,
         0x4E2D, 0x6587, 0x1F600, 0xBD, 0x2160, 0xE01, 0xE48, 0x60]
ALPHABET = [chr(c) for c in CODES] + list("sSdtTlLrRevVmM!?.,;:()[]{}<>/#$%^&*-_=+|~\"\\")


def corpus(quick: bool, repo: Path):
    rng = random.Random(4)
    step = 7 if quick else 1
    # Every scalar value in a few contexts.
    for c in range(0, 0x110000, step):
        if 0xD800 <= c <= 0xDFFF:
            continue
        ch = chr(c)
        yield f"x{ch}y {ch}\n{ch}{ch} 1{ch}'{ch} \t{ch}", False
    for _ in range(2000 if quick else 40000):
        n = rng.randint(1, 40)
        yield "".join(rng.choice(ALPHABET) for _ in range(n)), False
    # Cross the short/long BPE cutoff, with odd lengths and equal ranks.
    # Include exact powers of two and neighbors at several levels.
    for n in (62, 63, 64, 65, 66, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 8193):
        for text in ("x" * n, ("ababaa" * n)[:n], "!" * n, "漢字" * n,
                     "".join(rng.choices("ABCDEabcdef", k=n))):
            yield text, False
    yield "7" * 16385 + "٠١٢③" + "0" * 128, False
    yield "abc" * 512 + "<|im_end|>" + "xyz" * 384, True
    for n in (1, 2, 3, 50, 3000):
        for ws in (" ", "\n", "\t", " \n", "\r\n", "\n ", "  \t"):
            yield ws * n, False
            yield "a" + ws * n + "b", False
            yield ws * n + "!", False
    files = sorted(repo.glob("src/*.[chm]")) + sorted(repo.glob("docs/*.md")) + sorted(repo.glob("tools/*.py"))
    for path in files:
        yield path.read_text(errors="replace"), False
    for text in ("<|im_start|>user\nhi<|im_end|>\n", "<think>x</think><tool_call>\n",
                 "a<|im_end|><|im_end|>b", "<|reserved_token_248300|>", "<|im_start", "<<|im_end|>>",
                 "<tool_response></tool_response>", "<|fim_prefix|>x<|fim_suffix|>"):
        yield text, True
        yield text, False


def main() -> int:
    model, cli = Path(sys.argv[1]), sys.argv[2]
    quick = "--quick" in sys.argv
    enc = reference(model)
    cases = list(corpus(quick, Path(__file__).resolve().parents[1]))
    lines = "".join(json.dumps({"text": t, "special": s}) + "\n" for t, s in cases)
    out = subprocess.run([cli, str(model)], input=lines.encode(), capture_output=True, check=True)
    got = out.stdout.decode().splitlines()
    assert len(got) == len(cases), (len(got), len(cases))
    failures = 0
    for (text, special), line in zip(cases, got):
        if special:
            want = enc.encode(text, allowed_special="all")
        else:
            want = enc.encode(text, disallowed_special=())
        if json.loads(line) != want:
            failures += 1
            if failures <= 10:
                print("MISMATCH", ascii(text[:80]), special, want[:20], json.loads(line)[:20])
    # Every ID decodes to tiktoken's bytes.
    ids = list(range(enc.n_vocab))
    dec = subprocess.run([cli, str(model)], input=(json.dumps({"decode": ids}) + "\n").encode(),
                         capture_output=True, check=True).stdout.decode().strip()
    if bytes.fromhex(dec) != b"".join(enc.decode_single_token_bytes(i) for i in ids):
        failures += 1
        print("MISMATCH decode")
    print(f"{len(cases)} cases, {failures} mismatches")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
