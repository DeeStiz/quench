"""How a tokenizer.json is split into pieces: read from the file, or refused.

    python tests/tokenizer_rules_test.py build/tokenizer_cli
    python tests/tokenizer_rules_test.py build/tokenizer_cli --reference MODEL...

The first form uses synthetic files. --reference compares the token IDs of this
repository's text and of random text with Hugging Face tokenizers, which has to
be installed, for real models.
"""
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from qwen4_tokenizer_json_test import byte_symbols

ROOT = Path(__file__).resolve().parent.parent
END = r"|\s*[\r\n]+|\s+(?!\S)|\s+"
SUFFIX = "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
BEFORE, UPPER, LOWER = (r"[^\r\n\p{L}\p{N}]?", r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]",
                        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]")


def letters(digits):
    return rf"{SUFFIX}|{BEFORE}\p{{L}}+|\p{{N}}{digits}| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*" + END


def cased(suffix, digits):
    return (rf"{BEFORE}{UPPER}*{LOWER}+{suffix}|{BEFORE}{UPPER}+{LOWER}*{suffix}|\p{{N}}{digits}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*" + END)


PATTERNS = {
    "marks": rf"{SUFFIX}|{BEFORE}[\p{{L}}\p{{M}}]+|\p{{N}}| ?[^\s\p{{L}}\p{{M}}\p{{N}}]+[\r\n]*" + END,
    "letters": letters(""),         # Qwen3
    "letters_3": letters("{1,3}"),  # Llama 3, LFM3
    "cased_3": cased(SUFFIX + "?", "{1,3}"),  # o200k: Inkling-2, Glimmer, gpt-oss
    "cased": cased("", ""),         # Nemotron-H
}
# The pieces of each text, from Hugging Face tokenizers.
PIECES = {
    "marks": {
        "JavaScript's NaN": ['JavaScript', "'s", ' NaN'],
        '12345 a1': ['1', '2', '3', '4', '5', ' a', '1'],
        "I'LL say 'tis it's": ['I', "'LL", ' say', " '", 'tis', ' it', "'s"],
        'path/to\n/x //\r\n': ['path', '/to', '\n', '/x', ' //\r\n'],
        '  two\n\n  end  ': [' ', ' two', '\n\n', ' ', ' end', '  '],
        'e\u0301te\u0301 \u0301x': ['e\u0301te\u0301', ' \u0301x'],
        'Stra\xdfe \u01c5\u6f22\u5b57Ab': ['Stra\xdfe', ' \u01c5\u6f22\u5b57Ab'],
        '\t\xa0x_Y-z': ['\t', '\xa0x', '_Y', '-z'],
        '\u6f22AB (\u6f22AB \u65e5\u672cGDP': ['\u6f22AB', ' (', '\u6f22AB', ' \u65e5\u672cGDP'],
        '\u6f22A\u0301B\u02b0C \u65e5A\u6f22BC': ['\u6f22A\u0301B\u02b0C', ' \u65e5A\u6f22BC'],
        "\u6f22AB's (\u6f22A'll \u6f22'S": ['\u6f22AB', "'s", ' (', '\u6f22A', "'ll", ' \u6f22', "'S"],
    },
    "letters": {
        "JavaScript's NaN": ['JavaScript', "'s", ' NaN'],
        '12345 a1': ['1', '2', '3', '4', '5', ' a', '1'],
        "I'LL say 'tis it's": ['I', "'LL", ' say', " '", 'tis', ' it', "'s"],
        'path/to\n/x //\r\n': ['path', '/to', '\n', '/x', ' //\r\n'],
        '  two\n\n  end  ': [' ', ' two', '\n\n', ' ', ' end', '  '],
        'e\u0301te\u0301 \u0301x': ['e', '\u0301te', '\u0301', ' \u0301', 'x'],
        'Stra\xdfe \u01c5\u6f22\u5b57Ab': ['Stra\xdfe', ' \u01c5\u6f22\u5b57Ab'],
        '\t\xa0x_Y-z': ['\t', '\xa0x', '_Y', '-z'],
        '\u6f22AB (\u6f22AB \u65e5\u672cGDP': ['\u6f22AB', ' (', '\u6f22AB', ' \u65e5\u672cGDP'],
        '\u6f22A\u0301B\u02b0C \u65e5A\u6f22BC': ['\u6f22A', '\u0301B\u02b0C', ' \u65e5A\u6f22BC'],
        "\u6f22AB's (\u6f22A'll \u6f22'S": ['\u6f22AB', "'s", ' (', '\u6f22A', "'ll", ' \u6f22', "'S"],
    },
    "letters_3": {
        "JavaScript's NaN": ['JavaScript', "'s", ' NaN'],
        '12345 a1': ['123', '45', ' a', '1'],
        "I'LL say 'tis it's": ['I', "'LL", ' say', " '", 'tis', ' it', "'s"],
        'path/to\n/x //\r\n': ['path', '/to', '\n', '/x', ' //\r\n'],
        '  two\n\n  end  ': [' ', ' two', '\n\n', ' ', ' end', '  '],
        'e\u0301te\u0301 \u0301x': ['e', '\u0301te', '\u0301', ' \u0301', 'x'],
        'Stra\xdfe \u01c5\u6f22\u5b57Ab': ['Stra\xdfe', ' \u01c5\u6f22\u5b57Ab'],
        '\t\xa0x_Y-z': ['\t', '\xa0x', '_Y', '-z'],
        '\u6f22AB (\u6f22AB \u65e5\u672cGDP': ['\u6f22AB', ' (', '\u6f22AB', ' \u65e5\u672cGDP'],
        '\u6f22A\u0301B\u02b0C \u65e5A\u6f22BC': ['\u6f22A', '\u0301B\u02b0C', ' \u65e5A\u6f22BC'],
        "\u6f22AB's (\u6f22A'll \u6f22'S": ['\u6f22AB', "'s", ' (', '\u6f22A', "'ll", ' \u6f22', "'S"],
    },
    "cased_3": {
        "JavaScript's NaN": ['Java', "Script's", ' Na', 'N'],
        '12345 a1': ['123', '45', ' a', '1'],
        "I'LL say 'tis it's": ["I'LL", ' say', " '", 'tis', " it's"],
        'path/to\n/x //\r\n': ['path', '/to', '\n', '/x', ' //\r\n'],
        '  two\n\n  end  ': [' ', ' two', '\n\n', ' ', ' end', '  '],
        'e\u0301te\u0301 \u0301x': ['e\u0301te\u0301', ' \u0301x'],
        'Stra\xdfe \u01c5\u6f22\u5b57Ab': ['Stra\xdfe', ' \u01c5\u6f22\u5b57Ab'],
        '\t\xa0x_Y-z': ['\t', '\xa0x', '_Y', '-z'],
        '\u6f22AB (\u6f22AB \u65e5\u672cGDP': ['\u6f22', 'AB', ' (', '\u6f22', 'AB', ' \u65e5\u672c', 'GDP'],
        '\u6f22A\u0301B\u02b0C \u65e5A\u6f22BC': ['\u6f22A\u0301B\u02b0', 'C', ' \u65e5A\u6f22', 'BC'],
        "\u6f22AB's (\u6f22A'll \u6f22'S": ['\u6f22', "AB's", ' (', '\u6f22', "A'll", " \u6f22'S"],
    },
    "cased": {
        "JavaScript's NaN": ['Java', 'Script', "'s", ' Na', 'N'],
        '12345 a1': ['1', '2', '3', '4', '5', ' a', '1'],
        "I'LL say 'tis it's": ['I', "'LL", ' say', " '", 'tis', ' it', "'s"],
        'path/to\n/x //\r\n': ['path', '/to', '\n', '/x', ' //\r\n'],
        '  two\n\n  end  ': [' ', ' two', '\n\n', ' ', ' end', '  '],
        'e\u0301te\u0301 \u0301x': ['e\u0301te\u0301', ' \u0301x'],
        'Stra\xdfe \u01c5\u6f22\u5b57Ab': ['Stra\xdfe', ' \u01c5\u6f22\u5b57Ab'],
        '\t\xa0x_Y-z': ['\t', '\xa0x', '_Y', '-z'],
        '\u6f22AB (\u6f22AB \u65e5\u672cGDP': ['\u6f22', 'AB', ' (', '\u6f22', 'AB', ' \u65e5\u672c', 'GDP'],
        '\u6f22A\u0301B\u02b0C \u65e5A\u6f22BC': ['\u6f22A\u0301B\u02b0', 'C', ' \u65e5A\u6f22', 'BC'],
        "\u6f22AB's (\u6f22A'll \u6f22'S": ['\u6f22', 'AB', "'s", ' (', '\u6f22', 'A', "'ll", ' \u6f22', "'S"],
    },
}


def tokenizer(pattern, pieces=()):
    vocab = {s: b for b, s in byte_symbols().items()}
    for piece in pieces:
        vocab.setdefault("".join(byte_symbols()[b] for b in piece.encode()), len(vocab))
    return {
        "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "model": {"type": "BPE", "ignore_merges": True, "vocab": vocab, "merges": []}}


def run(cli, model, texts):
    lines = "".join(json.dumps({"text": t}) + "\n" for t in texts)
    out = subprocess.run([cli, str(model)], input=lines, capture_output=True, text=True)
    return ([json.loads(line) for line in out.stdout.split("\n") if line], out.stderr)


def check_pieces(cli, root):
    pieces = [p for texts in PIECES.values() for split in texts.values() for p in split]
    # The family must not matter: Nemotron-H's rules used to come with its name.
    for family in ("nemotron_h", "lfm3_vl", "unknown"):
        (root / "config.json").write_text(json.dumps({"model_type": family}))
        for name, texts in PIECES.items():
            made = tokenizer(PATTERNS[name], pieces)
            (root / "tokenizer.json").write_text(json.dumps(made))
            symbols, vocab = byte_symbols(), made["model"]["vocab"]
            got, error = run(cli, root, texts)
            want = [[vocab["".join(symbols[b] for b in p.encode())] for p in split]
                    for split in texts.values()]
            assert got == want, (family, name, error, [t for t, g, w in zip(texts, got, want) if g != w])


def check_special(cli, root):
    """Special tokens are found whatever they start with. GLM has [gMASK] and /nothink."""
    made = tokenizer(PATTERNS["marks"])
    first = len(made["model"]["vocab"])
    names = ["<|user|>", "[gMASK]", "[gMASK]]", "/nothink"]
    made["added_tokens"] = [{"id": first + i, "content": n, "special": True} for i, n in enumerate(names)]
    (root / "config.json").write_text(json.dumps({"model_type": "unknown"}))
    (root / "tokenizer.json").write_text(json.dumps(made))
    lines = [{"text": "[gMASK]<|user|>[a/nothink/[gMASK]]", "special": True}, {"text": "[gMASK]", "special": False}]
    out = subprocess.run([cli, str(root)], input="".join(json.dumps(x) + "\n" for x in lines),
                         capture_output=True, text=True)
    vocab, symbols = made["model"]["vocab"], byte_symbols()
    plain = lambda text: [vocab[symbols[b]] for b in text.encode()]
    want = [[first + 1, first, *plain("[a"), first + 3, *plain("/"), first + 2], plain("[gMASK]")]
    got = [json.loads(line) for line in out.stdout.splitlines()]
    assert got == want, (got, want, out.stderr)


def check_refused(cli, root):
    def change(path, value):
        made = copy.deepcopy(tokenizer(PATTERNS["marks"]))
        at = made
        for key in path[:-1]:
            at = at[key]
        at[path[-1]] = value
        return made

    split, byte = ("pre_tokenizer", "pretokenizers", 0), ("pre_tokenizer", "pretokenizers", 1)
    for path, value, reason in (
            (("pre_tokenizer",), None, "unsupported pre_tokenizer"),
            (("pre_tokenizer",), {"type": "ByteLevel", "use_regex": True}, "unsupported pre_tokenizer"),
            ((*split, "pattern"), {"Regex": PATTERNS["marks"] + "|x"}, "unsupported split pattern"),
            ((*split, "pattern"), {"String": " "}, "unsupported pre_tokenizer"),
            ((*split, "behavior"), "Removed", "unsupported pre_tokenizer"),
            ((*split, "invert"), True, "unsupported pre_tokenizer"),
            ((*byte, "use_regex"), True, "unsupported pre_tokenizer"),
            ((*byte, "add_prefix_space"), True, "unsupported pre_tokenizer"),
            (("normalizer",), {"type": "NFKC"}, "normalizer 'NFKC' is not supported"),
            (("model", "end_of_word_suffix"), "</w>", "end_of_word_suffix is not supported")):
        (root / "tokenizer.json").write_text(json.dumps(change(path, value)))
        got, error = run(cli, root, ["a"])
        assert not got and reason in error, (path, value, error)


def corpus(seed):
    texts = []
    for path in sorted((*ROOT.glob("src/*.c"), *ROOT.glob("docs/*.md")))[::9]:
        texts += [line for line in path.read_text().split("\n") if line.strip()]
    r = random.Random(seed)
    some = ["a", "B", "ß", "É", "e\u0301", "\u0301", "ǅ", "ʰ", "漢", "字", "ا", "१", "1", "23", "٣", " ", "  ",
            "\n", "\r\n", "\t", "\u00a0", "/", "'", "'s", "'LL", "'\u017f", "_", "-", ".", "😀", "NaN", "JavaScript"]
    return texts[:4000] + ["".join(r.choices(some, k=r.randint(1, 14))) for _ in range(4000)]


def check_reference(cli, models):
    from tokenizers import Tokenizer

    bad = 0
    for model in models:
        path = Path(model) / "tokenizer.json"
        if not path.exists():
            continue
        names = [a["content"] for a in json.loads(path.read_text())["added_tokens"]]
        texts = [t for t in corpus(1) if not any(n in t for n in names)]
        got, error = run(cli, model, texts)
        want = [e.ids for e in Tokenizer.from_file(str(path)).encode_batch(texts, add_special_tokens=False)]
        wrong = [t for t, g, w in zip(texts, got, want) if g != w] if len(got) == len(want) else [error]
        print(f"{Path(model).name}: {len(texts)} texts, {len(wrong)} different", *map(repr, wrong[:3]))
        bad += len(wrong)
    if bad:
        raise SystemExit(f"{bad} different")


def main():
    cli, *options = sys.argv[1:]
    if options:
        check_reference(cli, options[1:])
        return
    with tempfile.TemporaryDirectory() as tmp:
        check_pieces(cli, Path(tmp))
        check_special(cli, Path(tmp))
        check_refused(cli, Path(tmp))
    print("tokenizer rules: ok")


if __name__ == "__main__":
    main()
