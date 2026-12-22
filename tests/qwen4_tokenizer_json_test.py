"""A Qwen4 tokenizer.json (mlx-lm exports) encodes as tiktoken.model does:
Qwen4's piece pattern and whole pieces from the vocabulary (ignore_merges).
Synthetic files, no model.

    $PY tests/qwen4_tokenizer_json_test.py build/tokenizer_cli
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

# Qwen4's tiktoken pat_str, as its tokenizer.json repeats it.
PATTERN = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
           "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")

PRE_TOKENIZER = {"type": "Sequence", "pretokenizers": [
    {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": False},
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]}


def byte_symbols():
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = 0
    out = {}
    for b in range(256):
        if b in keep:
            out[b] = chr(b)
        else:
            out[b] = chr(256 + extra)
            extra += 1
    return out


def write_model(root, model_type):
    root.mkdir(parents=True, exist_ok=True)
    symbols = byte_symbols()
    vocab = {symbols[b]: b for b in range(256)}
    vocab.update({"Na": 256, "NaN": 257})
    tokenizer = {
        "added_tokens": [{"id": 258, "content": "<|im_end|>", "special": True},
                         {"id": 259, "content": "<|fim_prefix|>", "special": False}],
        "normalizer": None,
        "pre_tokenizer": PRE_TOKENIZER,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": True, "vocab": vocab, "merges": [["N", "a"]]},
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    (root / "tokenizer_config.json").write_text(json.dumps(
        {"added_tokens_decoder": {"258": {"content": "<|im_end|>", "special": True}}}))
    (root / "config.json").write_text(json.dumps({"model_type": model_type}))


def encode(cli, root, text, special=False):
    out = subprocess.run([cli, str(root)], input=json.dumps({"text": text, "special": special}) + "\n",
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def main():
    cli = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        qwen4 = Path(tmp) / "qwen4"
        write_model(qwen4, "qwen4_moe")
        # One piece (no case split) and one ID (no merge builds NaN).
        assert encode(cli, qwen4, "NaN") == [257], encode(cli, qwen4, "NaN")
        assert encode(cli, qwen4, "NaNa") == [256, 256]
        # " NaN" is not in the vocabulary: bytes, then the one merge.
        assert encode(cli, qwen4, "a NaN") == [ord("a"), ord(" "), 256, ord("N")]
        # Only use placeholders defined by this export. With added-token
        # matching disabled even a FIM marker stays ordinary user text.
        missing = "<|reserved_token_260|>"
        assert encode(cli, qwen4, missing, True) == list(missing.encode())
        fim = "<|fim_prefix|>"
        assert encode(cli, qwen4, fim, True) == [259]
        assert encode(cli, qwen4, fim) == list(fim.encode())
        assert encode(cli, qwen4, "<|im_end|>", True) == [258]
        # The rules are the file's, whatever the family.
        other = Path(tmp) / "other"
        write_model(other, "some_new_model")
        assert encode(cli, other, "NaN") == [257]
    print("qwen4 tokenizer.json: tiktoken pieces and whole-vocabulary pieces passed")


if __name__ == "__main__":
    main()
