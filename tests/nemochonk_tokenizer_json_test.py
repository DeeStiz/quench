"""NemoChonk tokenizer.json and GGUF exports encode as their original
tekken.json (src/tokenizer_tekken.c). Synthetic files, no model.

    $PY tests/nemochonk_tokenizer_json_test.py build/tokenizer_cli
"""
import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

# config.pattern of a v13/v15 tekken.json.
PATTERN = ("[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
           "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
           "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
           "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
NAMED = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
SPECIALS = NAMED + [f"<SPECIAL_{i}>" for i in range(len(NAMED), 10)]
TOKENS = [bytes([b]) for b in range(256)] + [
    b"th", b"he", b"the", b" the", b"Hello", b" World", b"12", b"123", b"\n\n", "\u00e9".encode(),
    b"\x00\x01", b"\xad\xff"]
TEXTS = ["", "the then", "Hello World", "HelloWorld", "1234567 12", "caf\u00e9 \u65e5\u672c", "a\n\n b  c",
         "[INST] the </s>", "x\x00\x01y", "\u00ad\u0143"]


def byte_symbols():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out = {b: chr(b) for b in keep}
    for b in range(256):
        if b not in out:
            out[b] = chr(256 + len(out) - len(keep))
    return out


def write_tekken(root):
    root.mkdir()
    (root / "tekken.json").write_text(json.dumps({
        "config": {"pattern": PATTERN, "version": "v15", "num_vocab_tokens": len(TOKENS),
                   "default_vocab_size": len(SPECIALS) + len(TOKENS),
                   "default_num_special_tokens": len(SPECIALS)},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(t).decode(), "token_str": None}
                  for i, t in enumerate(TOKENS)],
        "special_tokens": [{"rank": i, "token_str": t, "is_control": True}
                           for i, t in enumerate(NAMED)],
    }))


def export():
    symbols = byte_symbols()
    vocab = {t: i for i, t in enumerate(SPECIALS)}
    vocab |= {"".join(symbols[b] for b in t): len(SPECIALS) + i for i, t in enumerate(TOKENS)}
    return {
        "version": "1.0", "normalizer": None,
        "added_tokens": [{"id": i, "content": t, "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": True}
                         for i, t in enumerate(SPECIALS)],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "model": {"type": "BPE", "ignore_merges": True, "vocab": vocab, "merges": [["t", "h"]]},
    }


def write_export(root, tokenizer):
    root.mkdir()
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    write_config(root)


def write_config(root):
    (root / "config.json").write_text(json.dumps(
        {"model_type": "mistral_large5", "text_config": {"model_type": "mistral_large5"}}))


def write_gguf(root, types, pre="tekken-num3"):
    # Tokenizer only, with no other files in the folder. Tekken ranks come
    # from the IDs even in a file with no list of pair merges.
    def text(s):
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw

    def string(key, value):
        return text(key) + struct.pack("<I", 8) + text(value)

    tokens = list(export()["model"]["vocab"])
    data = (struct.pack("<4sIQQ", b"GGUF", 3, 0, 5)
            + string("general.architecture", "nemochonk")
            + string("tokenizer.ggml.model", "gpt2")
            + string("tokenizer.ggml.pre", pre)
            + text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens))
            + b"".join(map(text, tokens))
            + text("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(types))
            + struct.pack(f"<{len(types)}i", *types))
    root.mkdir()
    (root / "model.gguf").write_bytes(data + bytes(-len(data) % 32))


def run(cli, root):
    lines = [{"text": t, "special": s} for t in TEXTS for s in (False, True)]
    lines.append({"decode": list(range(len(SPECIALS) + len(TOKENS)))})
    lines.append({"format": True})
    return subprocess.run([cli, str(root)], input="".join(json.dumps(x) + "\n" for x in lines),
                          capture_output=True, text=True)


def main():
    cli = sys.argv[1]
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        write_tekken(root / "tekken")
        write_export(root / "export", export())
        plain = run(cli, root / "tekken")
        write_config(root / "tekken")  # Mistral's tekken.json beside an export's config.json
        want, have = run(cli, root / "tekken"), run(cli, root / "export")
        assert plain.stdout.splitlines()[:-1] == want.stdout.splitlines()[:-1]
        assert plain.stdout.splitlines()[-1] == "0" != want.stdout.splitlines()[-1]
        assert want.returncode == 0, want.stderr
        assert have.returncode == 0, have.stderr
        assert len(want.stdout.splitlines()) == 2 * len(TEXTS) + 2
        assert want.stdout == have.stdout

        types = [3] * len(SPECIALS) + [1] * len(TOKENS)
        write_gguf(root / "gguf", types)
        gguf = run(cli, root / "gguf")
        assert gguf.returncode == 0, gguf.stderr
        assert gguf.stdout == want.stdout
        for name, kinds, pre, message in (
            ("short", types[:-1], "tekken-num3", "cannot read the GGUF tokenizer"),
            ("gap", [1] + types[1:], "tekken-num3", "added token 0"),
            ("unused", types[:-1] + [5], "tekken-num3", "cannot read the GGUF tokenizer"),
            ("rules", types, "qwen2", "unsupported GGUF tokenizer"),
        ):
            write_gguf(root / name, kinds, pre)
            out = run(cli, root / name)
            assert out.returncode == 1 and message in out.stderr, (name, out.stderr)

        def broken(name, change, message):
            tokenizer = export()
            change(tokenizer)
            write_export(root / name, tokenizer)
            out = run(cli, root / name)
            assert out.returncode == 1 and message in out.stderr, (name, out.stderr)

        broken("merges", lambda t: t["model"].update(ignore_merges=False), "ignore_merges")
        broken("pattern", lambda t: t["pre_tokenizer"]["pretokenizers"][0].update(
            pattern={"Regex": "\\s+"}), "pattern")
        broken("order", lambda t: t["added_tokens"].reverse(), "added token 0")
        broken("text", lambda t: t["model"]["vocab"].update({"\u65e5": 266}), "vocab entry 266")
        broken("repeated", lambda t: t["model"]["vocab"].update(th=12), "vocab entry 12")
        broken("missing", lambda t: t["model"]["vocab"].pop("th"), "vocab entry 277")
    print("NemoChonk tokenizer.json and GGUF: ok")


if __name__ == "__main__":
    main()
