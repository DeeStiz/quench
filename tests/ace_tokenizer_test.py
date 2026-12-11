import json
from pathlib import Path
import random
import subprocess
import sys

from tokenizers import Tokenizer
from ace_ref import upstream

root = Path(sys.argv[1])
cli = sys.argv[2]
contract = upstream("lm/contract")
rng = random.Random(813)
alphabet = "aAéαЖ汉語かな한글שָمُעไทย वर्ष१२๑ٮⅣ¾001234🪩🧑‍🎤e\u0301\u0308\u1100\u1161\u11a8'<>|[]-_/! \u00a0\t\r\n\x00"
common = ["", "\r\n \t  \n\u00a0", "12,345.67890 Ⅳ ² ٤٥٦ ১২", "abcDEF HiThere it's I'LL 'ſ he're",
          "NFC: Cafe\u0301 A\u030a \u1100\u1161\u11a8 \u0344",
          "\ufeffCafe\u0301 \ufeff next", "<think>\ufeffcafé</think>", "\ufeff\ufeff",
          "中文歌词 日本語の歌 한국어 가사 ไทย", "γειά σου שלום עולם नमस्ते العربية",
          "<|im_start|>user\n café<|im_end|><think></think>",
          "<|00000|><|00001|><|01024|><|32767|><|32768|><|99999|>",
          contract.build_chat_prompt(contract.prepare_user_prompt("jazz café, 120 BPM",
                                                                   "[Intro]\r\n夜の歌\nSing!"))]
common += ["".join(rng.choices(alphabet, k=rng.randrange(150))) for _ in range(650)]
for component, vocab in [("lm", 280845), ("dit/tokenizer", 248070)]:
    directory = root / component
    path = directory / "tokenizer.json"
    hf = Tokenizer.from_file(str(path))
    assert hf.get_vocab_size() == vocab
    added = json.loads(path.read_text())["added_tokens"]
    cases = common + ["pré" + a["content"] + "世界" for a in added if a["id"] < 248077]
    if component == "lm":
        cases += ["".join(f"<|{i:05d}|>" for i in range(first, first + 256))
                  for first in range(0, 32768, 256)]
    expected = [enc.ids for enc in hf.encode_batch(cases, add_special_tokens=False)]
    requests = []
    for text, ids in zip(cases, expected, strict=True):
        requests += [{"text": text, "special": True}, {"decode": ids}]
    proc = subprocess.run([cli, str(directory)], input="".join(json.dumps(x) + "\n" for x in requests),
                          capture_output=True, text=True, check=True)
    outputs = proc.stdout.splitlines()
    assert len(outputs) == len(requests)
    for i, (text, ids) in enumerate(zip(cases, expected, strict=True)):
        actual = json.loads(outputs[i * 2])
        assert actual == ids, (component, repr(text), actual, ids)
        decoded = bytes.fromhex(outputs[i * 2 + 1]).decode()
        assert decoded == hf.decode(ids, skip_special_tokens=False), (component, repr(text), decoded)
    print(f"{component}: {len(cases)} encode/decode cases match HF tokenizers ({vocab} entries)")
