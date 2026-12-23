"""Check the Sandflow model-card prompt against the released BPE, without Metal."""
import json
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer

model = Path(sys.argv[1])
manifest = json.loads(subprocess.check_output(["build/qwen35_manifest_cli", model]))
assert manifest["hidden"] == 4096 and manifest["offset_norms"] and not manifest["tied"]
assert manifest["layers"] == 32 and manifest["bound"] == 427
info = json.loads(subprocess.check_output(["build/quench", "inspect", model]))
assert info["shards"] == 1 and info["tensors"] == 760
assert info["payload_bytes"]["vision"] == 912020960
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
if not hasattr(tokenizer, "encode"):
    tokenizer = tokenizer.compile()
system = dict(role="system", content="You are a Sandflow 3D model.")
header = '{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":false}'
flat = header.replace("parts", "flat")[:-1] + ',"largest_dimension":100}'
image = dict(type="image_url", image_url=dict(url="data:image/png;base64,..."))
marker = "<|vision_start|><|image_pad|><|vision_end|>"
desc = "A desk lamp.\n\nBrass base, white shade."


def user(content):
    return dict(role="user", content=content)


def prompt(content, spec=header, generate=True):
    return ("<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n"
            f"<|im_start|>user\n{spec}\n\n{content}<|im_end|>\n"
            + ("<|im_start|>assistant\n" if generate else ""))


cases = [
    (dict(messages=[user("  " + desc + "  ")]), prompt(desc)),
    (dict(messages=[user([dict(type="text", text=desc)])], add_generation_prompt=False),
     prompt(desc, generate=False)),
    (dict(messages=[system, user(flat + "\n\n" + desc)]), prompt(desc, flat)),
    # It never thinks, and clients ask every model to.
    (dict(messages=[user(desc)], enable_thinking=True, reasoning_effort="high"), prompt(desc)),
    (dict(messages=[user([image])]), prompt(marker)),
    (dict(messages=[user([image] * 4)]), prompt("\n".join([marker] * 4))),
    (dict(messages=[system, user([dict(type="text", text=flat + "\n\n"), image])]),
     prompt(marker, flat)),
]
bad = [dict(messages=[user(content)]) for content in
       ["", "a\0b", "<think>hello", marker, [image] * 5, [dict(type="text", text=desc), image],
        [dict(type="video")], header]]
bad.extend([dict(messages=[user(desc)], tools=[{}]),
            dict(messages=[user(desc), user(desc)]),
            dict(messages=[dict(role="system", content="Other"), user(desc)])])
payload = "".join(json.dumps(v) + "\n" for v in [c for c, _ in cases] + bad)
rows = subprocess.check_output(["build/chat_cli", model], input=payload, text=True)
for expected, line in zip([p for _, p in cases] + [None] * len(bad), rows.splitlines(), strict=True):
    got = json.loads(line)
    if expected is None:
        assert got.get("error"), got
    else:
        assert got["text"] == expected, got
        assert got["ids"] == tokenizer.encode(expected, add_special_tokens=False).ids, got
print(f"Dust 9B manifest, {len(cases)} prompts and ID arrays, {len(bad)} errors passed")
