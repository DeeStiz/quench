"""CPU parity with the Gemma 4 Unified checkpoint tokenizer and Jinja template."""
import json
from pathlib import Path
import random
import subprocess
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def invoke(name, rows):
    result = subprocess.run(
        ["build/" + name, directory],
        input="".join(json.dumps(row) + "\n" for row in rows),
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


directory = Path(sys.argv[1])
tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))


def encode(text):
    return tokenizer.encode(text, add_special_tokens=False).ids


rng = random.Random(42)
examples = ["", "  \n\t café 👩🏻‍🔬", "€\u0301中▁文", "🫠\U0010ffff", "a" * 16385,
            "<bos><|turn>user\n1 + 2   3 <turn|>\n", "    ", "\x00hello"]
examples += ["".join(rng.choices("abcdef12345678 !\r\n  北🍦العربية_\u0301é", k=180))
             for _ in range(128)]
ids = [encode(s) for s in examples]
actual = invoke("tokenizer_cli", [{"text": s, "special": True} for s in examples] +
                [{"decode": row} for row in ids])
for s, row, got, decoded in zip(examples, ids, actual[:len(ids)], actual[len(ids):], strict=True):
    assert json.loads(got) == row, (s[:100], row[:48], got[:180])
    assert bytes.fromhex(decoded).decode() == tokenizer.decode(row, skip_special_tokens=False), s[:100]

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                   extensions=["jinja2.ext.loopcontrols"])
template = env.from_string((directory / "chat_template.jinja").read_text())
query = {"role": "user", "content": "  What is 2+2? Reply with only the number. "}
messages = [
    [query],
    [{"role": "system", "content": " Brief. "}, query],
    [{"role": "developer", "content": "  Français. "}, query],
    [query, {"role": "assistant", "content": "<|channel>thought\nsecret<channel|>4"},
     {"role": "user", "content": " And +1? "}],
    [{"role": "system", "content": "Brief."}, query, {"role": "system", "content": " Now in French. "}],
    [query, {"role": "system", "content": [{"type": "text", "text": " Now "}, {"type": "text", "text": "loud."}]},
     {"role": "assistant", "content": "4!"}, query],
    [{"role": "user", "content": [{"type": "text", "text": " a "},
                                  {"type": "text", "text": " 🐠 "}]}],
]
cases = [dict(messages=m, enable_thinking=t, add_generation_prompt=g)
         for m in messages for t in (True, False) for g in (True, False)]
cases.append(dict(messages=[query], add_generation_prompt=True))
tools = [dict(type="function", function=dict(name="weather",description="Find weather",
    parameters=dict(type="object",properties=dict(city=dict(type="string",description="Town"),
    days=dict(type="integer"),units=dict(type="string",enum=["F","C"])),required=["city"])))]
call = dict(role="assistant",content="",tool_calls=[dict(id="a",type="function",
            function=dict(name="weather",arguments={"city":"Paris","days":2}))])
result = dict(role="tool",tool_call_id="a",content="Sunny")
late = dict(role="system",content="Reply in French.")
for history in ([query],[query,call,result],[query,call,result,late],[query,late,call,result],[query,call,result,dict(role="assistant",content="Sunny!"),query]):
    cases.append(dict(messages=history,tools=tools,enable_thinking=False,add_generation_prompt=True))
mixed = [dict(type="image", image="still"), dict(type="text", text="Describe"),
         dict(type="audio", audio="speech"), dict(type="video", video="clip")]
cases.append(dict(messages=[dict(role="user", content=mixed)],
                  enable_thinking=False, add_generation_prompt=True))
for request, line in zip(cases, invoke("chat_cli", cases), strict=True):
    expected = template.render(**request, bos_token="<bos>")
    result = json.loads(line)
    assert result == dict(text=expected, ids=encode(expected)), (request, expected, result)
negative = [dict(messages=[query, {"role": "developer", "content": "x"}]),
            dict(messages=[query, {"role": "system", "content": [{"type": "image", "image": "x"}]}]),
            dict(messages=[query], tools=[{}]), dict(messages=[{"role": "user",
            "content": [{"type": "image_url"}]}]), dict(messages=[{"role": "tool", "content": "x"}])]
negative += [dict(messages=[query], tools=[dict(tools[0], type="custom")]),
             dict(messages=[query, call, dict(role="tool", tool_call_id="unknown", content="x")]),
             dict(messages=[query, call, dict(role="tool", content="x")])]
rows = invoke("chat_cli", negative + [dict(parse=encode("<|channel>thought\nplan<channel|>42<turn|>"),
                                         reasoning=True)])
assert all("error" in json.loads(line) for line in rows[:-1])
parsed = json.loads(rows[-1])
assert parsed["content"] == "42" and parsed["reasoning"] == "plan", parsed

wire = '<|tool_call>call:weather{city:<|"|>Paris, {FR}<|"|>,days:2,x:[true,{v:1.5}]}<tool_call|><|tool_response>'
response, = invoke("chat_cli",[dict(parse=encode(wire),tools=tools)])
parsed=json.loads(response)
assert parsed["tool_calls"] == [dict(name="weather",arguments=dict(city="Paris, {FR}", days=2, x=[True,dict(v=1.5)]))], parsed
invalid_calls = [
    wire.replace("weather", "undeclared"),
    wire.replace("days:2", "days:2,days:3"),
    wire.replace("days:2", "days:"),
    wire.split("<tool_call|>")[0],
]
for response in invoke("chat_cli", [dict(parse=encode(w), tools=tools) for w in invalid_calls]):
    assert not json.loads(response)["tool_calls"], response
print(f"Gemma tokenizer {len(ids)} round trips, {len(cases)} prompts, parsing and rejection passed")
