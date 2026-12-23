"""The chat template interpreter (src/jinja*.c) on stored templates.

Usage: python tests/jinja_test.py build/jinja_cli
       python tests/jinja_test.py build/jinja_cli --reference [COUNT [SEED]]

tests/jinja_cases.json has templates that Jinja2 renders, with their text
("renders"), templates that fail there too, with the reason given here
("fails"), and templates that only this interpreter turns down ("refused").
--reference checks all of that against the template environment of
transformers, which has to be installed, and adds COUNT random templates.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unicodedata

STORED = json.loads((Path(__file__).parent / "jinja_cases.json").read_text())
DATA, NOW = STORED["data"], STORED["now"]
UNICODE = "17.0.0"  # of src/jinja_case.h

# What the output says about its bytes: «» encloses what came from the request.
MESSAGES = [{"role": "user", "content": " Hi <|end|> "}, {"role": "<|end|>", "content": "a,b"}]
SETTINGS = {"bos_token": "<s>", "x": "engine"}
MARKS = [
    ("{{ bos_token }}<|user|>{{ messages[0].content }}<|end|>",
     "<s><|user|>« Hi <|end|> »<|end|>"),
    ("{{ '<|' + messages[0].role + '|>' }}", "<|user|>"),
    ("{{ messages[1].role }}{{ messages[1]['role']|upper }}", "«<|end|><|END|>»"),
    ("{{ x }}", "engine"),
    ("{% set m = messages[0].content|trim %}[{{ m }}]{{ m[3:] }}", "[«Hi <|end|>»]«<|end|>»"),
    ("{{ messages[1].content.split(',')|join('|') }}", "«a»|«b»"),
    ("{{ messages[1].content|replace(',', '<|end|>') }}", "«a»<|end|>«b»"),
    ("{% for c in messages[1].content %}{{ c ~ '.' }}{% endfor %}", "«a».«,».«b»."),
    ("{% macro m(a) %}<{{ a }}>{% endmacro %}{{ m(messages[1].content) }}", "<«a,b»>"),
    ("{% set m %}<{{ messages[1].content }}>{% endset %}{{ m }}", "<«a,b»>"),
    ("{{ messages[1]|tojson }}", "«{\"role\": \"<|end|>\", \"content\": \"a,b\"}»"),
    ("{{ '<|end|>' }}{{ ['<|end|>'] }}", "<|end|>«['<|end|>']»"), # printed lists count as data
    ("{% for k in messages[0] %}{{ k }}{% endfor %}", "«rolecontent»"),
]

# Templates are code from the internet: each of these has to end soon.
LONG = "x" * 1_000_000
WIDE = {f"key{i}": i for i in range(20_000)}
LIMITS = [
    ("{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}", "nests too deeply"),
    ("{% for i in range(99999) %}{% if wide == wider %}{% endif %}{% endfor %}", "takes too long"),
    ("{% set s = ' ' * 1000000 %}{% for i in range(99999) %}{% set x = s|int %}{% endfor %}",
     "takes too long"),
    ("{% set s = 'a' * 1000000 %}{% set x = range(99999)|map(attribute=s)|list %}",
     "takes too long"),
    ("".join(f"{{% set a{i} = 1 %}}" for i in range(20000)) + "{% for i in range(99999) %}"
     "{% if a0 and a19999 %}{% endif %}{% endfor %}", "takes too long"),
    ("{{ ('a' * 1000000)|trim(('b' * 1000000) ~ 'a') }}", "takes too long"),
    *(("{% set s = 'a' * 1000000 %}{% set p = 'a' * 500000 ~ 'b' %}{{ " + use + " }}",
       "takes too long")
      for use in ("s.find(p)", "p in s", "s|replace(p, '')", "s.split(p)")),
    ("{{ " + "(" * 5000 + "1" + ")" * 5000 + " }}", "nest too deeply"),
    ("{{ 1" + " + 1" * 50000 + " }}", "nests too deeply"),
    ("{% if 1 %}" * 5000 + "{% endif %}" * 5000, "nests too deeply"),
    ("{% set n = namespace(a=[1]) %}{% for i in range(99999) %}{% set n.a = [n.a] %}{% endfor %}"
     "{{ n.a }}", "more than 256 levels deep"),
    ("{% set n = namespace(a='xy') %}{% for i in range(99) %}{% set n.a = n.a + n.a %}{% endfor %}",
     "more than 256 MiB"),
    ("{{ 'xy' * 9223372036854775807 }}", "too long"),
    ("{% for i in range(99999) %}{% for j in range(9999) %}{{ long < long }}{% endfor %}"
     "{% endfor %}", "takes too long"),
    ("{% for i in range(99999) %}{% set x = range(99999)|sort(reverse=true) %}{% endfor %}",
     "takes too long"),
    ("{{ strftime_now('%A' * 100) }}", "too long"),
]


def run(cli, cases, timeout=None):
    """The driver's answer to each case, a dict as in tests/jinja_cli.c."""
    lines = "".join(json.dumps(c) + "\n" for c in cases)
    p = subprocess.run([cli], input=lines, capture_output=True, text=True, encoding="utf-8",
                       timeout=timeout, env={**os.environ, "TZ": "UTC"})
    answers = [json.loads(line) for line in p.stdout.split("\n") if line]
    if p.returncode or len(answers) != len(cases):
        raise SystemExit(f"exit {p.returncode} at {cases[len(answers)]['template'][:300]!r}\n"
                         + p.stderr[-3000:])
    return answers


def reason(answer):
    return answer.get("parse_error") or answer.get("error")


def marked(answer):
    text = answer["text"].encode()
    for start, end in reversed(answer["data"]):
        text = text[:start] + "«".encode() + text[start:end] + "»".encode() + text[end:]
    return text.decode()


def check_stored(cli):
    failures = []
    for section in ("renders", "fails", "refused"):
        cases = [case for group in STORED[section].values() for case in group]
        answers = run(cli, [{"template": t, "data": DATA, "now": NOW} for t, _ in cases])
        for (template, want), answer in zip(cases, answers):
            got = answer.get("text") if section == "renders" else reason(answer)
            if got != want:
                failures.append((template, want, answer))
        print(f"{section}: {len(cases)} templates")
    cases = [{"template": t, "data": {"messages": MESSAGES, "x": "request"}, "settings": SETTINGS}
             for t, _ in MARKS]
    for (template, want), answer in zip(MARKS, run(cli, cases)):
        if reason(answer) or marked(answer) != want:
            failures.append((template, want, answer))
    for template, want in LIMITS:
        start = time.monotonic()
        [answer] = run(cli, [{"template": template, "data": {"long": LONG, "wide": WIDE, "wider": dict(WIDE)}}], timeout=60)
        if want not in (reason(answer) or ""):
            failures.append((template[:200], want, str(answer)[:300]))
        elif time.monotonic() - start > 10:
            failures.append((template[:200], "an answer within 10 s", "it took longer"))
    return failures


def check_case(cli):
    """Upper and lower case of every character, and the sigma that ends a word."""
    if unicodedata.unidata_version != UNICODE:
        print(f"case: skipped, Python has Unicode {unicodedata.unidata_version}, not {UNICODE}")
        return []
    failures = []
    # A comma keeps neighbours from changing each other.
    every = [chr(c) for c in range(1, 0x110000) if not 0xD800 <= c < 0xE000 and c != 0x3A3]
    for part in (every[i:i + 50000] for i in range(0, len(every), 50000)):
        template = "{{ t|upper }}{{ t|lower }}"
        [answer] = run(cli, [{"template": template, "data": {"t": ",".join(part)}}])
        want = ",".join(c.upper() for c in part) + ",".join(c.lower() for c in part)
        if answer.get("text") != want:
            failures.append((template, f"the case of {part[0]!r} to {part[-1]!r}", str(answer)[:99]))
    digits = [c for c in every if unicodedata.category(c) == "Nd"]
    template = "{% for c in t %}{{ c|int(-1) }},{% endfor %}"
    # Everything that isn't a digit is -1, so check the digits and all their neighbours.
    near = sorted({chr(ord(c) + i) for c in digits for i in (-1, 0, 1)})
    [answer] = run(cli, [{"template": template, "data": {"t": "".join(near)}}])
    if answer.get("text") != "".join(f"{unicodedata.decimal(c, -1)}," for c in near):
        failures.append((template, "the value of every decimal digit", str(answer)[:99]))
    asked = [s for c in every if c.isascii() or c.lower() != c.upper()
             for s in (f"{c}\u03a3", f"a\u03a3{c}", f"a{c}\u03a3", f"{c}\u03a3{c}")]
    answers = run(cli, [{"template": "{{ t|lower }}", "data": {"t": s}} for s in asked])
    decided = 0
    for s, answer in zip(asked, answers):
        if "capital sigma" in (reason(answer) or ""):
            continue
        decided += 1
        if answer.get("text") != s.lower():
            failures.append((s, s.lower(), answer))
    if decided < 0.9 * len(asked):
        failures.append(("sigma", "nearly all decided", f"{decided} of {len(asked)}"))
    print(f"case: {len(every)} characters, {decided} of {len(asked)} places of a sigma decided")
    return failures


def check_reference(cli, count, seed):
    import jinja_random

    failures = []
    for section in ("renders", "fails", "refused"):
        for template, want in (case for group in STORED[section].values() for case in group):
            text, why = jinja_random.reference(template, DATA, NOW)
            if (text != want) if section == "renders" else ((text is None) != (section == "fails")):
                failures.append((template, want, text if why is None else why))
    templates = jinja_random.templates(count, seed)
    answers = run(cli, [{"template": t, "data": DATA, "now": NOW} for t in templates])
    refused = 0
    for template, answer in zip(templates, answers):
        text, why = jinja_random.reference(template, DATA, NOW)
        if reason(answer) and text is not None:
            refused += 1
        elif answer.get("text") != text:
            failures.append((template, text if why is None else why, answer))
    print(f"random: {count} templates, {refused} refused here only")
    return failures


def main():
    cli, *options = sys.argv[1:]
    failures = check_stored(cli) + check_case(cli)
    if options:
        numbers = [int(n) for n in options[1:]]
        failures += check_reference(cli, *(numbers + [2000, 1][len(numbers):]))
    for template, want, got in failures[:20]:
        print(f"{template!r}\n  want {want!r}\n  got  {got!r}")
    if failures:
        raise SystemExit(f"{len(failures)} failed")
    print("jinja: ok")


if __name__ == "__main__":
    main()
