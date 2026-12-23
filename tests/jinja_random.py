"""Random templates for tests/jinja_test.py --reference, and what transformers'
own template environment makes of a template. Needs jinja2 and transformers."""
import datetime
import os
import random

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from transformers.utils import chat_template_utils

STRINGS = ["'a'", "'Hello'", '"b c"', "''", "' x '", "'a,b,c'", "'\\n'", "'é日'", "'<b>'", "'3'",
           "'1.5'", '"it\'s"', "'role'", "'k'", "'b'"]
VALUES = ["0", "1", "2", "3", "7", "1.5", "-1", "true", "false", "none", "[]", "{}", "()"]
# The variables of tests/jinja_cases.json, some that templates set, and one that is never set.
NAMES = "x y s e n t f r l w d o q both multi sp u i m ns g missing".split()
FILTERS = """default('z') | default | d(1, true) | length | upper | lower | trim | trim('a')
 | string | join | join(', ') | join('-', attribute='role') | first | last | list | int | int(5)
 | float | tojson | tojson(indent=2) | tojson(sort_keys=true) | replace('a', 'b')
 | replace('l', 'L', 1) | sort | sort(reverse=true) | sort(attribute='n') | sort(attribute=0)|list
 | sort(attribute=-1) | sort(attribute='n.0') | unique(attribute=1)|list | map(attribute=0)|list
 | map(attribute=9)|list | map(attribute='role.0')|list | join('-', attribute=-1) | unique | unique|list
 | reverse | reverse|list | items | items|list | dictsort | map('upper') | map('upper')|list
 | map(attribute='role')|list | map('length')|list | select | select|list | reject|list
 | select('string')|list | select('in', g|list)|list | map('default', g|first)|list
 | reject('in', w)|list | selectattr('content')|list | selectattr('n', 'gt', 1)|list
 | rejectattr('role', 'equalto', 'user')|list | safe""".replace("\n", "").split(" | ")
TESTS = """defined, undefined, none, string, number, integer, float, boolean, mapping, sequence,
 iterable, true, false, odd, even, divisibleby 2, divisibleby(3), eq 3, equalto('a'), ne 1, lt 3,
 gt 1, ge 2, le 2, in l, sameas none, sameas true, callable""".replace("\n", "").split(", ")
METHODS = """upper() lower() strip() strip('a') lstrip() rstrip() split() split(',') split('l',1)
 startswith('a') endswith('o') startswith(('a','H')) endswith(('a',('o',)))
 startswith(('H',1)) endswith(()) replace('l','L') find('l') join(['a','b']) join(w) get('b')
 get('missing',1) items() keys() values() items()|list keys()|list values()|list""".split()
KEYS = ["b", "c", "k", "role", "content", "n", "items", "missing", "index", "first", "last"]
OPERATORS = "+ - * / // % ~ ~ + == != < <= > >= in and or and or".split() + ["not in"]
INDEXES = ["0", "-1", "1:", ":2", "::-1", "1:3", "::2"] + [repr(k) for k in KEYS]
LOOP = "index index0 first last length revindex revindex0 previtem nextitem depth".split()


class Writer:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def expression(self, depth=0):
        r, deeper = self.r, depth + 1
        if depth > 3 or r.random() < .18:
            return r.choice([r.choice(NAMES), r.choice(NAMES), r.choice(STRINGS), r.choice(VALUES)])
        some = lambda: self.expression(deeper)
        many = lambda most: [some() for _ in range(r.randrange(most))]
        operand = lambda: self.operand(depth)
        return r.choices([
            lambda: f"{operand()}|{r.choice(FILTERS)}",
            lambda: f"{operand()} is {r.choice(['', '', 'not '])}{r.choice(TESTS)}",
            lambda: f"{operand()}.{r.choice(METHODS)}",
            lambda: f"{operand()}.{r.choice(KEYS)}",
            lambda: f"{operand()}[{r.choice([some(), *INDEXES])}]",
            lambda: f"{some()} {r.choice(OPERATORS)} {some()}",
            lambda: f"not {some()}",
            lambda: f"-{operand()}",
            lambda: f"{some()} if {some()} else {some()}",
            lambda: f"{some()} if {some()}",
            lambda: f"[{', '.join(many(4))}]",
            lambda: "(" + "".join(e + ", " for e in many(3)) + ")",
            lambda: "{" + ", ".join(f"{r.choice(STRINGS)}: {e}" for e in many(3)) + "}",
            lambda: r.choice(["range(3)", "range(1, 6, 2)", "namespace(b=1)", "dict(b=2)",
                              "mac(1)", "mac(l, b=s)", "mac()"]),
            lambda: f"({some()})",
        ], weights=[12, 8, 8, 6, 6, 16, 4, 2, 4, 1, 4, 3, 3, 2, 3])[0]()

    def operand(self, depth):
        e = self.expression(depth + 1)
        return e if e.isidentifier() else f"({e})"

    def space(self):
        return self.r.choice(["", "", "", "", "\n", "  ", "\n  ", " \n", "x", " y ", "\n\n"])

    def tag(self, inside, block=True):
        signs = ["", "", "", "", "-", "+" if block else ""]
        left, right = self.r.choice(signs), self.r.choice(signs)
        return f"{{%{left} {inside} {right}%}}" if block else f"{{{{{left} {inside} {right}}}}}"

    def loop(self, depth):
        r = self.r
        head = f"for {r.choice(['i', 'i', 'i', 'm', 'i, m'])} in {self.expression(1)}"
        if r.random() < .25:
            head += f" if {self.expression(2)}"
        out = self.tag(head) + self.body(depth)
        if r.random() < .15:
            out += self.tag(r.choice(["break", "continue"]))
        if r.random() < .5:
            out += self.tag("loop." + r.choice(LOOP), block=False)
        if r.random() < .2:
            out += self.tag("else") + self.body(depth)
        return out + self.tag("endfor")

    def condition(self, depth):
        out = self.tag(f"if {self.expression(1)}") + self.body(depth)
        if self.r.random() < .3:
            out += self.tag(f"elif {self.expression(1)}") + self.body(depth)
        if self.r.random() < .5:
            out += self.tag("else") + self.body(depth)
        return out + self.tag("endif")

    def statement(self, depth=0):
        r = self.r
        if depth > 2 or r.random() < .45:
            return self.tag(self.expression(), block=False)
        around = lambda head, end: self.tag(head) + self.body(depth) + self.tag(end)
        targets = ["i", "x", "m", "s", "ns.b", "i, m"]
        return r.choices([
            lambda: self.condition(depth),
            lambda: self.loop(depth),
            lambda: self.tag(f"set {r.choice(targets)} = {self.expression(1)}"),
            lambda: around(f"set {r.choice(['i', 'x'])}", "endset"),
            lambda: around(f"macro mac({r.choice(['', 'a', 'a, b=2', 'x=1, b=x', 'a=b, b=x', 'x=x'])})", "endmacro"),
            lambda: around("generation", "endgeneration"),
            lambda: "{#" + r.choice(["", "-", "+"]) + " c " + r.choice(["", "-"]) + "#}",
        ], weights=[15, 15, 10, 4, 4, 2, 5])[0]()

    def body(self, depth):
        count = self.r.choice([0, 1, 1, 2])
        return "".join(self.space() + self.statement(depth + 1) for _ in range(count)) + self.space()

    def template(self):
        r = self.r
        start = "{% set ns = namespace(b=1) %}" if r.random() < .4 else ""
        if r.random() < .3:
            start += "{% macro mac(a=1, b=2) %}{{ a }}{{ b }}{% endmacro %}"
        if r.random() < .3:  # an iterator, which each reader leaves shorter
            start += "{% set g = " + r.choice(["l", "w", "o"]) + "|" + r.choice(["select", "map('string')"]) + " %}"
        count = r.choice([1, 1, 2, 3])
        return start + "".join(self.space() + self.statement() for _ in range(count)) + self.space()


def reference(template, data, now):
    """(text, None), or (None, reason) when the template fails."""
    clock = datetime.datetime.fromtimestamp(now, datetime.timezone.utc)
    try:
        compiled = chat_template_utils._compile_jinja_template(template)
        compiled.globals["strftime_now"] = clock.strftime
        return compiled.render(**data), None
    except Exception as e:  # whatever Jinja2, Python or the template raises
        return None, f"{type(e).__name__}: {e}"


def templates(count, seed):
    writer = Writer(seed)
    return [writer.template() for _ in range(count)]
