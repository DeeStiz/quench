"""Deterministic task registry for tools/reasoning_bench.py (suites extended and full).

Every prompt is generated from (GEN_SEED, task name, haystack size) with a
SHA-256 counter generator, so the same arguments give byte-identical requests
on every host and Python build. Every expected answer is computed here; the
self-test (tests/reasoning_bench_test.py) recomputes each one from the prompt
text by a second route and checks a canned good transcript and several bad ones.
Never add a task whose answer depends on contested world knowledge.
"""
from dataclasses import dataclass, field
import datetime
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
import re

SUITE_VERSION = "eval-1"
GEN_SEED = 20261216
# Approximate prompt tokens per long-context haystack (sized as 4 characters a
# token; the server's usage.prompt_tokens records the real count).
DEFAULT_HAYSTACK = 6000
LONG_LIMIT = 8192


class Rng:
    """SHA-256 counter generator: stable across hosts, Python versions and hash seeds."""

    def __init__(self, *label):
        self.key = hashlib.sha256(json.dumps(label).encode()).digest()
        self.n = 0

    def u64(self):
        block = hashlib.sha256(self.key + self.n.to_bytes(8, "little")).digest()
        self.n += 1
        return int.from_bytes(block[:8], "little")

    def below(self, n):
        limit = (1 << 64) - (1 << 64) % n
        while (x := self.u64()) >= limit:
            pass
        return x % n

    def between(self, lo, hi):
        return lo + self.below(hi - lo + 1)

    def choice(self, seq):
        return seq[self.below(len(seq))]

    def shuffle(self, seq):
        for i in range(len(seq) - 1, 0, -1):
            j = self.below(i + 1)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def sample(self, seq, k):
        return self.shuffle(list(seq))[:k]


# ---------------------------------------------------------------- JSON helpers

class Obj(dict):
    """A parsed JSON object that remembers key order and rejects duplicate keys."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self.order = [k for k, _ in pairs]
        if len(self.order) != len(self):
            raise ValueError("duplicate key")


def parse_json(text):
    return json.loads(text, parse_float=Decimal, object_pairs_hook=Obj)


def to_json(v):
    """Compact JSON with exact Decimals and literal (unescaped) unicode."""
    if v is None or isinstance(v, bool):
        return json.dumps(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, Decimal):
        return format(v, "f")
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(to_json(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + to_json(x)
                              for k, x in v.items()) + "}"
    raise TypeError(type(v))


def same(expected, actual, path="$"):
    """None when equal with matching JSON types, else a short reason.

    Integers must be JSON integers (true is not 1, 5.0 is not 5). An expected
    Decimal accepts any JSON number of equal value. Strings compare exactly with
    no unicode normalisation."""
    def kind(x):
        if isinstance(x, bool):
            return "boolean"
        if isinstance(x, int):
            return "integer"
        if isinstance(x, (Decimal, float)):
            return "number"
        if isinstance(x, str):
            return "string"
        if isinstance(x, (list, tuple)):
            return "array"
        if isinstance(x, dict):
            return "object"
        return "null"
    ke, ka = kind(expected), kind(actual)
    if ke == "number" and ka in ("number", "integer"):
        return None if Decimal(str(actual)) == Decimal(str(expected)) else \
            f"{path}: expected {format(Decimal(str(expected)), 'f')}, got {actual}"
    if ke != ka:
        return f"{path}: expected {ke}, got {ka}"
    if ke == "array":
        if len(expected) != len(actual):
            return f"{path}: expected {len(expected)} items, got {len(actual)}"
        for i, (e, a) in enumerate(zip(expected, actual)):
            if r := same(e, a, f"{path}[{i}]"):
                return r
        return None
    if ke == "object":
        if expected.keys() != actual.keys():
            return f"{path}: expected keys {sorted(expected)}, got {sorted(actual)}"
        for k in expected:
            if r := same(expected[k], actual[k], f"{path}.{k}"):
                return r
        return None
    return None if expected == actual else f"{path}: expected {expected!r}, got {actual!r}"


def mutate(v):
    """A well-formed but wrong value of the same shape."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1
    if isinstance(v, Decimal):
        return v + 1
    if isinstance(v, str):
        return v + "x"
    if isinstance(v, (list, tuple)):
        if not v:
            return [0]
        return [mutate(v[0]), *v[1:]]
    if isinstance(v, dict):
        k = next(iter(v))
        return {**v, k: mutate(v[k])}
    raise TypeError(type(v))


# ---------------------------------------------------------------- graders

def short(s, n=80):
    s = repr(s)
    return s if len(s) <= n else s[:n - 3] + "..."


class Grader:
    def check(self, content):
        raise NotImplementedError

    def good(self):
        raise NotImplementedError

    def wrong(self):
        raise NotImplementedError

    def bad(self):
        g = self.good()
        return [("wrong value", self.wrong()), ("fenced", f"```\n{g}\n```"),
                ("labelled", f"Answer: {g}")]


class Integer(Grader):
    def __init__(self, value):
        self.value = value

    def check(self, content):
        s = content.strip()
        if not re.fullmatch(r"-?[0-9]+", s):
            return False, f"not a bare integer: {short(s)}"
        if int(s) != self.value:
            return False, f"expected {self.value}, got {s}"
        return True, "ok"

    def good(self):
        return str(self.value)

    def wrong(self):
        return str(self.value + 1)


class Exact(Grader):
    """Exact text after removing surrounding whitespace (or only trailing newlines)."""

    def __init__(self, text, alt_wrong=None):
        self.text = text
        self.alt_wrong = alt_wrong

    def check(self, content):
        s = content.strip()
        if s == self.text:
            return True, "ok"
        got, want = s.split("\n"), self.text.split("\n")
        for i, (g, w) in enumerate(zip(got, want)):
            if g != w:
                return False, f"line {i + 1}: expected {short(w, 60)}, got {short(g, 60)}"
        return False, f"expected {len(want)} lines, got {len(got)}" if len(got) != len(want) \
            else f"expected {short(self.text)}, got {short(s)}"

    def good(self):
        return self.text

    def wrong(self):
        if self.alt_wrong is not None:
            return self.alt_wrong
        lines = self.text.split("\n")
        lines[-1] = lines[-1][:-1] + ("0" if lines[-1][-1:] != "0" else "1")
        return "\n".join(lines)


class JsonValue(Grader):
    def __init__(self, value, ordered=False):
        self.value = value
        self.ordered = ordered

    def check(self, content):
        try:
            actual = parse_json(content)
        except ValueError as e:
            return False, f"not bare JSON ({e.__class__.__name__}): {short(content.strip())}"
        if r := same(self.value, actual):
            return False, r
        if self.ordered and isinstance(actual, Obj) and actual.order != list(self.value):
            return False, f"key order {actual.order}, expected {list(self.value)}"
        return True, "ok"

    def good(self):
        return to_json(self.value)

    def wrong(self):
        return to_json(mutate(self.value))

    def bad(self):
        out = super().bad()
        if self.ordered:
            out.append(("key order", to_json(dict(reversed(list(self.value.items()))))))
        return out


class StopPrefix(Grader):
    """Content ended by a stop string: the prefix before it, with the stop omitted."""

    def __init__(self, prefix, full):
        self.prefix = prefix
        self.full = full

    def check(self, content):
        if content.rstrip() != self.prefix.rstrip():
            return False, f"expected {short(self.prefix)} before the stop, got {short(content)}"
        return True, "ok"

    def good(self):
        return self.prefix

    def wrong(self):
        return self.prefix.replace(self.prefix.split()[0], "omega", 1)

    def bad(self):
        return [*super().bad(), ("stop string kept", self.full)]


class LengthPrefix(Grader):
    """Content cut by max_tokens: a nonempty prefix of the requested text."""

    def __init__(self, target):
        self.target = target

    def check(self, content):
        s = content.strip()
        if not s:
            return False, "empty content"
        if not self.target.startswith(s):
            return False, f"not a prefix of the requested text: {short(s)}"
        return True, "ok"

    def good(self):
        return self.target[:40]

    def wrong(self):
        return "1 2 4 5 6 7"

    def bad(self):
        return [("wrong value", self.wrong()), ("labelled", "Numbers: " + self.good())]


# ---------------------------------------------------------------- task model

@dataclass
class Call:
    name: str
    args: dict
    result: str


@dataclass
class Turn:
    user: str
    grader: Grader
    calls: list = field(default_factory=list)
    finish: str = "stop"
    # Extra request fields; a value of None removes the field from the body.
    request: dict = field(default_factory=dict)
    # usage -> (ok, reason); canned usage for the good transcript; bad usages.
    usage: object = None
    canned_usage: dict = None
    bad_usage: list = field(default_factory=list)
    # Scripted earlier messages inserted before this turn's user message.
    history: list = field(default_factory=list)


@dataclass
class Task:
    name: str
    category: str
    turns: list
    tools: list = None
    min_limit: int = 0
    no_tool_calls: bool = False

    def fingerprint(self):
        spec = dict(name=self.name, tools=self.tools, min_limit=self.min_limit, turns=[
            dict(user=t.user, history=t.history, request=t.request, finish=t.finish,
                 calls=[[c.name, to_json(c.args), c.result] for c in t.calls],
                 answer=t.grader.good()) for t in self.turns])
        return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def tool(name, description, properties, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties) if required is None else required}}}


def single(name, category, prompt, grader, **kw):
    turn_kw = {k: kw.pop(k) for k in list(kw) if k in ("request", "usage", "canned_usage",
                                                        "bad_usage", "finish", "calls")}
    return Task(name, category, [Turn(prompt, grader, **turn_kw)], **kw)


INT_ONLY = " Return only the integer."
JSON_ONLY = " Return only the JSON, without Markdown."

# ---------------------------------------------------------------- arithmetic

def arith_product(r, size):
    a, b = r.between(100000, 999999), r.between(100000, 999999)
    return single("arith_product", "arithmetic",
                  f"Compute {a} * {b}. Return only the integer, without digit separators.",
                  Integer(a * b))


def arith_sum40(r, size):
    xs = [r.between(1000, 9999) for _ in range(40)]
    return single("arith_sum40", "arithmetic",
                  "Add these 40 integers: " + ", ".join(map(str, xs)) + "." + INT_ONLY,
                  Integer(sum(xs)))


def arith_fraction(r, size):
    fs = [(r.between(1, 19), r.between(2, 24)) for _ in range(4)]
    total = sum((Fraction(p, q) for p, q in fs), Fraction(0))
    text = " + ".join(f"{p}/{q}" for p, q in fs)
    return single("arith_fraction", "arithmetic",
                  f"Compute {text} exactly. Return only the reduced fraction as p/q "
                  "(write p/1 for a whole number).",
                  Exact(f"{total.numerator}/{total.denominator}"))


def arith_gcd_lcm(r, size):
    primes = [2, 3, 5, 7, 11, 13]
    nums = []
    for _ in range(3):
        n = 1
        for p in primes:
            n *= p ** r.below(4)
        nums.append(max(n, 2))
    g = math.gcd(*nums)
    l = math.lcm(*nums)
    return single("arith_gcd_lcm", "arithmetic",
                  f"For {nums[0]}, {nums[1]} and {nums[2]}, return a JSON array "
                  "[greatest common divisor, least common multiple]." + JSON_ONLY,
                  JsonValue([g, l]))


def arith_modpow(r, size):
    b, e, m = r.between(2, 50), r.between(20, 60), r.between(97, 997)
    return single("arith_modpow", "arithmetic",
                  f"Compute {b}^{e} mod {m}." + INT_ONLY, Integer(pow(b, e, m)))


def arith_hex(r, size):
    n = r.between(10 ** 6, 10 ** 9)
    return single("arith_hex", "arithmetic",
                  f"Write {n} in hexadecimal using lowercase digits and no prefix. "
                  "Return only the digits.", Exact(format(n, "x"), alt_wrong=format(n + 1, "x")))


# ---------------------------------------------------------------- units and dates

def iso(d):
    return d.isoformat()


def rand_date(r, lo=2001, hi=2099):
    start = datetime.date(lo, 1, 1).toordinal()
    return datetime.date.fromordinal(start + r.below(datetime.date(hi, 12, 31).toordinal() - start))


def date_add(r, size):
    d, n = rand_date(r, 2001, 2040), r.between(1000, 20000)
    return single("date_add", "units_dates",
                  f"In the proleptic Gregorian calendar, which date is {n} days after {iso(d)}? "
                  "Return only the date as YYYY-MM-DD.",
                  Exact(iso(d + datetime.timedelta(days=n)),
                        alt_wrong=iso(d + datetime.timedelta(days=n + 1))))


def date_diff(r, size):
    a, b = sorted([rand_date(r), rand_date(r)])
    return single("date_diff", "units_dates",
                  f"How many days are there from {iso(a)} to {iso(b)} in the Gregorian calendar "
                  "(the first date counts as day zero)?" + INT_ONLY, Integer((b - a).days))


WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def weekday(r, size):
    d = rand_date(r)
    w = d.weekday()
    return single("weekday", "units_dates",
                  f"Which day of the week is {iso(d)} in the Gregorian calendar? "
                  "Return only the English day name with an initial capital.",
                  Exact(WEEKDAYS[w], alt_wrong=WEEKDAYS[(w + 1) % 7]))


def offset_text(minutes):
    sign = "+" if minutes >= 0 else "-"
    return f"UTC{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def utc_offset(r, size):
    src = r.choice([330, 345, 540, 570, -150, -210, 600])
    dst = r.choice([-180, -300, -420, 60, 765, -570])
    d = rand_date(r, 2010, 2030)
    t = datetime.datetime(d.year, d.month, d.day, r.between(0, 23), r.between(0, 59),
                          tzinfo=datetime.timezone(datetime.timedelta(minutes=src)))
    u = t.astimezone(datetime.timezone(datetime.timedelta(minutes=dst)))
    return single("utc_offset", "units_dates",
                  f"A meeting starts at {t.strftime('%Y-%m-%d %H:%M')} in fixed offset {offset_text(src)}. "
                  f"What is the local date and time in fixed offset {offset_text(dst)}? "
                  "Return only YYYY-MM-DDTHH:MM.",
                  Exact(u.strftime("%Y-%m-%dT%H:%M"),
                        alt_wrong=(u + datetime.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")))


def duration_sum(r, size):
    ds = [(r.below(4), r.below(60), r.below(60)) for _ in range(8)]
    total = sum(h * 3600 + m * 60 + s for h, m, s in ds)
    text = ", ".join(f"{h}h {m}m {s}s" for h, m, s in ds)
    return single("duration_sum", "units_dates",
                  f"Add these durations: {text}. Return only the total as HH:MM:SS "
                  "with two digits per field.",
                  Exact(f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}",
                        alt_wrong=f"{total // 3600:02d}:{total // 60 % 60:02d}:{(total + 1) % 60:02d}"))


def unit_bytes(r, size):
    g, m, k = r.between(1, 9), r.between(1, 1023), r.between(1, 1023)
    return single("unit_bytes", "units_dates",
                  f"How many bytes are {g} GiB + {m} MiB + {k} KiB (binary units)?" + INT_ONLY,
                  Integer(g * 2 ** 30 + m * 2 ** 20 + k * 2 ** 10))


# ---------------------------------------------------------------- code tracing

def run_python(src):
    """Run one fixed snippet (ours, never model output) and return what it printed."""
    printed = []
    exec(src, {"print": printed.append, "__builtins__": __builtins__})
    return printed[0]


def trace_task(name, src, intro="For the following Python code give the printed value only, as JSON."):
    value = run_python(src)
    return single(name, "code_trace", f"{intro}\n{src}", JsonValue(value))


def trace_slices(r, size):
    xs = [r.between(-50, 99) for _ in range(14)]
    return trace_task("trace_slices", f"xs = {xs}\nprint(xs[2:-3:2] + xs[::-4][:3])")


def trace_dict(r, size):
    words = [r.choice(["ash", "elm", "fir", "oak", "yew", "bay"]) for _ in range(18)]
    src = (f"words = {words!r}\n"
           "counts = {}\n"
           "for w in words:\n"
           "    counts[w] = counts.get(w, 0) + 1\n"
           "print([[w, c] for w, c in sorted(counts.items(), key=lambda p: (-p[1], p[0]))])")
    return trace_task("trace_dict", src.replace("'", '"'))


def trace_closure(r, size):
    k = r.between(2, 9)
    src = (f"k = {k}\n"
           "fs = [lambda: i * k for i in range(4)]\n"
           "gs = [lambda i=i: i * k for i in range(4)]\n"
           "k += 1\n"
           "print([f() for f in fs] + [g() for g in gs])")
    return trace_task("trace_closure", src)


def trace_generator(r, size):
    n, a, b = r.between(4, 7), r.between(5, 20), r.between(-9, -1)
    src = (f"def g(n):\n"
           "    total = 0\n"
           "    while n:\n"
           "        x = yield total\n"
           "        total += x if x is not None else n\n"
           "        n -= 1\n"
           f"it = g({n})\n"
           f"print([next(it), it.send({a}), next(it), it.send({b})])")
    return trace_task("trace_generator", src)


def trace_finally(r, size):
    a, b = r.between(1, 50) * 2 + 1, r.between(1, 50) * 2
    src = ("def f(x):\n"
           "    log = []\n"
           "    try:\n"
           "        log.append('t')\n"
           "        if x % 2:\n"
           "            raise ValueError(x)\n"
           "        return log\n"
           "    except ValueError:\n"
           "        log.append('e')\n"
           "        return log\n"
           "    finally:\n"
           "        log.append('f')\n"
           f"print([f({a}), f({b})])")
    return trace_task("trace_finally", src)


def trace_bits(r, size):
    x = r.between(1 << 10, (1 << 20) - 1)
    src = (f"x = {x}\n"
           "print([bin(x).count('1'), x & -x, x ^ (x >> 1), (x >> 3) & 0x1f])")
    return trace_task("trace_bits", src)


def c_uint8(a, b):
    """Python model of the C snippet in trace_c_uint8 (32-bit int and unsigned)."""
    return [a - b, (a - b) & 0xFF, ((a - b) & 0xFFFFFFFF) >> 28]


def c_uint8_source(a, b):
    return ("#include <stdint.h>\n#include <stdio.h>\n"
            f"int main(void) {{\n  uint8_t a = {a}, b = {b};\n  int c = a - b;\n"
            "  uint8_t d = a - b;\n  unsigned e = (unsigned)(a - b) >> 28;\n"
            '  printf("[%d,%u,%u]\\n", c, (unsigned)d, e);\n  return 0;\n}\n')


def trace_c_uint8(r, size):
    a, b = r.between(1, 120), r.between(130, 255)
    return single("trace_c_uint8", "code_trace",
                  "On a platform with 32-bit int, what does this C program print? "
                  "Return only the printed JSON array.\n" + c_uint8_source(a, b),
                  JsonValue(c_uint8(a, b)))


def collatz_steps(x):
    steps = 0
    while x != 1 and steps < 1000:
        x = 3 * x + 1 if x & 1 else x >> 1
        steps += 1
    return steps


def c_collatz_source(x):
    return ("#include <stdio.h>\n"
            f"int main(void) {{\n  unsigned x = {x};\n  int steps = 0;\n"
            "  while (x != 1 && steps < 1000) {\n    x = (x & 1) ? 3 * x + 1 : x >> 1;\n"
            "    steps++;\n  }\n"
            '  printf("%d\\n", steps);\n  return 0;\n}\n')


def trace_c_loop(r, size):
    x = r.between(30, 400)
    return single("trace_c_loop", "code_trace",
                  "What does this C program print?" + INT_ONLY + "\n" + c_collatz_source(x),
                  Integer(collatz_steps(x)))


# ---------------------------------------------------------------- structured JSON

ITEMS = ["widget", "bracket", "spindle", "gasket", "toggle", "rivet", "flange", "sprocket"]


def json_orders(r, size):
    rows, lines = [], []
    for i in range(8):
        oid, item, qty = 1000 + r.below(9000), r.choice(ITEMS), r.between(1, 12)
        price = (Decimal(r.between(105, 4999)) / 100).quantize(Decimal("0.01"))
        lines.append(f"Order {oid}: {qty} x {item} at {price} EUR each")
        rows.append({"id": oid, "item": item, "qty": qty, "total": qty * price})
    return single("json_orders", "structured_json",
                  "Convert these order lines to a JSON array, one object per line in the same order, "
                  'with exactly the keys "id" (integer), "item" (string), "qty" (integer) and '
                  '"total" (number, quantity times unit price).\n' + "\n".join(lines) + "\n"
                  + JSON_ONLY.strip(), JsonValue(rows))


NAMES = ["Abel", "Bea", "Cyd", "Dov", "Eda", "Fil", "Gus", "Hal", "Ines", "Jo", "Kai", "Liv"]


def json_group(r, size):
    people = r.sample(NAMES, 10)
    teams = [r.choice(["red", "blue", "green"]) for _ in people]
    grouped = {}
    for name, team in zip(people, teams):
        grouped.setdefault(team, []).append(name)
    expected = {t: sorted(v) for t, v in grouped.items()}
    pairs = ", ".join(f"{n} ({t})" for n, t in zip(people, teams))
    return single("json_group", "structured_json",
                  f"Group these people by team: {pairs}. Return a JSON object mapping each team "
                  "that has members to the alphabetically sorted array of its members." + JSON_ONLY,
                  JsonValue(expected))


UNICODE_WORDS = ["Zoë", "Ångström", "Łódź", "Ñandú", "Søren", "straße", "İkra", "東京駅", "Ωmega",
                 "café🚲", "naïve", "Dvořák"]


def json_unicode(r, size):
    words = r.sample(UNICODE_WORDS, 5)
    return single("json_unicode", "structured_json",
                  "Return a JSON object that maps each of these strings to its length in Unicode "
                  "code points, keeping the strings exactly as written (no escapes needed): "
                  + ", ".join(words) + "." + JSON_ONLY, JsonValue({w: len(w) for w in words}))


ESCAPE_PARTS = ['C:\\temp\\new', 'say "hi"', 'tab\there', 'line1\nline2', 'a/b', 'back\\\\slash']


def json_escape(r, size):
    parts = r.sample(ESCAPE_PARTS, 4)
    expected = {"first": parts[0], "count": len(parts), "joined": "|".join(parts)}
    return single("json_escape", "structured_json",
                  "Here is a JSON array of strings: " + json.dumps(parts) + "\nReturn a JSON object "
                  'with keys "first" (the first string), "count" (the number of strings) and '
                  '"joined" (all strings joined with "|"), escaping correctly.' + JSON_ONLY,
                  JsonValue(expected))


def json_numbers(r, size):
    small = Decimal(r.between(1, 999)) / Decimal(10 ** 7)
    big = 2 ** 53 + 1 + 2 * r.below(1000)
    neg = -Decimal(r.between(100001, 999999)) / 1000
    expected = {"small": small, "big": big, "negative": neg}
    return single("json_numbers", "structured_json",
                  f"Return a JSON object with keys small, big and negative holding exactly these "
                  f"values: small = {format(small, 'f')}, big = {big}, negative = {format(neg, 'f')}; "
                  "keep big an exact integer." + JSON_ONLY, JsonValue(expected))


def json_filter_sort(r, size):
    rows = [(n, r.between(40, 99), r.between(18, 70)) for n in r.sample(NAMES, 12)]
    t = r.between(60, 75)
    keep = sorted([x for x in rows if x[1] >= t], key=lambda x: (-x[1], x[0]))
    table = "\n".join(f"{n}: score {s}, age {a}" for n, s, a in rows)
    return single("json_filter_sort", "structured_json",
                  f"{table}\nReturn a JSON array of the names with score at least {t}, ordered by "
                  "descending score and then by name." + JSON_ONLY,
                  JsonValue([n for n, _, _ in keep]))


def json_ordered_keys(r, size):
    keys = r.sample(["zeta", "alpha", "mu", "kappa", "beta", "omega"], 5)
    vals = [r.between(1, 999) for _ in keys]
    return single("json_ordered_keys", "structured_json",
                  "Return one JSON object with these keys in exactly this order and these integer "
                  "values: " + ", ".join(f"{k}={v}" for k, v in zip(keys, vals)) + "." + JSON_ONLY,
                  JsonValue(dict(zip(keys, vals)), ordered=True))


# ---------------------------------------------------------------- tool calls

CUSTOMER_PARTS = (["Zoë", "Ågot", "Łucja", "Søren", "Iñigo", "Dvořák"],
                  ["Ångström", "Øster", "Müller", "Nuñez", "Šimek", "Çelik"])


def tool_unicode_arg(r, size):
    name = f"{r.choice(CUSTOMER_PARTS[0])} {r.choice(CUSTOMER_PARTS[1])}-{r.choice(CUSTOMER_PARTS[1])}"
    cents = r.between(10000, 999999)
    result = json.dumps({"customer": name, "balance_eur": f"{cents // 100}.{cents % 100:02d}"},
                        ensure_ascii=False)
    t = tool("lookup_customer", "Look up one customer's balance by exact name.",
             {"name": {"type": "string"}})
    return Task("tool_unicode_arg", "tool_calls", [Turn(
        f"Call lookup_customer once for the customer named {name} (exact spelling). "
        "Then return the balance in euro cents as a bare integer.",
        Integer(cents), calls=[Call("lookup_customer", {"name": name}, result)])], tools=[t])


def tool_number_args(r, size):
    cents = r.between(100001, 999999)
    if cents % 10 == 0:
        cents += 3
    amount = Decimal(cents) / 100
    ref = f"INV-{r.between(2020, 2029)}/{r.between(1, 9999):04d}"
    tid = f"TX-{r.between(10000, 99999)}"
    t = tool("transfer", "Send money.", {"amount": {"type": "number"},
                                         "currency": {"type": "string"},
                                         "reference": {"type": "string"}})
    return Task("tool_number_args", "tool_calls", [Turn(
        f"Use transfer once to send {amount} EUR with reference {ref}. Pass the amount as a JSON "
        "number and the currency as EUR. Then return only the transfer_id from the result.",
        Exact(tid, alt_wrong=tid + "0"),
        calls=[Call("transfer", {"amount": amount, "currency": "EUR", "reference": ref},
                    json.dumps({"status": "ok", "transfer_id": tid}))])], tools=[t])


NOTES = ['He said "use C:\\temp\\new" then left.', 'Path: C:\\Users\\Ada\\notes.txt "draft"',
         'Ratio 3/4 \\ "half" — done', 'Quote "a\\b" ends here']


def tool_escape_arg(r, size):
    text = r.choice(NOTES)
    t = tool("save_note", "Save one note.", {"text": {"type": "string"}})
    return Task("tool_escape_arg", "tool_calls", [Turn(
        "Call save_note once. Its text argument must be exactly the next line:\n"
        f"{text}\nThen return only the chars value from the result as an integer.",
        Integer(len(text)), calls=[Call("save_note", {"text": text},
                                        json.dumps({"saved": True, "chars": len(text)}))])],
        tools=[t])


def tool_chain(r, size):
    uid = r.between(1000, 9999)
    email = f"user{r.between(10, 99)}@example.test"
    amounts = [r.between(100, 9999) for _ in range(r.between(3, 5))]
    tools_ = [tool("find_user", "Find a user ID by email.", {"email": {"type": "string"}}),
              tool("list_orders", "List a user's orders.", {"user_id": {"type": "integer"}})]
    orders = [{"order": 7000 + i, "amount_cents": a} for i, a in enumerate(amounts)]
    return Task("tool_chain", "tool_calls", [Turn(
        f"Find the user with email {email}, then list that user's orders. Return only the total of "
        "amount_cents over all orders as an integer.",
        Integer(sum(amounts)),
        calls=[Call("find_user", {"email": email}, json.dumps({"user_id": uid})),
               Call("list_orders", {"user_id": uid}, json.dumps({"orders": orders}))])],
        tools=tools_)


def tool_multi(r, size):
    rates = {"USD": Decimal("0.9150"), "GBP": Decimal("1.1700"), "CHF": Decimal("1.0450")}
    items = [(Decimal(r.between(1000, 99999)) / 100, cur) for cur in ("USD", "GBP", "CHF")]
    calls, total = [], Decimal(0)
    for amount, cur in items:
        eur = (amount * rates[cur]).quantize(Decimal("0.01"))
        total += eur
        calls.append(Call("convert", {"amount": amount, "currency": cur},
                          json.dumps({"eur": format(eur, "f")})))
    t = tool("convert", "Convert an amount to EUR.", {"amount": {"type": "number"},
                                                      "currency": {"type": "string"}})
    text = ", ".join(f"{a} {c}" for a, c in items)
    return Task("tool_multi", "tool_calls", [Turn(
        f"Convert each amount to EUR with the convert tool, one call per amount: {text}. "
        "Then return only the sum of the eur results as a JSON number with two decimals.",
        JsonValue(total), calls=calls)], tools=[t])


def tool_nested_args(r, size):
    d = rand_date(r, 2027, 2030)
    hh, mm = r.between(8, 17), r.choice([0, 15, 30, 45])
    people = r.sample(["ana@example.test", "bo@example.test", "chi@example.test",
                       "dee@example.test"], 3)
    reminders = sorted(r.sample([5, 10, 15, 30, 60, 1440], 2))
    title = r.choice(["Budget review", "Kiln check", "Design crit"])
    eid = f"EV-{r.between(100000, 999999)}"
    args = {"title": title, "start": {"date": iso(d), "time": f"{hh:02d}:{mm:02d}"},
            "attendees": people, "reminders": reminders}
    t = tool("create_event", "Create a calendar event.", {
        "title": {"type": "string"},
        "start": {"type": "object", "properties": {"date": {"type": "string"},
                                                   "time": {"type": "string"}}},
        "attendees": {"type": "array", "items": {"type": "string"}},
        "reminders": {"type": "array", "items": {"type": "integer"}}})
    return Task("tool_nested_args", "tool_calls", [Turn(
        f"Create one event titled {title} on {iso(d)} at {hh:02d}:{mm:02d} (date as YYYY-MM-DD, "
        f"time as HH:MM) with attendees {', '.join(people)} in that order and reminders "
        f"{reminders[0]} and {reminders[1]} minutes before, as integers in that order. "
        "Then return only the event_id.", Exact(eid, alt_wrong=eid + "1"),
        calls=[Call("create_event", args, json.dumps({"event_id": eid}))])], tools=[t])


INVENTORY = tool("inventory", "Look up stock counts at one depot.",
                 {"depot": {"type": "string"}})


def tool_none_needed(r, size):
    a, b = r.between(11, 99), r.between(11, 99)
    return Task("tool_none_needed", "tool_calls", [Turn(
        f"Without calling any tool, compute {a} * {b}." + INT_ONLY, Integer(a * b))],
        tools=[INVENTORY], no_tool_calls=True)


def tool_large_result(r, size):
    n = 160
    lat = r.sample(range(10, 5000), n)
    entries = [{"id": 50000 + i, "route": r.choice(["/a", "/b", "/c", "/d"]), "latency_ms": l}
               for i, l in enumerate(lat)]
    best = max(entries, key=lambda e: e["latency_ms"])["id"]
    t = tool("get_log", "Fetch the request log.", {}, required=[])
    return Task("tool_large_result", "tool_calls", [Turn(
        "Call get_log once. Then return only the id of the entry with the highest latency_ms.",
        Integer(best), calls=[Call("get_log", {}, json.dumps({"entries": entries}))])], tools=[t])


# ---------------------------------------------------------------- long context

FIRST = ["Ilse", "Tomas", "Mirela", "Joon", "Aisha", "Bram", "Callum", "Dalia", "Emre", "Fenna",
         "Goran", "Hana", "Ivo", "Jarka", "Kofi", "Lene", "Mads", "Nora", "Oskar", "Petra"]
LAST = ["Brandt", "Okafor", "Lindqvist", "Moreau", "Vasquez", "Tanaka", "Novak", "Haddad",
        "Kowalski", "Ferreira", "Nyberg", "Osei"]
DEPOTS = ["Marlow", "Kestrel", "Ashby", "Brindle", "Corran", "Dunmore", "Elstow", "Farrow"]


def parcel_log(r, size):
    rows, seen, chars, i = [], set(), 0, 0
    while chars < 4 * size:
        while (code := f"{chr(65 + r.below(26))}{chr(65 + r.below(26))}-{r.between(1000, 9999)}") in seen:
            pass
        seen.add(code)
        row = dict(i=i, code=code, depot=r.choice(DEPOTS), time=f"{r.below(24):02d}:{r.below(60):02d}",
                   courier=f"{r.choice(FIRST)} {r.choice(LAST)}",
                   weight=(Decimal(r.between(5, 600)) / 10).quantize(Decimal("0.1")))
        row["line"] = (f"Entry {i:05d}: parcel {code} left depot {row['depot']} at {row['time']}, "
                       f"carried by {row['courier']}, weight {row['weight']} kg.")
        rows.append(row)
        chars += len(row["line"]) + 1
        i += 1
    return rows


def log_prompt(rows, question):
    return ("The following dispatch log is synthetic. Answer from the log alone.\n\n"
            + "\n".join(x["line"] for x in rows) + "\n\n" + question)


def needle(where):
    def build(r, size):
        rows = parcel_log(r, size)
        x = rows[min(len(rows) - 1, int(len(rows) * where))]
        return single(f"needle_{ {0.05: 'early', 0.5: 'middle', 0.95: 'late'}[where] }".replace(" ", ""),
                      "long_context",
                      log_prompt(rows, f"Who carried parcel {x['code']}? Return only the courier's "
                                       "full name."), Exact(x["courier"]))
    build.__name__ = f"needle_{where}"
    return build


def needle_multi(r, size):
    rows = parcel_log(r, size)
    picks = [rows[int(len(rows) * f)] for f in (0.2, 0.6, 0.85)]
    return single("needle_multi", "long_context",
                  log_prompt(rows, "Return a JSON array of the weights in kg of parcels "
                             + ", ".join(p["code"] for p in picks) + ", in that order, as numbers."
                             + JSON_ONLY), JsonValue([p["weight"] for p in picks]))


def haystack_count(r, size):
    rows = parcel_log(r, size)
    depot = r.choice(DEPOTS)
    n = sum(x["depot"] == depot and x["weight"] > 40 for x in rows)
    return single("haystack_count", "long_context",
                  log_prompt(rows, f"How many entries left depot {depot} with a weight above 40 kg?"
                             + INT_ONLY), Integer(n))


def register_last(r, size):
    lines, last, chars, i = [], {}, 0, 0
    while chars < 4 * size:
        reg, val = f"r{r.below(32):02d}", r.below(10000)
        line = f"Step {i:05d}: register {reg} := {val}"
        lines.append(line)
        last[reg] = val
        chars += len(line) + 1
        i += 1
    regs = r.sample(sorted(last), 3)
    return single("register_last", "long_context",
                  "Each step overwrites one register. Read the whole log.\n\n" + "\n".join(lines)
                  + "\n\nReturn a JSON object mapping " + ", ".join(regs)
                  + " to their final values as integers." + JSON_ONLY,
                  JsonValue({k: last[k] for k in regs}))


# ---------------------------------------------------------------- long output

def long_count(r, size):
    n = r.between(280, 320)
    return single("long_count", "long_output",
                  f"Write the integers from 1 to {n} in order, separated by single spaces, on one "
                  "line. Output nothing else.", Exact(" ".join(map(str, range(1, n + 1)))),
                  min_limit=LONG_LIMIT)


def long_csv(r, size):
    m = r.between(5, 9)
    n = r.between(90, 110)
    lines = [f"n,square,mod{m}"] + [f"{i},{i * i},{i % m}" for i in range(1, n + 1)]
    return single("long_csv", "long_output",
                  f"Write a CSV with header n,square,mod{m} and one row for each n from 1 to {n}: "
                  f"n, n squared, n modulo {m}. No spaces, no quotes, no blank lines, nothing else.",
                  Exact("\n".join(lines)), min_limit=LONG_LIMIT)


SYLLABLES = ["ka", "lo", "mi", "ne", "ru", "sa", "to", "vi", "ze", "po", "da", "fu"]


def long_reverse(r, size):
    words = ["".join(r.choice(SYLLABLES) for _ in range(r.between(2, 3))) for _ in range(120)]
    return single("long_reverse", "long_output",
                  "Here are 120 words: " + " ".join(words) + "\nWrite all 120 words in reverse order, "
                  "separated by single spaces. Output nothing else.",
                  Exact(" ".join(reversed(words))), min_limit=LONG_LIMIT)


def long_alphabet(r, size):
    n = r.between(28, 36)
    return single("long_alphabet", "long_output",
                  f"Write the lowercase English alphabet a to z as one 26-letter word on each of {n} "
                  "lines. Output nothing else.", Exact("\n".join(["abcdefghijklmnopqrstuvwxyz"] * n)),
                  min_limit=LONG_LIMIT)


def collatz(n):
    seq = [n]
    while n != 1:
        n = 3 * n + 1 if n % 2 else n // 2
        seq.append(n)
    return seq


def long_collatz(r, size):
    while not 80 <= len(collatz(n := r.between(100, 2000))) <= 130:
        pass
    return single("long_collatz", "long_output",
                  f"Starting from {n}, repeatedly halve even numbers and map odd numbers m to 3m+1 "
                  "until reaching 1. Return the whole sequence, including the start and the final 1, "
                  "as one JSON array." + JSON_ONLY, JsonValue(collatz(n)), min_limit=LONG_LIMIT)


# ---------------------------------------------------------------- format compliance

def fmt_word(r, size):
    w = "".join(r.choice(SYLLABLES) for _ in range(4))
    return single("fmt_word", "format", f"Reply with exactly the word: {w}",
                  Exact(w, alt_wrong=w[:-1]))


SENTENCE_WORDS = ["quiet", "copper", "lantern", "drifts", "over", "seven", "narrow", "bridges",
                  "while", "amber", "clocks", "hum"]


def fmt_upper(r, size):
    s = " ".join(r.sample(SENTENCE_WORDS, 8)) + "."
    return single("fmt_upper", "format",
                  f"Rewrite this sentence in uppercase, changing nothing else: {s}",
                  Exact(s.upper(), alt_wrong=s.upper().replace(".", "")))


def csv_field(s):
    return '"' + s.replace('"', '""') + '"' if ("," in s or '"' in s) else s


CSV_NOTES = ['fragile, top shelf', 'says "ok"', 'plain', 'a "b", c', 'no comma']


def fmt_csv_quote(r, size):
    # Four distinct notes out of five always include at least two that need quoting.
    rows = [(r.choice(NAMES), r.choice(DEPOTS), note) for note in r.sample(CSV_NOTES, 4)]
    text = "\n".join(",".join(csv_field(x) for x in row) for row in [("name", "city", "note"), *rows])
    listing = "\n".join(f"name={n!r} city={c!r} note={json.dumps(t)}" for n, c, t in rows)
    return single("fmt_csv_quote", "format",
                  "Write these records as CSV with the header name,city,note. Quote a field only if "
                  "it contains a comma or a double quote, doubling any embedded double quote. Use "
                  "one line per record and output nothing else.\n" + listing,
                  Exact(text))


def is_prime(n):
    return n > 1 and all(n % p for p in range(2, math.isqrt(n) + 1))


def fmt_yes_no(r, size):
    n = r.between(10001, 99999)
    if r.below(2):
        while not is_prime(n):
            n += 1
    yes = is_prime(n)
    return single("fmt_yes_no", "format", f"Is {n} a prime number? Reply with only yes or no, in lowercase.",
                  Exact("yes" if yes else "no", alt_wrong="no" if yes else "yes"))


def fmt_three_lines(r, size):
    w = "".join(r.choice(SYLLABLES) for _ in range(3))
    n = r.between(10000, 99999)
    lines = [w, str(n)[::-1], w.upper()]
    return single("fmt_three_lines", "format",
                  f"Write exactly three lines and nothing else: the word {w}; the digits of {n} in "
                  f"reverse order; the word {w} in uppercase.", Exact("\n".join(lines)))


# ---------------------------------------------------------------- stop conditions

def stop_task(name, words, stops, split_at):
    full = " ".join(words)
    prefix = " ".join(words[:split_at]) + " "
    return single(name, "stop", f"Output exactly this text and nothing else: {full}",
                  StopPrefix(prefix, full), request={"stop": stops})


def stop_single(r, size):
    w = r.sample(["alpha", "beta", "gamma", "delta", "kappa", "sigma"], 3)
    return stop_task("stop_single", [*w, "END", "omega", "tau"], ["END"], 3)


def stop_first_of_two(r, size):
    w = r.sample(["one", "two", "three", "four", "five"], 4)
    return stop_task("stop_first_of_two", [w[0], w[1], "@@", w[2], "##", w[3]], ["##", "@@"], 2)


def stop_unicode(r, size):
    w = r.sample(["über", "straße", "grün", "façade", "naïve"], 2)
    return stop_task("stop_unicode", [*w, "§", "weiter", "fort"], ["§"], 2)


def usage_exact(n):
    def check(usage):
        ct = usage.get("completion_tokens")
        rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if ct != n:
            return False, f"completion_tokens {ct}, expected exactly {n}"
        if rt != 0:
            return False, f"reasoning_tokens {rt}, expected 0"
        return True, "ok"
    return check


def length_exact(r, size):
    n = r.between(20, 40)
    target = " ".join(map(str, range(1, 401)))
    return single("length_exact", "stop",
                  "Write the integers from 1 to 400 separated by single spaces. Output nothing else.",
                  LengthPrefix(target), finish="length",
                  request={"reasoning_effort": "none", "max_tokens": n},
                  usage=usage_exact(n),
                  canned_usage={"completion_tokens": n,
                                "completion_tokens_details": {"reasoning_tokens": 0}},
                  bad_usage=[("overshoot", {"completion_tokens": n + 1,
                                            "completion_tokens_details": {"reasoning_tokens": 0}})])


# ---------------------------------------------------------------- multi-turn state

def mt_recall(r, size):
    code = f"{''.join(chr(65 + r.below(26)) for _ in range(2))}{r.between(2, 9)}-" \
           f"{r.choice(['ZEBRA', 'OTTER', 'HERON', 'MOOSE'])}-{r.between(10, 99)}"
    a, b = r.between(21, 89), r.between(21, 89)
    return Task("mt_recall", "multi_turn", [
        Turn(f"Remember this code word: {code}. Reply with exactly: OK", Exact("OK", alt_wrong="NO")),
        Turn(f"Compute {a} * {b}." + INT_ONLY, Integer(a * b)),
        Turn("What was the code word? Reply with only the code word.", Exact(code, alt_wrong=code[:-1]))])


def mt_running_total(r, size):
    start = r.between(100, 999)
    adds = [r.between(-300, 900) for _ in range(3)]
    turns = [Turn(f"Start a running total at {start}. Reply with only the total.", Integer(start))]
    total = start
    for x in adds:
        total += x
        turns.append(Turn(f"Add {x} to the running total. Reply with only the new total.", Integer(total)))
    return Task("mt_running_total", "multi_turn", turns)


def mt_list_edit(r, size):
    xs = r.sample(range(1, 90), 7)
    s = sorted(xs)
    edited = s[:-1] + [99]
    return Task("mt_list_edit", "multi_turn", [
        Turn(f"Here is a list: {xs}. Reply with it sorted ascending as a JSON array." + JSON_ONLY,
             JsonValue(s)),
        Turn("Remove the largest number from that sorted list and append 99. Reply with the new "
             "list as a JSON array." + JSON_ONLY, JsonValue(edited)),
        Turn("Reply with the sum of the current list." + INT_ONLY, Integer(sum(edited)))])


def mt_history(r, size):
    bins = r.sample(["north", "south", "east", "west", "attic"], 3)
    counts = [r.between(10, 500) for _ in bins]
    history = []
    for b, c in zip(bins, counts):
        history += [{"role": "user", "content": f"The {b} bin holds {c} bolts. Just acknowledge."},
                    {"role": "assistant", "content": "Noted."}]
    return Task("mt_history", "multi_turn", [Turn(
        "How many bolts are in all bins mentioned so far?" + INT_ONLY, Integer(sum(counts)),
        history=history)])


# ---------------------------------------------------------------- effort controls

def no_reasoning(usage):
    rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return (True, "ok") if rt == 0 else (False, f"reasoning_tokens {rt}, expected 0")


NO_REASONING_USAGE = {"completion_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 0}}
WITH_REASONING_USAGE = [("reasoned", {"completion_tokens": 40,
                                      "completion_tokens_details": {"reasoning_tokens": 37}})]


def effort_none(r, size):
    a, b = r.between(100, 999), r.between(100, 999)
    return single("effort_none", "effort", f"Compute {a} + {b}." + INT_ONLY, Integer(a + b),
                  request={"reasoning_effort": "none"}, usage=no_reasoning,
                  canned_usage=NO_REASONING_USAGE, bad_usage=WITH_REASONING_USAGE)


def effort_kwargs_off(r, size):
    a, b = r.between(100, 999), r.between(10, 99)
    return single("effort_kwargs_off", "effort", f"Compute {a} - {b}." + INT_ONLY, Integer(a - b),
                  request={"reasoning_effort": None,
                           "chat_template_kwargs": {"enable_thinking": False}},
                  usage=no_reasoning, canned_usage=NO_REASONING_USAGE,
                  bad_usage=WITH_REASONING_USAGE)


AGENT_VERSION = "agent-1"


def agent_tasks(gen_seed=GEN_SEED):
    """Ordered tool conversations, independent of the pinned extended suite."""
    r = Rng(AGENT_VERSION, gen_seed, "limits")
    limit = r.between(32, 96)
    string = {"type": "string"}
    read = tool("read_file", "Read one file from the project.", {"path": string})
    edit = tool("replace_line", "Replace one exact line. Include indentation but not the newline.",
                {"path": string, "old": string, "new": string})
    check = tool("run_test", "Run one named test.", {"name": string})
    path = "src/batch.py"
    old = f"    return size < {limit}"
    new = f"    return size <= {limit}"
    patch = Task("agent_boundary", "agent", [
        Turn("Read src/batch.py, then fix the upper bound: the maximum batch size itself is "
             "valid. Use replace_line to change only the comparison operator. Run test_batch "
             "after editing. Return only the number of tests passed.", Integer(3), calls=[
                 Call("read_file", {"path": path}, f"def accepts(size):\n{old}\n"),
                 Call("replace_line", {"path": path, "old": old, "new": new}, "1 line changed"),
                 Call("run_test", {"name": "test_batch"}, "3 passed, 0 failed")]),
        Turn("Without using tools again, give the smallest positive batch size now rejected. "
             "Return only the integer.", Integer(limit + 1))], tools=[read, edit, check])

    r = Rng(AGENT_VERSION, gen_seed, "retry")
    retries = r.between(3, 9)
    config = "config/jobs.ini"
    retry = single("agent_retry", "agent",
                   "Run test_jobs. If it fails, read the config file named in the failure, then "
                   "replace the failing setting with the expected value, preserving the line's "
                   "format. Rerun the same test. Return only the final setting line.",
                   Exact(f"retries={retries}"), tools=[read, edit, check], calls=[
                       Call("run_test", {"name": "test_jobs"},
                            f"FAIL {config}: expected retries {retries}, got 1"),
                       Call("read_file", {"path": config}, "[worker]\nretries=1\ntimeout=15\n"),
                       Call("replace_line", {"path": config, "old": "retries=1",
                                             "new": f"retries={retries}"}, "1 line changed"),
                       Call("run_test", {"name": "test_jobs"}, "1 passed")])

    r = Rng(AGENT_VERSION, gen_seed, "audit")
    worker = r.choice(["parse", "export", "index"])
    count = r.between(10, 49)
    audit = single("agent_audit", "agent",
                   "Read jobs.json, then read the report it names. For the active job only, "
                   "return the number of unfinished items as an integer. Do not edit or run tests.",
                   Integer(count - 7), tools=[read, edit, check], calls=[
                       Call("read_file", {"path": "jobs.json"},
                            json.dumps({"active": worker, "report": f"runs/{worker}.csv"})),
                       Call("read_file", {"path": f"runs/{worker}.csv"},
                            f"job,total,done\narchive,100,12\n{worker},{count},7\ncleanup,20,20\n")])
    return [patch, retry, audit]


BUILDERS = [
    arith_product, arith_sum40, arith_fraction, arith_gcd_lcm, arith_modpow, arith_hex,
    date_add, date_diff, weekday, utc_offset, duration_sum, unit_bytes,
    trace_slices, trace_dict, trace_closure, trace_generator, trace_finally, trace_bits,
    trace_c_uint8, trace_c_loop,
    json_orders, json_group, json_unicode, json_escape, json_numbers, json_filter_sort,
    json_ordered_keys,
    tool_unicode_arg, tool_number_args, tool_escape_arg, tool_chain, tool_multi, tool_nested_args,
    tool_none_needed, tool_large_result,
    needle(0.05), needle(0.5), needle(0.95), needle_multi, haystack_count, register_last,
    long_count, long_csv, long_reverse, long_alphabet, long_collatz,
    fmt_word, fmt_upper, fmt_csv_quote, fmt_yes_no, fmt_three_lines,
    stop_single, stop_first_of_two, stop_unicode, length_exact,
    mt_recall, mt_running_total, mt_list_edit, mt_history,
    effort_none, effort_kwargs_off,
]


def build_tasks(gen_seed=GEN_SEED, haystack=DEFAULT_HAYSTACK):
    """The extended suite in its fixed run order (order matters for cache state)."""
    tasks = []
    for b in BUILDERS:
        # Each builder draws from its own stream, so adding a task leaves the others unchanged.
        tasks.append(b(Rng(SUITE_VERSION, gen_seed, b.__name__), haystack))
    names = [t.name for t in tasks]
    assert len(set(names)) == len(names), names
    return tasks
