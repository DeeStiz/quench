"""GPU-free checks for the reasoning and coding benchmarks, task fixtures and comparison tool.

No live server: tasks run through an injected responder or a fake HTTP server
on an ephemeral loopback port. Every extended task's expected answer is
recomputed here from the prompt text by a second route, its canned good
transcript must pass and each canned bad transcript must fail.
"""
import contextlib
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import coding_bench as CB  # noqa: E402
import eval_tasks as E  # noqa: E402
import reasoning_bench as RB  # noqa: E402
import reasoning_compare as RC  # noqa: E402

# sha256 over the request bytes of all ten original tasks at three efforts,
# with and without --strict-format, captured from the pre-change tool
# (origin/main 3baccc46d9d9d5e1b81b9ab76579a28024194649).
LEGACY_REQUESTS = "04a37ce7a2ab8e409ce213dd76c10f67a6e82ad3db53b6ad30c01a9dc4b42fa7"
# sha256 over every extended task fingerprint at the default generation seed and size.
# A deliberate prompt change must update this and SUITE_VERSION together.
PINNED = "801c1fd49ff72d28ac9e4f72a119270a6a3e9e1e08b7c3bb7f7adbdab1673004"


def scratch():
    base = ROOT / "build"
    base.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


def reply(message, finish, usage=None):
    usage = usage or {"completion_tokens": 7, "prompt_tokens": 50,
                      "completion_tokens_details": {"reasoning_tokens": 2}}
    return json.dumps({"choices": [{"message": message, "finish_reason": finish}],
                       "usage": usage}).encode()


class Scripted:
    """Responder replaying canned replies in order and keeping the requests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, data):
        self.requests.append(json.loads(data))
        return self.replies.pop(0)


def call_message(calls, start=0):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call_{start + i}", "type": "function",
         "function": {"name": c.name, "arguments": E.to_json(c.args)}} for i, c in enumerate(calls)]}


def transcript(task, last=None, finish=None, usage=None, parallel=False, earlier=None):
    """Canned replies for task; overrides apply to the final answer of the last turn,
    earlier replaces the first turn's answer."""
    out = []
    for i, turn in enumerate(task.turns):
        if parallel and turn.calls:
            out.append(reply(call_message(turn.calls), "tool_calls"))
        else:
            for j, c in enumerate(turn.calls):
                out.append(reply(call_message([c], j), "tool_calls"))
        final = i == len(task.turns) - 1
        content = turn.grader.good()
        if final and last is not None:
            content = last
        if i == 0 and earlier is not None:
            content = earlier
        out.append(reply({"role": "assistant", "content": content},
                         (finish if final and finish else turn.finish),
                         (usage if final and usage else turn.canned_usage)))
    return out


def run(task, replies, strict=True):
    send = Scripted(replies)
    row = RB.run_task(task, send, "M", 117, "low", 0.0, 4096, strict)
    return row, send


def expected_of(g):
    for attr in ("value", "text", "prefix", "target"):
        if hasattr(g, attr):
            return getattr(g, attr)
    raise TypeError(g)


# ---------------------------------------------------------------- second-route verifiers

def jdn(y, m, d):
    a = (14 - m) // 12
    y2, m2 = y + 4800 - a, m + 12 * a - 3
    return d + (153 * m2 + 2) // 5 + 365 * y2 + y2 // 4 - y2 // 100 + y2 // 400 - 32045


def from_jdn(j):
    a = j + 32044
    b = (4 * a + 3) // 146097
    c = a - 146097 * b // 4
    d = (4 * c + 3) // 1461
    e = c - 1461 * d // 4
    m = (5 * e + 2) // 153
    return (100 * b + d - 4800 + m // 10, m + 3 - 12 * (m // 10), e - (153 * m + 2) // 5 + 1)


def dates(text):
    return [tuple(map(int, x)) for x in re.findall(r"(\d{4})-(\d\d)-(\d\d)", text)]


def ints(text):
    return [int(x) for x in re.findall(r"-?\d+", text)]


def py_snippet(prompt):
    printed = []
    exec(prompt.split("\n", 1)[1], {"print": printed.append})
    return printed[0]


def c_program(prompt, model):
    src = prompt[prompt.index("#include"):]
    cc = shutil.which("cc")
    if not cc:
        return model()
    with scratch() as d:
        path = Path(d)
        (path / "t.c").write_text(src)
        subprocess.run([cc, "-std=c11", "-O0", "-o", str(path / "t"), str(path / "t.c")], check=True)
        return json.loads(subprocess.run([str(path / "t")], check=True, capture_output=True,
                                         text=True).stdout)


def is_prime(n):
    if n < 2:
        return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7, 11, 13):
        x = pow(a, d, n)
        if x in (1, n - 1) or a % n == 0:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def log_rows(prompt):
    return [dict(code=m[0], depot=m[1], courier=m[2], weight=Decimal(m[3])) for m in re.findall(
        r"parcel ([A-Z]{2}-\d{4}) left depot (\w+) at \d\d:\d\d, carried by ([\w ]+), weight ([\d.]+) kg",
        prompt)]


def V_arith_product(t):
    a, b = map(int, re.search(r"(\d+) \* (\d+)", t.turns[0].user).groups())
    return [sum(a * (int(d) * 10 ** i) for i, d in enumerate(reversed(str(b))))]


def V_arith_sum40(t):
    xs = ints(t.turns[0].user.split(":", 1)[1])
    assert len(xs) == 40
    return [sum(xs)]


def V_arith_fraction(t):
    fs = re.findall(r"(\d+)/(\d+)", t.turns[0].user.split("exactly")[0])
    num, den = 0, 1
    for p, q in fs:
        num, den = num * int(q) + int(p) * den, den * int(q)
    g = Fraction(num, den)
    return [f"{g.numerator}/{g.denominator}"]


def V_arith_gcd_lcm(t):
    xs = ints(t.turns[0].user.split(",  ")[0])[:3]
    g = max(d for d in range(1, min(xs) + 1) if all(x % d == 0 for x in xs))
    l = next(m for m in itertools.count(max(xs), max(xs)) if all(m % x == 0 for x in xs))
    return [[g, l]]


def V_arith_modpow(t):
    b, e, m = map(int, re.search(r"(\d+)\^(\d+) mod (\d+)", t.turns[0].user).groups())
    acc = 1
    for _ in range(e):
        acc = acc * b % m
    return [acc]


def V_arith_hex(t):
    n = ints(t.turns[0].user)[0]
    out = ""
    while n:
        n, d = divmod(n, 16)
        out = "0123456789abcdef"[d] + out
    return [out]


def V_date_add(t):
    (y, m, d), = dates(t.turns[0].user)
    n = int(re.search(r"(\d+) days after", t.turns[0].user).group(1))
    return ["%04d-%02d-%02d" % from_jdn(jdn(y, m, d) + n)]


def V_date_diff(t):
    a, b = dates(t.turns[0].user)
    return [jdn(*b) - jdn(*a)]


def V_weekday(t):
    (y, m, d), = dates(t.turns[0].user)
    if m < 3:
        m, y = m + 12, y - 1
    h = (d + 13 * (m + 1) // 5 + y + y // 4 - y // 100 + y // 400) % 7  # 0 = Saturday
    return [["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"][h]]


def V_utc_offset(t):
    u = t.turns[0].user
    (y, mo, d), = dates(u)
    hh, mi = map(int, re.search(r" (\d\d):(\d\d) in", u).groups())
    offs = [(1 if s == "+" else -1) * (int(h) * 60 + int(m))
            for s, h, m in re.findall(r"UTC([+-])(\d\d):(\d\d)", u)]
    total = jdn(y, mo, d) * 1440 + hh * 60 + mi - offs[0] + offs[1]
    day, minute = divmod(total, 1440)
    return ["%04d-%02d-%02d" % from_jdn(day) + f"T{minute // 60:02d}:{minute % 60:02d}"]


def V_duration_sum(t):
    s = sum(int(h) * 3600 + int(m) * 60 + int(x)
            for h, m, x in re.findall(r"(\d+)h (\d+)m (\d+)s", t.turns[0].user))
    return [f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"]


def V_unit_bytes(t):
    g, m, k = map(int, re.search(r"(\d+) GiB \+ (\d+) MiB \+ (\d+) KiB", t.turns[0].user).groups())
    return [((g * 1024 + m) * 1024 + k) * 1024]


def V_trace(t):
    return [py_snippet(t.turns[0].user)]


def V_trace_c_uint8(t):
    a, b = map(int, re.search(r"a = (\d+), b = (\d+)", t.turns[0].user).groups())
    return [c_program(t.turns[0].user, lambda: E.c_uint8(a, b))]


def V_trace_c_loop(t):
    x = int(re.search(r"unsigned x = (\d+)", t.turns[0].user).group(1))
    return [c_program(t.turns[0].user, lambda: E.collatz_steps(x))]


def V_json_orders(t):
    rows = []
    for oid, qty, item, price in re.findall(r"Order (\d+): (\d+) x (\w+) at ([\d.]+) EUR",
                                            t.turns[0].user):
        rows.append({"id": int(oid), "item": item, "qty": int(qty),
                     "total": Decimal(price) * int(qty)})
    assert len(rows) == 8
    return [rows]


def V_json_group(t):
    out = {}
    for name, team in re.findall(r"(\w+) \((red|blue|green)\)", t.turns[0].user):
        out[team] = sorted(out.get(team, []) + [name])
    return [out]


def V_json_unicode(t):
    words = t.turns[0].user.split("written (no escapes needed): ")[1].split(". Return")[0].split(", ")
    return [{w: sum(1 for _ in w) for w in words}]


def V_json_escape(t):
    parts = json.loads(t.turns[0].user.split("strings: ")[1].split("\n")[0])
    return [{"first": parts[0], "count": len(parts), "joined": "|".join(parts)}]


def V_json_numbers(t):
    u = t.turns[0].user
    small = Decimal(re.search(r"small = ([\d.]+)", u).group(1))
    big = int(re.search(r"big = (\d+)", u).group(1))
    neg = Decimal(re.search(r"negative = (-\d+\.\d+)", u).group(1))
    assert big > 2 ** 53 and float(big) != big
    return [{"small": small, "big": big, "negative": neg}]


def V_json_filter_sort(t):
    u = t.turns[0].user
    rows = [(n, int(s)) for n, s in re.findall(r"(\w+): score (\d+)", u)]
    th = int(re.search(r"at least (\d+)", u).group(1))
    keep = [r for r in rows if r[1] >= th]
    keep.sort(key=lambda r: r[0])
    keep.sort(key=lambda r: r[1], reverse=True)
    return [[n for n, _ in keep]]


def V_json_ordered_keys(t):
    return [{k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", t.turns[0].user)}]


def V_tool_unicode_arg(t):
    turn = t.turns[0]
    name = re.search(r"customer named (.+) \(exact", turn.user).group(1)
    euros = json.loads(turn.calls[0].result)["balance_eur"]
    return [int(Decimal(euros) * 100)], [[("lookup_customer", {"name": name})]]


def V_tool_number_args(t):
    u = t.turns[0].user
    amount, ref = re.search(r"send ([\d.]+) EUR with reference (\S+)\.", u).groups()
    tid = json.loads(t.turns[0].calls[0].result)["transfer_id"]
    return [tid], [[("transfer", {"amount": Decimal(amount), "currency": "EUR", "reference": ref})]]


def V_tool_escape_arg(t):
    u = t.turns[0].user
    text = u.split("\n")[1]
    return [len(text)], [[("save_note", {"text": text})]]


def V_tool_chain(t):
    email = re.search(r"email (\S+),", t.turns[0].user).group(1)
    uid = json.loads(t.turns[0].calls[0].result)["user_id"]
    orders = json.loads(t.turns[0].calls[1].result)["orders"]
    return ([sum(o["amount_cents"] for o in orders)],
            [[("find_user", {"email": email}), ("list_orders", {"user_id": uid})]])


def V_tool_multi(t):
    items = re.findall(r"([\d.]+) (USD|GBP|CHF)", t.turns[0].user)
    total = sum(Decimal(json.loads(c.result)["eur"]) for c in t.turns[0].calls)
    for (amount, cur), c in zip(items, t.turns[0].calls):
        rate = {"USD": Decimal("0.915"), "GBP": Decimal("1.17"), "CHF": Decimal("1.045")}[cur]
        assert abs(Decimal(json.loads(c.result)["eur"]) - Decimal(amount) * rate) <= Decimal("0.005")
    return [total], [[("convert", {"amount": Decimal(a), "currency": c}) for a, c in items]]


def V_tool_nested_args(t):
    u = t.turns[0].user
    title = re.search(r"titled (.+?) on \d{4}-", u).group(1)
    (y, m, d), = dates(u)
    hh, mm = re.search(r"at (\d\d):(\d\d) \(", u).groups()
    people = re.findall(r"\w+@example\.test", u)
    rem = list(map(int, re.search(r"reminders (\d+) and (\d+)", u).groups()))
    eid = json.loads(t.turns[0].calls[0].result)["event_id"]
    return [eid], [[("create_event", {"title": title, "start": {"date": f"{y:04d}-{m:02d}-{d:02d}",
                                                                 "time": f"{hh}:{mm}"},
                                      "attendees": people, "reminders": rem})]]


def V_tool_none_needed(t):
    a, b = map(int, re.search(r"(\d+) \* (\d+)", t.turns[0].user).groups())
    return [a * b], [[]]


def V_tool_large_result(t):
    entries = json.loads(t.turns[0].calls[0].result)["entries"]
    top = sorted(entries, key=lambda e: -e["latency_ms"])
    assert top[0]["latency_ms"] > top[1]["latency_ms"]
    return [top[0]["id"]], [[("get_log", {})]]


def V_needle(t):
    code = re.search(r"Who carried parcel (\S+)\?", t.turns[0].user).group(1)
    hits = [r for r in log_rows(t.turns[0].user) if r["code"] == code]
    assert len(hits) == 1
    return [hits[0]["courier"]]


def V_needle_multi(t):
    codes = re.findall(r"[A-Z]{2}-\d{4}", t.turns[0].user.split("weights in kg of parcels")[1])
    rows = {r["code"]: r for r in log_rows(t.turns[0].user)}
    return [[rows[c]["weight"] for c in codes]]


def V_haystack_count(t):
    depot = re.search(r"left depot (\w+) with a weight", t.turns[0].user).group(1)
    return [sum(1 for r in log_rows(t.turns[0].user) if r["depot"] == depot and r["weight"] > 40)]


def V_register_last(t):
    u = t.turns[0].user
    last = {}
    for reg, val in re.findall(r"register (r\d\d) := (\d+)", u):
        last[reg] = int(val)
    regs = re.findall(r"r\d\d", u.split("Return a JSON object mapping")[1])
    return [{k: last[k] for k in regs}]


def V_long_count(t):
    n = int(re.search(r"from 1 to (\d+)", t.turns[0].user).group(1))
    return [" ".join(str(i) for i in range(1, n + 1))]


def V_long_csv(t):
    u = t.turns[0].user
    m = int(re.search(r"mod(\d+)", u).group(1))
    n = int(re.search(r"from 1 to (\d+)", u).group(1))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["n", "square", f"mod{m}"])
    for i in range(1, n + 1):
        w.writerow([i, i ** 2, i % m])
    return [buf.getvalue().rstrip("\n")]


def V_long_reverse(t):
    words = t.turns[0].user.split(": ", 1)[1].split("\n")[0].split(" ")
    assert len(words) == 120
    return [" ".join(words[::-1])]


def V_long_alphabet(t):
    n = int(re.search(r"each of (\d+)", t.turns[0].user).group(1))
    return ["\n".join("".join(chr(c) for c in range(97, 123)) for _ in range(n))]


def V_long_collatz(t):
    n = int(re.search(r"from (\d+)", t.turns[0].user).group(1))
    seq = [n]
    while seq[-1] > 1:
        x = seq[-1]
        seq.append(x // 2 if x % 2 == 0 else 3 * x + 1)
    return [seq]


def V_fmt_word(t):
    return [t.turns[0].user.split(": ")[1]]


def V_fmt_upper(t):
    s = t.turns[0].user.split("else: ")[1]
    return ["".join(chr(ord(c) - 32) if "a" <= c <= "z" else c for c in s)]


def V_fmt_csv_quote(t):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["name", "city", "note"])
    for n, c, note in re.findall(r"name='(\w+)' city='(\w+)' note=(\".*\")", t.turns[0].user):
        w.writerow([n, c, json.loads(note)])
    return [buf.getvalue().rstrip("\n")]


def V_fmt_csv_quote_needs_quotes(t):
    return sum(line.count('"') > 0 for line in t.turns[0].grader.text.split("\n")) >= 2


def V_fmt_yes_no(t):
    return ["yes" if is_prime(ints(t.turns[0].user)[0]) else "no"]


def V_fmt_three_lines(t):
    u = t.turns[0].user
    w = re.search(r"the word (\w+);", u).group(1)
    n = re.search(r"digits of (\d+)", u).group(1)
    return [f"{w}\n{''.join(reversed(n))}\n{w.upper()}"]


def V_stop(t):
    text = t.turns[0].user.split("nothing else: ")[1]
    stops = t.turns[0].request["stop"]
    cut = min(text.index(s) for s in stops)
    return [text[:cut]]


def V_length_exact(t):
    return [" ".join(map(str, range(1, 401)))]


def V_mt_recall(t):
    code = re.search(r"code word: (\S+)\.", t.turns[0].user).group(1)
    a, b = map(int, re.search(r"(\d+) \* (\d+)", t.turns[1].user).groups())
    return ["OK", a * b, code]


def V_mt_running_total(t):
    total, out = ints(t.turns[0].user)[0], []
    out.append(total)
    for turn in t.turns[1:]:
        total += ints(turn.user)[0]
        out.append(total)
    return out


def V_mt_list_edit(t):
    xs = json.loads(re.search(r"(\[.*\])", t.turns[0].user).group(1))
    s = sorted(xs)
    e = [x for x in s if x != max(s)] + [99]
    return [s, e, sum(e)]


def V_mt_history(t):
    return [sum(ints(m["content"])[0] for m in t.turns[0].history if m["role"] == "user")]


def V_effort_none(t):
    a, b = map(int, re.search(r"(\d+) \+ (\d+)", t.turns[0].user).groups())
    return [a + b]


def V_effort_kwargs_off(t):
    a, b = map(int, re.search(r"(\d+) - (\d+)", t.turns[0].user).groups())
    return [a - b]


VERIFY = {name[2:]: f for name, f in dict(globals()).items() if name.startswith("V_")}
VERIFY.pop("fmt_csv_quote_needs_quotes")
for n in ("trace_slices", "trace_dict", "trace_closure", "trace_generator", "trace_finally",
          "trace_bits"):
    VERIFY[n] = V_trace
for n in ("needle_early", "needle_middle", "needle_late"):
    VERIFY[n] = V_needle
for n in ("stop_single", "stop_first_of_two", "stop_unicode"):
    VERIFY[n] = V_stop


def exact_same(a, b):
    return E.same(a, b) is None and E.same(b, a) is None and type(a) is type(b)


# ---------------------------------------------------------------- tests

class LegacySuiteTest(unittest.TestCase):
    def capture(self):
        out = {}
        for effort in ["low", "high", "xhigh"]:
            for strict in [False, True]:
                for name in RB.LEGACY:
                    key = []

                    def send(data):
                        key.append(hashlib.sha256(data).hexdigest())
                        body = json.loads(data)
                        system = body["messages"][0]["role"] == "system"
                        if "tools" in body and len(body["messages"]) == (3 if system else 2):
                            msg = dict(role="assistant", content="", tool_calls=[dict(
                                id="call_0", type="function",
                                function=dict(name="inventory", arguments='{"depot": "Willow"}'))])
                            fin = "tool_calls"
                        else:
                            msg = dict(role="assistant", content="0")
                            fin = "stop"
                        return json.dumps(dict(choices=[dict(message=msg, finish_reason=fin)], usage=dict(
                            completion_tokens=1, completion_tokens_details=dict(reasoning_tokens=0)))).encode()
                    RB.trial("http://x/v1", "M", name, 117, effort, 0.0, 4096, strict, send=send)
                    out[f"{name}/{effort}/{int(strict)}"] = key
        return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()

    def test_requests_unchanged(self):
        self.assertEqual(self.capture(), LEGACY_REQUESTS)
        self.assertEqual(RB.SUITES["all"], [*RB.CASES, "tool", *RB.CODE])
        self.assertEqual(RB.SUITES["legacy"], RB.SUITES["all"])
        self.assertEqual(len(RB.SUITES["all"]), 10)

    def test_expected_answers(self):
        # trace: run the prompt's own snippet with fresh defaults.
        src = RB.CASES["trace"][0].split("\n", 1)[1]
        self.assertEqual(py_snippet("x\n" + src), RB.CASES["trace"][1])
        # patch: the corrected search terminates and returns the lower bound.
        for n in range(6):
            a = list(range(0, 2 * n, 2))
            for key in range(-1, 2 * n + 1):
                lo, hi = 0, n
                while lo < hi:
                    mid = lo + (hi - lo) // 2
                    if a[mid] < key:
                        lo = mid + 1
                    else:
                        hi = mid
                self.assertEqual(lo, sum(x < key for x in a))
        # schedule: exhaustive non-preemptive schedules on two machines.
        dur = dict(A=7, B=4, C=6, D=5, E=3, F=2)
        pre = dict(A=[], B=[], C=["A"], D=["B"], E=["B"], F=["D", "C"])
        best = None
        for order in itertools.permutations(dur):
            if any(order.index(p) > order.index(t) for t in order for p in pre[t]):
                continue
            for assign in itertools.product((0, 1), repeat=6):
                free, end = [0, 0], {}
                for t, m in zip(order, assign):
                    end[t] = max([free[m]] + [end[p] for p in pre[t]]) + dur[t]
                    free[m] = end[t]
                span = max(end.values())
                best = span if best is None else min(best, span)
        self.assertEqual(best, RB.CASES["schedule"][1])
        # modular: Chinese remainder stride.
        self.assertEqual(sum(1 for n in range(58, 10000, 77) if n % 5), RB.CASES["modular"][1])
        # cache: LRU of size 3.
        lru, misses = [], 0
        for k in [7, 4, 7, 9, 4, 5, 7, 5, 9, 3, 7, 9]:
            if k in lru:
                lru.remove(k)
            else:
                misses += 1
                if len(lru) == 3:
                    lru.pop(0)
            lru.append(k)
        self.assertEqual([misses, *lru], RB.CODE["cache"][1])
        # intervals: sweep integer time.
        iv = [(1, 4), (3, 8), (4, 7), (8, 12), (9, 11), (9, 10), (11, 13), (12, 14)]
        load = [sum(a <= t < b for a, b in iv) for t in range(20)]
        self.assertEqual([max(load), load.index(max(load)), sum(x >= 2 for x in load)],
                         RB.CODE["intervals"][1])
        # overflow: exhaustively on 8-bit unsigned arithmetic.
        ok = []
        for opt, f in enumerate([lambda n, d: ((n + d - 1) & 255) // d,
                                 lambda n, d: (1 + ((n - 1) & 255) // d) & 255,
                                 lambda n, d: n // d + (n % d != 0),
                                 lambda n, d: n // d + n % d], 1):
            if all(f(n, d) == -(-n // d) for n in range(256) for d in range(1, 256)):
                ok.append(opt)
        self.assertEqual(ok, [RB.CODE["overflow"][1]])
        # stable: Python's sort is stable.
        rows = [(3, 2, 8), (1, 3, 2), (3, 2, 1), (2, 1, 5), (1, 1, 9), (3, 1, 7)]
        self.assertEqual([r[2] for r in sorted(rows, key=lambda r: (-r[0], r[1]))],
                         RB.CODE["stable"][1])
        # ring: wrapping 8-bit counters.
        read, write = 249, 254
        write = (write + 8) & 255
        read = (read + 11) & 255
        write = (write + 9) & 255
        self.assertEqual([read, write, (write - read) & 255, write % 16], RB.CODE["ring"][1])
        self.assertEqual(238 - 52 - 13, 173)

    def test_grader(self):
        for name in RB.LEGACY:
            expected = 173 if name == "tool" else (RB.CODE if name in RB.CODE else RB.CASES)[name][1]
            good = expected if name == "patch" else json.dumps(expected)
            wrong = "lo=mid-1;" if name == "patch" else json.dumps(E.mutate(expected))
            for content, ok in [(good, True), (wrong, False), (f"```\n{good}\n```", False)]:
                replies = []
                if name == "tool":
                    replies.append(reply(dict(role="assistant", content="", tool_calls=[dict(
                        id="c", type="function", function=dict(
                            name="inventory", arguments='{"depot": "Willow"}'))]), "tool_calls"))
                replies.append(reply(dict(role="assistant", content=content), "stop"))
                row = RB.trial("", "M", name, 117, "low", 0, 4096, True, send=Scripted(replies))
                self.assertEqual(row["passed"], ok, (name, content, row["reason"]))
                self.assertEqual(row["reason"] == "ok", ok)


class ExtendedTasksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = E.build_tasks()

    def test_size(self):
        self.assertGreaterEqual(len(self.tasks) + len(RB.LEGACY), 60)
        cats = {t.category for t in self.tasks}
        for c in ("arithmetic", "units_dates", "code_trace", "structured_json", "tool_calls",
                  "long_context", "long_output", "format", "stop", "multi_turn", "effort"):
            self.assertIn(c, cats)

    def test_expected_answers_by_second_route(self):
        for task in self.tasks:
            with self.subTest(task=task.name):
                got = VERIFY[task.name](task)
                answers, calls = got if isinstance(got, tuple) else (got, None)
                want = [expected_of(t.grader) for t in task.turns]
                self.assertEqual(len(answers), len(want))
                for a, w in zip(answers, want):
                    self.assertTrue(exact_same(a, w), (a, w))
                if calls is not None:
                    for turn, expected in zip(task.turns, calls):
                        self.assertEqual(len(turn.calls), len(expected))
                        for c, (n, args) in zip(turn.calls, expected):
                            self.assertEqual(c.name, n)
                            self.assertTrue(exact_same(args, c.args), (args, c.args))
                elif any(t.calls for t in task.turns):
                    self.fail("tool task without a call verifier")

    def test_good_transcript_passes(self):
        for task in self.tasks:
            with self.subTest(task=task.name):
                row, send = run(task, transcript(task))
                self.assertTrue(row["passed"], row["reason"])
                self.assertEqual(send.replies, [])
                for body in send.requests:
                    self.assertEqual(body["messages"][0]["role"], "system")
                    self.assertEqual(body["max_tokens"],
                                     task.turns[0].request.get("max_tokens", max(4096, task.min_limit)))
                if any(t.calls for t in task.turns) and len(task.turns[0].calls) > 1:
                    row, _ = run(task, transcript(task, parallel=True))
                    self.assertTrue(row["passed"], "parallel calls: " + row["reason"])

    def test_bad_transcripts_fail(self):
        for task in self.tasks:
            last = task.turns[-1]
            variants = [(label, transcript(task, last=content)) for label, content in last.grader.bad()]
            flip = "stop" if last.finish == "length" else "length"
            variants.append(("finish " + flip, transcript(task, finish=flip)))
            variants += [(label, transcript(task, usage=u)) for label, u in last.bad_usage]
            if len(task.turns) > 1:
                variants.append(("earlier turn wrong",
                                 transcript(task, earlier=task.turns[0].grader.wrong())))
            if task.no_tool_calls:
                bogus = E.Call("inventory", {"depot": "Willow"}, "{}")
                variants.append(("called a tool", [reply(call_message([bogus]), "tool_calls")]))
            for turn in task.turns:
                for i, c in enumerate(turn.calls):
                    def swap(args, n=i, t=turn):
                        calls = [E.Call(x.name, args if j == n else x.args, x.result)
                                 for j, x in enumerate(t.calls)]
                        return [reply(call_message(calls[:n + 1]), "tool_calls")] * (n + 1)
                    if c.args:
                        variants.append((f"call {i} wrong value", swap(E.mutate(c.args))))
                        k = next(iter(c.args))
                        stringly = {**c.args, k: E.to_json(c.args[k]) if not isinstance(c.args[k], str)
                                    else c.args[k] + " "}
                        variants.append((f"call {i} retyped", swap(stringly)))
                        variants.append((f"call {i} extra argument", swap({**c.args, "extra": 1})))
                    else:
                        variants.append((f"call {i} unexpected argument", swap({"extra": 1})))
                if turn.calls:
                    variants.append(("skipped the call", transcript(task)[len(turn.calls):]))
            self.assertGreaterEqual(len(variants), 3, task.name)
            for label, replies in variants:
                with self.subTest(task=task.name, variant=label):
                    row, _ = run(task, replies)
                    self.assertFalse(row["passed"], label)
                    self.assertNotEqual(row["reason"], "ok")
                    self.assertNotIn("error", row, row["reason"])

    def test_csv_task_exercises_quoting(self):
        for seed in range(E.GEN_SEED, E.GEN_SEED + 20):
            t = next(x for x in E.build_tasks(gen_seed=seed, haystack=200) if x.name == "fmt_csv_quote")
            self.assertTrue(V_fmt_csv_quote_needs_quotes(t))
            self.assertEqual(V_fmt_csv_quote(t), [t.turns[0].grader.text])

    def test_wrong_value_and_format_variants_exist(self):
        for task in self.tasks:
            labels = [label for label, _ in task.turns[-1].grader.bad()]
            self.assertIn("wrong value", labels, task.name)
            self.assertTrue({"fenced", "labelled", "stop string kept"} & set(labels), task.name)

    def test_transport_errors_are_errors(self):
        task = self.tasks[0]

        def broken(data):
            raise ConnectionResetError("reset")
        row = RB.run_task(task, broken, "M", 117, "low", 0.0, 4096, True)
        self.assertFalse(row["passed"])
        self.assertIn("error", row)

    def test_request_overrides(self):
        tasks = {t.name: t for t in self.tasks}
        _, send = run(tasks["effort_kwargs_off"], transcript(tasks["effort_kwargs_off"]))
        self.assertNotIn("reasoning_effort", send.requests[0])
        self.assertEqual(send.requests[0]["chat_template_kwargs"], {"enable_thinking": False})
        _, send = run(tasks["length_exact"], transcript(tasks["length_exact"]))
        self.assertEqual(send.requests[0]["reasoning_effort"], "none")
        _, send = run(tasks["stop_unicode"], transcript(tasks["stop_unicode"]))
        self.assertEqual(send.requests[0]["stop"], ["§"])
        _, send = run(tasks["mt_recall"], transcript(tasks["mt_recall"]))
        self.assertEqual([m["role"] for m in send.requests[-1]["messages"]],
                         ["system", "user", "assistant", "user", "assistant", "user"])
        _, send = run(tasks["tool_chain"], transcript(tasks["tool_chain"]))
        last = send.requests[-1]["messages"]
        self.assertEqual([m["role"] for m in last][-4:], ["assistant", "tool", "assistant", "tool"])
        self.assertEqual(last[-1]["tool_call_id"], "call_1")


class DeterminismTest(unittest.TestCase):
    def digest(self, *args):
        return hashlib.sha256("".join(t.fingerprint() for t in E.build_tasks(*args)).encode()).hexdigest()

    def test_pinned_prompts(self):
        self.assertEqual(self.digest(), PINNED)

    def test_other_processes_and_hash_seeds(self):
        code = ("import sys, hashlib; sys.path.insert(0, sys.argv[1]); import eval_tasks as E; "
                "print(hashlib.sha256(''.join(t.fingerprint() for t in E.build_tasks()).encode()).hexdigest())")
        for seed in ("0", "12345"):
            out = subprocess.run([sys.executable, "-c", code, str(ROOT / "tools")], check=True,
                                 capture_output=True, text=True,
                                 env=dict(os.environ, PYTHONHASHSEED=seed)).stdout.strip()
            self.assertEqual(out, self.digest())

    def test_seed_and_size(self):
        a, b = E.build_tasks(), E.build_tasks(gen_seed=E.GEN_SEED + 1)
        changed = sum(x.fingerprint() != y.fingerprint() for x, y in zip(a, b))
        self.assertGreaterEqual(changed, len(a) - 4)  # a few tasks have small answer spaces
        small = {t.name: t for t in E.build_tasks(haystack=1500)}
        large = {t.name: t for t in E.build_tasks(haystack=24000)}
        for t in a:
            if t.category == "long_context":
                n = len(large[t.name].turns[0].user)
                self.assertGreater(n, 4 * 24000)
                self.assertLess(len(small[t.name].turns[0].user), n // 8)
            else:
                self.assertEqual(small[t.name].fingerprint(), t.fingerprint())

    def test_rng(self):
        r = E.Rng("x")
        draws = [r.below(7) for _ in range(7000)]
        self.assertEqual(set(draws), set(range(7)))
        self.assertTrue(all(800 < draws.count(k) < 1200 for k in range(7)))
        self.assertEqual([E.Rng("y").u64() for _ in range(2)], [E.Rng("y").u64()] * 2)


class CompareTest(unittest.TestCase):
    def test_exact_mcnemar(self):
        for n in range(0, 13):
            for b in range(n + 1):
                c = n - b
                # brute force: probability of a split at least as extreme as (b, c)
                worst = abs(b - c)
                p = sum(1 for signs in itertools.product((0, 1), repeat=n)
                        if abs(2 * sum(signs) - n) >= worst) / 2 ** n
                self.assertAlmostEqual(RC.mcnemar_exact(b, c), min(1.0, p), msg=(b, c))
        self.assertEqual(RC.min_one_way(5), None)
        self.assertEqual(RC.min_one_way(6), 6)
        self.assertAlmostEqual(RC.mcnemar_exact(0, 6), 0.03125)

    def rows(self, passed, extra=None):
        out = []
        for i, ok in enumerate(passed):
            msg = {"role": "assistant", "content": f"{i}{'' if ok else 'x'}"}
            out.append(dict(case=f"t{i}", effort="low", category="arithmetic", passed=ok,
                            reason="ok" if ok else "wrong", fingerprint=f"f{i}",
                            turns=[dict(response=dict(choices=[dict(message=msg)]))]))
        return out + (extra or [])

    def test_compare(self):
        a = self.rows([True] * 8 + [False] * 4)
        b = self.rows([False] * 6 + [True] * 2 + [False] * 3 + [True])
        b[7]["turns"][0]["response"]["choices"][0]["message"]["content"] = "changed"
        b.append(dict(case="new", effort="low", passed=True, fingerprint="z", turns=[]))
        a.append(dict(case="moved", effort="low", passed=True, fingerprint="p", turns=[]))
        b.append(dict(case="moved", effort="low", passed=True, fingerprint="q", turns=[]))
        a.append(dict(case="err", effort="low", passed=False, error="URLError", turns=[]))
        req = dict(model="A", messages=[dict(role="user", content="q")], seed=117, max_tokens=4096)
        for side, seed, model in ((a, 117, "A"), (b, 118, "B")):
            side.append(dict(case="seeded", effort="low", passed=side is a, fingerprint="s", turns=[
                dict(request=dict(req, seed=seed, model=model), response=dict(choices=[dict(message={})]))]))
        for side, model in ((a, "A"), (b, "B")):  # another model name alone still pairs
            side.append(dict(case="renamed", effort="low", passed=True, fingerprint="r", turns=[
                dict(request=dict(req, model=model), response=dict(choices=[dict(message={})]))]))
        b.append(dict(case="err", effort="low", passed=True, fingerprint="e", turns=[]))
        with scratch() as d:
            pa, pb = Path(d) / "a.jsonl", Path(d) / "b.results.json"
            pa.write_text("".join(json.dumps(r) + "\n" for r in a))
            pb.write_text(json.dumps(dict(rows=b)))
            r = RC.compare(RC.load(pa), RC.load(pb))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(RC.main([str(pa), str(pb)]), 0)
        self.assertEqual(len(r["regressed"]), 6)
        self.assertEqual(len(r["improved"]), 1)
        self.assertEqual(r["pairs"], 13)
        self.assertEqual(r["settings_changed"], [(("seeded", "low"), ["seed"])])
        self.assertAlmostEqual(r["p"], RC.mcnemar_exact(6, 1))
        self.assertEqual(r["same_verdict_changed"], [("t7", "low")])
        self.assertEqual(r["only_b"], [("new", "low")])
        self.assertEqual(r["prompt_changed"], [("moved", "low")])
        self.assertEqual([e[0] for e in r["errors"]], [("err", "low")])
        text = out.getvalue()
        self.assertIn("pass -> fail: 6", text)
        self.assertIn("p = 0.125", text)
        self.assertIn("request changed (excluded) seeded (low): seed", text)

    def test_reply_hash_ignores_transient_fields(self):
        x = dict(turns=[dict(response=dict(choices=[dict(message=dict(
            content="a", tool_calls=[dict(id="1", function=dict(name="f"))]))]))])
        y = json.loads(json.dumps(x))
        y["turns"][0]["response"]["choices"][0]["message"]["tool_calls"][0]["id"] = "2"
        self.assertEqual(RC.reply_hash(x), RC.reply_hash(y))


class FakeServer:
    """A loopback stand-in for quench-server that answers every task correctly,
    except for the names in wrong."""

    def __init__(self, tasks, wrong=(), arch="qwen4"):
        self.top_k = set()
        self.by_user = {}
        for t in tasks:
            for i, turn in enumerate(t.turns):
                assert turn.user not in self.by_user, turn.user
                self.by_user[turn.user] = (t, i)
        self.legacy = {(RB.CODE if n in RB.CODE else RB.CASES)[n][0]: n
                       for n in RB.LEGACY if n != "tool"}
        self.wrong = set(wrong)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, raw):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                # As the server lists them: one resident LLM, an idle
                # alternate, and a CPU voice lane that is always active.
                self.send(json.dumps({"data": [
                    {"id": "M", "quench": {"active": True, "lane": "llm",
                                           "architecture": arch}},
                    {"id": "other", "quench": {"active": False, "lane": "llm",
                                               "architecture": "gemma4"}},
                    {"id": "supertonic", "quench": {"active": True, "lane": "tts",
                                                    "architecture": "supertonic"}},
                ]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send(owner.answer(body))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def answer(self, body):
        self.top_k.add(body.get("top_k"))
        msgs = body["messages"]
        users = [i for i, m in enumerate(msgs) if m["role"] == "user"]
        text = msgs[users[-1]]["content"]
        if text in self.legacy:
            name = self.legacy[text]
            v = (RB.CODE if name in RB.CODE else RB.CASES)[name][1]
            content = "lo=mid+1;" if name == "patch" else json.dumps(v)
            return reply({"role": "assistant", "content": "0" if name in self.wrong else content}, "stop")
        if "inventory" in text and "Willow" in text:
            if msgs[-1]["role"] == "tool":
                return reply({"role": "assistant", "content": "173"}, "stop")
            return reply(call_message([E.Call("inventory", {"depot": "Willow"}, "")]), "tool_calls")
        task, i = self.by_user[text]
        turn = task.turns[i]
        done = sum(1 for m in msgs[users[-1]:] if m["role"] == "tool")
        if done < len(turn.calls):
            return reply(call_message([turn.calls[done]], done), "tool_calls")
        good = turn.grader.good() if task.name not in self.wrong else turn.grader.wrong()
        return reply({"role": "assistant", "content": good}, turn.finish, turn.canned_usage)

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class AgentTest(unittest.TestCase):
    def test_ordered_workflows(self):
        boundary, retry, audit = E.agent_tasks()
        read, edit, _ = boundary.turns[0].calls
        self.assertEqual(edit.args["old"], read.result.splitlines()[1])
        self.assertEqual(edit.args["new"], edit.args["old"].replace("<", "<="))
        self.assertEqual(int(boundary.turns[1].grader.good()), ints(read.result)[0] + 1)
        fail, config, change, rerun = retry.turns[0].calls
        self.assertEqual(fail.args, rerun.args)
        self.assertIn(change.args["old"], config.result.splitlines())
        self.assertEqual(change.args["new"], f"retries={ints(fail.result)[0]}")
        spec, report = audit.turns[0].calls
        active = json.loads(spec.result)["active"]
        job = next(j for j in csv.DictReader(report.result.splitlines()) if j["job"] == active)
        self.assertEqual(int(audit.turns[0].grader.good()), int(job["total"]) - int(job["done"]))
        for task in (boundary, retry, audit):
            self.assertTrue(run(task, transcript(task))[0]["passed"])
            self.assertFalse(run(task, transcript(task, parallel=True))[0]["passed"])
            self.assertFalse(run(task, transcript(task, last="wrong"))[0]["passed"])
        replies = transcript(retry)
        replies[1], replies[2] = replies[2], replies[1]
        row, _ = run(retry, replies)
        self.assertFalse(row["passed"])
        self.assertEqual((row["tool_correct"], row["tool_attempts"], row["tool_required"]), (1, 2, 4))

    def test_agent_cost_includes_misses_not_infrastructure_errors(self):
        task = E.agent_tasks()[2]
        good, _ = run(task, transcript(task))
        miss, _ = run(task, transcript(task, last="wrong"))
        self.assertIsNone(RB.agent_summary([miss])["seconds_per_success"])
        self.assertIsNone(RB.agent_summary([good])["cached_fraction"])
        self.assertIsNone(RB.agent_summary([good])["energy_j"])
        for row in (good, miss):
            row.update(energy_j=3, wall_s=5, cached_tokens=60)
            for t in row["turns"]:
                t["response"]["usage"]["prompt_tokens_details"] = {"cached_tokens": 20}
        metrics = RB.agent_summary([good, miss])
        self.assertEqual(metrics["seconds_per_success"], 10)
        self.assertEqual(metrics["joules_per_success"], 6)
        self.assertEqual(metrics["cached_fraction"], 0.4)
        failed, _ = run(task, [b"invalid JSON"])
        self.assertIsNone(RB.agent_summary([good, failed])["seconds_per_success"])

    def test_agent_http_summary(self):
        server = FakeServer(E.agent_tasks(), wrong={"agent_boundary"})
        self.addCleanup(server.close)
        with scratch() as d, contextlib.redirect_stdout(io.StringIO()):
            path = Path(d) / "agent.jsonl"
            self.assertEqual(RB.main(["M", str(path), "--port", str(server.port), "--suite", "agent"]), 1)
            result = json.loads(path.with_suffix(".results.json").read_text())
            metrics = result["agent"]
            self.assertEqual((metrics["successes"], metrics["tasks"]), (2, 3))
            self.assertEqual(metrics["tool_precision"], 1)
            self.assertEqual(metrics["tool_recall"], 1)
            self.assertGreater(metrics["seconds_per_success"], 0)


class EndToEndTest(unittest.TestCase):
    def test_server_effort_profile(self):
        tasks = E.build_tasks(haystack=800)
        server = FakeServer(tasks)
        self.addCleanup(server.close)
        with scratch() as d, contextlib.redirect_stdout(io.StringIO()):
            path = Path(d) / "profile.jsonl"
            self.assertEqual(RB.main(["M", str(path), "--port", str(server.port), "--suite", "full",
                                      "--only", "tool,tool_chain,effort_none", "--effort", "default",
                                      "--haystack-tokens", "800"]), 0)
            rows = {r["case"]: r for r in map(json.loads, path.read_text().splitlines())}
        for name in ("tool", "tool_chain"):
            self.assertEqual(rows[name]["effort"], "default")
            self.assertGreater(len(rows[name]["turns"]), 1)
            for turn in rows[name]["turns"]:
                self.assertNotIn("reasoning_effort", turn["request"])
        self.assertEqual(rows["effort_none"]["turns"][0]["request"]["reasoning_effort"], "none")

    def test_coding_effort_includes_warmup_and_followup(self):
        event = b'data: {"usage":{"prompt_tokens":2,"completion_tokens":1}}\n'
        for flags, effort in [([], "low"), (["--effort", "default"], "default"), (["--effort", "none"], "none")]:
            with (
                scratch() as d,
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(CB, "prompts", return_value={name: name for name in CB.LIMITS}),
                patch.object(CB.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(event)) as post,
            ):
                path = Path(d) / "coding.jsonl"
                CB.main([str(path), "M", *flags])
                rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual([r["effort"] for r in rows], [effort] * 4)
            self.assertEqual(post.call_count, 5)
            for call in post.call_args_list:
                body = json.loads(call.args[0].data)
                if effort == "default":
                    self.assertNotIn("reasoning_effort", body)
                else:
                    self.assertEqual(body["reasoning_effort"], effort)

    def test_cli_against_fake_server(self):
        tasks = E.build_tasks(haystack=800)
        good = FakeServer(tasks)
        bad = FakeServer(tasks, wrong={"arith_product", "date_add", "trace_bits", "json_orders",
                                       "tool_chain", "needle_late", "patch"})
        try:
            with scratch() as d:
                d = Path(d)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    common = ["--suite", "full", "--strict-format", "--effort", "low",
                              "--haystack-tokens", "800"]
                    self.assertEqual(RB.main(["M", str(d / "a.jsonl"), "--port", str(good.port),
                                              *common]), 0)
                    self.assertEqual(RB.main(["M", str(d / "b.jsonl"), "--port", str(bad.port),
                                              *common]), 1)
                    self.assertEqual(RB.main(["M", str(d / "c.jsonl"), "--port", str(good.port),
                                              "--suite", "all", "--strict-format"]), 0)
                res = json.loads((d / "a.results.json").read_text())
                self.assertEqual(res["categories"]["all"]["passed"], len(tasks) + 10)
                self.assertEqual(len((d / "a.jsonl").read_text().splitlines()), len(tasks) + 10)
                self.assertEqual(json.loads((d / "c.results.json").read_text())["categories"]["all"]["total"], 10)
                with contextlib.redirect_stdout(io.StringIO()):
                    RB.main(["M", str(d / "loose.jsonl"), "--port", str(good.port), "--suite", "all"])
                loose = RC.compare(RC.load(d / "c.results.json"), RC.load(d / "loose.jsonl"))
                self.assertEqual(loose["pairs"], 0)
                self.assertEqual(len(loose["settings_changed"]), 10)
                r = RC.compare(RC.load(d / "a.results.json"), RC.load(d / "b.jsonl"))
                self.assertEqual(len(r["regressed"]), 7)
                self.assertEqual(r["improved"], [])
                self.assertLess(r["p"], 0.05)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(RB.main(["M", "--list", "--suite", "full"]), 0)
                self.assertIn(f"{len(tasks) + 10} tasks", out.getvalue())
        finally:
            good.close()
            bad.close()

    def test_each_family_keeps_its_top_k(self):
        tasks = E.build_tasks(haystack=800)
        for arch, top_k in RB.TOP_K.items():
            server = FakeServer(tasks, arch=arch)
            try:
                with scratch() as d, contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(RB.main(["M", str(Path(d) / "a.jsonl"), "--port", str(server.port),
                                              "--suite", "full", "--only", "patch,arith_product"]), 0)
                self.assertEqual(server.top_k, {top_k})
            finally:
                server.close()


if __name__ == "__main__":
    unittest.main()
