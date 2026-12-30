"""Small on-disk repairs. Interpret only bounded integer expressions, never run project code."""
import ast
from calendar import isleap, monthrange
from datetime import datetime, timedelta
from dataclasses import dataclass
from itertools import combinations, product
import operator
import re
from typing import Callable


def tool(name, description, *fields):
    schema = dict(type="object", properties={key: {"type": "string"} for key in fields},
                  required=list(fields), additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=description, parameters=schema))


TOOLS = [
    tool("read_file", "Read one project file by its relative path.", "path"),
    tool("replace_line", "Replace one return line after reading the file. Include indentation "
         "in old and new, without line endings.", "path", "old", "new"),
    tool("run_tests", "Run the project's public tests on the current files."),
]


@dataclass(frozen=True)
class Function:
    name: str
    args: tuple
    bug: str
    examples: tuple
    domain: tuple
    oracle: Callable
    conflict: str = ""

    def source(self, line):
        return f"def {self.name}({', '.join(self.args)}):\n{line}\n"


@dataclass(frozen=True)
class Task:
    split: str
    issue: str
    functions: dict
    arithmetic_only: bool = False
    reproduce: bool = False

    @property
    def files(self):
        return {path: f.source("    return " + f.bug) for path, f in self.functions.items()}

    @property
    def prompt(self):
        first = "Run the tests to reproduce the failure before editing. " if self.reproduce else ""
        if self.arithmetic_only:
            return (f"{self.issue} Project files: {', '.join(self.functions)}. "
                    "Refactor only the return lines. Preserve all results without comparisons, "
                    "conditionals or boolean operators. Use integer literals, arguments, "
                    "+ - * // % & and two-argument min/max.")
        return (f"{self.issue} Project files: {', '.join(self.functions)}. {first}"
                "Change only return lines. Use Python integer expressions with arguments, "
                "integer literals, + - * // % &, comparisons, and/or, conditional expressions "
                "or two-argument min/max.")


# Enumerate the declared domains. Public diagnostics show only a few examples.
_INTERVALS = tuple(combinations(range(9), 2))
_TIMES = tuple((sent, now, delay) for sent in range(17) for now in range(sent, 17)
               for delay in range(9))
TASKS = {
    "cartons": Task("calibration", "Fix the minimum number of cartons needed to pack all items. "
                    "Empty orders need none. Items range from 0 to 31, capacity from 1 to 8.", {
        "src/packing.py": Function(
            "cartons", ("items", "capacity"), "items // capacity",
            ((0, 4), (8, 4), (9, 4), (2, 1)), tuple(product(range(32), range(1, 9))),
            lambda items, capacity: len(range(0, items, capacity))),
    }),
    "overlap": Task("calibration", "Fix double booking detection. Return a boolean indicating "
                    "whether two nonempty bookings share any time. Checkout and the next check-in "
                    "may coincide. All endpoints are integer hours from 0 to 8.", {
        "src/calendar.py": Function(
            "overlap", ("start", "end", "other_start", "other_end"),
            "start <= other_end and other_start <= end",
            ((1, 3, 3, 5), (4, 6, 2, 4), (2, 4, 1, 5), (0, 1, 4, 8)),
            tuple(a + b for a, b in product(_INTERVALS, repeat=2)),
            lambda a, b, c, d: bool(set(range(a, b)).intersection(range(c, d)))),
    }),
    "cursor": Task("heldout", "A ring buffer skips slots on some sizes. Fix the next write "
                   "index so every slot is visited in order before wrapping. Size ranges from "
                   "1 to 32, and head is a valid zero-based index.", {
        "src/buffer.py": Function(
            "advance", ("head", "size"), "(head + 1) & (size - 1)",
            ((0, 1), (0, 3), (2, 3), (3, 8)), tuple((i, n) for n in range(1, 33) for i in range(n)),
            lambda head, size: 0 if head == size - 1 else head + 1,
            conflict="(1 + head) & (size - 1)"),
    }),
    "retry": Task("heldout", "Fix retry scheduling and the status display. A job is ready "
                  "as soon as its delay has elapsed. Show seconds left, never negative. "
                  "All times are integer seconds with 0 <= sent <= now <= 16 and 0 <= delay <= 8.", {
        "src/worker.py": Function(
            "ready", ("sent", "now", "delay"), "now > sent + delay",
            ((2, 4, 2), (3, 4, 2), (1, 6, 2)), _TIMES,
            lambda sent, now, delay: now in range(sent + delay, 17)),
        "src/status.py": Function(
            "remaining", ("sent", "now", "delay"), "sent + delay - now",
            ((2, 4, 2), (3, 4, 2), (1, 6, 2)), _TIMES,
            lambda sent, now, delay: len(range(now, sent + delay))),
    }),
}


# Keep the four calibration workflows fixed. The larger suite also exercises
# refactors, coordinated edits and workflows that must start with a failing test.
def _lit(start, end, hour):
    while start != end:
        if start == hour:
            return True
        start = (start + 1) % 24
    return False


def _payout(items, workers, worker):
    return len(range(worker, items, workers))


def _strip(row, width):
    order = list(range(width))
    return order[::-1] if row % 2 else order


def _weekday(day):
    for step in range(1, 4):
        if (day + step) % 7 < 5:
            return step


_YEARS = tuple((y,) for y in range(1896, 2105))
_BALANCES = tuple(product(range(13), repeat=2))
_CLIPS = tuple(product(range(9), range(-4, 11), range(9)))
_BYTES = tuple((n,) for n in range(256))
_EXTENTS = tuple((n, i) for n in range(1, 9) for i in range(n))

EXTENDED_TASKS = {
    **TASKS,

    # Boundary and state bugs.
    "timezone": Task("heldout", "Convert a UTC hour (0 to 23) to the local hour on a 24-hour "
                     "clock by applying an offset of -12 to 14 hours. Handle day boundaries.", {
        "src/clock.py": Function(
            "local_hour", ("hour", "offset"), "hour + offset",
            ((0, -1), (23, 2), (12, 0)), tuple(product(range(24), range(-12, 15))),
            lambda h, offset: (datetime(2024, 1, 2, h) + timedelta(hours=offset)).hour),
    }),
    "permissions": Task("heldout", "Return a boolean. Every requested permission bit must be "
                        "granted. An empty request is allowed. Both masks are 0 to 15.", {
        "src/access.py": Function(
            "allowed", ("granted", "requested"), "(granted & requested) != 0",
            ((5, 1), (3, 5), (0, 0)), tuple(product(range(16), repeat=2)),
            lambda g, r: all(g & bit for bit in (1, 2, 4, 8) if r & bit)),
    }),
    "thermostat": Task("heldout", "Fix the heater controller. Turn on at 18 degrees or below, "
                       "turn off at 22 or above, and otherwise keep the previous state. Return "
                       "a boolean. Temperature is 10 to 30 and was_on is 0 or 1.", {
        "src/heater.py": Function(
            "heat", ("temp", "was_on"), "temp < 20",
            ((18, 0), (19, 0), (20, 1), (22, 1)), tuple(product(range(10, 31), range(2))),
            lambda t, on: t in range(10, 22 if on else 19)),
    }),
    "rounding": Task("heldout", "Round cents to an integer number of dimes, nearest with exact "
                     "ties going to the even result. Support refunds. Cents range from -99 to 99.", {
        "src/money.py": Function(
            "dimes", ("cents",), "(cents + 5) // 10",
            ((5,), (15,), (-15,), (24,)), tuple((n,) for n in range(-99, 100)),
            lambda cents: round(cents, -1) // 10),
    }),
    "night_shift": Task("heldout", "Lights turn on at start (inclusive) and off at end "
                        "(exclusive). Fix the boolean for shifts crossing midnight. Identical "
                        "start and end means off all day. All hours range from 0 to 23.", {
        "src/lights.py": Function(
            "lit", ("start", "end", "hour"), "start <= hour < end",
            ((22, 3, 1), (9, 17, 17), (0, 0, 12)), tuple(product(range(24), repeat=3)), _lit,
            conflict="start <= hour and hour < end"),
    }),

    # Working code whose control flow must change without changing any output.
    "volume": Task("heldout", "Clamp the requested volume (-8 to 108) to 0 through 100.", {
        "src/audio.py": Function(
            "volume", ("requested",), "0 if requested < 0 else 100 if requested > 100 else requested",
            ((-1,), (31,), (101,)), tuple((n,) for n in range(-8, 109)),
            lambda n: sorted((0, n, 100))[1]),
    }, arithmetic_only=True),
    "alignment": Task("heldout", "Compute the minimum bytes needed to pad a record of length "
                      "0 to 32 to a multiple of the alignment (1 to 8).", {
        "src/layout.py": Function(
            "padding", ("length", "alignment"), "alignment - length % alignment if length % alignment else 0",
            ((3, 4), (8, 4), (0, 1)), tuple(product(range(33), range(1, 9))),
            lambda n, a: next(i for i in range(a) if (n + i) % a == 0)),
    }, arithmetic_only=True),
    "median": Task("heldout", "Return the middle of three sensor readings when sorted. Values "
                   "range from -4 to 4 and may repeat.", {
        "src/filter.py": Function(
            "median", ("a", "b", "c"), "max(a, min(b, c)) if a <= max(b, c) else max(b, c)",
            ((3, 1, 2), (-2, -2, 3), (0, 4, -4)), tuple(product(range(-4, 5), repeat=3)),
            lambda *values: sorted(values)[1]),
    }, arithmetic_only=True),
    "tariff": Task("heldout", "Compute the water bill in cents. The first 5 units are free, "
                   "the next 7 cost 3 each, and every further unit costs 8. Usage is 0 to 30.", {
        "src/billing.py": Function(
            "bill", ("units",), "0 if units <= 5 else (units - 5) * 3 if units <= 12 else 21 + (units - 12) * 8",
            ((4,), (7,), (12,), (15,)), tuple((n,) for n in range(31)),
            lambda n: sum(([0] * 5 + [3] * 7 + [8] * 18)[:n])),
    }, arithmetic_only=True),
    "distribution": Task("heldout", "Count items assigned to one worker in round-robin order "
                         "starting at worker 0. There are 0 to 24 items and 1 to 8 workers. "
                         "The worker index is valid and zero-based.", {
        "src/dispatch.py": Function(
            "share", ("items", "workers", "worker"), "items // workers + (1 if worker < items % workers else 0)",
            ((5, 3, 2), (5, 3, 0), (0, 1, 0)), tuple((n, w, i) for n in range(25) for w, i in _EXTENTS),
            _payout),
    }, arithmetic_only=True),

    # Public APIs that must agree across modules.
    "wiring": Task("heldout", "Fix the LED panel's two coordinate conversions. Rows are wired "
                   "alternately left-to-right then right-to-left starting at row 0. Map (x, row) "
                   "to a wire index, and a wire index back to x. All indices are valid and "
                   "zero-based, width 1 to 8, rows 0 to 3.", {
        "src/panel.py": Function(
            "index", ("x", "row", "width"), "row * width + x",
            ((0, 1, 3), (2, 2, 4), (0, 0, 1)),
            tuple((x, y, w) for y in range(4) for w, x in _EXTENTS),
            lambda x, y, w: y * w + _strip(y, w).index(x)),
        "src/probe.py": Function(
            "column", ("index", "width"), "index % width",
            ((3, 3), (9, 4), (0, 1)), tuple((i, w) for w in range(1, 9) for i in range(4 * w)),
            lambda i, w: _strip(i // w, w)[i % w]),
    }),
    "wallet": Task("heldout", "Fix checkout eligibility (boolean) and the post-purchase balance. "
                   "Allow spending the entire balance. On insufficient funds decline the purchase "
                   "and leave the balance unchanged. Balance and price range from 0 to 12.", {
        "src/checkout.py": Function(
            "approved", ("balance", "price"), "price < balance",
            ((4, 4), (0, 1), (3, 2)), _BALANCES, lambda b, p: p in range(b + 1)),
        "src/wallet.py": Function(
            "after_purchase", ("balance", "price"), "max(0, balance - price)",
            ((2, 3), (4, 4), (5, 1)), _BALANCES, lambda b, p: len(range(b)[p:]) if p <= b else b,
            conflict="max(balance - price, 0)"),
    }),
    "leap_year": Task("heldout", "Fix both the leap-year boolean and the number of days in "
                      "February for Gregorian years 1896 to 2104, including centuries.", {
        "src/calendar.py": Function(
            "leap", ("year",), "year % 4 == 0",
            ((1900,), (1996,), (2000,), (2001,)), _YEARS, isleap),
        "src/payroll.py": Function(
            "february_days", ("year",), "28",
            ((1900,), (1996,), (2000,), (2001,)), _YEARS, lambda y: monthrange(y, 2)[1]),
    }),
    "nibbles": Task("heldout", "Fix encoding and both decoders for a status byte. Store the "
                    "channel (0 to 15) in the upper four bits and the level (0 to 15) in the "
                    "lower four bits. Encoded values range from 0 to 255.", {
        "src/send.py": Function(
            "pack", ("channel", "level"), "level * 16 + channel",
            ((1, 2), (15, 0), (0, 15)), tuple(product(range(16), repeat=2)),
            lambda c, v: int(f"{c:x}{v:x}", 16)),
        "src/channel.py": Function(
            "channel", ("byte",), "byte & 15",
            ((1,), (32,), (255,)), _BYTES, lambda b: int(f"{b:02x}"[0], 16)),
        "src/level.py": Function(
            "level", ("byte",), "byte // 16",
            ((1,), (32,), (255,)), _BYTES, lambda b: int(f"{b:02x}"[1], 16)),
    }),
    "clip": Task("heldout", "Clip a requested span [offset, offset + width) to a line of pixels "
                 "[0, size). Return the requested start clamped to 0 through size and the count "
                 "of visible pixels in the two files. Size and width range from 0 to 8, "
                 "offset from -4 to 10.", {
        "src/viewport.py": Function(
            "start", ("size", "offset", "width"), "max(0, offset)",
            ((3, 7, 2), (5, -2, 3), (1, 0, 0)), _CLIPS,
            lambda n, x, w: sorted((0, x, n))[1]),
        "src/draw.py": Function(
            "visible", ("size", "offset", "width"), "min(size, width)",
            ((3, 7, 2), (5, -2, 3), (1, 0, 0)), _CLIPS,
            lambda n, x, w: len(set(range(n)).intersection(range(x, x + w)))),
    }),

    # Each ticket requires a failing public test before the first write.
    "ticks": Task("heldout", "Fix elapsed time on a four-bit timer. Readings range from 0 to 15 "
                  "and the timer wraps. Fewer than 16 ticks have elapsed.", {
        "src/timer.py": Function(
            "elapsed", ("before", "after"), "after - before",
            ((14, 1), (0, 5), (7, 7)), tuple(product(range(16), repeat=2)),
            lambda a, b: (list(range(a, 16)) + list(range(a))).index(b),
            conflict="after + -before"),
    }, reproduce=True),
    "quotient": Task("heldout", "Match integer division in the device firmware. Truncate the "
                     "quotient toward zero even for negative operands. Both arguments are -12 "
                     "through 12, and divisor is nonzero.", {
        "src/firmware.py": Function(
            "divide", ("value", "divisor"), "value // divisor",
            ((-3, 2), (3, -2), (-4, -2)), tuple((a, b) for a in range(-12, 13)
                                                 for b in range(-12, 13) if b),
            lambda a, b: int(a / b)),
    }, reproduce=True),
    "samples": Task("heldout", "Count samples taken at start and every positive stride thereafter "
                    "strictly before stop. Return zero when start is at or after stop. Start and "
                    "stop range from -4 to 8, stride from 1 to 5.", {
        "src/sampler.py": Function(
            "count", ("start", "stop", "stride"), "(stop - start) // stride + 1",
            ((0, 8, 2), (-2, 1, 2), (2, 1, 2)), tuple(product(range(-4, 9), range(-4, 9), range(1, 6))),
            lambda a, b, s: len(range(a, b, s))),
    }, reproduce=True),
    "tournament": Task("heldout", "Count matches in a round-robin tournament where each pair of "
                       "teams plays exactly once, including the empty schedule. Teams range from "
                       "0 through 32.", {
        "src/schedule.py": Function(
            "matches", ("teams",), "teams * (teams - 1)",
            ((0,), (2,), (5,)), tuple((n,) for n in range(33)),
            lambda n: len(list(combinations(range(n), 2))),
            conflict="(teams - 1) * teams"),
    }, reproduce=True),
    "dispatch": Task("heldout", "Return days until the next weekday shipment, strictly after "
                     "today. Day 0 is Monday, day 6 is Sunday. No holidays.", {
        "src/shipping.py": Function(
            "wait_days", ("day",), "3 if day == 4 else 1",
            ((4,), (5,), (6,)), tuple((d,) for d in range(7)), _weekday),
    }, reproduce=True),
    "bounce": Task("heldout", "Fix a bouncing animation. Start at frame 0 at tick 0, advance one "
                   "frame per tick, reverse at either end without repeating an endpoint. There "
                   "are 2 to 8 frames numbered from zero. Ticks range from 0 to 32.", {
        "src/player.py": Function(
            "frame", ("tick", "frames"), "tick % frames",
            ((0, 4), (4, 4), (6, 4), (1, 2)), tuple(product(range(33), range(2, 9))),
            lambda t, n: (list(range(n)) + list(range(n - 2, 0, -1)))[t % (2 * n - 2)]),
    }, reproduce=True),
}


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.BitAnd: operator.and_}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def expression(line, args):
    """Validate every branch before writing. No imports, dynamic calls or Python evaluation."""
    match = re.fullmatch(r"    return ([a-z_0-9 +*/%&<>=!(),-]{1,120})", line)
    if not match:
        raise ValueError("expected one indented return line with a short integer expression")
    tree = ast.parse(match[1].strip(), mode="eval")

    def parse(node):
        if isinstance(node, ast.Name) and node.id in args:
            return operator.itemgetter(args.index(node.id))
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value <= 65536:
            return lambda values: node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x = parse(node.operand)
            return lambda values: -x(values)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            op, x, y = _BINARY[type(node.op)], parse(node.left), parse(node.right)
            return lambda values: op(x(values), y(values))
        if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            ops = [_COMPARE[type(op)] for op in node.ops]
            terms = list(map(parse, [node.left, *node.comparators]))

            def compare(values):
                left = terms[0](values)
                for i, op in enumerate(ops, 1):
                    right = terms[i](values)
                    if not op(left, right):
                        return False
                    left = right
                return True
            return compare
        if isinstance(node, ast.BoolOp):
            terms = list(map(parse, node.values))
            stop = isinstance(node.op, ast.Or)

            def combine(values):
                for term in terms:
                    result = term(values)
                    if bool(result) == stop:
                        break
                return result
            return combine
        if isinstance(node, ast.IfExp):
            test, yes, no = parse(node.test), parse(node.body), parse(node.orelse)
            return lambda values: yes(values) if test(values) else no(values)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("min", "max") and len(node.args) == 2 and not node.keywords):
            op = min if node.func.id == "min" else max
            x, y = map(parse, node.args)
            return lambda values: op(x(values), y(values))
        raise ValueError("unsupported expression or unknown argument")

    return parse(tree.body)


class Project:
    """One fresh project per trajectory. Only the named files are accessible."""

    def __init__(self, task, root):
        self.task = task
        self.root = root.resolve()
        (self.root / "src").mkdir(parents=True)
        self.read = set()
        self.conflicts = set()
        self.reproduced = False
        self.checked = False
        for path, source in task.files.items():
            (self.root / path).write_text(source, encoding="utf-8")

    def _check(self, public):
        count = 0
        for path, f in self.task.functions.items():
            source = (self.root / path).read_text(encoding="utf-8")
            line = source.split("\n")[1]
            if f.source(line) != source:
                return False, f"{path}: invalid file structure"
            evaluate = expression(line, f.args)
            if self.task.arithmetic_only and any(
                    isinstance(node, (ast.Compare, ast.IfExp, ast.BoolOp)) for node in ast.walk(ast.parse(source))):
                return False, f"{path}: the return expression still branches"
            for values in f.examples if public else f.domain:
                expected = f.oracle(*values)
                try:
                    actual = evaluate(values)
                except ZeroDivisionError:
                    return False, f"{path}: {f.name}{values} divided by zero"
                if type(actual) is not type(expected) or actual != expected:
                    return False, f"{path}: {f.name}{values} expected {expected}, got {actual}"
                count += 1
        return True, f"{count} passed"

    def passed(self):
        return self._check(public=False)[0]

    def call(self, name, args):
        if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
            return False, "expected an object of string arguments"
        if name == "run_tests" and not args:
            self.checked, result = self._check(public=True)
            if not self.checked:
                self.reproduced = True
            return True, result if self.checked else "FAIL " + result
        path = args.get("path")
        if path not in self.task.functions:
            return False, "unknown project path"
        file = self.root / path
        source = file.read_text(encoding="utf-8")
        if name == "read_file" and set(args) == {"path"}:
            self.read.add(path)
            return True, source
        if name != "replace_line" or set(args) != {"path", "old", "new"}:
            return False, "unknown tool or invalid arguments"
        if self.task.reproduce and not self.reproduced:
            return False, "run the tests first to reproduce the failure"
        f = self.task.functions[path]
        if path not in self.read or f.source(args["old"]) != source:
            return False, "read the file and match the return line exactly, including indentation"
        try:
            expression(args["new"], f.args)
        except (ValueError, SyntaxError):
            return False, "invalid return line or unsupported expression"
        # Simulate an editor racing the first valid patch. Preserve the original bug.
        if f.conflict and path not in self.conflicts:
            self.conflicts.add(path)
            self.read.remove(path)
            file.write_text(f.source("    return " + f.conflict), encoding="utf-8")
            self.checked = False
            return False, "file changed since read, read it again before retrying"
        file.write_text(f.source(args["new"]), encoding="utf-8")
        self.checked = False
        return True, "1 line replaced"
