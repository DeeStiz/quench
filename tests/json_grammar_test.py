"""Random texts from the JSON Schema grammars, checked against the schema by a
second implementation that shares nothing with the C code.

    python tests/json_grammar_test.py build/json_grammar_test
"""

import datetime
import json
import random
import re
import subprocess
import sys

SCHEMAS = [
    True,
    {"type": "object"},
    {"type": "string", "minLength": 1, "maxLength": 6},
    {"type": "number", "minimum": -12.5, "maximum": 0.125},
    {"type": "number", "exclusiveMinimum": 3},
    {"type": "integer", "exclusiveMaximum": -99},
    {"type": "integer", "minimum": 1, "maximum": 9007199254740991},
    {"type": "array", "items": {"type": "integer", "minimum": 8, "maximum": 1203}, "minItems": 1, "maxItems": 4},
    {"type": ["array", "null"], "prefixItems": [{"type": "boolean"}, {"const": "x"}], "items": {"type": "number"}},
    {
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": "^[A-Z][a-z]{1,8}( [A-Z]\\.)?$"},
            "id": {"type": "string", "pattern": "\\d-[^x\"\\\\]"},
            "tags": {"type": "array", "items": {"enum": ["a", "ab", "b\"c", "\u00e9", 7]}, "maxItems": 3},
            "when": {"type": "string", "format": "date-time"},
        },
        "required": ["id", "when"],
        "additionalProperties": False,
    },
    {
        "type": "object",
        "properties": {"kind": {"type": "string"}, "kin": {"type": "null"}},
        "required": ["kind"],
        "additionalProperties": {"type": "integer"},
    },
    {
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "value": {"type": "integer", "minimum": 0, "maximum": 9},
                    "children": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 2},
                },
                "required": ["value", "children"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/node",
    },
    {
        "oneOf": [
            {
                "type": "object",
                "properties": {"kind": {"const": "circle"}, "r": {"type": "number", "minimum": 0}},
                "required": ["kind", "r"],
            },
            {
                "type": "object",
                "properties": {"kind": {"const": "box"}, "w": {"type": "integer"}, "h": {"type": "integer"}},
                "required": ["kind", "w", "h"],
            },
            {"type": "null"},
        ]
    },
    {"type": "string", "format": "email"},
    {"type": "string", "format": "duration"},
    {"type": "string", "format": "time"},
    {"type": "string", "pattern": "^(\\w+\\s?){1,3}$|end$"},
    {"type": "string", "pattern": "^[^\\u0000-\\u00ff]+.\\S*$"},
]

FORMATS = {
    "date-time": r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)",
    "time": r"\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)",
    "email": r"[^@\s]+@[^@\s]+\.[^@\s]+",
    "duration": r"P(?=.)(\d+W|(\d+Y)?(\d+M)?(\d+D)?(T(?=.)(\d+H)?(\d+M)?(\d+S)?)?)",
}


def kind(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return "integer"
    return {float: "number", str: "string", list: "array", dict: "object"}[type(value)]


def same(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return kind(a) == kind(b) and a == b


def valid(schema, value, root):
    if schema is True or schema is False:
        return schema
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].split("/")[1:]:
            target = target[part]
        return valid(target, value, root)
    if "const" in schema and not same(schema["const"], value):
        return False
    if "enum" in schema and not any(same(e, value) for e in schema["enum"]):
        return False
    if "anyOf" in schema and not any(valid(s, value, root) for s in schema["anyOf"]):
        return False
    if not all(valid(s, value, root) for s in schema.get("allOf", [])):
        return False
    if "oneOf" in schema and sum(valid(s, value, root) for s in schema["oneOf"]) != 1:
        return False
    what = kind(value)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if what not in types and not (what == "integer" and "number" in types):
            return False
    if what in ("integer", "number"):
        return (
            value >= schema.get("minimum", value)
            and value <= schema.get("maximum", value)
            and ("exclusiveMinimum" not in schema or value > schema["exclusiveMinimum"])
            and ("exclusiveMaximum" not in schema or value < schema["exclusiveMaximum"])
        )
    if what == "string":
        # Python's \s, \w and \d take more than ECMA-262's outside ASCII, and
        # its $ also matches before a final new line.
        pattern = schema.get("pattern", "").replace("$", "\\Z")
        return (
            schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 1 << 30)
            and re.search(pattern, value) is not None
            and ("format" not in schema or re.fullmatch(FORMATS[schema["format"]], value) is not None)
        )
    if what == "array":
        first = schema.get("prefixItems", [])
        return schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 1 << 30) and all(
            valid(first[i] if i < len(first) else schema.get("items", True), v, root) for i, v in enumerate(value)
        )
    if what == "object":
        named = schema.get("properties", {})
        return all(k in value for k in schema.get("required", [])) and all(
            valid(named[k] if k in named else schema.get("additionalProperties", True), v, root)
            for k, v in value.items()
        )
    return True


def random_schema(rng, depth):
    """A schema from the supported keywords, small enough to end."""
    pick = rng.randrange(9 if depth else 6)
    low, high = sorted((round(rng.uniform(-300, 300), rng.randrange(3)) for _ in range(2)))
    if pick == 0:
        return {"type": "boolean"}
    if pick == 1:
        return {"type": "integer", "minimum": int(low) - 1, "maximum": int(high) + 1}
    if pick == 2:
        return {"type": "number", "minimum": low, "exclusiveMaximum": high + 1}
    if pick == 3:
        least = rng.randrange(4)
        return {"type": "string", "minLength": least, "maxLength": least + rng.randrange(4)}
    if pick == 4:
        return {"enum": rng.sample([None, True, 0, -1.5, "a", "aa", "b", "\n", "\u20ac"], rng.randrange(1, 6))}
    if pick == 5:
        return {"type": ["null", "integer"]}
    if pick == 6:
        least = rng.randrange(3)
        return {
            "type": "array",
            "items": random_schema(rng, depth - 1),
            "minItems": least,
            "maxItems": least + rng.randrange(3),
        }
    if pick == 7:
        return {"anyOf": [random_schema(rng, depth - 1) for _ in range(rng.randrange(1, 4))]}
    names = rng.sample(["a", "ab", "abc", "b", "id", "na me", "\u00fc", 'q"', "z\\"], rng.randrange(1, 5))
    made = {
        "type": "object",
        "properties": {n: random_schema(rng, depth - 1) for n in names},
        "required": [n for n in names if rng.random() < 0.6],
    }
    if rng.random() < 0.6:
        made["additionalProperties"] = rng.choice([False, True, {"type": "null"}])
    return made


VALUES = [None, True, False, 0, 1, 1.0, 2**53, 2**53 + 1, 2.0**53, 2, -1, 0.5, "", "a", "b", "ab",
          "null", "true", "1", "[]", "</tool_call>", "a</atem:parameter>", "\n</parameter>\n",
          "a\r\nb", "a\nb", [], [0], ["a"], [0, "a"], [[]], {}, {"a": 0}, {"a": "a"}, {"b": 1},
          {"a": 1, "b": "a"}, {"c": None}, {"a": None, "c": 0}, {"a": {"a": 0}}]


def untidy_schema(rng, depth):
    """Keywords in any combination, most of them without a type."""
    def inner():
        return untidy_schema(rng, depth - 1) if depth else rng.choice([True, False, {}, {"type": "integer"}])

    if rng.random() < 0.15:
        return rng.choice([True, False, {}])
    made = {}
    if rng.random() < 0.5:
        types = ["null", "boolean", "integer", "number", "string", "array", "object"]
        made["type"] = rng.choice(types) if rng.random() < 0.7 else rng.sample(types, 2)
    keywords = {
        "const": lambda: rng.choice(VALUES),
        "enum": lambda: rng.sample(VALUES, rng.randrange(1, 5)),
        "anyOf": lambda: [inner() for _ in range(rng.randrange(1, 4))],
        "oneOf": lambda: [inner() for _ in range(rng.randrange(1, 4))],
        "allOf": lambda: [inner() for _ in range(rng.choice([1, 1, 2]))],
        "properties": lambda: {n: inner() for n in rng.sample("abc", rng.randrange(1, 4))},
        "required": lambda: rng.sample("abc", rng.randrange(3)),
        "additionalProperties": inner,
        "items": inner,
        "prefixItems": lambda: [inner() for _ in range(rng.randrange(1, 3))],
        "minItems": lambda: rng.randrange(3),
        "maxItems": lambda: rng.randrange(3),
        "minLength": lambda: rng.randrange(3),
        "maxLength": lambda: rng.randrange(3),
        "pattern": lambda: rng.choice(["^a", "b$", "^$", "^[0-9]$", "^null$"]),
        "minimum": lambda: rng.choice([-1, 0, 0.5, 1]),
        "maximum": lambda: rng.choice([0, 0.5, 1, 2]),
        "exclusiveMinimum": lambda: rng.choice([-1, 0]),
        "exclusiveMaximum": lambda: rng.choice([1, 2]),
    }
    for key in rng.sample(sorted(keywords), rng.choice([1, 1, 2, 2, 3])):
        made[key] = keywords[key]()
    return made


def untidy(count, judge=None):
    """Whatever the grammar of an untidy schema accepts must be valid."""
    rng = random.Random(20261223)
    schemas = [untidy_schema(rng, 2) for _ in range(count)]
    texts = [json.dumps(v, separators=(",", ":")) for v in VALUES]
    lines = "".join(json.dumps([s, texts]) + "\n" for s in schemas)
    out = subprocess.run([sys.argv[1], "accept"], input=lines, capture_output=True, text=True, check=True)
    answers = out.stdout.splitlines()
    assert len(answers) == count, (len(answers), count)
    taken, failures = 0, []
    for schema, answer in zip(schemas, answers, strict=True):
        if answer.startswith("refused"):
            continue
        taken += 1
        for value, text, yes in zip(VALUES, texts, answer, strict=True):
            if yes == "1" and not (judge or valid)(schema, value, schema):
                failures.append(f"accepted but not valid: {text} for {json.dumps(schema)}")
    print(f"json_grammar_test.py: {taken} of {count} untidy schemas taken, {len(failures)} failures")
    assert taken > count // 10, taken
    return failures


def is_date(text):
    try:
        return datetime.date.fromisoformat(text) is not None
    except ValueError:
        return False


def formats():
    """Every day of some years against the calendar, and the longest names."""
    dates = [f"{y}-{m:02}-{d:02}" for y in ("0004", "0100", "1900", "2000", "2023", "2024", "2026", "2100", "2400")
             for m in range(14) for d in range(33)]
    long, label = "a" * 63, "b" * 24
    hosts = {"a": 1, "a.b.c.d.e.f": 1, f"{long}.{long}.com": 1, ".".join([label] * 10): 1, "a" * 64: 0,
             ".".join([long] * 4): 0, ".".join([label] * 11): 0, "-a": 0, "a-": 0, "a..b": 0}
    emails = {"a.b+c@d.org": 1, "a" * 64 + "@d.org": 1, "a" * 65 + "@d.org": 0, "a@d": 0, ".a@d.org": 0,
              ".".join(["a" * 16] * 4) + "@d.org": 0, "a@" + ".".join([long] * 4): 0}
    wanted = [({"format": "date"}, {d: is_date(d) for d in dates}),
              ({"format": "date-time"}, {d + "T12:00:00Z": is_date(d) for d in dates}),
              ({"format": "hostname"}, hosts), ({"format": "email"}, emails)]
    lines = "".join(json.dumps([{"type": "string", **s}, [json.dumps(t) for t in texts]]) + "\n" for s, texts in wanted)
    out = subprocess.run([sys.argv[1], "accept"], input=lines, capture_output=True, text=True, check=True)
    failures, answers = [], out.stdout.splitlines()
    assert len(answers) == len(wanted), out.stdout[:300]
    for (schema, texts), answer in zip(wanted, answers, strict=True):
        assert len(answer) == len(texts), answer[:200]
        failures += [f"{text!r} as {schema}: {yes}" for (text, ok), yes in zip(texts.items(), answer, strict=True)
                     if (yes == "1") != bool(ok)]
    return failures


def finite_choices():
    """A strict union of constants or enums keeps each branch's checks."""
    options = [{"const": x} for x in ["red", "blue", False, 0, 1, "1", None]]
    names = [{"const": f"item{i}"} for i in range(20)]
    permitted = [{"type": "integer", "enum": [i, "other"]} for i in range(20)]
    lists = [{"enum": [2 * i, 2 * i + 1]} for i in range(5000)]
    prefix = "x" * 550
    long = [{"const": prefix + str(i)} for i in range(2100)]
    cases = [
        ({"oneOf": options}, ['"red"', '"blue"', "false", "0", "1", '"1"', "null", "true", "2"], "111111100"),
        ({"oneOf": names + [{"enum": [2**53, 0]}, {"const": 2**53 + 1}]},
         [str(2**53), str(2**53 + 1), str(2**53 + 2), '"item19"'], "1101"),
        ({"oneOf": names + [{"enum": ["item19", "item3"]}]}, [], 'refused: "oneOf" choices 3 and 20 '),
        ({"oneOf": permitted + [{"const": "other"}]}, ['"other"', "19", "20"], "110"),
        ({"oneOf": permitted + [{"const": 4.0}]}, [], 'refused: "oneOf" choices 4 and 20 '),
        ({"oneOf": [{"type": "integer", "enum": list(range(i, 20, 2)) + ["x"]} for i in range(2)]},
         ["4", "5", '"x"'], "110"),
        ({"oneOf": [{"const": [1]}, {"const": {"k": [2]}}, {"enum": [3, 3.0, 4]}]},
         ["[1]", '{"k":[2]}', "3", "4", "5"], "11110"),
        ({"$defs": {"v": {"const": 2}}, "oneOf": [{"$ref": "#/$defs/v"}, {"const": 1}]},
         ["1", "2", "3"], "110"),
        ({"anyOf": names + [{"const": 4, "enum": [5]}]}, [],
         'refused: "const" leaves no value to choose (at #/anyOf/20)'),
        ({"oneOf": names + [{"const": 4, "minimum": 5}]}, [],
         'refused: "minimum" next to "const" is not supported (at #/oneOf/20)'),
    ]
    for x, y in [(0, -0.0), (2**53, float(2**53)), ({"a": 1, "b": [2]}, {"b": [2.0], "a": 1.0})]:
        cases.append(({"oneOf": [{"const": x}, {"const": y}]}, [], 'refused: "oneOf" choices 0 and 1 '))
    for key in ("oneOf", "anyOf"):
        # Separate parses once lost later values. Separate rules also
        # exhausted the place limit before sharing long prefixes.
        cases.append(({key: lists}, ["0", "4096", "9999", "10000"], "1110"))
        cases.append(({key: long}, [json.dumps(prefix + i) for i in ("0", "2099", "2100")], "110"))
    return cases


def indexed_choices():
    """The accelerated rule and enum lookups must preserve the schema language."""
    def tag(values):
        return {"type": "object", "properties": {"k": {"enum": values}}, "required": ["k"]}

    def choice(a, b):
        return {"oneOf": [tag(list(range(0, 60, 2)) + [a]), tag(list(range(1, 60, 2)) + [b])]}

    # Force several table growths before looking up the same recursive rule.
    node = {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 2}
    ref = {"$ref": "#/$defs/node"}
    cases = [
        ({"$defs": {"node": node}, "anyOf": [ref] + [{"const": i} for i in range(210)] + [ref]},
         ["[[],[[]]]", "[1]", "140", "210"], "1010"),
        ({"anyOf": [{} for _ in range(4096)]}, ["42", "true", "[]", "/"], "1110"),
        ({"oneOf": [tag(list(range(i, 96 * 96, 96))) for i in range(96)]},
         ['{"k":0}', '{"k":7001}', '{"k":9215}', '{"k":9216}', '{}'], "11100"),
        (choice(2**53, 2**53 + 1), ['{"k":9007199254740992}', '{"k":9007199254740993}'], "11"),
        (choice(["a", 1], ["a", 2]), ['{"k":["a",1]}', '{"k":["a",3]}'], "10"),
        (choice("a", "aa"), ['{"k":"a"}', '{"k":"aa"}', '{"k":"b"}'], "110"),
    ]
    # Each choice waits for the same optional space after "{". Four
    # open parses per tag used to drop every tag past the first 1,024.
    tags = [dict(tag([i]), additionalProperties=False) for i in range(1200)]
    cases.append(({"oneOf": tags},
                  ['{"k":0}', '{"k":1023}', '{"k":1024}', '{"k":1199}', '{"k":1200}',
                   '{ "k":1199}', '{\n  "k":1199}', '{\r\n\t"k":1199}', '{\r"k":1199}',
                   '{\t"k":1199}', '{  "k":1199}'], "11110111000"))
    simple = [{"properties": {"k": {"const": i}}, "required": ["k"]} for i in range(20)]
    for last in (tag([14.0]), simple[14]):
        cases.append(({"oneOf": simple + [last]}, [], 'refused: "oneOf" choices 14 and 20 '))
    optional = {"properties": {"k": {"const": 21}}}
    cases.append(({"oneOf": simple + [optional]}, [], 'refused: "oneOf" choices 0 and 20 '))
    # Duplicate enum values within one choice need not overlap another.
    cases.append(({"oneOf": simple + [tag([23, 23.0, 24])]}, ['{"k":23}', '{"k":24}'], "11"))
    # A repeated key need not mean an overlap (rounding and alternative tags).
    cases.append(({"oneOf": simple + [tag([2**53]), tag([2**53 + 1])]},
                  ['{"k":9007199254740993}'], "1"))
    two = [dict(properties=dict(k=dict(const=20), other=dict(const=name)), required=["k", "other"])
           for name in ["left", "right"]]
    cases.append(({"oneOf": simple + two}, ['{"k":20,"other":"left"}', '{"k":20}'], "10"))
    for x, y in [(100, 100.0), (0, -0.0), (2**53, float(2**53)), ("same", "same"),
                 ({"a": 1, "b": [2]}, {"b": [2.0], "a": 1.0}), ([1, "x"], [1.0, "x"])]:
        cases.append((choice(x, y), [], 'refused: "oneOf" choices 0 and 1 '))
    # A tie with a different integer must not hide the actual overlap.
    tied = choice(2**53 + 1, float(2**53))
    tied["oneOf"][0]["properties"]["k"]["enum"].append(2**53)
    cases.append((tied, [], 'refused: "oneOf" choices 0 and 1 '))
    # Two fields identify a choice. Even two parses per tag would lose
    # choice 2048, and neither field by itself can prove exclusivity.
    grid = [{"properties": {"group": {"const": i // 64}, "k": {"const": i % 64},
                             "note": {"type": "string"}},
             "required": ["group", "k"], "additionalProperties": False} for i in range(4160)]
    texts = ['{"group":%d,"k":%d}' % divmod(i, 64) for i in range(len(grid))]
    cases.append(({"oneOf": grid}, texts + [
        '{\n "group": 64, "k": 63,"note":"end" }', '{"group":64,"k":64}', '{"group":65,"k":0}',
        '{"group":64,"k":63,"note":7}', '{"k":63,"group":64}', '{"group":  64,"k":63}'],
        "1" * len(texts) + "100000"))
    # A list of spellings may branch at several digits. Both the enclosing
    # object and its tag can be references, with annotation and a continuation.
    objects = [{"properties": {"k": {"$ref": f"#/$defs/t/{i}"}, "ok": {"type": "boolean"}},
                "required": ["k", "ok"], "title": str(i)} for i in range(2100)]
    values = [{"enum": [i, i + 5000, i + 10000]} for i in range(len(objects))]
    cases.append(({"$defs": {"o": objects, "t": values},
                   "oneOf": [{"$ref": f"#/$defs/o/{i}"} for i in range(len(objects))]},
                  ['{"k":0,"ok":true}', '{"k":7099,"ok":false}', '{"k":12099,"ok":true}',
                   '{"k":2100,"ok":true}', '{"k":12099}', '{"k":2099,"ok":0}'], "111000"))
    # Transitive enum overlap keeps rows together. Even where several
    # pairs conflict, the same first conflict must be reported.
    bridge = [tag([100, 101]), tag([103]), tag([102, 103, 101]), tag([100, 102])]
    cases.append(({"oneOf": simple + bridge}, [], 'refused: "oneOf" choices 20 and 22 '))
    cases.append(({"oneOf": grid[:-1] + [grid[65]]}, [], 'refused: "oneOf" choices 65 and 4159 '))
    # Combining branches may not bypass schema validation or whitespace.
    cases.append(({"anyOf": grid[:256] + [{"type": "string", "not": {}}]},
                  [], 'refused: "not" is not supported (at #/anyOf/256)'))
    cases.extend(finite_choices())
    lines = "".join(json.dumps([schema, texts]) + "\n" for schema, texts, _ in cases)
    result = subprocess.run([sys.argv[1], "accept"], input=lines, capture_output=True, text=True, check=True)
    errors = []
    for i, ((_, _, want), got) in enumerate(zip(cases, result.stdout.splitlines(), strict=True)):
        if not (got.startswith(want) if want.startswith("refused:") else got == want):
            errors.append(f"indexed schema {i}: expected {want!r}, got {got[:200]!r}")
    return errors


def no_repeats(pairs):
    names = [k for k, _ in pairs]
    if len(names) != len(set(names)):
        # Names that the schema does not declare may repeat: the grammar cannot
        # remember them. Declared ones may not.
        no_repeats.seen.append(sorted(n for n in set(names) if names.count(n) > 1))
    return dict(pairs)


def main():
    rng = random.Random(20261222)
    schemas = SCHEMAS + [random_schema(rng, 3) for _ in range(300)]
    lines = "".join(json.dumps(s) + "\n" for s in schemas)
    out = subprocess.run([sys.argv[1], "sample", "40"], input=lines, capture_output=True, text=True, check=True)
    groups = out.stdout.split("\n.\n")
    total = 0
    failures = []
    for schema, group in zip(schemas, groups, strict=False):
        texts = [json.loads(line) for line in group.splitlines() if line.startswith('"')]
        if not texts:
            failures.append(f"no text for {json.dumps(schema)}: {group[:200]}")
        for text in texts:
            total += 1
            no_repeats.seen = []
            try:
                value = json.loads(text, object_pairs_hook=no_repeats, parse_constant=lambda c: 1 / 0)
            except (ValueError, ZeroDivisionError) as error:
                failures.append(f"not JSON ({error}): {text!r} for {json.dumps(schema)}")
                continue
            declared = json.dumps(schema)
            if any(json.dumps(name) + ":" in declared for names in no_repeats.seen for name in names):
                failures.append(f"a declared name twice: {text!r} for {declared}")
            if not valid(schema, value, schema):
                failures.append(f"not valid: {text!r} for {declared}")
    assert len(groups) == len(schemas) + 1, (len(groups), len(schemas))
    failures += untidy(6000) + formats() + indexed_choices()
    for line in failures[:20]:
        print("FAIL", line)
    print(f"json_grammar_test.py: {total} texts for {len(schemas)} schemas, {len(failures)} failures")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
