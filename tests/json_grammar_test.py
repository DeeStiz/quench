"""Random texts from the JSON Schema grammars, checked against the schema by a
second implementation that shares nothing with the C code.

    python tests/json_grammar_test.py build/json_grammar_test
"""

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
    if isinstance(value, int):
        return "integer"
    return {float: "number", str: "string", list: "array", dict: "object"}[type(value)]


def same(a, b):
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
    for line in failures[:20]:
        print("FAIL", line)
    print(f"json_grammar_test.py: {total} texts for {len(schemas)} schemas, {len(failures)} failures")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
