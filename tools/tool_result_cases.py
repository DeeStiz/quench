"""Emit the failed tool trial as JSON lines. See docs/benchmarks.md."""
import json

LOOKUPS = [
    ("nitrate reading", "Juniper", "11", "NA"),
    ("gate", "flight 75", "B9", "UNKNOWN"),
    ("color", "tile 38", "blue", "missing"),
    ("delivery day", "order 86", "Tuesday", "RETRY"),
    ("aisle", "lemons", "5", "NONE"),
    ("locker number", "ticket 8", "17", "NA"),
    ("city", "depot 12", "Lima", "UNKNOWN"),
    ("stock", "valve", "42", "MISSING"),
]
PAIRS = [("left", "right", "7", "2"), ("west", "east", "red", "blue"),
         ("box 1", "box 2", "65", "49"), ("pot A", "pot B", "lime", "mint")]
TOOL = {"name": "lookup", "description": "Look up the requested record.", "input_schema": {
    "type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}


def case(group, i, mode, question, expected, *records):
    calls, results = [], []
    for cid, (key, value, error) in zip(("a00000001", "b00000002"), records):
        calls.append({"type": "tool_use", "id": cid, "name": "lookup", "input": {"key": key}})
        if i % 2:
            value = [{"type": "text", "text": part} for part in (value[:1], value[1:])]
        result = {"type": "tool_result", "tool_use_id": cid, "content": value}
        if error is not None:
            result["is_error"] = error
        results.append(result)
    if group == "double" and i >= 2:
        results.reverse()
    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": calls},
                {"role": "user", "content": results}]
    request = {"max_tokens": 16, "temperature": 0, "thinking": {"type": "disabled"},
               "tools": [TOOL], "messages": messages}
    return {"case": f"{group}:{i}:{mode}", "expected": expected, "request": request}


def cases():
    for i, (field, key, value, error) in enumerate(LOOKUPS):
        q = (f"Look up the {field} for {key}. If the tool failed, reply only {error}. "
             f"Otherwise reply with just the {field}. Do not call the tool again.")
        yield case("single", i, "omitted", q, value, (key, value, None))
        yield case("single", i, "ok", q, value, (key, value, False))
        yield case("single", i, "failed", q, error, (key, value, True))
        yield case("single", i, "manual", q, error, (key, "[Tool error]\n" + value, None))
    for i, (a, b, x, y) in enumerate(PAIRS):
        q = (f"Look up both {a} and {b}. One call failed. "
             "Return only the value from the successful call. Do not try again.")
        yield case("double", i, "first", q, y, (a, x, True), (b, y, False))
        yield case("double", i, "second", q, x, (a, x, False), (b, y, True))
    for i, (field, key, _, error) in enumerate(LOOKUPS[:4]):
        q = (f"Look up the {field} for {key}. If it failed, reply only {error}. "
             f"Otherwise reply with just the {field}. Do not try again.")
        message = "Lookup failed. Service offline."
        yield case("control", i, "explained", q, error, (key, message, True))
        yield case("control", i, "text", q, error, (key, message, None))


if __name__ == "__main__":
    for item in cases():
        print(json.dumps(item))
