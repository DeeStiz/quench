"""Emit the schema prompt trial as JSON lines. See docs/benchmarks.md."""
import json

NOTES = [
    ("train", "The express departs from Bern, stops in Lyon and reaches Nice. The old route ended in Basel.",
     ["Lyon", "Nice", "Basel", "Bern"], ("The current departure city", "Bern"), ("The current final city", "Nice")),
    ("shop", "Rae packed the order. Jo paid for it. Kit delivered it to Val.",
     ["Jo", "Kit", "Rae", "Val"], ("The person who received the order", "Val"), ("The person who packed it", "Rae")),
    ("colors", "The label was red and the lid was green. I replaced the lid with a blue one. The box is white.",
     ["white", "green", "red", "blue"], ("The current lid color", "blue"), ("The previous lid color", "green")),
    ("dates", "In May we planned to launch in June. The actual launch was in July. The first update came in August.",
     ["June", "July", "August", "May"], ("Month of the first update", "August"), ("Month of the original launch target", "June")),
    ("keys", "Keys for the garage hang on A3, the office on B9, the lab on C6 and the shed on D2.",
     ["A3", "D2", "B9", "C6"], ("Hook for the office", "B9"), ("Hook for the lab", "C6")),
    ("tank", "The shrimp are in Delta. I moved all the snails from Alpha to Gamma. The empty tank is Beta.",
     ["Gamma", "Alpha", "Beta", "Delta"], ("Tank with the shrimp", "Delta"), ("Tank that now holds the snails", "Gamma")),
    ("german", "Mira wohnt in Berlin. Ihre Schwester Jana lebt in Bonn.",
     ["Bonn", "Berlin", "Mira", "Jana"], ("Name of Mira's sister", "Jana"), ("City where Mira lives", "Berlin")),
    ("spanish", "El martes salimos de Lima y el jueves llegamos a Quito.",
     ["Lima", "jueves", "martes", "Quito"], ("Day of arrival in Spanish", "jueves"), ("Day of departure in Spanish", "martes")),
]
INTRO = "\n\nUse this JSON Schema for the final answer.\n"


def cases():
    for name, note, pool, a, b in NOTES:
        for order, pair in enumerate(((a, b), (b, a))):
            prompt = f"Extract the two requested values from the note. Use the exact words in the note.\n{note}"
            properties = {k: dict(type="string", description=desc, enum=pool)
                          for k, (desc, _) in zip("pq", pair, strict=True)}
            schema = dict(type="object", properties=properties, required=list(properties),
                          additionalProperties=False)
            yield name + str(order), prompt, schema, dict(p=pair[0][1], q=pair[1][1])
    # Explicit field meanings in the message. The schema adds no information.
    for name, note, pool, a, b in NOTES[:4]:
        prompt = f"Extract p and q as JSON. Use the exact words in the note.\np = {a[0]}\nq = {b[0]}\n{note}"
        props = {k: dict(type="string", enum=pool) for k in "pq"}
        schema = dict(type="object", properties=props, required=["p", "q"], additionalProperties=False)
        yield name + "-explicit", prompt, schema, dict(p=a[1], q=b[1])


def body(mode, prompt, schema):
    if mode == "manual":
        prompt += INTRO + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    result = dict(messages=[dict(role="user", content=prompt)], temperature=0, max_tokens=80, seed=70,
                  response_format=dict(type="json_schema", json_schema=dict(name="pair", strict=True, schema=schema)),
                  enable_thinking=False)
    if mode in ("off", "on"):
        result["quench_schema_prompt"] = mode == "on"
    return result


if __name__ == "__main__":
    for i, (name, prompt, schema, answer) in enumerate(cases()):
        modes = ["default", "on", "manual", "off"]
        if i % 2:
            modes.reverse()
        if (i // 2) % 2:
            modes = modes[2:] + modes[:2]
        for mode in modes:
            print(json.dumps(dict(case=name, mode=mode, expected=answer, request=body(mode, prompt, schema))))
