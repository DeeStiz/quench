"""Gemma property trials. Each strict tool call selects one of four options."""
import json


def cases():
    options = (
        (("cedar", "pearl", "ember", "slate"), ("amber", "maple", "indigo", "cobalt")),
        (("orbit", "tulip", "marble", "spruce"), ("poppy", "coral", "mint", "hazel")),
    )
    for i in range(8):
        pos = i % 4
        choices = list(options[i // 4][i % 2])
        if i >= 4:
            choices.reverse()
        goal = choices[pos]
        enums = {"enum": choices}
        variants = {
            "typed": {"type": "string", **enums},
            "implicit": enums,
            "list": {"type": ["string", "null"], **enums},
            "reference": {"$ref": "#/$defs/Label"},
            "union": {"anyOf": [{"const": s} for s in choices]},
            "nested": {"type": "object", "properties": {"tag": enums},
                       "required": ["tag"], "additionalProperties": False},
        }
        for name, schema in variants.items():
            params = {"type": "object", "properties": {"x": schema},
                      "required": ["x"], "additionalProperties": False}
            if name == "reference":
                params["$defs"] = {"Label": variants["typed"]}
            fn = {"name": "choose", "description": "Select a label from the options in order.",
                  "parameters": params, "strict": True}
            key = "x.tag" if name == "nested" else "x"
            ordinal = ("first", "second", "third", "fourth")[pos]
            body = {"tools": [{"type": "function", "function": fn}],
                    "tool_choice": {"type": "function", "function": {"name": "choose"}},
                    "enable_thinking": False, "temperature": 0, "max_tokens": 36}
            expected = {"x": {"tag": goal} if name == "nested" else goal}
            for mode, value in (("position", f"the {ordinal} option in the declaration"),
                                ("literal", f'the label "{goal}"')):
                text = f"Call choose with {key} set to {value}."
                request = {**body, "messages": [{"role": "user", "content": text}]}
                yield {"case": f"{name}-{mode}-{i}", "request": request, "expected": expected}


if __name__ == "__main__":
    for row in cases():
        print(json.dumps(row))
