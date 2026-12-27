"""Emit the structured tool-result and large-tag trials. See docs/benchmarks.md."""
from copy import deepcopy
from itertools import product
import json

from tool_result_cases import PAIRS, cases as lookups


def fixed(**values):
    return {"type": "object", "properties": {k: {"const": v} for k, v in values.items()},
            "required": list(values), "additionalProperties": False}


def constrain(request, schema, shown=False):
    request["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    if shown:
        request["quench_schema_prompt"] = True


def cases():
    for item in lookups():
        group, index, failed = item["case"].split(":")
        if group != "double":
            continue
        a, b, x, y = PAIRS[int(index)]
        for mode in ("text", "string", "enum", "shown", "grid", "visible", "wide"):
            request = deepcopy(item["request"])
            expected = item["expected"]
            if mode == "string":
                constrain(request, {"type": "string"})
            elif mode in ("enum", "shown"):
                constrain(request, {"type": "string", "enum": [x, y],
                                    "description": "Only the value from the successful lookup."},
                          mode == "shown")
            elif mode != "text":
                # Every source can take every value, including the failed result.
                size = 16 if mode == "wide" else 4
                keys = [a, b] + [f"ref{i}" for i in range(size - 2)]
                values = [x, y] + [f"code{i}" for i in range(size - 2)]
                choices = [fixed(source=k, value=v) for k, v in product(keys, values)]
                request["messages"][0]["content"] = (
                    f"Look up both {a} and {b}. One call failed. Return a JSON object with "
                    '"source" (the successful key) and "value" (its result). Do not try again.')
                request["max_tokens"] = 48
                constrain(request, {"oneOf": choices}, mode == "visible")
                expected = {"source": b if failed == "first" else a, "value": expected}
            yield {"case": f"{mode}:{index}:{failed}", "request": request, "expected": expected}

    # Prompts on each side of the old 2,048-choice cut. No schema in the prompt.
    for i, k in enumerate([109, 403, 1701, 2047, 2048, 2407, 2731, 2999]):
        prompt = f'Return exactly {{"k":{k}}}'
        request = {"max_tokens": 24, "temperature": 0, "thinking": {"type": "disabled"},
                   "messages": [{"role": "user", "content": prompt}]}
        constrain(request, {"oneOf": [fixed(k=j) for j in range(3000)]})
        yield {"case": f"tag:{i}:{k}", "request": request, "expected": {"k": k}}


if __name__ == "__main__":
    for item in cases():
        print(json.dumps(item))
