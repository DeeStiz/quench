"""Compare two macOS json_grammar_test binaries on identical schema requests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

from competitive_bench import isolated, thermal
from memory_probe import host_state


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def composite(case, n):
    rows, texts = [], []
    for i in range(n):
        a, b = divmod(i, 32)
        props = {"x": {"const": a}, "y": {"const": b}}
        example = {"x": a, "y": b}
        if case == "lists":
            props = {"x": {"enum": [a, a + 1000]}, "y": {"enum": [b, b + 100]}}
            example = {"x": a + 1000, "y": b + 100}
        elif case == "triples":
            example = {f"k{d}": i // 10 ** d % 10 for d in range(3)}
            props = {k: {"const": v} for k, v in example.items()}
        elif case == "constant":
            props = {"kind": {"const": "event"}, "code": {"const": i}}
            example = {"kind": "event", "code": i}
        rows.append({"type": "object", "properties": props, "required": list(props),
                     "additionalProperties": False})
        if i in (0, n // 2, n - 2, n - 1):
            texts.append(compact(example))
    expected = "111100"
    if case == "last-tie":
        rows[-1] = rows[-2]
        expected = f'refused: "oneOf" choices {n - 2} and {n - 1} '
    return {"oneOf": rows}, texts + ["{}", "null"], expected


def request(case, n):
    if case in ("integers", "labels", "pairs", "prefix"):
        # Compare the same accepted language. The old compiler refused
        # oneOf on these values, so only time anyOf.
        values = list(range(n))
        if case in ("labels", "prefix"):
            stem = "step/" if case == "labels" else "tool.result." * 5
            values = [f"{stem}{i:05d}" for i in values]
        rows = [{"const": x} for x in values]
        if case == "pairs":
            rows = [{"enum": [i, i + n]} for i in values]
            values += list(range(n, n * 2))
        texts = [compact(values[i]) for i in (0, len(values) // 2, -2, -1)]
        return {"anyOf": rows}, texts + ["-1", "null"], "111100"
    if case in ("grid", "lists", "triples", "constant", "last-tie"):
        return composite(case, n)

    def tag(values):
        return {"type": "object", "properties": {"k": {"enum": values}},
                "required": ["k"], "additionalProperties": False}

    if case == "small":
        schema = {"oneOf": [tag(["fish", "otter"]), tag(["turtle", "snail"])]}
        return schema, ['{"k":"fish"}', '{"k":"rat"}'], "10"
    if case == "any":
        return {"anyOf": [{} for _ in range(n)]}, ["true", "42", "null", "/"], "1110"
    rows = [[i] for i in range(n)] if case == "tags" else [list(range(i, n * n, n)) for i in range(n)]
    if case == "nested":
        rows = [[{"v": [i]} for i in row] for row in rows]
    if case == "strings":
        rows = [[f"tag{i:05}" for i in row] for row in rows]
    if case == "overlap":
        rows[-1][-1] = rows[-2][-1]
    values = [rows[0][0], rows[n // 2][-1], rows[-1][-1], -1]
    expected = f'refused: "oneOf" choices {n - 2} and {n - 1} ' if case == "overlap" else "1110"
    return {"oneOf": [tag(row) for row in rows]}, [compact({"k": v}) for v in values], expected


def measure(binary):
    # One child per worker so RUSAGE_CHILDREN's peak belongs to that child.
    data = sys.stdin.buffer.read()
    start = time.monotonic()
    proc = subprocess.run([binary, "accept"], input=data, capture_output=True, check=True, timeout=60)
    wall = time.monotonic() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    if proc.stderr:
        raise RuntimeError(proc.stderr[:300])
    print(json.dumps([proc.stdout.decode(), wall, usage.ru_utime + usage.ru_stime, usage.ru_maxrss]))


def sample(binary, data, expected, repeat):
    level, swaps = host_state()
    start = thermal()
    raw = subprocess.check_output([sys.executable, __file__, "--worker", binary], input=data)
    end = thermal()
    after, final_swaps = host_state()
    output, wall, cpu, peak = json.loads(raw)
    lines = output.splitlines()
    if len(lines) != repeat or not all(line.startswith(expected) if expected.startswith("refused")
                                       else line == expected for line in lines):
        raise ValueError(f"unexpected acceptance result {lines[:2]}")
    return [round(wall, 6), round(cpu, 6), peak, start, end, level, after, final_swaps - swaps,
            hashlib.sha256(data).hexdigest(), hashlib.sha256(output.encode()).hexdigest()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--composite", action="store_true", help="benchmark multi-field object tags")
    mode.add_argument("--finite", action="store_true", help="benchmark unions of fixed values")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    binaries = {"before": args.before.resolve(), "after": args.after.resolve()}
    if args.before.samefile(args.after):
        parser.error("supply separate binaries")
    for path in binaries.values():
        sample(path, b'[{"type":"integer"},["1","true"]]' + b"\n", "10", 1)
    if args.dry_run:
        return
    isolated()
    deadline = time.monotonic() + 540
    while thermal() and deadline - time.monotonic() > 420:
        time.sleep(2)
    cases = [("small", 2, 500), ("any", 20000, 1), ("any", 40000, 1), ("any", 80000, 1),
             ("tags", 900, 1), ("strings", 120, 1), ("nested", 98, 1), ("overlap", 200, 1),
             ("numbers", 100, 1), ("numbers", 200, 1), ("numbers", 300, 1)]
    if args.composite:
        cases = [("small", 2, 500), ("tags", 900, 5), ("grid", 64, 20), ("grid", 1024, 1),
                 ("constant", 1024, 1), ("lists", 576, 1), ("triples", 1000, 1),
                 ("last-tie", 1024, 1), ("numbers", 200, 1), ("any", 20000, 1)]
    if args.finite:
        cases = [("small", 2, 500), ("integers", 4, 500), ("integers", 1024, 5),
                 ("integers", 8192, 1), ("labels", 8192, 1), ("prefix", 4096, 1),
                 ("pairs", 1024, 5), ("tags", 900, 5), ("grid", 1024, 1), ("any", 20000, 1)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("case,n,repeat,round,arm,bytes,wall_s,cpu_s,peak_bytes,thermal_start,thermal_end,"
                    "pressure_start,pressure_end,swapouts,input_sha256,output_sha256".split(","))
    for pair in range(4):
        for index, (case, n, repeat) in enumerate(cases):
            schema, texts, expected = request(case, n)
            data = (compact([schema, texts]) + "\n").encode() * repeat
            outputs = set()
            for arm in (reversed(binaries) if (pair + index) % 2 else binaries):
                if deadline - time.monotonic() < 65:
                    raise TimeoutError("benchmark window exhausted")
                result = sample(binaries[arm], data, expected, repeat)
                writer.writerow([case, n, repeat, pair + 1, arm, len(data), *result])
                sys.stdout.flush()
                outputs.add(result[-1])
            if len(outputs) != 1:
                raise ValueError(f"acceptance changed for {case} {n}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        measure(sys.argv[2])
    else:
        main()
