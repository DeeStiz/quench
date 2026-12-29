"""Prepare GLN proof completions and repairs for an offline Lean checker.

The manifest stores only ranges and checksums of constantterm/gln (Apache-2.0).
Local output contains adapted upstream excerpts and their reference solutions.
Send only the prompt to the model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import textwrap
from urllib.request import urlopen

COMMIT = "9924a353b78b2920c20fdf585ae0e302d6206451"
SOURCE = f"https://raw.githubusercontent.com/constantterm/gln/{COMMIT}/ForMathlib/"
MANIFEST = Path(__file__).with_name("lean_tasks.json")


def extract(source, lines, spec):
    """Use reviewed inclusive line numbers, not a general-purpose Lean parser."""
    first, declaration, last = spec["range"]
    if not 1 <= first <= declaration <= last <= len(lines):
        raise ValueError(f"Invalid line range in {spec['id']}")
    theorem = "\n".join(lines[declaration - 1:last])
    match = re.search(r"\b(?:lemma|theorem) (\S+)", theorem)
    header, marker, body = theorem.partition(" :=")
    if not marker or not match or not ("." + spec["name"]).endswith("." + match[1]):
        raise ValueError(f"Missing target {spec['name']}")

    # The pinned sources include term proofs and 'fun u => by' in addition
    # to conventional tactic proofs. Every hole accepts a tactic sequence.
    intro = re.match(r" (?:fun \w+ => )?by(?:\n| )", body)
    if intro:
        header += " :=" + intro[0].rstrip()
        proof = body[intro.end():]
        if not intro[0].endswith("\n"):
            proof = "  " + proof
    else:
        header += " := by"
        proof = "  exact " + body.lstrip()

    # Replace the source imports with one common, pinned Mathlib environment.
    # Keep only the dependency prefix and the requested number of proof lines.
    keep = spec.get("keep", 0)
    tactics = proof.splitlines()
    context = lines[first - 1:declaration - 1]
    prefix = "import Mathlib\n\n" + "\n".join(context + [header] + tactics[:keep]) + "\n"
    tail = "\n".join(tactics[keep:])
    reference = textwrap.dedent(tail)
    if keep < 0 or not reference or reference[0].isspace():
        raise ValueError(f"Empty or misaligned reference in {spec['id']}")
    task = {"id": spec["id"], "category": spec["id"].split("-")[0],
            "source": f"ForMathlib/{source}#L{declaration}-L{last}",
            "name": match[1], "full_name": spec["name"], "prefix": prefix,
            "indent": len(tail) - len(tail.lstrip()), "reference": reference,
            "suffix": "".join(f"end {n}".strip() + "\n" for n in spec.get("end", []))}
    prompt = "Finish the last Lean proof. Return only the missing tactic lines."
    if "broken" in spec:
        task["broken"] = spec["broken"]
        prompt = ("Replace this failing proof ending with corrected tactic lines only:\n"
                  + spec["broken"] + "\n\nThe Lean file up to the failing lines follows.")
    task["prompt"] = prompt + "\n\n" + prefix
    if reference in task["prompt"]:
        raise ValueError(f"Reference already in prompt for {spec['id']}")
    return task


def prepare(source):
    tasks = []
    for path, spec in json.loads(MANIFEST.read_text(encoding="utf-8")).items():
        if source is not None:
            data = (source / path).read_bytes()
        else:
            with urlopen(SOURCE + path, timeout=30) as response:
                data = response.read(1024 * 1024)
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path} at {COMMIT}")
        lines = data.decode().splitlines()
        tasks.extend(extract(path, lines, item) for item in spec["tasks"])
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="local ForMathlib directory")
    mode.add_argument("--download", action="store_true", help="fetch pinned source files from GitHub")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        tasks = prepare(args.source)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(tasks, out, ensure_ascii=False, indent=2)
            out.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
