#!/usr/bin/env python3.15
"""Fill in the generated tables of README.md, AGENTS.md and docs/runtime.md.

The model-family tables come from the registry in src/model_family.c joined with
docs/data/families.toml, the README's speed tables from docs/data/speed.toml.
Each sits between `<!-- begin NAME ... -->` and `<!-- end NAME -->`. Run this
after changing a source. With --check it writes nothing and fails if a table is
out of date; tests/docs_tables_test.py runs that in `make portable-test`.
"""

import argparse
import datetime
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parent.parent
COMMITS = "https://github.com/DeeStiz/quench/commit/"

# What the tables call each QD_CAP_* bit. A bit missing here is an error.
INPUTS = {"IMAGE": "images", "AUDIO": "audio", "VIDEO": "video"}
DRAFTS = {"MTP": "MTP", "DFLASH": "DFlash2", "DSPARK": "DSpark", "COPIES": "copied drafts"}
KV = {"NVFP4": "NVFP4", "KV_Q8": "Q8/K8V4"}
OTHER = {"REPETITION": "repetition penalty", "LOOP_DEPTH": "`--loop-depth`",
         "INT8_PREFILL": "[8-bit prompts](int8-prefill.md)",
         "SSD_EXPERTS": "[experts on the SSD](ssd-experts.md)",
         "PARK_DISK": "[prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts)"}
USUAL = {"CHAT": "chat", "TOOLS": "tools", "SAMPLING": "sampling", "REUSE": "prefix reuse", "PARK": "parking"}

# Speed table columns by list in speed.toml: field and heading.
SPEED = {
    "chat": {"plain": "Plain", "drafted": "Drafted", "first": "First token"},
    "lane": {"result": "Result"},
}
SPEED_FIELDS = {"model", "settings", "workload", "date", "commit", "source"}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def braced(text):
    """Yield the contents of each outermost {...}."""
    depth = start = 0
    for i, c in enumerate(text):
        if c == "{":
            depth += 1
            if depth == 1:
                start = i + 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                yield text[start:i]


def listed(words, last="and"):
    return f" {last} ".join([", ".join(words[:-1]), words[-1]] if words[1:] else words)


def read_families():
    """The rows of k_families in order, each with its families.toml entry."""
    header = read("src/model_family.h")
    source = re.sub(r"//.*", "", read("src/model_family.c"))
    notes = tomllib.loads(read("docs/data/families.toml"))
    unknown = set(re.findall(r"QD_CAP_(\w+) =", header))
    unknown -= {bit for bits in (INPUTS, DRAFTS, KV, OTHER, USUAL) for bit in bits}
    if unknown:
        raise SystemExit(f"tools/docs_tables.py has no wording for {sorted(unknown)}")
    chat = dict(re.findall(r"\[(QD_ARCH_\w+)\] = &qc_(\w+)_chat_ops", read("src/chat.c")))
    plan = dict(re.findall(r"\[(QD_ARCH_\w+)\] = &qd_plan_(\w+)", read("src/model_plan.c")))

    families = []
    for row in braced(next(braced(source[source.index("k_families[] =") :]))):
        arch = re.search(r"\.arch = (\w+)", row)[1]
        name = re.search(r'\.name = "(.+?)"', row)[1]
        types = re.findall(r'\{(?:NULL, )?"(\w+)"', row)
        caps = re.findall(r"QD_CAP_(\w+)", row)
        rows = re.findall(r"\.dflash_m(?:in|ax)_rows = (\d+)", row)
        shared = "QD_ENGINE_DECODER" in row
        # What --dflash loads isn't a DFlash2 model in every family.
        own_draft = re.search(r'\.draft = "(\w+)"', row)
        kinds = {**DRAFTS, "DFLASH": own_draft[1].upper()} if own_draft else DRAFTS
        if name not in notes:
            raise SystemExit(f"docs/data/families.toml has no [{name}]")
        note = notes.pop(name)
        families.append({
            **note,
            "arch": arch,
            "title": re.search(r'\.display_name = "(.+?)"', row)[1],
            "types": list(dict.fromkeys(types)),
            "chat": note.get("chat", f"src/chat_{'decoder' if shared else chat[arch]}.c"),
            "plan": f"src/plan_{'decoder' if shared else plan[arch]}.c",
            "inputs": ["text"] + [word for bit, word in INPUTS.items() if bit in caps],
            "drafts": [word for bit, word in kinds.items() if bit in caps],
            "rows_of": kinds["DFLASH"] if "DFLASH" in caps else None,
            "rows": "–".join(rows),
            "kv": ["BF16"] + [word for bit, word in KV.items() if bit in caps],
            "other": [word for bit, word in OTHER.items() if bit in caps],
            "usual": [word for bit, word in USUAL.items() if bit in caps],
        })
    archs = re.findall(r"(QD_ARCH_\w+) = [1-9]", header)
    if notes or [f["arch"] for f in families] != archs:
        raise SystemExit(f"k_families, qd_arch and docs/data/families.toml disagree: {archs}, {sorted(notes)}")
    return families


def table(heads, rows):
    lines = [heads, ["---"] * len(heads), *rows]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def link(target, base=""):
    return f"[{Path(target.split('#')[0]).name}]({target.removeprefix(base)})"


def readme_families(families):
    rows = []
    for f in families:
        words = {
            "input": listed(f["inputs"]),
            "drafting": listed(f["drafts"], "or") or "no drafting",
            "kv": listed(f["kv"], "or") + " KV",
        }
        rows.append([f"**{f['title']}**", f["readme"].format(**words), link(f["guide"])])
    return table(["Family", "Highlights", "Guide"], rows)


def runtime_families(families):
    usual = [word for word in USUAL.values() if all(word in f["usual"] for f in families)]
    rows = []
    for f in families:
        drafts = [f"{d} ({f['rows']} rows)" if d == f["rows_of"] else d for d in f["drafts"]]
        lacks = [f"no {word}" for word in USUAL.values() if word not in f["usual"]]
        rows.append([
            f"[{f['title']}]({f['guide'].removeprefix('docs/')})",
            ", ".join(f"`{t}`" for t in f["types"]),
            *(", ".join(words) or "—" for words in (f["inputs"], drafts, f["kv"], f["other"] + lacks)),
        ])
    heads = ["Family", "`model_type`", "Input", "Drafting", "KV cache", "Also"]
    return f"Every family has {listed(usual)}.\n\n" + table(heads, rows)


def agents_families(families):
    rows = []
    for f in families:
        build = ", ".join(f"`{path}`" for path in f["build"].split(", "))
        rows.append([f["title"], build, f"`{f['chat']}`", f"`{f['plan']}`", link(f["guide"])])
    return table(["Family", "Make fragment", "Chat", "Memory plan", "Guide"], rows)


def speed(kind, data):
    columns, machine = SPEED[kind], data["machine"]
    rows = []
    for e in data[kind]:
        if SPEED_FIELDS - e.keys() or e.keys() - SPEED_FIELDS - columns.keys() - {"machine"}:
            raise SystemExit(f"docs/data/speed.toml: {e.get('model')} has a missing or unknown field: {sorted(e)}")
        if type(e["date"]) is not datetime.date or not re.fullmatch("[0-9a-f]{40}", e["commit"]):
            raise SystemExit(f"docs/data/speed.toml: {e['model']} needs a date and a full commit")
        where = f" (on a {e['machine']})" if e.get("machine", machine) != machine else ""
        rows.append([
            f"**{e['model']}** ({e['settings']})",
            e["workload"] + where,
            *(e.get(c, "—") for c in columns),
            f"[{e['date']:%b} {e['date'].day}, {e['date'].year}]({e['source']}), "
            f"[`{e['commit'][:7]}`]({COMMITS}{e['commit']})",
        ])
    unit = "Tokens per second after the first token, and time to the first token, on" if kind == "chat" else "On"
    return f"{unit} a {machine}:\n\n" + table(["Model", "Workload", *columns.values(), "Measured"], rows)


def pages():
    """The generated blocks of each page."""
    families, data = read_families(), tomllib.loads(read("docs/data/speed.toml"))
    return {
        "README.md": {
            "speed": speed("chat", data),
            "lane-speed": speed("lane", data),
            "families": readme_families(families),
        },
        "AGENTS.md": {"families": agents_families(families)},
        "docs/runtime.md": {"families": runtime_families(families)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="write nothing, fail if a table is out of date")
    check = parser.parse_args().check
    stale = []
    for path, blocks in pages().items():
        old = new = read(path)
        for name, body in blocks.items():
            pattern = rf"(<!-- begin {name}: [^\n]*-->\n).*?(<!-- end {name} -->)"
            new, found = re.subn(pattern, lambda m: f"{m[1]}\n{body}\n\n{m[2]}", new, flags=re.S)
            if found != 1:
                raise SystemExit(f"{path} needs one `begin {name}` and `end {name}` comment, found {found}")
        if new != old:
            stale.append(path)
            if not check:
                (ROOT / path).write_text(new, encoding="utf-8")
    if stale and check:
        raise SystemExit(f"out of date: {', '.join(stale)}. Run python3.15 tools/docs_tables.py")
    print("docs tables:", f"wrote {', '.join(stale)}" if stale else "up to date")


if __name__ == "__main__":
    main()
