"""NemoChonk's drafts give the same reply as no drafts, past 2,048 positions too.

From there on, attention reads only the 2,048 keys its indexer picks. The model is
asked to write a file again, so that it copies: once after a prompt longer than
that, and once from just below it, so that drafted steps cross the boundary.
Output IDs must be equal, and most drafts must be accepted for the run to count.
Prints whether the final BF16 logits are equal as well. A model with an MTP head is
also run with one to three drafts from it, and answers two ordinary questions, where
few copies are found. The last of those runs reads experts from the SSD.

    quench-build gpu --consumers-paused -- make nemochonk-drafts-test
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemochonk_ssd_test import ROOT, Cli  # noqa: E402

KEYS = 2048  # what the indexer picks
TOKENS = 240
QUESTIONS = {
    "ocean": "Why is the ocean salty? Explain it in a few paragraphs.",
    "code": "Write a C function that merges two sorted arrays of int, with a short explanation.",
}


def prompts(model):
    """Requests of about 3,000 IDs and of just under KEYS, with the reply begun."""
    chat = Cli(ROOT / "build/chat_cli", model)
    code = (ROOT / "src/nemochonk.c").read_text()

    def ids(characters):
        part = code[:characters]
        ask = "Write this file again without any change.\n\n" + part
        head = chat(messages=[{"role": "user", "content": ask}], reasoning_effort="low")["ids"]
        reply = "[THINK]I copy the file.[/THINK]" + part[:300]
        tail = subprocess.run([ROOT / "build/tokenizer_cli", model], text=True, check=True,
                              input=json.dumps({"text": reply, "special": True}) + "\n",
                              stdout=subprocess.PIPE).stdout
        return head + json.loads(tail)

    past, size = ids(10000), 10000
    below = past
    while len(below) > KEYS - 40:
        size -= max(20, (len(below) - KEYS) * 2)
        below = ids(size)
    questions = {name: chat(messages=[{"role": "user", "content": text}], reasoning_effort="low")["ids"]
                 for name, text in QUESTIONS.items()}
    chat.close()
    assert len(past) > KEYS + 200 and KEYS - 140 < len(below), (len(past), len(below))
    return {"past 2,048": past, "across 2,048": below, **questions}


def has_head(model):
    """A GGUF companion, or the head's tensors in a converted checkpoint or an export."""
    index = Path(model) / "model.safetensors.index.json"
    names = json.loads(index.read_text())["weight_map"] if index.exists() else ()
    return any(Path(model).glob("companions/mtp-*.gguf")) or any(
        n.startswith(("mtp_layers.0.", "language_model.mtp.")) for n in names)


def run(model, cases, copies, mtp, gib):
    engine = Cli(ROOT / "build/stream_cli")
    opened = engine(open=dict(model=model, metallib=str(ROOT / "build/stages.metallib"),
                              capacity=6144, chunk=2048, copy_gram=copies, mtp=mtp, expert_gib=gib))
    if not opened["opened"]:
        sys.exit("the model did not open")
    results = {name: engine(ids=ids, max_tokens=TOKENS, logits=True, measure=True)
               for name, ids in cases.items()}
    engine(close=True)
    engine.close()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model")
    p.add_argument("--plans", help="only these, separated by commas; the first is compared with")
    p.add_argument("--expert-gib", type=float, default=22, help="memory for experts in the SSD run")
    p.add_argument("--dry-run", action="store_true", help="make the prompts, no GPU")
    args = p.parse_args()
    cases = prompts(args.model)
    print({name: len(ids) for name, ids in cases.items()}, "prompt IDs", flush=True)
    plans = [("no drafts", 0, 0, 0), ("copied", 8, 0, 0)]
    if has_head(args.model):
        plans += [(f"MTP {n}", 0, n, 0) for n in (1, 2, 3)] + [("MTP 3 SSD", 0, 3, args.expert_gib)]
    if args.plans:
        plans = [next(p for p in plans if p[0] == name) for name in args.plans.split(",")]
    print("plans:", ", ".join(p[0] for p in plans), flush=True)
    if args.dry_run:
        return 0
    base, failed = None, 0
    for plan, copies, mtp, gib in plans:
        results = run(args.model, cases, copies, mtp, gib)
        base = base or results
        for name, r in results.items():
            want = base[name]
            same = r["out"] == want["out"] and len(r["out"]) == TOKENS
            enough = plan == "no drafts" or name in QUESTIONS and (not mtp or r["accepted"]) or \
                r["accepted"] * 2 > r["proposed"] > TOKENS // 4
            failed += not (same and enough)
            print(f"{plan:9s} {name:12s} {(r['generated'] - 1) / r['decode_s']:6.1f} IDs/s  "
                  f"accepted {r['accepted']}/{r['proposed']}{'' if enough else ' TOO FEW'}  "
                  f"IDs {'same' if same else 'DIFFERENT'}, "
                  f"logits {'same' if r['logits'] == want['logits'] else 'differ'}, "
                  f"thermal {r['thermal']}", flush=True)
            if not same:
                at = next((i for i, (a, b) in enumerate(zip(r["out"], want["out"])) if a != b), None)
                print(f"      first different ID: {at}", flush=True)
    print("FAILED" if failed else "ok")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
