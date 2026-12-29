"""NemoChonk with experts on the SSD gives the same output as with all in memory.

Every run answers the same requests: a prompt of some 5,000 IDs, a follow-up that
reuses the conversation, a short question, and the long prompt with copied drafts.
Output IDs and the final BF16 logits must be equal for every memory size. Prints
the speeds and how many experts had to be read (docs/ssd-experts.md). The file is
dropped from macOS's cache before each run, so that reads come from the SSD.

A model that is larger than memory has no run with all experts to compare with.
Check its layout on a cut that fits (tools/nemochonk_mlx_cut.py).

    quench-build gpu --consumers-paused -- make nemochonk-ssd-test
"""

import argparse
import ctypes
import json
import mmap
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from memory_probe import host_state


class Cli:
    def __init__(self, *command):
        self.p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __call__(self, **body):
        print(json.dumps(body), file=self.p.stdin, flush=True)
        line = self.p.stdout.readline()
        if not line:
            sys.exit(f"the driver stopped with status {self.p.wait()}")
        result = json.loads(line)
        if "error" in result:
            sys.exit(result["error"])
        return result

    def close(self):
        self.p.stdin.close()
        return self.p.wait()


def drop_cache(model):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_longlong]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    for path in Path(model).iterdir():
        if path.suffix.lower() not in (".safetensors", ".gguf") or not path.is_file():
            continue
        with path.open("rb") as file:
            size = path.stat().st_size
            at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, file.fileno(), 0)
            if at == ctypes.c_void_p(-1).value or libc.msync(at, size, 2):  # MS_INVALIDATE
                sys.exit(f"cannot drop {path} from the file cache")
            libc.munmap(at, size)


def prompts(args):
    chat = Cli(args.chat, args.chat_model or args.model)
    code = (ROOT / "src/nemochonk.c").read_text()[:args.characters]
    long = [{"role": "user", "content": "Explain what this file does, step by step.\n\n" + code}]
    short = [{"role": "user", "content": "Why is the ocean salty? Answer in one paragraph."}]
    ids = [chat(messages=m, reasoning_effort="low")["ids"] for m in (long, short)]
    chat.close()
    return ids


def run(args, long, short, gib, stream):
    drop_cache(args.model)
    engine = Cli(stream)
    results = []
    for copies in (0, 8):
        opened = engine(open=dict(model=args.model, metallib=args.metallib, capacity=16384,
                                  chunk=2048, copy_gram=copies, expert_gib=gib))
        if not opened["opened"]:
            sys.exit("the model did not open")
        ask = lambda ids: engine(ids=ids, max_tokens=args.tokens, reuse=True, logits=True, measure=True)
        first = ask(long)
        results.append(("long" + (", copies" if copies else ""), first))
        if not copies:
            results.append(("follow-up", ask(long + first["out"][:-1] + short[1:])))
            results.append(("short", ask(short)))
            results.append(("short again", ask(short)))
        engine(close=True)
    if engine.close():
        sys.exit("the stream driver failed")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model")
    p.add_argument("--chat-model", help="the folder whose tokenizer renders the prompts")
    p.add_argument("--gib", default="0,22,8", help="memory for experts; 0 is all in memory")
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--characters", type=int, default=16000)
    p.add_argument("--stream", default="build/stream_cli")
    p.add_argument("--baseline-stream", help="compare two drivers in both orders for each SSD budget")
    p.add_argument("--chat", default="build/chat_cli")
    p.add_argument("--metallib", default="build/stages.metallib")
    p.add_argument("--dry-run", action="store_true", help="render the prompts, no GPU")
    args = p.parse_args()
    long, short = prompts(args)
    print(f"prompts of {len(long)} and {len(short)} IDs", flush=True)
    trials = []
    for gib in map(float, args.gib.split(",")):
        pair = [args.baseline_stream, args.stream]
        drivers = pair + pair[::-1] if args.baseline_stream and gib else [args.stream]
        for driver in drivers:
            if not Path(driver).is_file():
                p.error(f"missing stream driver: {driver}")
            trials.append((gib, driver))
    if args.dry_run:
        return 0
    base, failed = None, 0
    for gib, driver in trials:
        before = host_state()
        results = run(args, long, short, gib, driver)
        print(f"{driver}: host (pressure, swapouts) {before} -> {host_state()}", flush=True)
        base = base or results
        for (name, r), (_, want) in zip(results, base):
            same = "" if r is want else "same" if all(
                r[k] == want[k] for k in ("out", "logits", "reused", "accepted")) else "DIFFERENT"
            failed += same == "DIFFERENT"
            use = r["experts"]
            print(f"{gib:5.1f} GiB  {name:12s} first ID {r['first_id_s']:6.2f} s  "
                  f"{(r['generated'] - 1) / r['decode_s']:6.1f} tokens/s  "
                  f"read {use['prompt'][1]:5d}/{use['prompt'][0]:5d} (waited {use['prompt'][2]:.2f} s), "
                  f"{use['reply'][1]:5d}/{use['reply'][0]:5d} ({use['reply'][2]:.2f} s)  "
                  f"Metal {r['metal_bytes'] / 2**30:.1f} GiB  peak {r['peak_bytes'] / 2**30:.1f} GiB "
                  f"thermal {r['thermal']}  {same}", flush=True)
            if same == "DIFFERENT":
                at = next((j for j, (a, b) in enumerate(zip(r["out"], want["out"])) if a != b), None)
                print(f"      first different ID: {at}", flush=True)
    print("FAILED" if failed else "ok")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
