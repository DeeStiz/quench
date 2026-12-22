"""Whole-model parity of the Qwen3.5 adapter on the tiny synthetic checkpoints.

Usage:
  python tests/qwen35_parity_test.py run MODEL_ROOT BUILD_DIR OUT_DIR [--ace-heads JSON]
      (GPU: run it through tests/qwen35_gpu_guard.sh)
  python tests/qwen35_parity_test.py check MODEL_ROOT OUT_DIR [--ace-ref PATH]
      (CPU)

MODEL_ROOT comes from tests/qwen35_reference.py (plain/, loop/, ace/, reference.json);
--ace-heads is build/ace_head_cli's output for the ACE stages. `run` drives
BUILD_DIR/qwen35_cli and BUILD_DIR/quench-generate (one short process per
configuration) and stores Quench's IDs, logits and taps in OUT_DIR; `check` measures
them against CPU oracles (tests/qwen35_oracle.py) and prints one JSON line per check.

Why a float32 oracle: Quench and the MLX BF16 reference are two BF16 implementations,
each a few percent (relative max logit error) away from exact arithmetic on the same
BF16 weights; on this random tiny model many steps have top-2 gaps inside that error,
so exact greedy-ID equality with the BF16 reference is not a meaningful gate. Every
numeric gate is therefore taken on Quench's own trajectory against the upstream model
in float32 (teacher-forced recomputation of each context), with MLX BF16's own
distance from float32 on the same contexts as the yardstick:

  logits   per configuration, Quench's median and largest relative error
           (max |Q - E| / max |E|) at most LOGIT_MEDIAN / LOGIT_MAX times MLX BF16's;
  greedy   every step's ID within tau of the float32 optimum:
           E[id] >= max E - tau, tau = 2 * max |B - E| at that step (a BF16
           implementation with MLX's error there could rank those two either way);
           where the float32 top-2 gap is itself within tau (ambiguous_steps, about
           half the looped steps here) this accepts either ID, so there only the
           logit gate constrains Quench;
  taps     each logical layer's prefill rows, and its row of a decode step, within
           TAP_RATIO times MLX BF16's error.

Routes (--route, set for the engine through QUENCH_QWEN35_PREFILL): `rows` keeps
prefill on the row kernels, whose bits do not depend on the chunk, and must pass
everything here. `matrix` sends chunks of 16 rows or more through the matrix
units, whose rounding depends on the chunk, so its Quench-against-Quench bit
comparisons are reported and not gated; the float32 gates apply to it unchanged.
Decode steps have their own kernels (src/qwen35_step.metal) on both routes, except
in ACE loops, which keep the row kernels.

Exact (Quench against Quench, no tolerance; gated on the rows route):
  chunking   prefill as one chunk, token at a time and in split chunks give the same IDs
             and bit-identical logits;
  heads      restricted runs (tiny model block / allow lists at depth 2; the ACE
             plan, abc and music heads from src/ace_head.c at the real 280,845-ID
             vocabulary): every ID allowed, the restricted step's logits (allowed
             entries) bit-identical to an unrestricted forward over the same context,
             and the ID the masked argmax of those logits (ties to the lowest ID);
             each stage's restriction
             must change at least one choice. Near-optimality as `greedy` with the
             masked float32 oracle;
  taps       rows after a split prefill equal the same rows of the one-chunk prefill;
             in ACE loops a decode step's tap equals the last row of the prefill that
             ends there;
             the last layer's tap, final-normed and projected on the CPU, reproduces the
             logits within BF16 rounding (HEAD_TOL);
  generate   quench-generate's IDs equal qwen35_cli's.
Controls (must be rejected, so the gates can fail): loop depth 1's logits, IDs and
taps measured against the depth-2 oracle on the same contexts.
Informational: IDs equal to the BF16 reference run, float32-argmax agreement counts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

LOGIT_MEDIAN, LOGIT_MAX, TAP_RATIO, HEAD_TOL = 1.25, 1.5, 1.5, 0.02
MODES = (("one_chunk", 64, []), ("token", 1, []), ("split", 4, [3]))


def configs(root):
    return [("plain", root / "plain", None)] + [(f"loop{d}", root / "loop", d) for d in (1, 2, 3)]


def as_float(u):
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def last_chunk(count, chunk, splits):
    """Rows of the last prefill chunk (the adapter's chunking with forced splits)."""
    i = rows = 0
    while i < count:
        end = min(i + chunk, count)
        for s in splits:
            if i < s < end:
                end = s
        rows, i = end - i, end
    return rows


def layer_groups(layers, size=8):
    return [list(range(layers))[i:i + size] for i in range(0, layers, size)]


class Cli:
    def __init__(self, build, model, chunk, depth=None):
        self.p = subprocess.Popen([str(build / "qwen35_cli")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        opened = self.send({"open": {"model": str(model), "metallib": str(build / "stages.metallib"),
                                     "capacity": 64, "chunk": chunk,
                                     **({"loop_depth": depth} if depth else {})}})
        assert opened.get("opened"), opened
        self.layers = opened["logical_layers"]

    def send(self, command):
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()
        reply = json.loads(self.p.stdout.readline())
        assert "error" not in reply, (command, reply)
        return reply

    def close(self):
        self.send({"close": True})
        self.p.stdin.close()
        self.p.wait(timeout=60)


# ---- run (GPU) ---------------------------------------------------------------------

def run(args):
    root, build, out = Path(args.model), Path(args.build), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((root / "reference.json").read_text())
    prompts, tokens = ref["prompts"], ref["tokens"]
    got = {"runs": {}, "taps": {}, "heads": {}, "generate": {}}

    def greedy(cli, name, prompt, head=None, splits=()):
        r = cli.send({"ids": prompt, "max_tokens": tokens, "splits": list(splits),
                      "head": head or {}, "dump": str(out / name)})
        return r["out"]

    def forced(cli, name, prompt, ids):
        """Unrestricted one-step forwards over prompt + ids[:k] (logits in name.k)."""
        for k in range(len(ids)):
            cli.send({"ids": prompt + ids[:k], "max_tokens": 1, "head": {},
                      "dump": str(out / f"{name}.{k}")})

    def taps(cli, name, prompt, max_tokens=1, splits=()):
        shapes = []
        for g, group in enumerate(layer_groups(cli.layers)):
            r = cli.send({"ids": prompt, "max_tokens": max_tokens, "splits": list(splits),
                          "taps": group, "dump": str(out / f"{name}.g{g}")})
            shapes.append({"layers": group, "shapes": r["tap_shapes"], "out": r["out"]})
        return shapes

    for name, model, depth in configs(root):
        runs = {}
        for mode, chunk, splits in MODES:
            cli = Cli(build, model, chunk, depth)
            assert cli.layers == (6 if depth is None else 4 + 2 * depth), cli.layers
            runs[mode] = [greedy(cli, f"{name}.{mode}.p{i}", p, splits=splits)
                          for i, p in enumerate(prompts)]
            tp = prompts[2]
            if mode == "one_chunk":
                got["taps"][name] = {"layers": cli.layers, "prefill": taps(cli, f"{name}.tap", tp)}
                step = taps(cli, f"{name}.tapstep", tp, max_tokens=2)
                got["taps"][name]["step"] = step
                first = step[0]["out"][0]
                got["taps"][name]["step_prefill"] = taps(cli, f"{name}.tapstepref", tp + [first])
            elif mode == "split":
                got["taps"][name]["split"] = taps(cli, f"{name}.tapsplit", tp, splits=splits)
            cli.close()
        got["runs"][name] = runs

    # Restricted heads on the tiny model (depth 2): the reference's block and allow lists.
    cli = Cli(build, root / "loop", 64, 2)
    for kind, head in (("block", {"block": [ref["block"]["range"]]}),
                       ("allow", {"allow": ref["allow"]["ranges"]})):
        ids = greedy(cli, f"head.{kind}", ref["prompts"][1], head=head)
        forced(cli, f"head.{kind}.forced", ref["prompts"][1], ids)
        got["heads"][kind] = {"head": head, "prompt": ref["prompts"][1], "ids": ids,
                              "model": "loop", "depth": 2, "vocab": ref["vocab"]}
    cli.close()

    # ACE stage heads at the real vocabulary (depth 2, the sidecar's default).
    if args.ace_heads and ref.get("ace"):
        stages = json.loads(Path(args.ace_heads).read_text())["stages"]
        cli = Cli(build, root / "ace", 64, 2)
        for stage, spec in stages.items():
            head = {"allow": spec["allow"], "block": spec["block"]}
            for i, prompt in enumerate(ref["ace"]["prompts"]):
                key = f"ace.{stage}.p{i}"
                ids = greedy(cli, key, prompt, head=head)
                forced(cli, f"{key}.forced", prompt, ids)
                got["heads"][key] = {"head": head, "prompt": prompt, "ids": ids, "model": "ace",
                                     "depth": 2, "vocab": ref["ace"]["vocab"], "stage": stage}
        cli.close()

    for name, model, extra in (("plain", root / "plain", []), ("loop2", root / "loop", []),
                               ("loop3", root / "loop", ["--loop-depth", "3"])):
        got["generate"][name] = []
        for prompt in prompts:
            r = subprocess.run([str(build / "quench-generate"), str(model), "--ids",
                                *map(str, prompt), "--tokens", str(tokens), *extra],
                               capture_output=True, text=True, timeout=120)
            got["generate"][name].append(json.loads(r.stdout)["generated_ids"]
                                         if r.returncode == 0 else {"error": r.stderr})
    (out / "quench.json").write_text(json.dumps(got))
    print(json.dumps({"stored": str(out / "quench.json")}))
    return 0


# ---- check (CPU) -------------------------------------------------------------------

def logits_file(out, name, vocab):
    return as_float(np.fromfile(out / f"{name}.logits", dtype=np.uint16).reshape(-1, vocab))


def logits_bits(out, name, vocab):
    return np.fromfile(out / f"{name}.logits", dtype=np.uint16).reshape(-1, vocab)


def tap_rows(out, name, groups):
    """{layer: [rows, width] uint16} from the dumps of taps()."""
    rows = {}
    for g, group in enumerate(groups):
        data = np.fromfile(out / f"{name}.g{g}.taps", dtype=np.uint16)
        at = 0
        for layer, (r, w) in zip(group["layers"], group["shapes"]):
            rows[layer] = data[at:at + r * w].reshape(r, w)
            at += r * w
    return rows


def mask_of(head, vocab):
    allowed = np.zeros(vocab, bool) if head.get("allow") else np.ones(vocab, bool)
    for a, b in head.get("allow") or []:
        allowed[a:b + 1] = True
    for a, b in head.get("block") or []:
        allowed[a:b + 1] = False
    return allowed


def step_stats(q, e, b, chosen, allowed=None):
    """Relative errors of Quench (q) and MLX BF16 (b) against float32 (e), and whether
    chosen is within tau of the float32 optimum (over allowed entries)."""
    if allowed is not None:
        q, e, b = q[allowed], e[allowed], b[allowed]
        chosen = int(np.flatnonzero(allowed).searchsorted(chosen))
    scale = float(np.abs(e).max())
    err_b = float(np.abs(b - e).max())
    tau = 2.0 * err_b
    gap = float(e.max() - e[chosen])
    top2 = np.sort(e)[-2:] if e.size > 1 else np.array([0.0, np.inf])
    return {"err_q": float(np.abs(q - e).max()) / scale, "err_b": err_b / scale,
            "near": gap <= tau, "gap": gap, "tau": tau,
            "ambiguous": bool(top2[1] - top2[0] <= tau),
            "f32_top": int(np.argmax(e)) == chosen, "b_f32_top": int(np.argmax(b)) == int(np.argmax(e))}


def check(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qwen35_oracle import Oracle  # CPU MLX; imported here so `run` needs no MLX

    root, out = Path(args.model), Path(args.out)
    ref = json.loads((root / "reference.json").read_text())
    got = json.loads((out / "quench.json").read_text())
    prompts, vocab, hidden = ref["prompts"], ref["vocab"], ref["hidden"]
    failures, report = [], []

    def record(entry, ok, exact=False):
        if exact and args.route == "matrix":
            entry["informational"], entry["bit_equal"], ok = True, bool(ok), True
        entry["pass"] = bool(ok)
        report.append(entry)
        print(json.dumps(entry), flush=True)
        if not ok:
            failures.append(entry["check"])

    oracles = {}

    def oracle(model, depth, f32):
        key = (str(model), depth, f32)
        if key not in oracles:
            oracles[key] = Oracle(model, depth, f32=f32, ace_ref=args.ace_ref)
        return oracles[key]

    summary = {}
    for name, model, depth in configs(root):
        f32, b16 = oracle(model, depth, True), oracle(model, depth, False)
        runs = got["runs"][name]
        steps = []
        for i, prompt in enumerate(prompts):
            ids = runs["one_chunk"][i]
            Q = logits_file(out, f"{name}.one_chunk.p{i}", vocab)
            far = []
            for k in range(len(ids)):
                ctx = prompt + ids[:k]
                s = step_stats(Q[k], f32.logits(ctx), b16.logits(ctx), ids[k])
                steps.append(s)
                if not s["near"]:
                    far.append({"step": k, "id": ids[k], "gap": s["gap"], "tau": s["tau"]})
            bf_ref = ref["runs"][name][i]["ids"]
            record({"check": f"{name}.greedy.prompt{i}", "ids": ids, "far_from_f32": far,
                    "ids_equal_bf16_reference": ids == bf_ref,
                    "first_difference_bf16_reference": next(
                        (k for k, (a, b) in enumerate(zip(ids, bf_ref)) if a != b), None)},
                   not far)
            for mode in ("token", "split"):
                same_ids = runs[mode][i] == ids
                same = same_ids and np.array_equal(
                    logits_bits(out, f"{name}.{mode}.p{i}", vocab),
                    logits_bits(out, f"{name}.one_chunk.p{i}", vocab))
                record({"check": f"{name}.chunking.{mode}.prompt{i}", "bit_identical": same}, same,
                       exact=True)
        eq, eb = [s["err_q"] for s in steps], [s["err_b"] for s in steps]
        stats = {"median_q": float(np.median(eq)), "median_b": float(np.median(eb)),
                 "max_q": max(eq), "max_b": max(eb),
                 "f32_top_q": sum(s["f32_top"] for s in steps),
                 "f32_top_b": sum(s["b_f32_top"] for s in steps), "steps": len(steps),
                 # Steps whose float32 top-2 gap is within tau: there the greedy gate
                 # accepts either ID and only the logit gate constrains Quench.
                 "ambiguous_steps": sum(s["ambiguous"] for s in steps)}
        summary[name] = stats
        record({"check": f"{name}.logits_vs_f32", **stats},
               stats["median_q"] <= LOGIT_MEDIAN * stats["median_b"]
               and stats["max_q"] <= LOGIT_MAX * stats["max_b"])

        # Taps.
        t = got["taps"][name]
        layers = list(range(t["layers"]))
        tp = prompts[2]
        pre = tap_rows(out, f"{name}.tap", t["prefill"])
        exact, approx = f32.hidden(tp, layers), b16.hidden(tp, layers)
        for layer in layers:
            q = as_float(pre[layer])
            e, b = exact[layer], approx[layer]
            scale = float(np.abs(e).max())
            eq_, eb_ = float(np.abs(q - e).max()) / scale, float(np.abs(b - e).max()) / scale
            record({"check": f"{name}.taps.layer{layer}", "rows": q.shape[0], "err_q": eq_,
                    "err_b": eb_}, q.shape == e.shape and eq_ <= TAP_RATIO * eb_)
        split = tap_rows(out, f"{name}.tapsplit", t["split"])
        rows = last_chunk(len(tp), MODES[2][1], MODES[2][2])
        ok = all(split[layer].shape[0] == rows and
                 np.array_equal(split[layer], pre[layer][-rows:]) for layer in layers)
        record({"check": f"{name}.taps.split_rows_bit_identical",
                "rows": int(split[layers[0]].shape[0])}, ok, exact=True)
        step = tap_rows(out, f"{name}.tapstep", t["step"])
        if depth is None:
            ctx = tp + t["step"][0]["out"][:1]
            exact, approx = f32.hidden(ctx, layers), b16.hidden(ctx, layers)
            for layer in layers:
                q, e, b = as_float(step[layer]), exact[layer], approx[layer]
                scale = float(np.abs(e).max())
                eq_, eb_ = float(np.abs(q - e[-1:]).max()) / scale, float(np.abs(b - e).max()) / scale
                record({"check": f"{name}.taps.decode_step.layer{layer}", "err_q": eq_, "err_b": eb_},
                       q.shape == e[-1:].shape and eq_ <= TAP_RATIO * eb_)
        else:
            step_ref = tap_rows(out, f"{name}.tapstepref", t["step_prefill"])
            ok = all(step[layer].shape[0] == 1 and np.array_equal(step[layer][0], step_ref[layer][-1])
                     for layer in layers)
            record({"check": f"{name}.taps.decode_step_bit_identical"}, ok, exact=True)
        # The last layer's tap through the final norm and the tied head (CPU, float64 on
        # the BF16 values) against Quench's logits for that prefill.
        x = as_float(pre[layers[-1]][-1]).astype(np.float64)
        w = np.array(f32.tower.norm.weight).astype(np.float64)  # sanitized: 1 + w
        table = np.array(f32.tower.embed_tokens.weight).astype(np.float64)
        logits_cpu = table @ (x / np.sqrt(np.mean(x * x) + 1e-6) * w)
        Q0 = logits_file(out, f"{name}.one_chunk.p2", vocab)[0].astype(np.float64)
        rel = float(np.abs(logits_cpu - Q0).max() / np.abs(logits_cpu).max())
        record({"check": f"{name}.taps.last_layer_to_logits", "rel_err": rel}, rel <= HEAD_TOL)

    # Controls: depth 1's Quench outputs against the depth-2 oracle.
    f32, b16 = oracle(root / "loop", 2, True), oracle(root / "loop", 2, False)
    steps = []
    for i, prompt in enumerate(prompts):
        ids = got["runs"]["loop1"]["one_chunk"][i]
        Q = logits_file(out, f"loop1.one_chunk.p{i}", vocab)
        for k in range(len(ids)):
            ctx = prompt + ids[:k]
            steps.append(step_stats(Q[k], f32.logits(ctx), b16.logits(ctx), ids[k]))
    eq, eb = [s["err_q"] for s in steps], [s["err_b"] for s in steps]
    accepted = (np.median(eq) <= LOGIT_MEDIAN * np.median(eb) and max(eq) <= LOGIT_MAX * max(eb))
    far = sum(not s["near"] for s in steps)
    record({"check": "control.depth_swap.logits", "median_q": float(np.median(eq)),
            "median_b": float(np.median(eb)), "steps_far_from_f32": far, "rejected": not accepted},
           not accepted and far > 0)
    pre = tap_rows(out, "loop1.tap", got["taps"]["loop1"]["prefill"])
    exact, approx = f32.hidden(prompts[2], [5]), b16.hidden(prompts[2], [5])
    scale = float(np.abs(exact[5]).max())
    eq_ = float(np.abs(as_float(pre[5]) - exact[5]).max()) / scale
    eb_ = float(np.abs(approx[5] - exact[5]).max()) / scale
    record({"check": "control.depth_swap.taps.layer5", "err_q": eq_, "err_b": eb_,
            "rejected": eq_ > TAP_RATIO * eb_}, eq_ > TAP_RATIO * eb_)

    # Restricted heads.
    for key, h in got["heads"].items():
        model = root / h["model"]
        V = h["vocab"]
        f32, b16 = oracle(model, h["depth"], True), oracle(model, h["depth"], False)
        allowed = mask_of(h["head"], V)
        ids, prompt = h["ids"], h["prompt"]
        R = logits_bits(out, f"head.{key}" if key in ("block", "allow") else key, V)
        allowed_ids = all(allowed[i] for i in ids)
        plumb, changed, far, ties = [], 0, [], 0
        for k in range(len(ids)):
            U = logits_bits(out, (f"head.{key}" if key in ("block", "allow") else key)
                            + f".forced.{k}", V)[0]
            same = np.array_equal(R[k][allowed], U[allowed])
            uf = as_float(U)
            masked = np.where(allowed, uf, -np.inf)
            # The kernel's argmax: largest allowed logit, ties to the lowest ID.
            pick_ok = int(np.argmax(masked)) == ids[k]
            ties += int((masked == masked.max()).sum() > 1)
            if not (same and pick_ok):
                plumb.append({"step": k, "logits_equal": bool(same), "pick_is_masked_argmax": pick_ok})
            changed += int(not allowed[int(np.argmax(uf))])
            ctx = prompt + ids[:k]
            s = step_stats(uf, f32.logits(ctx), b16.logits(ctx), ids[k], allowed)
            if not s["near"]:
                far.append({"step": k, "id": ids[k], "gap": s["gap"], "tau": s["tau"]})
        entry = {"check": f"heads.{key}", "ids": ids, "all_allowed": allowed_ids,
                 "plumbing_mismatches": plumb, "far_from_f32": far,
                 "steps_restriction_changed": changed, "argmax_ties": ties}
        record(entry, allowed_ids and not far)
        record({"check": f"heads.{key}.plumbing"}, not plumb, exact=True)
    for stage in ("plan", "abc", "music"):
        keys = [k for k, h in got["heads"].items() if h.get("stage") == stage]
        if keys:
            n = sum(next(r for r in report if r["check"] == f"heads.{k}")["steps_restriction_changed"]
                    for k in keys)
            record({"check": f"heads.ace.{stage}.exercised", "steps_restriction_changed": n}, n > 0)

    for name, outs in got["generate"].items():
        for i, ids in enumerate(outs):
            ok = ids == got["runs"][name]["one_chunk"][i]
            record({"check": f"quench-generate.{name}.prompt{i}", "ids_equal_qwen35_cli": ok}, ok)

    for name, s in summary.items():
        print(f"{name}: rel max logit err vs f32 over {s['steps']} steps: MLX-bf16 median "
              f"{s['median_b']:.4f} max {s['max_b']:.4f} | Quench median {s['median_q']:.4f} "
              f"max {s['max_q']:.4f}; f32 argmax kept: MLX-bf16 {s['f32_top_b']}, "
              f"Quench {s['f32_top_q']}; top-2 within tau {s['ambiguous_steps']}", file=sys.stderr)
    print(json.dumps({"checks": len(report), "failures": failures}))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("build")
    r.add_argument("out")
    r.add_argument("--ace-heads")
    c = sub.add_parser("check")
    c.add_argument("model")
    c.add_argument("out")
    c.add_argument("--ace-ref", default=os.environ.get("ACE_REF", str(Path.home() / "Worktrees/ace-music-ref")))
    for command in (r, c):
        command.add_argument("--route", choices=("rows", "matrix"), default="rows")
    args = parser.parse_args()
    os.environ["QUENCH_QWEN35_PREFILL"] = args.route
    return run(args) if args.command == "run" else check(args)


if __name__ == "__main__":
    raise SystemExit(main())
