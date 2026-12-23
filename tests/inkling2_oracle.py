"""Inkling-2 logits and greedy IDs against mlx-vlm (a test oracle only).

  python tests/inkling2_oracle.py float32 MODEL DIR              # CPU, minutes
  python tests/inkling2_oracle.py float32-nvfp4 MODEL DIR        # CPU, minutes
  python tests/inkling2_oracle.py mlx MODEL DIR                  # GPU
  python tests/inkling2_oracle.py quench MODEL DIR CLI METALLIB  # GPU
  python tests/inkling2_oracle.py judge DIR

`make inkling2-float32` runs the first two and `make inkling2-oracle-test`, in an
exclusive window, the rest. DIR keeps the token IDs and each run's results, so
judge can be repeated without a GPU. Every run gets the same IDs, never text.

The prompts are a short chat, code past the 1,024-ID sliding window, and prose
past position 8,192, where global attention starts scaling with the logarithm
of the position. Each engine prefills a prompt, then takes the text's own next
IDs one at a time (teacher forcing), without drafts. It also continues freely
with its own greedy IDs.

judge applies tools/check_accuracy.py's rules. MLX with 1,024-ID chunks is the
reference. MLX with other chunk sizes, and with the last IDs in one pass
instead of one by one, shows how far rounding alone moves it. Quench passes
when its KL divergence, logit and layer errors stay within twice that, and its
greedy ID differs only where the reference's top two are closer than rounding
moves them. The same rules are then applied to the distance from a 32-bit run.

Those rules look at the worst position, where a few very large activations hide
small mistakes. MLX runs with one detail wrong (no logarithmic scaling, a
sliding window one ID short) pass them. So judge checks two more things: each
visit's median error, by the same factor of two, and how much of each mistake
is in Quench's output at the first visit the mistake changes (0 none, 1 all).

An NVFP4 cache rounds far more than BF16 does. That run is held to twice the
distance between the 32-bit runs with and without such a cache instead. judge
also prints where it fails the BF16 rules, which does not change the result.
One 32-bit run says little about the worst position, so the two short prompts
are repeated with the keys and values first rounded to BF16 at random.

float32 runs the reference's own code with 32-bit weights and values on the
CPU, because MLX's 32-bit results on the M5 GPU have been wrong before
(docs/lfm3.md). Two parts are replaced so that it finishes: attention takes its
queries in blocks, through the reference's own cache, and each expert's rows
share one matrix product. float32-nvfp4 also rounds the cached keys and values
to NVFP4 as src/nvfp4.h defines it: groups of 16 with a half-precision scale.
"""
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from check_accuracy import judge as verdict, noise_envelope  # noqa: E402

STEPS = 32  # teacher-forced positions: the prompt's last row, then one-row steps
FREE = 64   # greedy IDs each engine generates on its own
SLACK = 2.0
REPEATS = 4  # extra 32-bit NVFP4 runs of the two short prompts
WRONG = {"scaling": "no logarithmic scaling", "window": "a sliding window one ID short"}
CHAT = ("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        "<|message_user|><|content_text|>Why is the sky blue, and why are sunsets red?<|end_message|>")
REPLY = ("<|message_model|><|content_text|>Air molecules scatter short wavelengths far more than long "
         "ones, so blue light reaches your eyes from every direction. At sunset the light crosses much "
         "more air, most of the blue is scattered out of the beam, and the red is what is left.")


def load_cases(model, folder):
    """[(name, IDs, prompt length, MLX chunk sizes)], fixed by the first run in this folder."""
    saved = folder / "cases.json"
    if not saved.exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(f"{model}/tokenizer.json")

        def encode(text):
            return tok.encode(text, add_special_tokens=False).ids
        chat, reply = encode(CHAT), encode(REPLY)
        code = encode("".join((ROOT / "src" / name).read_text()
                              for name in ("scratch_pool.c", "graph_cache.c")))
        prose = encode((ROOT / "docs/archive/engine-audit.md").read_text())
        cases = [("chat", chat + reply, len(chat), [1024, 24, 16]),
                 ("code", code, 1300, [1024, 512, 256]),
                 ("prose", prose, 12000, [1024, 512, 2048])]
        cases = [(name, ids[:n + STEPS], n, chunks) for name, ids, n, chunks in cases]
        assert all(len(ids) == n + STEPS for _, ids, n, _ in cases), "a text is too short"
        folder.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(cases))
    return json.loads(saved.read_text())


def tap_visits(language, rows):
    """Record the last rows of every layer visit's output."""
    visits, layer = [], language.DecoderLayer.__call__

    def tapped(self, *args, **kwargs):
        y = layer(self, *args, **kwargs)
        visits.append(y[0, -rows():])
        return y
    language.DecoderLayer.__call__ = tapped
    return visits


def mlx(model, folder):
    import copy
    import mlx.core as mx
    from mlx_vlm.models.inkling2 import language
    from mlx_vlm.utils import load_model
    cases = load_cases(model, folder)
    net = load_model(Path(model)).language_model
    want = 1
    visits = tap_visits(language, lambda: want)

    def forward(ids, cache, rows):
        """The last rows' logits [rows, vocab] and visit outputs [rows, visits, hidden]."""
        nonlocal want
        want = max(rows, 1)
        visits.clear()
        h = net(mx.array(ids)[None], cache=cache, return_hidden=True, skip_logits=True).hidden_states[-1]
        if not rows:
            mx.eval([c.state for c in cache])
            return None
        logits = net._logits_from_norm(net.model.norm(h[:, -rows:]))[0]
        taps = mx.stack(visits, axis=1).astype(mx.float32)
        mx.eval(logits, taps, [c.state for c in cache])
        return np.array(logits), np.array(taps)

    def prefill(ids, chunk, cache, rows):
        out = None
        for at in range(0, len(ids), chunk):
            out = forward(ids[at:at + chunk], cache, rows if at + chunk >= len(ids) else 0)
        return out

    runs = {}

    def record(run, i, steps):
        run = runs.setdefault(run, {})
        run[f"logits{i}"] = np.concatenate([logits for logits, _ in steps])
        run[f"taps{i}"] = np.concatenate([taps for _, taps in steps])
        return run

    def follow(ids, n, cache):
        return [forward(ids[k:k + 1], cache, 1) for k in range(n, n + STEPS - 1)]

    for i, (name, ids, n, chunks) in enumerate(cases):
        for j, chunk in enumerate(chunks):
            cache = net.make_cache()
            first = prefill(ids[:n], chunk, cache, 1)
            free = copy.deepcopy(cache) if j != 1 else None
            run = record("mlx-base" if not j else f"mlx-alt{j}", i, [first, *follow(ids, n, cache)])
            print(f"{name}: {chunk}-ID chunks", flush=True)
            if free:
                row, out, margin = first[0][0], [], []
                while True:
                    top = np.partition(row, -2)[-2:]
                    out.append(int(row.argmax()))
                    margin.append(top[1] - top[0])
                    if len(out) == FREE:
                        break
                    row = forward(out[-1:], free, 1)[0][0]
                run[f"free{i}"], run[f"margin{i}"] = np.array(out), np.array(margin)
        cache = net.make_cache()
        prefill(ids[:n - 1], chunks[0], cache, 0)
        record("mlx-rows", i, [forward(ids[n - 1:n + STEPS - 1], cache, STEPS)])
        print(f"{name}: forced IDs in one pass", flush=True)

    # The long prompt again with one detail of the reference wrong.
    local = [layer.self_attn for layer in net.model.layers if layer.self_attn.is_sliding]
    scale, window = net.config.log_scaling_alpha, local[0].sliding
    for wrong in WRONG:
        net.config.log_scaling_alpha = 0. if wrong == "scaling" else scale
        for attention in local:
            attention.sliding = window - 1 if wrong == "window" else window
        cache = net.make_cache()
        record(f"wrong-{wrong}", i, [prefill(ids[:n], chunks[0], cache, 1), *follow(ids, n, cache)])
        print(f"{name}: wrong {wrong}", flush=True)
    for name, run in runs.items():
        np.savez(folder / f"{name}.npz", **run)


def quench(model, folder, cli, metallib):
    cases = load_cases(model, folder)
    for name, chunk, kv in (("quench-1024", 1024, "bf16"), ("quench-2048", 2048, "bf16"),
                            ("quench-nvfp4", 1024, "nvfp4")):
        run = {}
        with tempfile.TemporaryDirectory() as tmp:
            options = dict(model=model, metallib=metallib, capacity=16384, chunk=chunk, kv_cache=kv)
            requests = {"open": {"open": options}}
            for i, (_, ids, n, _) in enumerate(cases):
                forced = {"ids": ids[:n], "max_tokens": STEPS, "force": ids[n:]}
                requests[f"forced{i}"] = forced | {"taps": [0], "tap_steps": True, "dump": f"{tmp}/{i}"}
                requests[f"free{i}"] = {"ids": ids[:n], "max_tokens": FREE}
                if name == "quench-1024":  # the taps must not change the logits
                    requests[f"untapped{i}"] = forced | {"dump": f"{tmp}/untapped{i}"}
            requests["close"] = {"close": True}
            done = subprocess.run([cli], input="".join(json.dumps(x) + "\n" for x in requests.values()),
                                  text=True, capture_output=True)
            replies = [json.loads(x) for x in done.stdout.splitlines()]
            if done.returncode or len(replies) != len(requests) or any("error" in r for r in replies):
                sys.exit(f"{cli} failed: {done.stderr[-2000:]} {[r for r in replies if 'error' in r]}")
            replies = dict(zip(requests, replies))
            for i in range(len(cases)):
                (visits, hidden), = replies[f"forced{i}"]["tap_shapes"]
                run[f"logits{i}"] = np.fromfile(f"{tmp}/{i}.logits", np.uint16).reshape(STEPS, -1)
                run[f"taps{i}"] = np.fromfile(f"{tmp}/{i}.taps", np.uint16).reshape(STEPS, visits, hidden)
                run[f"free{i}"] = np.array(replies[f"free{i}"]["out"])
                if f"untapped{i}" in requests:
                    plain = np.fromfile(f"{tmp}/untapped{i}.logits", np.uint16)
                    assert np.array_equal(plain, run[f"logits{i}"].ravel()), "the taps changed the logits"
        np.savez(folder / f"{name}.npz", **run)
        print(f"{chunk}-ID chunks, {kv} KV", flush=True)


class Experts:
    """One layer's experts in FP32 from the packed checkpoint, one matrix product per expert."""
    FP4 = np.float32([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    BYTE = np.arange(256)
    PAIR = np.stack([FP4[BYTE & 15], FP4[BYTE >> 4]], -1).copy().view(np.complex64)[:, 0]  # one lookup, two values
    E4M3 = np.float32(np.where(BYTE >> 7, -1., 1.) * np.where(
        BYTE >> 3 & 15, (1 + (BYTE & 7) / 8) * 2. ** ((BYTE >> 3 & 15) - 7.), (BYTE & 7) / 8 * 2. ** -6))

    def __init__(self, switch, prefix, tensor, config, pool):
        self.switch, self.prefix, self.tensor, self.pool = switch, prefix, tensor, pool
        self.caps = config.mlp_gate_softcap, config.mlp_up_softcap
        self.checked = False

    def weight(self, part, e):
        name = f"{self.prefix}.{part}_proj"
        w = self.tensor(f"{name}.weight", e).view(np.uint8)
        s = self.tensor(f"{name}.scales", e)
        if self.switch[f"{part}_proj"].mode == "nvfp4":
            values, scale = self.PAIR.take(w).view(np.float32), self.E4M3[s] * self.tensor(f"{name}.weight_scale_2", e)
        else:
            values, scale = self.E4M3.take(w), np.ldexp(np.float32(1), s.astype(np.int32) - 127)
        values = values.reshape(*s.shape, -1)
        values *= scale[..., None]
        return values.reshape(len(s), -1)

    def __call__(self, x, indices):
        import mlx.core as mx
        rows, ids = np.array(x[0]), np.array(indices[0])
        out = np.empty((ids.size, rows.shape[1]), np.float32)
        gate_cap, up_cap = self.caps

        def expert(e):
            slots = np.flatnonzero(ids == e)
            if slots.size:
                h = rows[slots // ids.shape[1]]
                gate, up = h @ self.weight("gate", e).T, h @ self.weight("up", e).T
                mid = np.tanh(gate / gate_cap) * gate_cap / (1 + np.exp(-gate)) * np.tanh(up / up_cap) * up_cap
                out[slots] = mid @ self.weight("down", e).T
        list(self.pool.map(expert, range(self.switch.num_experts)))
        out = out.reshape(1, *ids.shape, -1)
        if not self.checked:  # one row through the reference's own packed multiply
            own = np.array(self.switch(x[:, :1], indices[:, :1]))
            assert np.allclose(own, out[:, :1], rtol=1e-3, atol=1e-4 * np.abs(own).max()), self.prefix
            self.checked = True
        return mx.array(out)


def round_nvfp4(x, bf16=False):
    """x as an NVFP4 cache returns it: groups of 16, each with an FP16 scale of its largest value / 6.

    With bf16, x is first rounded up or down to BF16's 8 bits at random."""
    import mlx.core as mx
    if bf16:
        unit = mx.power(2., mx.floor(mx.log2(mx.maximum(mx.abs(x), 1e-30))) - 7)
        x = mx.floor(x / unit + mx.random.uniform(shape=x.shape)) * unit
    groups = x.reshape(*x.shape[:-1], -1, 16)
    top = mx.abs(groups).max(-1, keepdims=True)
    size = mx.abs(groups) * mx.where(top > 0, 6 / mx.maximum(top, 1e-30), 0)
    levels = mx.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    code = sum((size >= t).astype(mx.int32) for t in (.25, .75, 1.25, 1.75, 2.5, 3.5, 5))
    scale = (top / 6).astype(mx.float16).astype(mx.float32)
    return (mx.where(groups < 0, -1., 1.) * levels[code] * scale).reshape(x.shape)


def float32(model, folder, nvfp4=False):
    from concurrent.futures import ThreadPoolExecutor
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map_with_path
    from mlx_vlm.models.inkling2 import language
    from mlx_vlm.utils import load_model
    from safetensors import safe_open
    mx.set_default_device(mx.cpu)
    mx.disable_compile()
    cases = load_cases(model, folder)
    net = load_model(Path(model), lazy=True).language_model

    def widen(_, m):
        """Affine weights in FP32: dequantized, or for the embedding when a row is read."""
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            m.scales, m.biases = m.scales.astype(mx.float32), m.biases.astype(mx.float32)
        if isinstance(m, nn.QuantizedLinear):
            y = nn.Linear(1, 1, bias=False)
            y.weight = mx.dequantize(m.weight, m.scales, m.biases, m.group_size, m.bits)
            return y
        return m
    net.update_modules(tree_map_with_path(widen, net.leaf_modules(), is_leaf=nn.Module.is_module))
    net.set_dtype(mx.float32)

    weight_map = json.loads((Path(model) / "model.safetensors.index.json").read_text())["weight_map"]
    files = {f: safe_open(f"{model}/{f}", "numpy") for f in set(weight_map.values())}

    def tensor(name, e):
        return files[weight_map[name]].get_slice(name)[e]
    pool = ThreadPoolExecutor(4)
    for i, layer in enumerate(net.model.layers):
        prefix = f"language_model.model.layers.{i}.mlp.switch_mlp"
        layer.mlp.switch_mlp = Experts(layer.mlp.switch_mlp, prefix, tensor, net.config, pool)
    attend = language.Attention.__call__

    def in_blocks(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
        inputs = [x, x if key_input is None else key_input, x if value_input is None else value_input]
        cache = language.AttentionSinkKVCache(self.sliding or None), language.ArraysCache(4)
        parts = []
        for at in range(0, x.shape[1], 256):
            parts.append(attend(self, *(v[:, at:at + 256] for v in inputs), cache=cache))
            mx.eval(parts[-1], cache[0].state, cache[1].state)
        return mx.concatenate(parts, axis=1)
    language.Attention.__call__ = in_blocks
    seed = 0
    if nvfp4:
        append = language.AttentionSinkKVCache.update_and_fetch
        language.AttentionSinkKVCache.update_and_fetch = (
            lambda self, k, v: append(self, round_nvfp4(k, seed > 0), round_nvfp4(v, seed > 0)))
    visits = tap_visits(language, lambda: STEPS)
    for seed in range(1 + REPEATS if nvfp4 else 1):
        mx.random.seed(seed)
        run = {}
        for i, (name, ids, _, _) in enumerate(cases[:2] if seed else cases):
            visits.clear()
            h = net.model(mx.array(ids[:-1])[None], skip_final_norm=True)
            logits = net._logits_from_norm(net.model.norm(h[:, -STEPS:]))[0]
            run[f"logits{i}"], run[f"taps{i}"] = np.array(logits), np.array(mx.stack(visits, axis=1))
            print(name, len(ids) - 1, f"IDs{f', repeat {seed}' if seed else ''}", flush=True)
        np.savez(folder / f"float32{'-nvfp4' if nvfp4 else ''}{f'-{seed}' if seed else ''}.npz", **run)


def as_float(a):
    return (a.astype(np.uint32) << 16).view(np.float32) if a.dtype == np.uint16 else a


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def measure(ref, run, i):
    """tools/check_accuracy.py's measures of a run's prompt i against a reference run."""
    a, b = as_float(ref[f"logits{i}"]), as_float(run[f"logits{i}"])
    p, q = log_softmax(a), log_softmax(b)
    kl = (np.exp(p) * (p - q)).sum(-1)
    top = np.partition(a, -2)[:, -2:]
    flips = np.flatnonzero(a.argmax(-1) != b.argmax(-1))
    u, v = (as_float(r[f"taps{i}"])[1:].astype(np.float64) for r in (ref, run))
    layers = np.linalg.norm(u - v, axis=-1) / np.linalg.norm(u, axis=-1)
    assert np.isfinite(b).all() and np.isfinite(layers).all(), "a run has non-finite values"
    return dict(positions=STEPS, generated=[STEPS, STEPS], max_kl=float(kl.max()), mean_kl=float(kl.mean()),
                max_logit_diff=float(np.abs(a - b).max()), max_layer_error=float(layers.max()),
                worst_visit=int(layers.max(0).argmax()), median_layer_errors=np.median(layers, 0).tolist(),
                greedy_flips=[dict(position=int(k), margin=float(top[k, 1] - top[k, 0])) for k in flips])


def show(name, m):
    flips = ", ".join(f"{f['margin']:.3f}" for f in m["greedy_flips"])
    print(f"  {name:<12} KL mean {m['mean_kl']:.2e} max {m['max_kl']:.2e}  logit {m['max_logit_diff']:.3f}  "
          f"layer {m['max_layer_error']:.3f} median {np.median(m['median_layer_errors']):.4f}  "
          f"greedy {STEPS - len(m['greedy_flips'])}"
          f"/{STEPS}{f' (margins {flips})' if flips else ''}")


def failures(m, noise):
    """check_accuracy.py's rules, and each visit's median error by the same factor."""
    floor = np.max([n["median_layer_errors"] for n in noise], 0)
    ratio = np.array(m["median_layer_errors"]) / np.maximum(floor, 1e-9)
    m["median_ratio"] = float(ratio.max())
    late = [f"median error at visit {ratio.argmax()} is {ratio.max():.2f} x noise"] if ratio.max() > SLACK else []
    return verdict(m, noise_envelope(noise), SLACK), late


def judge(folder):
    cases = json.loads((folder / "cases.json").read_text())
    runs = {p.stem: np.load(p) for p in sorted(folder.glob("*.npz"))}
    base = runs["mlx-base"]
    others = [r for r in runs if r.startswith("mlx-") and r != "mlx-base"]
    quench_runs = [r for r in runs if r.startswith("quench-")]
    exact = [r for r in quench_runs if r != "quench-nvfp4"]
    wrong_runs = [r for r in runs if r.startswith("wrong-")]
    assert len(others) >= 3 and exact, "run mlx and quench first"
    report, failed = {}, []
    for i, (name, ids, n, _) in enumerate(cases):
        # Against MLX, and against the 32-bit run when there is one.
        for truth, noise in (("mlx-base", others), ("float32", ["mlx-base", *others])):
            if truth not in runs:
                continue
            print(f"{name} ({n} IDs) against {truth}")
            measures = {r: measure(runs[truth], runs[r], i) for r in noise + quench_runs + wrong_runs
                        if f"logits{i}" in runs[r]}
            for r, m in measures.items():
                show(r, m)
                if r in noise:
                    continue
                worst, typical = failures(m, [measures[k] for k in noise])
                m["failures"] = worst + typical
                if r in exact:
                    print(f"  {'':<12} median error at most {m['median_ratio']:.2f} x noise at any visit")
                    failed += [f"{name}, {r} against {truth}: {f}" for f in m["failures"]]
                elif r in wrong_runs:
                    print(f"  {'':<12} {WRONG[r[6:]]}: {'; '.join(m['failures']) or 'not caught by these rules'}")
                else:
                    print(f"  {'':<12} by the BF16 rules: {'; '.join(m['failures']) or 'passes'}")
            coarse = [r for r in runs if r.startswith("float32-nvfp4") and f"logits{i}" in runs[r]]
            if truth == "float32" and coarse and "quench-nvfp4" in runs:
                for r in coarse:
                    measures[r] = measure(runs[truth], runs[r], i)
                    show(r[8:], measures[r])
                ours = measures["quench-nvfp4"]
                ours["nvfp4_failures"] = sum(failures(ours, [measures[r] for r in coarse]), [])
                print(f"  {'quench-nvfp4':<12} median error at most {ours['median_ratio']:.2f} x theirs at any visit")
                failed += [f"{name}, quench-nvfp4 against 32-bit with an NVFP4 cache: {f}"
                           for f in ours["nvfp4_failures"]]
            report[f"{name} {truth}"] = measures
        free = {}
        for r in ["mlx-alt2", *quench_runs]:
            differs = np.flatnonzero(runs[r][f"free{i}"] != base[f"free{i}"])
            free[r] = None if not differs.size else dict(
                position=int(differs[0]), margin=float(base[f"margin{i}"][differs[0]]))
            print(f"  {FREE} greedy IDs, {r}: " + ("all equal" if not differs.size else
                  f"equal up to {differs[0]}, where MLX's top two are {free[r]['margin']:.3f} apart"))
        report[f"{name} greedy"] = free
    # The share of each mistake in a run's distance from 32-bit, along the change it made in MLX.
    if "float32" in runs:
        def taps(r):
            return as_float(runs[r][f"taps{i}"]).astype(np.float64)
        for w in wrong_runs:
            change = taps(w) - taps("mlx-base")
            v = int(np.flatnonzero(np.abs(change).max((0, 2)))[0])
            d = change[:, v]
            share = {r: float(((taps(r) - taps("float32"))[:, v] * d).sum() / (d * d).sum())
                     for r in [w, "mlx-base", *others, *exact]}
            print(f"{WRONG[w[6:]]}, share at visit {v}: " + ", ".join(f"{r} {x:.2f}" for r, x in share.items()))
            report[f"{w} share"] = dict(visit=v, share=share)
            failed += [f"{r} has {x:.2f} of {WRONG[w[6:]]}" for r, x in share.items() if (abs(x) > .5) != (r == w)]
    if not {"float32", "float32-nvfp4"} <= runs.keys():
        print("The 32-bit runs are missing, so nothing was compared with them and the NVFP4 cache was not judged.")
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    print("\n".join(["FAILED", *failed]) if failed else "passed")
    return bool(failed)


if __name__ == "__main__":
    commands = {"float32": (float32, 2), "float32-nvfp4": (partial(float32, nvfp4=True), 2),
                "mlx": (mlx, 2), "quench": (quench, 4), "judge": (judge, 1)}
    command, count = commands.get(sys.argv[1] if len(sys.argv) > 1 else "", (None, 0))
    if not command or len(sys.argv) != 2 + count:
        sys.exit(__doc__)
    args = sys.argv[2:]
    at = 0 if command is judge else 1
    args[at] = Path(args[at])
    sys.exit(command(*args))
