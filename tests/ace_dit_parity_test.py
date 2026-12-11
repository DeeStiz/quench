"""quench-dit against upstream's MLX DiT (CPU, BF16 and float32) on synthetic weights.

Usage:
    python tests/ace_dit_parity_test.py ORACLE_DIR BUILD_DIR --ref ~/Worktrees/ace-music-ref

ORACLE_DIR comes from tests/ace_dit_reference.py. Every GPU process runs through
tests/qwen35_gpu_guard.sh (one GPU test at a time, live server unchanged); exit 3/4/5 from
the guard stops the test.

Per case (first window; a continuation window with a 256-frame overlap, redo 16; a short
Euler window with APG guidance at scale 3):
  - text encoders: Quench vs float32, next to MLX BF16 vs float32;
  - teacher-forced forwards: Quench's conditional velocity at the float32 trajectory's own
    states and times, next to MLX BF16 at the same states (the per-forward gate);
  - the whole sampler (noise injected): the final latent vs float32, next to MLX BF16;
    the forward times must equal the oracle's exactly, and the locked overlap rows must
    equal the reference exactly.
Then: streaming mode over 400 codes must reproduce the single first window bit for bit in
the locked rows, and the continuation latent goes through build/quench-decode (synthetic
width-4 decoder) and is compared with upstream's MLX decoder on the same latent.

Errors are relative Frobenius norms ||x - f32|| / ||f32||. The gate is Quench <= MLX BF16
(aggregated over forwards / cases), the brief's "at least as close to the float32 oracle".
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "tests" / "qwen35_gpu_guard.sh"


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - b) / np.linalg.norm(b))


def guarded(cmd):
    run = subprocess.run(["sh", str(GUARD), *map(str, cmd)], capture_output=True, text=True)
    if run.returncode in (3, 4, 5):
        sys.exit(f"GPU guard refused or the live server changed (exit {run.returncode}): "
                 f"{run.stderr.strip()} -- stopping GPU work")
    if run.returncode:
        sys.exit(f"{cmd[0]} failed ({run.returncode}): {run.stderr.strip()}")
    return run.stderr.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("oracle")
    parser.add_argument("build")
    parser.add_argument("--ref", required=True)
    args = parser.parse_args()
    oracle, build = Path(args.oracle), Path(args.build)
    dit = build / "quench-dit"
    metallib = build / "stages.metallib"
    model = oracle / "model"
    cases = json.loads((oracle / "cases.json").read_text())
    failures = []
    report = {}
    text_q, text_m = [], []
    for name, case in cases.items():
        d = oracle / name
        q = d / "quench"
        (q / "trace").mkdir(parents=True, exist_ok=True)
        f32, bf = d / "f32", d / "bf16"
        cond = np.load(f32 / "uncond.npy") == 0
        np.save(q / "teacher_states.npy", np.load(f32 / "states.npy")[cond])
        np.save(q / "teacher_times.npy", np.load(f32 / "times.npy")[cond])
        guarded([dit, "--model", model, "--metallib", metallib, "--request", d / "request.json",
                 "--teacher", q / "teacher_states.npy", "--times", q / "teacher_times.npy",
                 "-o", q / "teacher_velocity.npy", "--text", q])
        log = guarded([dit, "--model", model, "--metallib", metallib, "--request", d / "request.json",
                       "-o", q / "latent.npy", "--trace", q / "trace"])
        r = {"log": log.splitlines()[-1]}
        for part in ("prompt", "lyric"):
            exact = np.load(f32 / f"{part}.npy")
            r[f"{part}_quench"] = rel(np.load(q / f"{part}.npy"), exact)
            r[f"{part}_mlx_bf16"] = rel(np.load(bf / f"{part}.npy"), exact)
            text_q.append(r[f"{part}_quench"])
            text_m.append(r[f"{part}_mlx_bf16"])
        exact = np.load(f32 / "velocity.npy")[cond]
        tq = [rel(v, e) for v, e in zip(np.load(q / "teacher_velocity.npy"), exact)]
        tm = [rel(v, e) for v, e in zip(np.load(bf / "teacher_velocity.npy"), exact)]
        r["teacher_quench_mean"], r["teacher_quench_max"] = float(np.mean(tq)), float(np.max(tq))
        r["teacher_mlx_bf16_mean"], r["teacher_mlx_bf16_max"] = float(np.mean(tm)), float(np.max(tm))
        latent = np.load(q / "latent.npy")
        exact = np.load(f32 / "latent.npy")
        r["latent_quench"] = rel(latent, exact)
        r["latent_mlx_bf16"] = rel(np.load(bf / "latent.npy"), exact)
        # The solver's forward times (conditional forwards) must be MLX's exactly.
        qt = np.load(q / "trace" / "times.npy")[np.load(q / "trace" / "uncond.npy") == 0]
        r["times_exact"] = bool(np.array_equal(qt, np.load(f32 / "times.npy")[cond]))
        request = json.loads((d / "request.json").read_text())
        reference = np.load(d / "reference.npy")
        locked = len(reference) - request["redo"]
        r["locked_exact"] = bool(np.array_equal(latent[:locked], reference[:locked]))
        r["finite"] = bool(np.isfinite(latent).all())
        report[name] = r
        print(f"{name}: text prompt {r['prompt_quench']:.4f} (MLX bf16 {r['prompt_mlx_bf16']:.4f}), "
              f"lyric {r['lyric_quench']:.4f} ({r['lyric_mlx_bf16']:.4f}); teacher-forced velocity "
              f"mean {r['teacher_quench_mean']:.4f} max {r['teacher_quench_max']:.4f} (MLX bf16 mean "
              f"{r['teacher_mlx_bf16_mean']:.4f} max {r['teacher_mlx_bf16_max']:.4f}); final latent "
              f"{r['latent_quench']:.4f} (MLX bf16 {r['latent_mlx_bf16']:.4f}); times exact "
              f"{r['times_exact']}, locked rows exact {r['locked_exact']}")
        if not (r["times_exact"] and r["locked_exact"] and r["finite"]):
            failures.append(f"{name}: times/locked/finite")
        if r["teacher_quench_mean"] > r["teacher_mlx_bf16_mean"]:
            failures.append(f"{name}: teacher-forced velocity error above MLX BF16's")
        if r["latent_quench"] > r["latent_mlx_bf16"]:
            failures.append(f"{name}: final latent error above MLX BF16's")
    report["text_mean"] = {"quench": float(np.mean(text_q)), "mlx_bf16": float(np.mean(text_m))}
    print(f"text encoders, mean over cases: Quench {np.mean(text_q):.4f}, MLX bf16 {np.mean(text_m):.4f}")
    if np.mean(text_q) > np.mean(text_m):
        failures.append("text encoders: mean error above MLX BF16's")

    # Streaming windows: 400 codes = the first window (256) and a final 0-400 window with
    # a 256-frame overlap (redo 16). The locked 240 rows are the first window's output.
    if "first" in cases:
        first = json.loads((oracle / "first" / "request.json").read_text())
        cont = json.loads((oracle / "continue" / "request.json").read_text()) if "continue" in cases else None
        if cont is not None:
            s = oracle / "stream"
            s.mkdir(exist_ok=True)
            req = dict(cont, stream=True, redo=16, noise=str(oracle / "first" / "noise.f32"))
            req.pop("reference")
            (s / "request.json").write_text(json.dumps(req))
            log = guarded([dit, "--model", model, "--metallib", metallib, "--request", s / "request.json",
                           "-o", s / "song.npy"])
            song = np.load(s / "song.npy")
            single = np.load(oracle / "first" / "quench" / "latent.npy")
            ok = song.shape == (400, 128) and np.array_equal(song[:240], single[:240]) and np.isfinite(song).all()
            report["stream"] = {"windows_log": log, "locked_rows_equal_first_window": bool(ok)}
            print(f"stream: {song.shape[0]} frames, rows 0-239 equal the single first window: {ok}")
            if not ok:
                failures.append("stream: locked rows differ from the first window")
        del first

    # Hand-off: the continuation latent through quench-decode and upstream's MLX decoder.
    if "continue" in cases:
        sys.path.insert(0, str(ROOT / "tests"))
        import audio_ace_reference as audio  # noqa: E402
        import mlx.core as mx  # noqa: E402

        mx.set_default_device(mx.cpu)
        from safetensors.numpy import save_file  # noqa: E402

        dec = oracle / "decoder"
        dec.mkdir(exist_ok=True)
        config = dict(latent_channels=128, fft_size=4096, hop_size=480, samples_per_latent=1920,
                      width=4, chunk_frames=128, chunk_overlap=32)
        (dec / "config.json").write_text(json.dumps(config))
        save_file(audio.synthetic_weights(4, seed=0), str(dec / "weights.safetensors"))
        latent_path = oracle / "continue" / "quench" / "latent.npy"
        wav = oracle / "continue" / "quench" / "latent.wav"
        guarded([build / "quench-decode", "--model", dec, "--metallib", metallib, "--latent", latent_path,
                 "-o", wav])
        rate, pcm = wavfile.read(str(wav))  # IEEE float32 stereo
        assert rate == 48000 and pcm.dtype == np.float32 and pcm.ndim == 2 and pcm.shape[1] == 2
        frames = len(pcm)
        upstream = np.array(audio.cpu_decoder(audio.load_upstream(args.ref), dec).decode(
            mx.array(np.load(latent_path)), start_sample=0))
        err = pcm.astype(np.float64) - upstream
        snr = 10 * np.log10(np.sum(upstream.astype(np.float64) ** 2) / max(np.sum(err ** 2), 1e-300))
        report["decode"] = {"samples": int(frames), "expected": 400 * 1920, "snr_db": float(snr)}
        print(f"decode: quench-dit latent -> quench-decode {frames} samples (expected {400 * 1920}), "
              f"SNR vs upstream MLX decoder {snr:.1f} dB")
        if frames != 400 * 1920 or snr < 100:
            failures.append("decode hand-off")
    (oracle / "parity.json").write_text(json.dumps(report, indent=1))
    if failures:
        sys.exit("DiT parity failures: " + "; ".join(failures))
    print("DiT parity: all gates pass")


if __name__ == "__main__":
    main()
