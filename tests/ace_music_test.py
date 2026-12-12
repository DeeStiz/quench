"""build/quench-music against upstream ACE-Music and Quench's standalone tools.

Usage:
    python tests/ace_music_test.py dry BUILD_DIR WORK_DIR [--ace-model ~/models/ACE-Music-V1-Flash]
    python tests/ace_music_test.py gpu BUILD_DIR WORK_DIR [--ace-model ...] [--ref ~/Worktrees/ace-music-ref]

dry (CPU, no Metal; the checkpoint's config and tokenizer files only): quench-music --dry-run on
captions, lyrics and plans (including plans whose duration upstream rewrites) must give upstream's
LM prompt IDs (contract.prepare_user_prompt / build_chat_prompt + the LM tokenizer), the music
prefix IDs (chat + plan + "\\n\\n"), the DiT duration, the caption and lyric texts
(conditions.format_condition) and their DiT tokenizer IDs (truncated to 512 / 2048), and the
music-code budget.

gpu (tiny random fixtures with the real vocabularies, every GPU process under
tests/qwen35_gpu_guard.sh; exit 3/4/5 from the guard stops the test):
  - plan stage: the IDs quench-music's plan stage writes (greedy, a random model never closes the
    plan, so quench-music exits 6 after one attempt) equal build/qwen35_cli's greedy IDs for the
    same prompt and the plan head;
  - music stage (given plan, greedy): the music IDs equal qwen35_cli's under the music head, every
    ID a code or a final stop;
  - DiT: the song latent equals quench-dit's streaming run on the same codes, caption and lyric
    IDs and noise, bit for bit (the LM shares the session);
  - windows and audio: the windows are upstream Timeline's; the WAV equals upstream's MLX decoder
    (CPU, float32) on each dumped window latent pushed through upstream Timeline.accept/finish,
    SNR >= 100 dB;
  - --codes: the same plan and codes without the LM give the same WAV bit for bit;
  - sampling: a sampled run is reproducible for its seed, differs for another seed, and keeps
    every ID inside its stage head.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
GUARD = TESTS / "qwen35_gpu_guard.sh"
sys.path.insert(0, str(TESTS))
from ace_ref import upstream  # noqa: E402

CASES = [
    dict(caption="An upbeat synth-pop track with bright pads", lyrics="[Verse]\nHello world\n[Chorus]\nla la la",
         plan="<think>\nbpm: 120\ncaption: Bright synth-pop with a driving kick\nduration: 180\nkeyscale: C major\n"
              "language: en\ntimesignature: 4\n</think>"),
    dict(caption="  Lo-fi beat  ", lyrics="",
         plan="<think>\nbpm: 84\ncaption: Dusty lo-fi hip hop,\n  mellow Rhodes chords\nduration: 12\n"
              "keyscale: A minor\ntimesignature: 4\n</think>"),
    dict(caption="Chanson française", lyrics="[Couplet]\nBonjour le monde\r\nau revoir",
         plan="<think>\nbpm: 96.5\ncaption: none\nduration: 900\nkeyscale: B♭ major\nlanguage: fr, en\n"
              "timesignature: 3/4\n</think>", max_duration=240),
    dict(caption="Ambient", lyrics="[Instrumental]",
         plan="<think>\ncaption: Slow ambient drone\nduration: 45\n</think> trailing text", max_duration=30),
    dict(caption="J-pop ballad", lyrics="[Verse]\n\u3053\u3093\u306b\u3061\u306f\n\u4e16\u754c",
         plan="<think>\nbpm: 70\ncaption: 'Gentle J-pop ballad: piano and strings'\nduration: '200'\n"
              "keyscale: E major\nlanguage: unknown\ntimesignature: 4\n</think>"),
    dict(caption="x" * 5000, lyrics="[Verse]\n" + "la " * 3000,
         plan="<think>\nbpm: 128\ncaption: Long\nduration: 60\nlanguage: en\n</think>"),
]


def guarded(cmd, ok=(0,)):
    run = subprocess.run(["sh", str(GUARD), *map(str, cmd)], capture_output=True, text=True)
    if run.returncode in (3, 4, 5):
        sys.exit(f"GPU guard refused or isolation was lost (exit {run.returncode}): "
                 f"{run.stderr.strip()} -- stopping GPU work")
    if run.returncode not in ok:
        sys.exit(f"{Path(str(cmd[0])).name} failed ({run.returncode}): {run.stderr.strip()[-2000:]}")
    return run


def expected(case, lm_tok, dit_tok, contract, conditions, maximum):
    caption, lyrics = case["caption"].strip(), case["lyrics"].strip()
    user = contract.prepare_user_prompt(case["caption"], case["lyrics"])
    chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
    plan, complete = contract.extract_cot(case["plan"])
    assert complete
    meta = contract.parse_cot_metadata(plan)
    _, duration = contract.automatic_code_generation_budget(meta, units_per_second=1)
    duration = min(duration, maximum)
    if duration != contract.inferred_duration_seconds(meta, units_per_second=1):
        plan = contract.replace_cot_duration(plan, duration, units_per_second=1)
        meta = contract.parse_cot_metadata(plan)
    cond = conditions.Condition(caption=meta.get("caption") or caption, lyrics=lyrics, duration_seconds=duration,
                                bpm=meta.get("bpm"), timesignature=meta.get("timesignature"),
                                keyscale=meta.get("keyscale"), vocal_language=meta.get("language"))
    import re
    words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
    first = str(cond.vocal_language or "").split(",")[0].strip()
    if words and (not first or first in ("unknown", "und", "zxx", "None", "none", "null", "N/A")):
        # Upstream would ask py3langid; quench-music takes --language (default en).
        cond = conditions.Condition(**{**cond.__dict__, "vocal_language": "en"})
    caption_text, lyric_text = conditions.format_condition(cond)
    return dict(
        prompt_ids=lm_tok.encode(chat, add_special_tokens=False),
        music_prefix_ids=lm_tok.encode(chat + plan + "\n\n", add_special_tokens=False),
        caption_text=caption_text, lyric_text=lyric_text,
        caption_ids=dit_tok(caption_text, truncation=True, max_length=512)["input_ids"],
        lyric_ids=dit_tok(lyric_text, truncation=True, max_length=2048)["input_ids"],
        duration_seconds=duration, plan=plan,
        music_limit=contract.code_generation_budget(maximum))


def dry(args):
    from transformers import AutoTokenizer

    contract, conditions = upstream("lm/contract"), upstream("lm/conditions")
    model = Path(args.ace_model).expanduser()
    lm_tok = AutoTokenizer.from_pretrained(model / "lm", local_files_only=True)
    dit_tok = AutoTokenizer.from_pretrained(model / "dit" / "tokenizer", local_files_only=True)
    work = Path(args.work) / "dry"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for i, case in enumerate(CASES):
        d = work / str(i)
        d.mkdir()
        (d / "plan.txt").write_text(case["plan"])
        (d / "caption.txt").write_text(case["caption"])
        (d / "lyrics.txt").write_text(case["lyrics"])
        maximum = float(case.get("max_duration", 600))
        cmd = [Path(args.build) / "quench-music", "--model", model, "--caption-file", d / "caption.txt",
               "--lyrics-file", d / "lyrics.txt", "--plan", d / "plan.txt", "--dry-run", "--dump", d,
               "--max-duration", str(maximum)]
        run = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        lm = json.loads((d / "lm.json").read_text())
        cond = json.loads((d / "condition.json").read_text())
        exp = expected(case, lm_tok, dit_tok, contract, conditions, maximum)
        for key in ("prompt_ids", "music_prefix_ids", "music_limit"):
            assert lm[key] == exp[key], (i, key)
        for key in ("caption_text", "lyric_text", "caption_ids", "lyric_ids", "plan"):
            assert cond[key] == exp[key], (i, key, cond[key] if "text" in key else "")
        assert cond["duration_seconds"] == exp["duration_seconds"], (i, cond["duration_seconds"])
        print(f"case {i}: prompt {len(exp['prompt_ids'])} IDs, music prefix {len(exp['music_prefix_ids'])}, "
              f"caption {len(exp['caption_ids'])}, lyric {len(exp['lyric_ids'])} IDs, duration "
              f"{exp['duration_seconds']:g} s: match")
    # A prompt with no plan: just the LM prompt.
    d = work / "noplan"
    d.mkdir()
    run = subprocess.run([str(Path(args.build) / "quench-music"), "--model", str(model), "--caption", "Rock",
                          "--lyrics", "[Verse]\nyeah", "--dry-run", "--dump", str(d)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    user = contract.prepare_user_prompt("Rock", "[Verse]\nyeah")
    chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
    assert json.loads((d / "lm.json").read_text())["prompt_ids"] == lm_tok.encode(chat, add_special_tokens=False)
    print(f"quench-music dry run: {len(CASES) + 1} cases match upstream's prompt, plan and condition IDs")


# ---- GPU ---------------------------------------------------------------------------


def fixtures(args, work):
    """lm/ (looped Qwen3.5, real 280,845-ID vocabulary), dit/ (real 248,320-ID text vocabulary),
    decoder/ (width 4), with the checkpoint's tokenizer files."""
    import ace_dit_reference as dit_ref
    import audio_ace_reference as audio
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from safetensors.numpy import save_file

    model = work / "model"
    if (model / "ready-16384").exists():
        return model
    shutil.rmtree(model, ignore_errors=True)
    ace = Path(args.ace_model).expanduser()
    lm_fixture = work / "lm-fixture"
    # The plan-only attempt reserves the default 600 s music budget (15,000
    # positions) plus prompt and plan. The standalone LM fixture has only 256.
    subprocess.run([sys.executable, str(TESTS / "qwen35_reference.py"), str(lm_fixture),
                    "--initial-rows", "16384"], check=True)
    shutil.copytree(lm_fixture / "ace", model / "lm")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(ace / "lm" / name, model / "lm" / name)
    dit = model / "dit"
    dit.mkdir(parents=True)
    dit_ref.TEXT["vocab_size"] = json.loads((ace / "dit" / "config.json").read_text())["text_tower"]["vocab_size"]
    (dit / "config.json").write_text(json.dumps({"patch_size": 1, "tower": dit_ref.TOWER, "text_tower": dit_ref.TEXT,
                                                 "sampler": dit_ref.SAMPLER}, indent=1))
    mx.save_safetensors(str(dit / "weights.safetensors"), dit_ref.synthetic_weights())
    shutil.copytree(ace / "dit" / "tokenizer", dit / "tokenizer")
    dec = model / "decoder"
    dec.mkdir()
    (dec / "config.json").write_text(json.dumps(dict(latent_channels=128, fft_size=4096, hop_size=480,
                                                     samples_per_latent=1920, width=4, chunk_frames=128,
                                                     chunk_overlap=32)))
    save_file(audio.synthetic_weights(4, seed=0), str(dec / "weights.safetensors"))
    (model / "ready-16384").write_text("ok")
    return model


def cli_greedy(build, metallib, model_dir, prompt, tokens, head, capacity):
    commands = [
        {"open": {"model": str(model_dir), "metallib": str(metallib), "capacity": capacity, "chunk": 512}},
        {"ids": prompt, "max_tokens": tokens, "head": head},
        {"close": True},
    ]
    proc = subprocess.run(["sh", str(GUARD), str(build / "qwen35_cli")], input="\n".join(map(json.dumps, commands)) + "\n",
                          capture_output=True, text=True)
    if proc.returncode in (3, 4, 5):
        sys.exit(f"GPU guard refused or isolation was lost (exit {proc.returncode}) -- stopping GPU work")
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == len(commands) and all("error" not in line for line in lines), lines
    return lines[1]["out"]


def gpu(args):
    import audio_ace_reference as audio
    import mlx.core as mx
    from scipy.io import wavfile

    mx.set_default_device(mx.cpu)
    build = Path(args.build)
    metallib = build / "stages.metallib"
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    model = fixtures(args, work)
    # Independently exercise stream sampling on the looped LM without ACE's
    # external sampler. The pipeline below covers ACE's restricted heads.
    requests = [{"open": {"model": str(model / "lm"), "metallib": str(metallib),
                          "capacity": 256, "chunk": 64}}]
    for seed in (7, 7, 8):
        requests.append({"ids": [5, 8, 12, 13], "max_tokens": 12,
                         "sampling": {"temperature": 1, "top_k": 32, "top_p": .95, "seed": seed}})
    requests.append({"close": True})
    proc = subprocess.run(["sh", str(GUARD), str(build / "stream_cli")],
                          input="".join(json.dumps(r) + "\n" for r in requests),
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(replies) == len(requests) and replies[0]["opened"], replies
    a, b, c = [r["out"] for r in replies[1:-1]]
    assert len(a) == 12 and a == b and a != c, replies
    print("Qwen3.5 stream sampling: identical seed replay and distinct second seed")
    timeline_mod = upstream("timeline")
    music = build / "quench-music"
    base = [music, "--model", model, "--metallib", metallib, "--caption", "Synthetic test song",
            "--lyrics", "[Verse]\nla la la", "--greedy"]
    plan = work / "plan.txt"
    plan.write_text("<think>\nbpm: 120\ncaption: Synthetic fixture song\nduration: 16\nkeyscale: C major\n"
                    "language: en\ntimesignature: 4\n</think>")
    heads = json.loads(subprocess.run([str(build / "ace_head_cli"), str(model / "lm"), "280845"], capture_output=True,
                                      text=True, check=True).stdout)
    stops = set(heads["vocab"]["stops"])
    plan_stops = stops | {heads["vocab"]["think_end"]}
    heads = {k: {"allow": v["allow"], "block": v["block"]} for k, v in heads["stages"].items()}

    # Plan stage (no plan given): a random model does not close the plan.
    d = work / "plan_stage"
    shutil.rmtree(d, ignore_errors=True)
    guarded([*base, "--plan-limit", "12", "--dump", d, "-o", d / "x.wav"], ok=(6,))
    lm = json.loads((d / "lm.json").read_text())
    ref = cli_greedy(build, metallib, model / "lm", lm["prompt_ids"], 12, heads["plan"], 4096)
    ids = lm["plan_ids"]
    assert ids and ids == ref[: len(ids)] and (len(ids) == 12 or ids[-1] in plan_stops), (ids, ref)
    print(f"plan stage: {len(lm['plan_ids'])} greedy IDs equal qwen35_cli's under the plan head")

    # Whole pipeline with the plan given (greedy music codes, 400 codes at most: two windows).
    d = work / "full"
    shutil.rmtree(d, ignore_errors=True)
    full = guarded([*base, "--plan", plan, "--music-limit", "400", "--dump", d, "-o", d / "song.wav"])
    assert "reused 399360 locked PCM frames" in full.stderr, full.stderr
    lm = json.loads((d / "lm.json").read_text())
    cond = json.loads((d / "condition.json").read_text())
    ref = cli_greedy(build, metallib, model / "lm", lm["music_prefix_ids"], 400, heads["music"], 8192)
    ids = lm["music_ids"]
    assert ids == ref[: len(ids)] and (len(ids) == 400 or ids[-1] in stops), "music IDs differ from qwen35_cli's"
    first = 248077
    assert all(first <= i < first + 32768 for i in ids[:-1]) and lm["codes"] == [i - first for i in ids if first <= i < first + 32768]
    print(f"music stage: {len(ids)} greedy IDs equal qwen35_cli's under the music head ({len(lm['codes'])} codes)")
    codes = lm["codes"]
    # DiT: quench-dit streaming on the same inputs.
    req = dict(music_tokens=codes, caption_ids=cond["caption_ids"], lyric_ids=cond["lyric_ids"], stream=True,
               redo=16, noise="noise.f32")
    (d / "dit.json").write_text(json.dumps(req))
    guarded([build / "quench-dit", "--model", model / "dit", "--metallib", metallib, "--request", d / "dit.json",
             "-o", d / "dit_song.npy"])
    song, solo = np.load(d / "song.npy"), np.load(d / "dit_song.npy")
    assert song.shape == solo.shape == (len(codes), 128) and np.array_equal(song, solo), "song latent differs"
    print(f"DiT: song latent [{len(codes)}, 128] equals quench-dit's streaming run bit for bit")
    # Windows and PCM through upstream's Timeline and MLX decoder.
    windows = json.loads((d / "windows.json").read_text())
    tl = timeline_mod.Timeline(16)
    decoder = audio.cpu_decoder(audio.load_upstream(args.ref), model / "decoder")
    pieces = []
    k = 0
    while (w := tl.next_window(len(codes), True)) is not None:
        got = windows[k]
        assert (got["start"], got["end"], got["overlap"], got["redo"], got["final"]) == \
            (w.start, w.end, w.overlap, w.redo, w.final), (got, w)
        latent = np.load(d / f"window_{k}.npy")
        start = tl.committed - w.start * timeline_mod.SAMPLES_PER_FRAME
        pcm = np.array(decoder.decode(mx.array(latent), start_sample=start), np.float32)
        pieces.append(tl.accept(w, latent, pcm, pcm_start=start, codec_tail=0)[1])
        k += 1
    pieces.append(tl.finish()[1])
    assert k == len(windows)
    expect = np.concatenate(pieces)
    rate, wav = wavfile.read(str(d / "song.wav"))
    assert rate == 48000 and wav.shape == expect.shape, (wav.shape, expect.shape)
    err = wav.astype(np.float64) - expect
    snr = 10 * math.log10(np.sum(expect.astype(np.float64) ** 2) / max(np.sum(err ** 2), 1e-300))
    assert snr >= 100, snr
    print(f"audio: {k} windows as upstream Timeline schedules them; WAV ({len(wav)} samples) vs upstream "
          f"decoder + Timeline SNR {snr:.1f} dB")
    # --codes: same plan and codes without the LM.
    (d / "codes.json").write_text(json.dumps(codes))
    e = work / "codes"
    shutil.rmtree(e, ignore_errors=True)
    guarded([*base, "--plan", plan, "--codes", d / "codes.json", "--dump", e, "-o", e / "song.wav"])
    assert (e / "song.wav").read_bytes() == (d / "song.wav").read_bytes(), "--codes WAV differs"
    print("--codes: the WAV equals the full run's byte for byte")
    # The opt-in decoder rounds convolution inputs. Keep the FP32
    # reference gate above and compare the same codes at both precisions.
    fast = work / "fast.wav"
    guarded([*base, "--plan", plan, "--codes", d / "codes.json", "--fast-decoder", "-o", fast])
    rate, approx = wavfile.read(str(fast))
    assert rate == 48000 and approx.shape == wav.shape and np.isfinite(approx).all()
    err = approx.astype(np.float64) - wav
    snr = 10 * math.log10(np.sum(wav.astype(np.float64) ** 2) / max(np.sum(err ** 2), 1e-300))
    assert snr >= 50, snr
    print(f"--fast-decoder: {snr:.1f} dB vs FP32 on identical codes")
    # Reuse the same codes and noise. The tiled DiT uses a different
    # reduction order, but the published audio must still be finite.
    tiled = work / "tiled"
    shutil.rmtree(tiled, ignore_errors=True)
    guarded([*base, "--plan", plan, "--codes", d / "codes.json", "--fast-dit",
             "--fast-decoder", "--dump", tiled, "-o", tiled / "song.wav"])
    rate, output = wavfile.read(str(tiled / "song.wav"))
    assert rate == 48000 and output.shape == wav.shape and np.isfinite(output).all()
    target = np.load(d / "song.npy").astype(np.float64)
    candidate = np.load(tiled / "song.npy").astype(np.float64)
    guarded([build / "quench-dit", "--model", model / "dit", "--metallib", metallib,
             "--request", d / "dit.json", "--fast-dit", "-o", tiled / "dit_song.npy"])
    assert np.array_equal(candidate, np.load(tiled / "dit_song.npy")), "tiled DiT replay differs"
    similarity = np.sum(candidate * target) / (np.linalg.norm(candidate) * np.linalg.norm(target))
    assert similarity > 0.99, similarity
    print(f"--fast-dit: latent cosine {similarity:.6f}")
    # Sampling.
    outs = []
    for seed in (7, 7, 8):
        s = work / f"sampled{len(outs)}"
        shutil.rmtree(s, ignore_errors=True)
        cmd = [x for x in base if x != "--greedy"]
        guarded([*cmd, "--plan", plan, "--music-limit", "64", "--seed", seed, "--dump", s, "-o", s / "song.wav"])
        lm = json.loads((s / "lm.json").read_text())
        assert all(first <= i < first + 32768 for i in lm["music_ids"][:-1])
        outs.append(lm["music_ids"])
    assert outs[0] == outs[1] and outs[0] != outs[2]
    print("sampling: same seed, same IDs; another seed, other IDs; every ID inside the music head")
    print("quench-music GPU checks: all pass")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("dry", "gpu"))
    parser.add_argument("build")
    parser.add_argument("work")
    parser.add_argument("--ace-model", default=os.path.expanduser("~/models/ACE-Music-V1-Flash"))
    parser.add_argument("--ref", default=os.path.expanduser("~/Worktrees/ace-music-ref"))
    args = parser.parse_args()
    dry(args) if args.mode == "dry" else gpu(args)


if __name__ == "__main__":
    main()
