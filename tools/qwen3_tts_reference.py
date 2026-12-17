#!/usr/bin/env python3.15
"""Qwen3-TTS reference: an independent PyTorch (CPU, float32) model of the
checkpoint that dumps per-stage tensors for the native engine's tests.

Tooling only; nothing on the inference path imports it. It reads the
safetensors files directly and follows the architecture described in
docs/qwen3-tts.md. It does not import the upstream qwen-tts package, so it
is a second implementation rather than a copy of upstream; agreement is
checked end to end by transcribing the result (docs/qwen3-tts.md#accuracy).

Writes raw little-endian float32/int32 files plus manifest.json into --out:

  text_ids         int32 [n]          the full assistant prompt IDs
  ref_24k          f32 [samples]      reference clip at 24 kHz
  ref_mel          f32 [frames, 128]  speaker-encoder log-mel
  speaker          f32 [enc_dim]      x-vector (speaker embedding)
  prefill          f32 [p, hidden]    talker prefill input embeddings
  trailing         f32 [t, hidden]    text embeddings added one per frame
  pad_embed        f32 [hidden]       tts_pad projection added after the text
  talker_logits    f32 [frames+1, 3072] raw codec_head logits per step
  talker_hidden    f32 [frames+1, hidden] final-norm talker state per step
  predictor_logits f32 [frames, groups-1, 2048] raw code predictor logits
  codes            int32 [frames, groups] greedy codes (EOS frame excluded)
  codec_latent     f32 [frames, 1024]  codec pre-transformer output
  wav              f32 [samples]      24 kHz codec output (also wav.wav)

Greedy talker decoding applies the upstream generation processors:
repetition penalty (generation_config.json, 1.05) over earlier first-codebook
IDs, suppression of IDs vocab-1024..vocab-1 except EOS, and EOS masked for
the first two frames. The code predictor is plain argmax. Voice cloning uses
the speaker embedding only (x-vector mode) with streaming text input.

  build/venv/bin/python tools/qwen3_tts_reference.py --model ~/models/Qwen3-TTS-12Hz-1.7B-Base \
      --ref build/jfk.wav --out build/qwen3_tts/ref1
Needs torch, numpy, soundfile, librosa and transformers (tokenizer only).
"""
import argparse
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = np.frombuffer(data[a:b], dtype=np.uint8)
        if info["dtype"] == "BF16":
            v = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F32":
            v = raw.view(np.float32)
        else:
            raise SystemExit(f"{name}: unexpected dtype {info['dtype']}")
        out[name] = torch.from_numpy(v.reshape(info["shape"]).copy())
    return out


def save(out, manifest, name, array, dtype):
    a = np.ascontiguousarray(np.asarray(array, dtype=dtype))
    a.tofile(os.path.join(out, name))
    manifest[name] = {"dtype": np.dtype(dtype).name, "shape": list(a.shape)}


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, theta):
    # x [heads, n, d], half-split rotation (rotate_half).
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    ang = (pos.double()[:, None] * inv[None]).float()
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    rot = torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)
    return x * cos + rot * sin


class Decoder:
    """Qwen3-style decoder stack with a growing KV cache (q/k RMS norm)."""

    def __init__(self, W, prefix, layers, heads, kv_heads, head_dim, eps, theta):
        self.W, self.p, self.layers = W, prefix, layers
        self.h, self.kvh, self.d, self.eps, self.theta = heads, kv_heads, head_dim, eps, theta
        self.reset()

    def reset(self):
        self.k = [None] * self.layers
        self.v = [None] * self.layers
        self.n = 0

    def __call__(self, x):
        W, p, n = self.W, self.p, x.shape[0]
        pos = torch.arange(self.n, self.n + n)
        for i in range(self.layers):
            L = f"{p}.layers.{i}."
            h = rms(x, W[L + "input_layernorm.weight"], self.eps)
            q = (h @ W[L + "self_attn.q_proj.weight"].T).view(n, self.h, self.d).transpose(0, 1)
            k = (h @ W[L + "self_attn.k_proj.weight"].T).view(n, self.kvh, self.d).transpose(0, 1)
            v = (h @ W[L + "self_attn.v_proj.weight"].T).view(n, self.kvh, self.d).transpose(0, 1)
            q = rope(rms(q, W[L + "self_attn.q_norm.weight"], self.eps), pos, self.theta)
            k = rope(rms(k, W[L + "self_attn.k_norm.weight"], self.eps), pos, self.theta)
            self.k[i] = k if self.k[i] is None else torch.cat([self.k[i], k], 1)
            self.v[i] = v if self.v[i] is None else torch.cat([self.v[i], v], 1)
            rep = self.h // self.kvh
            K = self.k[i].repeat_interleave(rep, 0)
            V = self.v[i].repeat_interleave(rep, 0)
            s = (q @ K.transpose(1, 2)) / math.sqrt(self.d)
            total = K.shape[1]
            mask = torch.arange(total)[None, :] > (pos[:, None])
            s = s.masked_fill(mask[None], float("-inf"))
            a = (torch.softmax(s, -1) @ V).transpose(0, 1).reshape(n, self.h * self.d)
            x = x + a @ W[L + "self_attn.o_proj.weight"].T
            h = rms(x, W[L + "post_attention_layernorm.weight"], self.eps)
            g = h @ W[L + "mlp.gate_proj.weight"].T
            u = h @ W[L + "mlp.up_proj.weight"].T
            x = x + (F.silu(g) * u) @ W[L + "mlp.down_proj.weight"].T
        self.n += n
        return rms(x, W[f"{p}.norm.weight"], self.eps)


def conv_same_reflect(x, w, b, dilation):
    k = w.shape[-1]
    total = dilation * (k - 1)
    if total:
        x = F.pad(x, (total // 2, total - total // 2), mode="reflect")
    return F.conv1d(x, w, b, dilation=dilation)


def speaker_embedding(W, mel, cfg):
    p = "speaker_encoder."
    x = mel.T[None]  # [1, 128, T]
    ks, ds = cfg["kernels"], cfg["dilations"]
    tdnn = lambda name, x, k, d: F.relu(conv_same_reflect(x, W[name + ".conv.weight"], W[name + ".conv.bias"], d))
    x = tdnn(p + "blocks.0", x, ks[0], ds[0])
    outs = []
    for i in range(1, len(cfg["channels"]) - 1):
        B = f"{p}blocks.{i}."
        r = x
        h = tdnn(B + "tdnn1", x, 1, 1)
        parts = torch.chunk(h, cfg["scale"], 1)
        res, prev = [], None
        for j, part in enumerate(parts):
            if j == 0:
                y = part
            elif j == 1:
                y = tdnn(f"{B}res2net_block.blocks.{j - 1}", part, ks[i], ds[i])
            else:
                y = tdnn(f"{B}res2net_block.blocks.{j - 1}", part + prev, ks[i], ds[i])
            res.append(y)
            prev = y
        h = tdnn(B + "tdnn2", torch.cat(res, 1), 1, 1)
        m = h.mean(2, keepdim=True)
        m = F.relu(F.conv1d(m, W[B + "se_block.conv1.weight"], W[B + "se_block.conv1.bias"]))
        m = torch.sigmoid(F.conv1d(m, W[B + "se_block.conv2.weight"], W[B + "se_block.conv2.bias"]))
        x = h * m + r
        outs.append(x)
    x = tdnn(p + "mfa", torch.cat(outs, 1), 1, 1)
    T = x.shape[-1]
    mean = x.mean(2, keepdim=True)
    std = ((x - mean).pow(2).mean(2, keepdim=True)).clamp(min=1e-12).sqrt()
    a = torch.cat([x, mean.expand(-1, -1, T), std.expand(-1, -1, T)], 1)
    a = torch.tanh(tdnn(p + "asp.tdnn", a, 1, 1))
    a = F.conv1d(a, W[p + "asp.conv.weight"], W[p + "asp.conv.bias"])
    a = torch.softmax(a, 2)
    mean = (a * x).sum(2, keepdim=True)
    std = ((a * (x - mean).pow(2)).sum(2, keepdim=True)).clamp(min=1e-12).sqrt()
    pooled = torch.cat([mean, std], 1)
    return F.conv1d(pooled, W[p + "fc.weight"], W[p + "fc.bias"])[0, :, 0]


def log_mel(wav):
    import librosa
    basis = torch.from_numpy(librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000)).float()
    y = F.pad(torch.from_numpy(wav)[None, None], ((1024 - 256) // 2, (1024 - 256) // 2), mode="reflect")[0]
    spec = torch.stft(y, 1024, hop_length=256, win_length=1024, window=torch.hann_window(1024),
                      center=False, return_complex=True)
    mag = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    return torch.log((basis @ mag).clamp(min=1e-5))[0].T  # [frames, 128]


def causal_conv(x, w, b, dilation=1, groups=1):
    k = (w.shape[-1] - 1) * dilation + 1
    return F.conv1d(F.pad(x, (k - 1, 0)), w, b, dilation=dilation, groups=groups)


def snake(x, alpha, beta):
    a, b = alpha.exp()[None, :, None], beta.exp()[None, :, None]
    return x + (1.0 / (b + 1e-9)) * torch.sin(x * a).pow(2)


def codec_decode(C, codes, cfg):
    p = "decoder."
    q = None
    for g in range(codes.shape[1]):
        grp = "rvq_first" if g == 0 else "rvq_rest"
        j = 0 if g == 0 else g - 1
        s = C[f"{p}quantizer.{grp}.vq.layers.{j}._codebook.embedding_sum"]
        u = C[f"{p}quantizer.{grp}.vq.layers.{j}._codebook.cluster_usage"].clamp(min=1e-5)
        e = (s / u[:, None])[codes[:, g]].T[None]  # [1, 256, T]
        if g == 0:
            q = F.conv1d(e, C[p + "quantizer.rvq_first.output_proj.weight"])
            rest = None
        else:
            rest = e if rest is None else rest + e
    q = q + F.conv1d(rest, C[p + "quantizer.rvq_rest.output_proj.weight"])
    h = causal_conv(q, C[p + "pre_conv.conv.weight"], C[p + "pre_conv.conv.bias"])  # [1,1024,T]
    x = h[0].T @ C[p + "pre_transformer.input_proj.weight"].T + C[p + "pre_transformer.input_proj.bias"]
    T = x.shape[0]
    heads, hd, win, eps = cfg["heads"], cfg["head_dim"], cfg["window"], cfg["eps"]
    pos = torch.arange(T)
    allowed = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - win)
    for i in range(cfg["layers"]):
        L = f"{p}pre_transformer.layers.{i}."
        h = rms(x, C[L + "input_layernorm.weight"], eps)
        qh = rope((h @ C[L + "self_attn.q_proj.weight"].T).view(T, heads, hd).transpose(0, 1), pos, cfg["theta"])
        kh = rope((h @ C[L + "self_attn.k_proj.weight"].T).view(T, heads, hd).transpose(0, 1), pos, cfg["theta"])
        vh = (h @ C[L + "self_attn.v_proj.weight"].T).view(T, heads, hd).transpose(0, 1)
        s = (qh @ kh.transpose(1, 2)) / math.sqrt(hd)
        s = s.masked_fill(~allowed[None], float("-inf"))
        a = (torch.softmax(s, -1) @ vh).transpose(0, 1).reshape(T, heads * hd)
        x = x + C[L + "self_attn_layer_scale.scale"] * (a @ C[L + "self_attn.o_proj.weight"].T)
        h = rms(x, C[L + "post_attention_layernorm.weight"], eps)
        m = (F.silu(h @ C[L + "mlp.gate_proj.weight"].T) * (h @ C[L + "mlp.up_proj.weight"].T)) @ C[L + "mlp.down_proj.weight"].T
        x = x + C[L + "mlp_layer_scale.scale"] * m
    x = rms(x, C[p + "pre_transformer.norm.weight"], eps)
    x = x @ C[p + "pre_transformer.output_proj.weight"].T + C[p + "pre_transformer.output_proj.bias"]
    latent = x.clone()
    h = x.T[None]
    for u in range(2):
        U = f"{p}upsample.{u}."
        w = C[U + "0.conv.weight"]
        h = F.conv_transpose1d(h, w, C[U + "0.conv.bias"], stride=w.shape[-1])
        r = h
        y = causal_conv(h, C[U + "1.dwconv.conv.weight"], C[U + "1.dwconv.conv.bias"], groups=h.shape[1])
        y = F.layer_norm(y.transpose(1, 2), (y.shape[1],), C[U + "1.norm.weight"], C[U + "1.norm.bias"], 1e-6)
        y = F.gelu(y @ C[U + "1.pwconv1.weight"].T + C[U + "1.pwconv1.bias"])
        y = (y @ C[U + "1.pwconv2.weight"].T + C[U + "1.pwconv2.bias"]) * C[U + "1.gamma"]
        h = r + y.transpose(1, 2)
    h = causal_conv(h, C[p + "decoder.0.conv.weight"], C[p + "decoder.0.conv.bias"])
    for b, rate in enumerate(cfg["rates"]):
        B = f"{p}decoder.{b + 1}.block."
        h = snake(h, C[B + "0.alpha"], C[B + "0.beta"])
        h = F.conv_transpose1d(h, C[B + "1.conv.weight"], C[B + "1.conv.bias"], stride=rate)
        h = h[..., :h.shape[-1] - rate]
        for r, dil in enumerate((1, 3, 9)):
            R = f"{B}{r + 2}."
            y = snake(h, C[R + "act1.alpha"], C[R + "act1.beta"])
            y = causal_conv(y, C[R + "conv1.conv.weight"], C[R + "conv1.conv.bias"], dilation=dil)
            y = snake(y, C[R + "act2.alpha"], C[R + "act2.beta"])
            y = causal_conv(y, C[R + "conv2.conv.weight"], C[R + "conv2.conv.bias"])
            h = h + y
    n = len(cfg["rates"]) + 1
    h = snake(h, C[f"{p}decoder.{n}.alpha"], C[f"{p}decoder.{n}.beta"])
    h = causal_conv(h, C[f"{p}decoder.{n + 1}.conv.weight"], C[f"{p}decoder.{n + 1}.conv.bias"])
    return h.clamp(-1, 1)[0, 0], latent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True, help="reference speech WAV")
    ap.add_argument("--text", default="Hello from Quench. This voice runs natively on the Mac.")
    ap.add_argument("--language", default="english")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--sample", type=int, default=None, metavar="SEED",
                    help="sample with generation_config.json (top-k, temperature) instead of greedy")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(args.out, exist_ok=True)
    manifest = {"text": args.text, "language": args.language}

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    tc, cc = cfg["talker_config"], cfg["talker_config"]["code_predictor_config"]
    gen = json.load(open(os.path.join(args.model, "generation_config.json")))
    ccfg = json.load(open(os.path.join(args.model, "speech_tokenizer", "config.json")))["decoder_config"]
    W = load_safetensors(os.path.join(args.model, "model.safetensors"))
    C = load_safetensors(os.path.join(args.model, "speech_tokenizer", "model.safetensors"))

    import soundfile as sf
    wav, sr = sf.read(args.ref, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 24000:
        import librosa
        wav = librosa.resample(y=wav.astype(np.float32), orig_sr=int(sr), target_sr=24000)
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    save(args.out, manifest, "ref_24k", wav, np.float32)
    mel = log_mel(wav)
    save(args.out, manifest, "ref_mel", mel.numpy(), np.float32)
    se = cfg.get("speaker_encoder_config", {})
    spk = speaker_embedding(W, mel, {
        "channels": se.get("enc_channels", [512, 512, 512, 512, 1536]),
        "kernels": se.get("enc_kernel_sizes", [5, 3, 3, 3, 1]),
        "dilations": se.get("enc_dilations", [1, 2, 3, 4, 1]),
        "scale": se.get("enc_res2net_scale", 8)})
    save(args.out, manifest, "speaker", spk.numpy(), np.float32)

    from transformers import Qwen2TokenizerFast
    tok = Qwen2TokenizerFast(vocab_file=os.path.join(args.model, "vocab.json"),
                             merges_file=os.path.join(args.model, "merges.txt"))
    body = tok(args.text, add_special_tokens=False)["input_ids"]
    im_start, im_end, assistant, nl = cfg["im_start_token_id"], cfg["im_end_token_id"], cfg["assistant_token_id"], 198
    ids = [im_start, assistant, nl] + body + [im_end, nl, im_start, assistant, nl]
    save(args.out, manifest, "text_ids", ids, np.int32)

    temb = W["talker.model.text_embedding.weight"]
    cemb = W["talker.model.codec_embedding.weight"]
    P = "talker.text_projection."
    proj = lambda x: (F.silu(x @ W[P + "linear_fc1.weight"].T + W[P + "linear_fc1.bias"])
                      @ W[P + "linear_fc2.weight"].T + W[P + "linear_fc2.bias"])
    text = lambda xs: proj(temb[torch.tensor(xs)])
    bos, eos, pad = text([cfg["tts_bos_token_id"], cfg["tts_eos_token_id"], cfg["tts_pad_token_id"]])
    lang = args.language.lower()
    prefix = ([tc["codec_nothink_id"], tc["codec_think_bos_id"], tc["codec_think_eos_id"]] if lang == "auto" else
              [tc["codec_think_id"], tc["codec_think_bos_id"], tc["codec_language_id"][lang], tc["codec_think_eos_id"]])
    codec = torch.cat([cemb[torch.tensor(prefix)], spk[None], cemb[torch.tensor([tc["codec_pad_id"], tc["codec_bos_id"]])]])
    pads = torch.cat([pad[None].expand(codec.shape[0] - 2, -1), bos[None]])
    prefill = torch.cat([text(ids[:3]), pads + codec[:-1], text(ids[3:4]) + codec[-1:]])
    trailing = torch.cat([text(ids[4:-5]), eos[None]])
    save(args.out, manifest, "prefill", prefill.numpy(), np.float32)
    save(args.out, manifest, "trailing", trailing.numpy(), np.float32)
    save(args.out, manifest, "pad_embed", pad.numpy(), np.float32)

    talker = Decoder(W, "talker.model", tc["num_hidden_layers"], tc["num_attention_heads"],
                     tc["num_key_value_heads"], tc["head_dim"], tc["rms_norm_eps"], tc["rope_theta"])
    pred = Decoder(W, "talker.code_predictor.model", cc["num_hidden_layers"], cc["num_attention_heads"],
                   cc["num_key_value_heads"], cc["head_dim"], cc["rms_norm_eps"], cc["rope_theta"])
    to_mtp = lambda x: x @ W["talker.code_predictor.small_to_mtp_projection.weight"].T + \
        W["talker.code_predictor.small_to_mtp_projection.bias"] \
        if "talker.code_predictor.small_to_mtp_projection.weight" in W else x
    pemb = [W[f"talker.code_predictor.model.codec_embedding.{g}.weight"] for g in range(tc["num_code_groups"] - 1)]
    head = W["talker.codec_head.weight"]
    vocab, eos_id = tc["vocab_size"], tc["codec_eos_token_id"]
    penalty = float(gen.get("repetition_penalty", 1.05))
    rng = torch.Generator().manual_seed(args.sample) if args.sample is not None else None

    def pick(logits, kind):
        if rng is None:
            return int(torch.argmax(logits))
        l = logits / float(gen.get(kind + "temperature", 0.9))
        k = int(gen.get(kind + "top_k", 50))
        v, i = torch.topk(l, k)
        return int(i[torch.multinomial(torch.softmax(v, -1), 1, generator=rng)])

    manifest["sample_seed"] = args.sample
    hidden = talker(prefill)[-1]
    t_logits, t_hidden, p_logits, codes, seen = [], [], [], [], set()
    for step in range(args.max_frames):
        logits = hidden @ head.T
        t_logits.append(logits.numpy().copy())
        t_hidden.append(hidden.numpy().copy())
        l = logits.clone()
        for i in seen:
            l[i] = l[i] * penalty if l[i] < 0 else l[i] / penalty
        l[vocab - 1024:] = torch.where(torch.arange(vocab - 1024, vocab) == eos_id, l[vocab - 1024:], float("-inf"))
        if step < 2:
            l[eos_id] = float("-inf")
        c0 = pick(l, "")
        if c0 == eos_id:
            break
        seen.add(c0)
        pred.reset()
        x = torch.stack([hidden, cemb[c0]])
        frame, fl = [c0], []
        for g in range(1, tc["num_code_groups"]):
            o = pred(to_mtp(x))[-1]
            lg = o @ W[f"talker.code_predictor.lm_head.{g - 1}.weight"].T
            fl.append(lg.numpy().copy())
            c = pick(lg, "subtalker_")
            frame.append(c)
            x = pemb[g - 1][c][None]
        p_logits.append(np.stack(fl))
        codes.append(frame)
        e = cemb[frame[0]] + sum(pemb[g - 1][frame[g]] for g in range(1, len(frame)))
        e = e + (trailing[step] if step < trailing.shape[0] else pad)
        hidden = talker(e[None])[-1]
    manifest["stopped"] = len(codes) < args.max_frames
    save(args.out, manifest, "talker_logits", np.stack(t_logits), np.float32)
    save(args.out, manifest, "talker_hidden", np.stack(t_hidden), np.float32)
    save(args.out, manifest, "predictor_logits", np.stack(p_logits), np.float32)
    save(args.out, manifest, "codes", np.array(codes), np.int32)

    audio, latent = codec_decode(C, torch.tensor(codes), {
        "heads": ccfg["num_attention_heads"], "head_dim": ccfg["head_dim"], "window": ccfg["sliding_window"],
        "eps": ccfg["rms_norm_eps"], "theta": ccfg["rope_theta"], "layers": ccfg["num_hidden_layers"],
        "rates": ccfg["upsample_rates"]})
    save(args.out, manifest, "codec_latent", latent.numpy(), np.float32)
    audio = audio.numpy().astype(np.float32)
    save(args.out, manifest, "wav", audio, np.float32)
    sf.write(os.path.join(args.out, "wav.wav"), audio, 24000, subtype="PCM_16")
    manifest["frames"] = len(codes)
    manifest["seconds"] = len(audio) / 24000.0
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in ("frames", "seconds", "stopped")}))


if __name__ == "__main__":
    main()
