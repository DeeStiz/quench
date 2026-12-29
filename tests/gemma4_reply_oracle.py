"""Replies about pictures from E2B and E4B, against transformers in FP32 on the CPU.

  python tests/gemma4_reply_oracle.py MLX_MODEL REPLIES CASE...

REPLIES is what tests/gemma4_images_test.py --save wrote, and a CASE one of its
CASES. Both encoder and decoder layers are transformers' own, with the weights of
the MLX folder unpacked one layer at a time (up to 15 GB of memory). The reference
reads the prompt and Quench's reply, and names every token where it would have
chosen another. Needs torch, transformers, safetensors, tokenizers and pillow.
"""
import io
import json
import math
from pathlib import Path
import sys

import jinja2
import numpy as np
from PIL import Image
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from transformers.models.gemma4 import modeling_gemma4 as g
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from gemma4_images_test import CASES, pictures
from gemma4_vision_oracle import from_mlx, reference

IMAGE, BEGIN, END, TURN = 258880, 255999, 258882, 106
PREFIX = "language_model.model."


class Weights:
    def __init__(self, folder, quantization):
        self.quantization, self.files = quantization, {}
        for path in folder.glob("*.safetensors"):
            file = safe_open(path, "pt")
            self.files |= {name: file for name in file.keys()}

    def raw(self, name):
        return self.files[PREFIX + name].get_tensor(PREFIX + name)

    def matrix(self, name, rows=slice(None)):
        """Unpacked, in FP32."""
        codes = self.raw(name + ".weight")[rows]
        if codes.dtype != torch.uint32:
            return codes.float()
        how = self.quantization.get(PREFIX + name, self.quantization)
        scale, bias = (self.raw(name + part)[rows].float()[..., None] for part in (".scales", ".biases"))
        bits = np.unpackbits(codes.contiguous().numpy().view(np.uint8), axis=1, bitorder="little")
        codes = bits.reshape(len(bits), -1, how["bits"]) @ (1 << np.arange(how["bits"], dtype=np.uint8))
        codes = torch.from_numpy(codes).reshape(len(codes), -1, how["group_size"]).float()
        return (codes * scale + bias).reshape(len(codes), -1)

    def fill(self, layer, at):
        state = {}
        for name, empty in layer.state_dict().items():
            module = f"{at}.{name}".removesuffix(".weight")
            state[name] = (self.matrix(module) if PREFIX + module + ".scales" in self.files
                           else self.raw(f"{at}.{name}").float().reshape(empty.shape))
        layer.load_state_dict(state, assign=True)


def resized(png):
    """To whole 48-pixel patches, 280 at most, as the model's processor does."""
    image = Image.open(io.BytesIO(png)).convert("RGBA")
    scale = math.sqrt(280 * 48 * 48 / (image.width * image.height))
    return np.asarray(image.resize([int(n * scale / 48) * 48 for n in image.size], Image.BICUBIC))


@torch.no_grad()
def main(folder, replies, *names):
    folder = Path(folder)
    replies = json.loads(Path(replies).read_text())[folder.name]
    config = json.loads((folder / "config.json").read_text())
    text = Gemma4TextConfig(**config["text_config"])
    text._attn_implementation = "eager"
    weights = Weights(folder, config["quantization"])
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(
        (folder / "chat_template.jinja").read_text())
    encode = reference(from_mlx(folder)[1])
    features = {name: encode(resized(png)) for name, png in pictures().items()}
    layers, inputs, width = text.num_hidden_layers, text.hidden_size_per_layer_input, text.hidden_size
    table = weights.matrix("embed_tokens")
    project = weights.matrix("per_layer_model_projection")
    norm = g.Gemma4RMSNorm(inputs, eps=text.rms_norm_eps)
    norm.load_state_dict({"weight": weights.raw("per_layer_projection_norm.weight").float()})
    rotary = g.Gemma4TextRotaryEmbedding(text)

    runs = []
    for name in names:
        parts = CASES[name][0]
        shown = [features[p] for p in parts if p in features]
        prompt = template.render(add_generation_prompt=True, enable_thinking=False, bos_token="<bos>", messages=[
            {"role": "user", "content": [{"type": "image"} if p in features else {"type": "text", "text": p}
                                         for p in parts]}])
        ids, rows = [], iter(shown)
        for token in tokenizer.encode(prompt, add_special_tokens=False).ids:
            ids += [BEGIN, *[IMAGE] * len(next(rows)), END] if token == IMAGE else [token]
        reply = tokenizer.encode(replies[name], add_special_tokens=False).ids + [TURN]
        every = torch.tensor(ids + reply[:-1])
        seen, at = every == IMAGE, torch.arange(len(every))
        x = table[every] * width ** 0.5
        x[seen] = torch.from_numpy(np.concatenate(shown))
        # Rows of a picture take the padding token's inputs, and their own projection.
        own = weights.matrix("embed_tokens_per_layer", torch.where(seen, 0, every)) * inputs ** 0.5
        own = (norm((x @ project.T * width ** -0.5).reshape(-1, layers, inputs))
               + own.reshape(-1, layers, inputs)) * 2 ** -0.5
        before = at[None] <= at[:, None]
        near = before & (at[:, None] - at[None] < text.sliding_window)
        runs.append({"name": name, "start": len(ids) - 1, "reply": reply, "x": x[None], "own": own[None],
                     "shared": g.KVSharingDict(None),
                     "mask": {kind: torch.where(m, 0.0, torch.finfo(torch.float32).min)[None, None]
                              for kind, m in (("full_attention", before), ("sliding_attention", near))},
                     "turn": {kind: rotary(x[None], at[None], kind) for kind in set(text.layer_types)}})
    for i, kind in enumerate(text.layer_types):
        with torch.device("meta"):
            layer = g.Gemma4TextDecoderLayer(text, i)
        weights.fill(layer, f"layers.{i}")
        for run in runs:
            run["x"] = layer(run["x"], run["own"][:, :, i], shared_kv_states=run["shared"],
                             position_embeddings=run["turn"][kind], attention_mask=run["mask"][kind])
    scale, differ = weights.raw("norm.weight").float(), 0
    for run in runs:
        x = run["x"][0, run["start"]:]
        logits = (x * (x.pow(2).mean(-1, keepdim=True) + text.rms_norm_eps).pow(-0.5) * scale) @ table.T
        logits = 30 * torch.tanh(logits / 30)
        same = 0
        for row, token in zip(logits, run["reply"], strict=True):
            best = int(row.argmax())
            same += best == token
            if best != token:
                print(f"  {tokenizer.id_to_token(token)!r} {row[token]:.3f}, but the reference chooses "
                      f"{tokenizer.id_to_token(best)!r} {row[best]:.3f}")
        differ += len(run["reply"]) - same
        print(f"{run['name']}: {run['start'] + 1} prompt IDs, {same} of {len(run['reply'])} tokens "
              f"are the reference's choice: {replies[run['name']]!r}")
    sys.exit(differ > 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
