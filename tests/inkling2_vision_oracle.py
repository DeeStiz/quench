"""Inkling-2's image input against mlx-vlm (a test oracle only). No GPU.

  python tests/inkling2_vision_oracle.py MODEL build/lfm3_vision_cli [GGUF_MODEL]

Draws images of different shapes, one with transparency, and sends each to Quench as
the PNG of a request. The pixels that Quench prepares must be those of the
checkpoint's processor, and the features of the MLX checkpoint and of a GGUF model's
companion must match mlx-vlm's encoder in float32 on the CPU. Images past Quench's
512 tokens are made smaller first, which the reference doesn't do, so for those only
the grid is checked.
"""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

SIDE = 40


def drawing(width, height, transparent=False):
    """A sky, a sun, a red house, some stripes and a number."""
    y, x = np.mgrid[:height, :width]
    base = np.stack([90 + 80 * y / height, 140 + 60 * x / width, 230 - 90 * y / height], -1)
    image = Image.fromarray(base.astype(np.uint8)).convert("RGBA" if transparent else "RGB")
    d, u = ImageDraw.Draw(image), min(width, height)
    d.ellipse((u * .08, u * .08, u * .3, u * .3), fill=(250, 220, 60))
    d.rectangle((width * .4, height * .45, width * .75, height * .9), fill=(190, 40, 30))
    d.polygon([(width * .36, height * .45), (width * .79, height * .45),
               (width * .575, height * .2)], fill=(80, 50, 30))
    for i in range(0, width, 14):
        d.line((i, height * .93, i + 6, height), fill=(20, 110, 40), width=3)
    d.text((width * .5, height * .6), "47", fill="white", font_size=max(10, u // 6))
    if transparent:
        fade = np.array(image)
        fade[..., 3] = np.where(y < height // 3, 0, np.where(x < width // 2, 128, 255))
        fade[fade[..., 3] == 0] = 0  # PNG keeps colours that no one can see
        image = Image.fromarray(fade)
    return image


CASES = {"square": drawing(320, 320), "wide": drawing(613, 217), "tall": drawing(121, 507),
         "small": drawing(23, 31), "clear": drawing(250, 170, True), "large": drawing(1700, 1000)}


def tower(model):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx_vlm.models.inkling2.config import VisionConfig
    from mlx_vlm.models.inkling2.vision import VisionModel
    config = json.loads((Path(model) / "config.json").read_text())["vision_config"]
    net = VisionModel(VisionConfig.from_dict(config))
    weights = {}
    for shard in sorted(Path(model).glob("model*.safetensors")):
        weights |= {k.removeprefix("vision_tower."): v.astype(mx.float32)
                    for k, v in mx.load(str(shard)).items() if k.startswith("vision_tower.")}
    net.load_weights(list(weights.items()), strict=True)
    return net


def quench(cli, model, image, folder):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    url = Path(folder) / "url.json"
    url.write_text(json.dumps(["data:image/png;base64," +
                               base64.b64encode(buffer.getvalue()).decode()]))
    out, pixels = Path(folder) / "out", Path(folder) / "pixels"
    printed = subprocess.run([cli, model, "url", url, out, pixels, "cpu"], check=True,
                             capture_output=True, text=True).stdout.splitlines()
    rows, columns = map(int, printed[0].split())
    rgba = np.fromfile(pixels, np.uint8).reshape(rows * SIDE, columns * SIDE, 4)
    bits = np.fromfile(out, np.uint16).astype(np.uint32) << 16
    return rgba, bits.view(np.float32).reshape(rows * columns, -1), printed[-1]


def main():
    import mlx.core as mx
    from mlx_vlm.models.inkling2.processing_inkling2 import Inkling2ImageProcessor
    model, cli, *others = sys.argv[1:]
    net, failed = tower(model), False
    for name, image in CASES.items():
        made = Inkling2ImageProcessor()(image)
        rows, columns = made["image_grid_thw"].tolist()[0][1:]
        want = None
        for path in [model, *others]:
            with tempfile.TemporaryDirectory() as folder:
                rgba, got, took = quench(cli, path, image, folder)
            grid = rgba.shape[0] // SIDE, rgba.shape[1] // SIDE
            if rows * columns > 512:
                ok = grid[0] * grid[1] <= 512 and abs(np.log(
                    image.width / image.height * grid[0] / grid[1])) < .1
                print(f"{name}: {rows}x{columns} tokens made {grid[0]}x{grid[1]}, "
                      f"{took}: {'ok' if ok else 'FAIL'}")
                failed |= not ok
                continue
            values = np.where(rgba[..., 3:] > 0, rgba[..., :3].astype(np.float32), -1) / 127.5 - 1
            tiles = values.reshape(rows, SIDE, columns, SIDE, 3).transpose(0, 2, 1, 3, 4)
            off = np.abs(tiles.reshape(-1, SIDE, SIDE, 3) - np.array(made["pixel_values"]))
            levels = float(off.max() * 127.5)
            if want is None:  # the encoders see the same pixels, rounded or not
                seen = tiles.reshape(-1, SIDE, SIDE, 3).astype(np.float32)
                y = net(mx.array(seen), image_grid_thw=made["image_grid_thw"])
                mx.eval(y)
                want = np.array(y.astype(mx.float32))
            error = np.linalg.norm(got - want) / np.linalg.norm(want)
            worst = (np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)).max()
            # Quench premultiplies, which rounds a half-transparent pixel by a level.
            ok = levels < (1.01 if name == "clear" else .01) and worst < .01
            print(f"{name}: {rows}x{columns} tokens, pixels off by {levels:.3f} levels, features "
                  f"{error:.5f} (worst row {worst:.5f}), {took}: {'ok' if ok else 'FAIL'}")
            failed |= not ok
    sys.exit(failed)


if __name__ == "__main__":
    main()
