"""Write the ACE-Music loop's initial-state table as a safetensors sidecar.

ACE-Music-V1-Flash ships no ``lm/loop/initial_state.safetensors``. Without it the
upstream loop (acemusic/lm/flash_loop.py, ``_Loop``) draws the table at load time:

    initial = mx.random.normal((24576, width), dtype=mx.bfloat16, key=mx.random.key(42))
    initial = initial / math.sqrt(width)

and prefers the sidecar when one exists. Quench reads the sidecar instead of
reproducing MLX's random number generator in C, so this tool computes exactly that
expression with MLX on the CPU device and saves it (tensor ``initial_state``, BF16).

    python tools/ace_loop_initial_state.py LM_DIR            # writes LM_DIR/loop/initial_state.safetensors
    python tools/ace_loop_initial_state.py LM_DIR --output PATH [--rows N] [--width W]
    python tools/ace_loop_initial_state.py --compare-devices  # CPU vs GPU draws on small shapes

The width defaults to config.json's hidden size. ``--compare-devices`` uses the GPU for a
few MB-sized draws; the full table is only ever drawn on the CPU here.

Device caveat (measured with MLX 0.32.5): CPU and GPU draws of the same shape agree bit
for bit on most shapes but not all; a (512, 2048) draw differed in 1 of 1,048,576 BF16
values (one rounding step). Upstream draws on the default device (the GPU on Apple
silicon) when the sidecar is missing, so this CPU table can differ from that in a few
values; with the sidecar present upstream and Quench read the same table.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)

ROWS = 24576
SEED = 42


def draw(rows, width, device=None):
    """The upstream expression, evaluated on device (CPU unless given)."""
    with mx.stream(device or mx.cpu):
        table = mx.random.normal((rows, width), dtype=mx.bfloat16, key=mx.random.key(SEED))
        table = table / math.sqrt(width)
        mx.eval(table)
    return table


def digest(array):
    return hashlib.sha256(memoryview(array.view(mx.uint16))).hexdigest()


def compare_devices():
    """Bit equality of CPU and GPU draws on small shapes (the GPU draws are MB-sized)."""
    if not mx.metal.is_available():
        print(json.dumps({"compare_devices": "no GPU"}))
        return 1
    status = 0
    for shape in ((64, 2048), (512, 2048), (777, 333)):
        cpu = draw(*shape)
        gpu = draw(*shape, device=mx.gpu)
        same = bool(mx.array_equal(cpu.view(mx.uint16), gpu.view(mx.uint16)).item())
        differ = (cpu.view(mx.uint16) != gpu.view(mx.uint16)).reshape(-1).tolist()
        where = [i for i, d in enumerate(differ) if d]
        flat_cpu, flat_gpu = cpu.reshape(-1), gpu.reshape(-1)
        print(json.dumps({"shape": list(shape), "bit_equal": same, "mismatched": len(where),
                          "examples": [{"index": i, "cpu": flat_cpu[i].item(), "gpu": flat_gpu[i].item()}
                                       for i in where[:4]],
                          "cpu_sha256": digest(cpu), "gpu_sha256": digest(gpu)}))
        status |= not same
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("lm", nargs="?", help="LM directory (holds config.json and loop/)")
    parser.add_argument("--output", help="output path (default LM/loop/initial_state.safetensors)")
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--width", type=int, help="hidden size (default from config.json)")
    parser.add_argument("--compare-devices", action="store_true")
    args = parser.parse_args()
    if args.compare_devices:
        return compare_devices()
    if not args.lm and not (args.output and args.width):
        parser.error("give LM_DIR, or --output and --width")
    width = args.width
    if width is None:
        config = json.loads((Path(args.lm) / "config.json").read_text())
        width = config.get("text_config", config)["hidden_size"]
    output = Path(args.output) if args.output else Path(args.lm) / "loop" / "initial_state.safetensors"
    table = draw(args.rows, width)
    output.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output), {"initial_state": table},
                        metadata={"source": "mx.random.normal((rows, width), bfloat16, key(42)) / sqrt(width)",
                                  "device": "cpu", "mlx": mx.__version__})
    print(json.dumps({"output": str(output), "shape": [args.rows, width], "dtype": "bfloat16",
                      "sha256": digest(table), "mlx": mx.__version__}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
