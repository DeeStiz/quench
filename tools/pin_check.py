"""Verify the precise local oMLX wheel and checkpoint used for the reference run."""

import hashlib
import json
import zipfile
from importlib.metadata import distribution
from pathlib import Path

from capture_inputs import PINS, shard_identity

PIN = "9f86abb63f5c23066933cc9a96e0f35e4b3c40c7"
WHEEL_SHA256 = "a1bef864a95a7c2984f2892b8de2c39a19f435912ee079f175f949293a91dd54"
# github.com/jundot/omlx release v0.8.6rc1 (commit PIN): oMLX-0.8.6rc1-macos26-27.dmg.
# Run the reference with the Python inside that app, which loads its compiled kernels.
RELEASE = "0.8.6rc1"
RELEASE_DMG_SHA256 = "409b8dfac8374c03332325c8ce4ed34340e07a0a4d6e50b865bddc8774497f1c"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_wheel(wheel):
    if digest(wheel) != WHEEL_SHA256:
        raise ValueError("expected the wheel saved with the pinned reference run")
    import omlx

    package = Path(omlx.__file__).resolve().parent
    if distribution("omlx").version != "0.8.6rc1":
        raise ValueError("unexpected oMLX distribution")
    with zipfile.ZipFile(wheel) as archive:
        for entry in archive.namelist():
            if entry.startswith("omlx/") and not entry.endswith("/"):
                with archive.open(entry) as stream:
                    expected = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest(package.parent / entry) != expected:
                    raise ValueError(f"installed wheel member differs: {entry}")


def verify(checkpoint, inputs, wheel):
    if inputs["reference_target"]["commit"] != PIN or inputs["metadata_sha256"] != PINS:
        raise ValueError("unexpected checkpoint metadata or reference revision")
    verify_wheel(wheel)
    for name, expected in PINS.items():
        if digest(checkpoint / name) != expected:
            raise ValueError(f"checkpoint metadata differs: {name}")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())
    if set(index["weight_map"].values()) != inputs["shards"].keys():
        raise ValueError("incomplete shard inventory")
    for name, expected in inputs["shards"].items():
        if shard_identity(checkpoint / name) != expected:
            raise ValueError(f"checkpoint shard differs: {name}")


def verify_gate_bundle(checkpoint, bundle):
    """Verify the frozen gate inputs before loading weights or measuring either arm."""
    inventory = bundle / "sha256.json"
    if (
        digest(inventory)
        != "7ba0f98ca43376b379352b26f9218704580f054e0f048b46fd4eed51b550e2d0"
    ):
        raise ValueError("unexpected gate fixture inventory")
    hashes = json.loads(inventory.read_bytes())
    for name in ("inputs.json", "identity.json", "chunks/hashes.json"):
        if digest(bundle / name) != hashes[name]:
            raise ValueError(f"bundle member digest mismatch: {name}")
    (wheel,) = (bundle / "wheels").glob("*.whl")
    verify(checkpoint, json.loads((bundle / "inputs.json").read_bytes()), wheel)
    return json.loads((bundle / "identity.json").read_bytes())


def verify_release(checkpoint):
    """Check the running oMLX is release 0.8.6rc1 with its compiled kernels, and the checkpoint metadata."""
    import importlib
    import mlx.core as mx
    import omlx

    if omlx.__version__ != RELEASE or mx.__version__ != "0.32.5":
        raise ValueError(f"expected oMLX {RELEASE} with MLX 0.32.5, got {omlx.__version__} / {mx.__version__}")
    for kernel in ("attention", "quant_matmul", "sparse_index"):
        importlib.import_module(f"omlx.custom_kernels.{kernel}._ext")
    for name, expected in PINS.items():
        if digest(checkpoint / name) != expected:
            raise ValueError(f"checkpoint metadata differs: {name}")
    return dict(omlx=omlx.__version__, commit=PIN, mlx=mx.__version__, omlx_path=str(Path(omlx.__file__).parent))
