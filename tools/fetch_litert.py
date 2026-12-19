"""Install the optional macOS LiteRT-LM C SDK and Core AI dispatch library under build/.

No model, credentials or Python inference dependencies. With --archives,
read the two pinned archives locally instead of downloading them.
"""

import argparse
import hashlib
from pathlib import Path
import platform
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

SDK = ("https://github.com/google-ai-edge/LiteRT-LM/releases/download/v0.21.0/"
       "CLiteRTLM_mac.xcframework.zip",
       "66eaa42dd57674203788a013d002fc6ac16da82a2608b84ebe25f98ac5da224e")
PREBUILTS = ("https://storage.googleapis.com/litert/binaries/2.5.0/litert_prebuilts.zip",
             "e17725909bf89d57e2a03b8e2fc816cf362cce019f10344e4e939468aa197ebe")
DISPATCH = "libLiteRtDispatch_AppleCoreAI.dylib"
DISPATCH_SHA = "5bec59873fe750044e40c62d9027736a4f257bbfa284e00167c4871bd7bfc075"
BUILD = Path(__file__).resolve().parents[1] / "build"


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch for {path.name}")


def fetch(spec, dest, archives):
    url, digest = spec
    name = url.rsplit("/", 1)[1]
    if archives:
        path = archives / name
    else:
        path = dest / name
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=120) as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
    verify(path, digest)
    return ZipFile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("the Apple Core AI dispatch library requires Apple silicon")
    target = BUILD / "litert"
    if target.exists() or target.is_symlink():
        parser.error(f"{target} already exists, refusing to overwrite it")
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="litert-", dir=BUILD) as name:
        scratch = Path(name)
        lane = scratch / "litert"
        lane.mkdir()
        with fetch(SDK, scratch, args.archives) as sdk:
            sdk.extractall(lane)
        lib = lane / "CLiteRTLM_mac.xcframework/macos-arm64_x86_64/libCLiteRTLM_mac.dylib"
        lib.chmod(0o755)
        with fetch(PREBUILTS, scratch, args.archives) as binaries:
            with binaries.open(f"macos_arm64/{DISPATCH}") as src, (lane / DISPATCH).open("xb") as out:
                shutil.copyfileobj(src, out)
        verify(lane / DISPATCH, DISPATCH_SHA)
        (lane / DISPATCH).chmod(0o755)
        lane.rename(target)
    print(f"Installed to {target}. Run make build/quench_embed_lane.dylib")


if __name__ == "__main__":
    main()
