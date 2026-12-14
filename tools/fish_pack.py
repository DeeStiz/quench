"""Stream the pinned Thinker into Quench's expert-only affine Q4 format."""
import argparse
import concurrent.futures
import contextlib
import io
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

REV = "ef956067ef3ec89fc59d9391719b5472854d8a59"
REPO = "fishaudio/realtime1-mini-thinker"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
CURL = ["curl", "-fsSL", "--proto", "=https", "--connect-timeout", "30",
        "--speed-limit", "1024", "--speed-time", "120"]
SHARDS = [f"model-{i:05d}-of-00015.safetensors" for i in range(1, 16)]


def q4(data):
    """64 weights per group: FP16 scale and minimum, then low nibble first."""
    x = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4").reshape(-1, 64)
    lo = x.min(axis=1, keepdims=True)
    scale = (x.max(axis=1, keepdims=True) - lo) / 15
    result = np.empty((len(x), 36), np.uint8)
    result[:, :4].view("<f2")[:] = np.concatenate([scale, lo], axis=1)
    if not np.isfinite(result[:, :4].view("<f2")).all():
        raise ValueError("non-finite quantization parameter")
    x -= lo
    x /= np.where(scale == 0, 1, scale)
    codes = np.rint(x).clip(0, 15).astype(np.uint8)
    result[:, 4:] = codes[:, ::2] | (codes[:, 1::2] << 4)
    return result.tobytes()


def convert(src, dst, size, sha):
    digest = hashlib.sha256()

    def read(n):
        data = src.read(n)
        if len(data) != n:
            raise ValueError("truncated source shard")
        digest.update(data)
        return data

    length = int.from_bytes(read(8), "little")
    if not 0 < length <= 8 << 20:
        raise ValueError("invalid safetensors header")
    header = json.loads(read(length))
    header.pop("__metadata__", None)
    order = sorted(header, key=lambda k: header[k]["data_offsets"][0])
    output = {}
    end = offset = 0
    for name in order:
        t = header[name]
        start, stop = t["data_offsets"]
        shape = t["shape"]
        n = stop - start
        if (start != end or stop > size - length - 8 or t["dtype"] != "BF16"
                or n <= 0 or n != 2 * math.prod(shape)):
            raise ValueError(f"unexpected source layout for {name}")
        end = stop
        if name.startswith("mtp."):
            continue
        dtype = "BF16"
        if ".mlp.experts." in name:
            if len(shape) != 3 or shape[2] % 64:
                raise ValueError(name)
            dtype = "U32"
            shape = [*shape[:2], shape[2] // 64 * 9]
            n = math.prod(shape) * 4
        output[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset+n])
        offset += n
    if end + length + 8 != size or not output:
        raise ValueError("unexpected source size")
    buf = json.dumps(output, separators=(",", ":")).encode()
    buf += b" " * (-len(buf) % 64)
    dst.write(len(buf).to_bytes(8, "little"))
    dst.write(buf)
    for name in order:
        a, b = header[name]["data_offsets"]
        while a < b:
            data = read(min(b-a, 8 << 20))
            a += len(data)
            if name in output:
                dst.write(q4(data) if output[name]["dtype"] == "U32" else data)
    if src.read(1) or digest.hexdigest() != sha:
        raise ValueError("source SHA256 mismatch")
    return list(output)


def install(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


@contextlib.contextmanager
def ranges(url, size):
    # Bounded read-ahead. Consume ranges in offset order to verify the complete
    # source against its LFS digest before publishing any output.
    step = 16 << 20
    def fetch(offset):
        end = min(size, offset+step)
        data = subprocess.check_output(CURL + ["--retry", "3", "--max-filesize", str(end-offset),
                                               "--range", f"{offset}-{end-1}", url])
        if len(data) != end-offset:
            raise ValueError("incomplete range")
        return data

    class Stream:
        def __init__(self, chunks):
            self.chunks = chunks
            self.chunk = io.BytesIO()

        def read(self, n):
            result = self.chunk.read(n)
            while len(result) < n:
                data = next(self.chunks, None)
                if data is None:
                    break
                self.chunk = io.BytesIO(data)
                result += self.chunk.read(n-len(result))
            return result

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        chunks = pool.map(fetch, range(0, size, step), buffersize=8)
        yield Stream(chunks)


def download(out, name, meta):
    target = out / name
    record = out / (name + ".json")
    if target.exists():
        info = json.loads(record.read_bytes())
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"invalid local shard {name}")
        return info["names"]
    if shutil.disk_usage(out).free < 8_000_000_000:
        raise RuntimeError("low disk space, free space and rerun to resume")
    print(f"Streaming {name}", flush=True)
    with tempfile.NamedTemporaryFile(dir=out, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            with ranges(BASE + name, meta["size"]) as src:
                names = convert(src, tmp, meta["size"], meta["lfs"]["sha256"])
            tmp.flush()
            tmp.seek(0)
            digest = hashlib.file_digest(tmp, "sha256").hexdigest()
            install(record, json.dumps(dict(names=names, sha256=digest)).encode())
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--audio-only", action="store_true",
                        help="stage the audio encoder shard for testing")
    args = parser.parse_args()
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    marker = out / ".quench-fish-q4-v1"
    if any(out.iterdir()) and (not marker.is_file() or marker.read_text() != REV):
        parser.error("use an empty directory or resume the same revision")
    install(marker, REV.encode())
    meta = json.loads(subprocess.check_output(
        CURL + [f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"]))
    files = {x["rfilename"]: x for x in meta["siblings"]}
    for name in ("LICENSE", "README.md", "config.json", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja"):
        data = subprocess.check_output(CURL + [BASE + name])
        entry = files[name]
        if "lfs" in entry:
            ok = hashlib.sha256(data).hexdigest() == entry["lfs"]["sha256"]
        else:
            ok = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() == entry["blobId"]
        if not ok:
            raise ValueError(f"checksum mismatch for {name}")
        install(out / name, data)
    index = {}
    for name in reversed(SHARDS):
        for key in download(out, name, files[name]):
            if key in index:
                raise ValueError(f"duplicate tensor {key}")
            index[key] = name
        if args.audio_only:
            break
    if not args.audio_only or not (out / "model.safetensors.index.json").exists():
        install(out / "model.safetensors.index.json", json.dumps({
            "metadata": {"quench_fish": "q4-v1", "source": REV}, "weight_map": index
        }).encode())


if __name__ == "__main__":
    main()
