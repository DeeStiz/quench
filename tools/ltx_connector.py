"""Extract the LTX 2.5 audio/video connectors from the pinned transformer, offline."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import tempfile

from media_pack import PACKS

OUTPUT = "ltx-2.5-connectors.gguf"
SHA256 = "e39ff96ae8a01cd5a9b996176d28dcfb8e17ba85767f7c960d28df3d0100a338"


def extract(source, target):
    # This is a fixed GGUF v3 layout. Reject other inputs before parsing.
    if hashlib.file_digest(source, "sha256").hexdigest() != PACKS["ltx-2.5"][0][-1]:
        raise ValueError("Expected the pinned LTX-2.5 transformer")
    source.seek(0)

    def number(fmt):
        return struct.unpack(fmt, source.read(struct.calcsize(fmt)))[0]

    def string():
        return source.read(number("<Q")).decode()

    magic, version, count, metadata = struct.unpack("<4sIQQ", source.read(24))
    for _ in range(metadata):
        string()
        kind = number("<I")
        if kind == 8:
            string()
        elif kind == 4:
            number("<I")
        else:
            raise ValueError("Unexpected GGUF metadata type")
    end_metadata = source.tell()
    tensors = []
    for _ in range(count):
        begin = source.tell()
        name = string()
        source.seek(8 * number("<I") + 4, os.SEEK_CUR)
        offset = number("<Q")
        tensors.append((offset, name, begin, source.tell()))
    data = (source.tell() + 31) & ~31
    tensors.sort()
    tensors.append((source.seek(0, os.SEEK_END) - data, "", 0, 0))

    # Retain the original metadata (including the license), tensor types,
    # alignment padding and payload bytes. Only the directory offsets change.
    selected = [(offset, start, end, tensors[i+1][0] - offset)
                for i, (offset, name, start, end) in enumerate(tensors[:-1])
                if "embeddings_connector." in name or "caption_projection." in name]
    target.write(struct.pack("<4sIQQ", magic, version, len(selected), metadata))
    source.seek(24)
    target.write(source.read(end_metadata - 24))
    cursor = 0
    for _, start, end, size in selected:
        source.seek(start)
        target.write(source.read(end - start - 8))
        target.write(struct.pack("<Q", cursor))
        cursor += size
    target.write(bytes(-target.tell() % 32))
    for offset, _, _, size in selected:
        source.seek(data + offset)
        target.write(source.read(size))
    target.seek(0)
    if hashlib.file_digest(target, "sha256").hexdigest() != SHA256:
        raise ValueError("Connector checksum mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    model = root / Path(PACKS["ltx-2.5"][0][2]).name
    out = root / OUTPUT
    if out.exists():
        with out.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == SHA256:
                return
        raise FileExistsError(out)
    with model.open("rb") as source, tempfile.NamedTemporaryFile(dir=root) as target:
        extract(source, target)
        os.link(target.name, out)


if __name__ == "__main__":
    main()
