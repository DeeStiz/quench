"""WAV writer checks through build/audio.dylib (ctypes); CPU only.

Usage: python tests/audio_io_test.py build/audio.dylib

Writes PCM16, PCM24 and float32 files (mono, stereo, 5 channels; several
sample rates; many small appends), then parses them with an independent RIFF
reader and, for integer PCM, with Python's wave module. Also checks rounding
and clamping, rejection of non-finite samples, the odd-size pad byte, and the
0xFFFFFFFF size placeholders on an unseekable stream (a pipe).
"""

import ctypes as ct
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import wave

import numpy as np

PCM16, PCM24, FLOAT32 = 0, 1, 2


def library(path):
    lib = ct.CDLL(path)
    lib.qa_wav_create.argtypes = [ct.c_char_p, ct.c_uint32, ct.c_uint16, ct.c_int]
    lib.qa_wav_create.restype = ct.c_void_p
    lib.qa_wav_stream.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint16, ct.c_int]
    lib.qa_wav_stream.restype = ct.c_void_p
    lib.qa_wav_write.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_size_t]
    lib.qa_wav_frames.argtypes = [ct.c_void_p]
    lib.qa_wav_frames.restype = ct.c_uint64
    lib.qa_wav_close.argtypes = [ct.c_void_p]
    return lib


def parse(data):
    """Independent RIFF parse: (format tag, channels, rate, bits, fact frames, samples array)."""
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    riff = struct.unpack("<I", data[4:8])[0]
    pos, fmt, fact, payload = 12, None, None, None
    while pos + 8 <= len(data):
        tag, size = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body = data[pos + 8 : pos + 8 + size]
        if tag == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
            if fmt[0] == 3:
                assert size == 18 and body[16:18] == b"\0\0"
            else:
                assert size == 16
        elif tag == b"fact":
            fact = struct.unpack("<I", body)[0]
        elif tag == b"data":
            payload = body
            assert len(body) == size
        pos += 8 + size + (size & 1)
    assert pos == len(data) and riff == len(data) - 8, (pos, len(data), riff)
    tag, channels, rate, byte_rate, block, bits = fmt
    assert block == channels * bits // 8 and byte_rate == rate * block
    if tag == 3:
        assert fact == len(payload) // block
        samples = np.frombuffer(payload, "<f4")
    elif bits == 16:
        samples = np.frombuffer(payload, "<i2").astype(np.int64)
    else:
        raw = np.frombuffer(payload, np.uint8).reshape(-1, 3).astype(np.int64)
        samples = raw[:, 0] | raw[:, 1] << 8 | raw[:, 2] << 16
        samples = np.where(samples >= 1 << 23, samples - (1 << 24), samples)
    return tag, channels, rate, bits, samples.reshape(-1, channels)


def quantise(x, bits):
    full = 2.0 ** (bits - 1)
    return np.rint(x.astype(np.float64) * full).clip(-full, full - 1).astype(np.int64)


def write(lib, path, rate, channels, fmt, audio, pieces):
    w = lib.qa_wav_create(str(path).encode(), rate, channels, fmt)
    assert w
    for piece in np.array_split(audio, pieces):
        piece = np.ascontiguousarray(piece, np.float32)
        assert lib.qa_wav_write(w, piece.ctypes.data_as(ct.POINTER(ct.c_float)), len(piece)) == 0
    assert lib.qa_wav_frames(w) == len(audio)
    assert lib.qa_wav_close(w) == 0


def main():
    lib = library(sys.argv[1])
    rng = np.random.default_rng(5)
    tmp = Path(tempfile.mkdtemp(prefix="wav-", dir=os.environ.get("TMPDIR")))
    edges = np.array([1.0, -1.0, 1.5, -1.5, 0.5 / 32768, 1.5 / 32768, -0.5 / 32768, 0.0], np.float32)
    count = 0
    for fmt, bits in ((PCM16, 16), (PCM24, 24), (FLOAT32, 32)):
        for channels in (1, 2, 5):
            for rate, frames, pieces in ((48000, 4801, 7), (44100, 1, 1), (8000, 333, 333), (96000, 0, 1)):
                audio = (rng.uniform(-1.2, 1.2, (frames, channels))).astype(np.float32)
                if frames >= 8:
                    audio[:8, 0] = edges
                path = tmp / f"t{bits}_{channels}_{rate}.wav"
                write(lib, path, rate, channels, fmt, audio, pieces)
                tag, ch, sr, b, got = parse(path.read_bytes())
                assert (tag, ch, sr, b) == (3 if fmt == FLOAT32 else 1, channels, rate, bits)
                assert got.shape == (frames, channels)
                if fmt == FLOAT32:
                    assert (got == audio).all()
                else:
                    assert (got == quantise(audio, bits)).all()
                    with wave.open(str(path)) as reader:  # the standard library agrees
                        assert reader.getnchannels() == channels and reader.getframerate() == rate
                        assert reader.getsampwidth() == bits // 8 and reader.getnframes() == frames
                count += 1
    # Rounding and clamping at the edges, PCM16: 1.0 -> 32767, -1.0 -> -32768, ties to even.
    assert (quantise(edges, 16).tolist() == [32767, -32768, 32767, -32768, 0, 2, 0, 0])
    # Non-finite samples are rejected and poison the writer.
    w = lib.qa_wav_create(str(tmp / "nan.wav").encode(), 48000, 2, PCM16)
    bad = np.array([0.1, np.nan], np.float32)
    assert lib.qa_wav_write(w, bad.ctypes.data_as(ct.POINTER(ct.c_float)), 1) != 0
    ok = np.zeros(2, np.float32)
    assert lib.qa_wav_write(w, ok.ctypes.data_as(ct.POINTER(ct.c_float)), 1) != 0
    assert lib.qa_wav_close(w) != 0
    assert not lib.qa_wav_create(str(tmp / "x.wav").encode(), 0, 2, PCM16)
    assert not lib.qa_wav_create(str(tmp / "x.wav").encode(), 48000, 0, PCM16)
    assert not lib.qa_wav_create(str(tmp / "missing" / "x.wav").encode(), 48000, 2, PCM16)
    # Unseekable stream: placeholders stay, the payload is intact.
    libc = ct.CDLL(None)
    libc.fdopen.argtypes = [ct.c_int, ct.c_char_p]
    libc.fdopen.restype = ct.c_void_p
    libc.fclose.argtypes = [ct.c_void_p]
    read_fd, write_fd = os.pipe()
    chunks = []
    reader = threading.Thread(target=lambda: chunks.append(os.fdopen(read_fd, "rb").read()))
    reader.start()
    stream = libc.fdopen(write_fd, b"wb")
    w = lib.qa_wav_stream(stream, 48000, 2, FLOAT32)
    audio = rng.standard_normal((1000, 2)).astype(np.float32)
    assert lib.qa_wav_write(w, audio.ctypes.data_as(ct.POINTER(ct.c_float)), 1000) == 0
    assert lib.qa_wav_close(w) == 0
    libc.fclose(stream)
    reader.join()
    data = chunks[0]
    assert struct.unpack("<I", data[4:8])[0] == 0xFFFFFFFF
    assert data[50:54] == b"data" and struct.unpack("<I", data[54:58])[0] == 0xFFFFFFFF
    assert (np.frombuffer(data[58:], "<f4").reshape(-1, 2) == audio).all()
    print(f"wav: {count} PCM16/PCM24/float32 files (1, 2, 5 channels; 8-96 kHz; 0-4801 frames in up to "
          f"333 appends) parse back exactly; clamping, NaN rejection and pipe placeholders ok")


if __name__ == "__main__":
    main()
