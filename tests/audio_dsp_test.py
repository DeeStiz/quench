"""Audio DSP checks through build/audio.dylib (ctypes).

Usage:
    python tests/audio_dsp_test.py build/audio.dylib cpu
    python tests/audio_dsp_test.py build/audio.dylib gpu build/stages.metallib

cpu: the kernel signature table against src/audio_dsp.metal and the registry;
     the inverse real FFT and centred overlap-add against NumPy (torch.istft
     center=True semantics) and an STFT round trip.
gpu: convolution, transposed convolution, activations and the axis swap on
     MB-sized random buffers against float64 NumPy references.
"""

import ctypes as ct
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", ct.c_uint32 * 15), ("params", ct.c_uint32 * 8),
                ("groups", ct.c_uint32 * 3), ("width", ct.c_uint32), ("count", ct.c_uint8)]


class Ops(ct.Structure):
    _fields_ = [("ops", ct.POINTER(Op)), ("count", ct.c_uint32), ("capacity", ct.c_uint32),
                ("fast_conv", ct.c_int)]


class Tensor(ct.Structure):
    _fields_ = [("buffer", ct.c_uint32), ("batch", ct.c_uint32), ("height", ct.c_uint32),
                ("width", ct.c_uint32), ("channels", ct.c_uint32)]


class Conv(ct.Structure):
    _fields_ = [(n, ct.c_uint32) for n in ("weight", "bias", "in_channels", "out_channels", "kernel_h",
                                           "kernel_w", "stride_h", "stride_w", "pad_h", "pad_w")]


NONE = 0xFFFFFFFF
F = ct.POINTER(ct.c_float)


def library(path):
    lib = ct.CDLL(path)
    lib.qa_dsp_signatures.argtypes = [ct.POINTER(ct.c_uint32)]
    lib.qa_dsp_signatures.restype = ct.POINTER(Signature)
    lib.qa_dsp_register.restype = ct.c_int
    lib.qd_lookup.argtypes = [ct.c_char_p]
    lib.qd_lookup.restype = ct.POINTER(Signature)
    lib.qd_registered_signature_at.argtypes = [ct.c_uint32]
    lib.qd_registered_signature_at.restype = ct.POINTER(Signature)
    lib.qa_istft_new.argtypes = [ct.c_uint32, ct.c_uint32, F]
    lib.qa_istft_new.restype = ct.c_void_p
    lib.qa_istft_free.argtypes = [ct.c_void_p]
    lib.qa_irfft_frames.argtypes = [ct.c_void_p, F, ct.c_uint32, ct.c_uint32, ct.c_size_t, F]
    lib.qa_overlap_add.argtypes = [ct.c_void_p, F, ct.c_uint32, ct.c_size_t, ct.c_size_t, F, ct.c_size_t]
    lib.stage_open.argtypes = [ct.c_char_p]
    lib.stage_buffer.argtypes = [ct.c_size_t]
    lib.stage_data.argtypes = [ct.c_uint]
    lib.stage_data.restype = ct.c_void_p
    lib.qa_conv2d.argtypes = [ct.POINTER(Ops), Tensor, ct.POINTER(Conv), ct.c_uint32, Tensor]
    lib.qa_conv_transpose2d.argtypes = lib.qa_conv2d.argtypes
    lib.qa_conv_out.argtypes = [ct.c_uint32] * 3
    lib.qa_conv_out.restype = ct.c_uint32
    lib.qa_conv_transpose_out.argtypes = [ct.c_uint32] * 4
    lib.qa_conv_transpose_out.restype = ct.c_uint32
    lib.qa_activation.argtypes = [ct.POINTER(Ops), ct.c_int, ct.c_uint32, ct.c_uint32, ct.c_uint64,
                                  ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_float]
    lib.qa_swap_axes.argtypes = [ct.POINTER(Ops)] + [ct.c_uint32] * 6
    lib.qa_submit.argtypes = [ct.POINTER(Ops)]
    lib.qa_submit.restype = ct.c_double
    lib.qa_ops_free.argtypes = [ct.POINTER(Ops)]
    return lib


def ptr(a):
    return a.ctypes.data_as(F)


# ---- CPU -----------------------------------------------------------------------------

def check_signatures(lib):
    import mlx.core as mx  # native_stages imports MLX; keep it off the GPU

    mx.set_default_device(mx.cpu)
    from native_stages import kernel_signatures  # the repo's MSL signature parser

    parsed = kernel_signatures()
    count = ct.c_uint32()
    table = lib.qa_dsp_signatures(ct.byref(count))
    names = []
    for i in range(count.value):
        entry = table[i]
        name = entry.name.decode()
        names.append(name)
        writes = {s for s in range(16) if entry.writes >> s & 1}
        assert name in parsed, f"{name} not in the .metal sources"
        assert (entry.count, writes) == (parsed[name][0], set(parsed[name][1])), name
        assert entry.byte_reads == 0, name
    metal = {k for k in parsed if k.startswith("qa_")}
    assert metal == set(names), f"kernels without a table entry: {metal - set(names)}"
    assert lib.qa_dsp_register() == 0 and lib.qa_dsp_register() == 0
    for name in names:
        found = lib.qd_lookup(name.encode())
        assert found and found.contents.name.decode() == name, name
    registered = []
    while lib.qd_registered_signature_at(len(registered)):
        registered.append(lib.qd_registered_signature_at(len(registered)).contents.name.decode())
    assert registered == names, registered  # registering twice is a no-op
    print(f"signatures: {len(names)} audio kernels match audio_dsp.metal and the registry")


def irfft_reference(spectrum, n):
    """numpy irfft with bins beyond the given ones zero."""
    full = np.zeros(spectrum.shape[:-1] + (n // 2 + 1,), complex)
    full[..., : spectrum.shape[-1]] = spectrum
    return np.fft.irfft(full, n=n)


def istft_reference(blocks, n, hop, window, first, count):
    """torch.istft(center=True) overlap-add of time blocks [frames, n], float64."""
    frames = blocks.shape[0]
    total = n + hop * (frames - 1)
    signal = np.zeros(total)
    norm = np.zeros(total)
    for f in range(frames):
        signal[f * hop : f * hop + n] += blocks[f] * window
        norm[f * hop : f * hop + n] += window * window
    with np.errstate(invalid="ignore", divide="ignore"):
        audio = signal / norm
    return audio[n // 2 + first : n // 2 + first + count]


def check_istft(lib):
    rng = np.random.default_rng(7)
    worst = 0.0
    for n, hop, frames, bins, custom in ((4096, 480, 37, 2048, False), (4096, 480, 70, 2049, False),
                                         (1920, 480, 21, 700, True), (16, 4, 9, 9, False),
                                         (960, 240, 3, 481, True)):
        window = (np.sqrt(np.hanning(n + 1)[:n]) if custom else
                  0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
        plan = lib.qa_istft_new(n, hop, ptr(window) if custom else None)
        assert plan, (n, hop)
        spec = (rng.standard_normal((frames, bins)) + 1j * rng.standard_normal((frames, bins))).astype(np.complex64)
        interleaved = np.ascontiguousarray(spec.view(np.float32).reshape(frames, 2 * bins))
        stride = 2 * bins + 6  # a padded frame stride
        padded = np.zeros((frames, stride), np.float32)
        padded[:, : 2 * bins] = interleaved
        blocks = np.zeros((frames, n), np.float32)
        assert lib.qa_irfft_frames(plan, ptr(padded), frames, bins, stride, ptr(blocks)) == 0
        expect = irfft_reference(spec.astype(np.complex128), n)
        err = np.abs(blocks - expect).max() / np.abs(expect).max()
        assert err < 2e-6, ("irfft", n, err)
        # Whole un-trimmed range and a window inside it, with an output stride of 2 (stereo).
        length = hop * (frames - 1)
        for first, count in ((0, length), (hop + 3, min(5 * hop, length - hop - 3))):
            out = np.full(2 * count, 99.0, np.float32)
            assert lib.qa_overlap_add(plan, ptr(blocks), frames, first, count, ptr(out), 2) == 0
            ref = istft_reference(blocks.astype(np.float64), n, hop, window.astype(np.float64), first, count)
            got = out[::2]
            assert (out[1::2] == 99.0).all()
            assert np.isfinite(ref).all()
            e = np.abs(got - ref).max() / np.abs(ref).max()
            assert e < 2e-6, ("overlap-add", n, first, e)
            worst = max(worst, err, e)
        lib.qa_istft_free(plan)

    # Round trip: centred STFT (zero padding, so check covered interior samples) then iSTFT.
    n, hop = 4096, 480
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    x = rng.standard_normal(48000)
    padded = np.pad(x, (n // 2, n // 2))
    frames = 1 + (len(padded) - n) // hop
    stft = np.stack([np.fft.rfft(padded[f * hop : f * hop + n] * window) for f in range(frames)])
    spec = np.ascontiguousarray(stft.astype(np.complex64).view(np.float32).reshape(frames, -1))
    plan = lib.qa_istft_new(n, hop, None)
    blocks = np.zeros((frames, n), np.float32)
    assert lib.qa_irfft_frames(plan, ptr(spec), frames, n // 2 + 1, n + 2, ptr(blocks)) == 0
    out = np.zeros(len(x), np.float32)
    assert lib.qa_overlap_add(plan, ptr(blocks), frames, 0, len(x), ptr(out), 1) == 0
    lib.qa_istft_free(plan)
    rt = np.abs(out[n:-n] - x[n:-n]).max()
    assert rt < 1e-5, rt
    print(f"istft: irfft and overlap-add within {worst:.2e} (relative to peak) of NumPy float64 "
          f"over 5 FFT sizes/windows; STFT round trip max error {rt:.2e}")


# ---- GPU -----------------------------------------------------------------------------

class Device:
    def __init__(self, lib, metallib):
        self.lib = lib
        assert lib.stage_open(metallib.encode()) == 0
        assert lib.qa_dsp_register() == 0
        self.bytes = 0

    def upload(self, array):
        array = np.ascontiguousarray(array, np.float32)
        h = self.lib.stage_buffer(max(4, array.nbytes))
        assert h >= 0
        self.bytes += array.nbytes
        ct.memmove(self.lib.stage_data(h), array.ctypes.data, array.nbytes)
        return h

    def empty(self, shape):
        return self.upload(np.full(shape, np.nan, np.float32))

    def read(self, h, shape):
        size = int(np.prod(shape))
        return np.ctypeslib.as_array(ct.cast(self.lib.stage_data(h), F), (size,)).reshape(shape).copy()

    def run(self, record, what="", fast=False):
        ops = Ops()
        ops.fast_conv = fast
        assert record(ct.byref(ops)) == 0, f"recording failed: {what}"
        assert self.lib.qa_submit(ct.byref(ops)) >= 0
        self.lib.qa_ops_free(ct.byref(ops))


def conv_reference(x, w, b, pad, stride, transposed, out_hw):
    """float64 NHWC convolution; transposed follows ConvTranspose2d with w [out, kh, kw, in]."""
    x, w = x.astype(np.float64), w.astype(np.float64)
    batch, h, wd, _ = x.shape
    cout, kh, kw, _ = w.shape
    ho, wo = out_hw
    y = np.zeros((batch, ho, wo, cout))
    for kt in range(kh):
        for kf in range(kw):
            contrib = x @ w[:, kt, kf, :].T  # [b, h, w, out] at input positions
            if transposed:
                ot = stride[0] * np.arange(h) + kt - pad[0]
                of = stride[1] * np.arange(wd) + kf - pad[1]
                mt, mf = (ot >= 0) & (ot < ho), (of >= 0) & (of < wo)
                y[:, ot[mt][:, None], of[mf][None, :]] += contrib[:, mt][:, :, mf]
            else:
                qt = np.arange(ho) - pad[0] + kt
                qf = np.arange(wo) - pad[1] + kf
                mt, mf = (qt >= 0) & (qt < h), (qf >= 0) & (qf < wd)
                y[:, np.arange(ho)[mt][:, None], np.arange(wo)[mf][None, :]] += contrib[:, qt[mt]][:, :, qf[mf]]
    if b is not None:
        y += b
    return y


def check_conv(dev, rng):
    lib = dev.lib
    worst = 0.0
    cases = [
        # batch, h, w, cin, cout, kernel, stride, pad, transposed, bias, residual
        (2, 5, 7, 32, 128, (3, 3), (1, 1), (1, 1), False, True, True),
        (1, 7, 8, 64, 64, (4, 4), (2, 2), (1, 1), True, False, True),
        (2, 3, 16, 16, 64, (3, 8), (1, 4), (1, 2), True, True, False),
        (2, 5, 7, 13, 70, (3, 3), (1, 1), (1, 1), False, True, True),
        (1, 33, 1, 128, 96, (1, 1), (1, 1), (0, 0), False, True, False),     # bottleneck-like 1-D
        (1, 9, 6, 20, 64, (3, 1), (1, 1), (1, 0), False, False, True),
        (2, 6, 40, 12, 2, (7, 7), (1, 1), (3, 3), False, True, False),       # narrow head
        (1, 6, 5, 3, 5, (5, 3), (1, 1), (0, 1), False, True, True),           # narrow, unpadded rows
        (2, 4, 8, 24, 32, (4, 4), (2, 2), (1, 1), True, True, True),          # decoder_stream 0/1
        (2, 3, 8, 16, 16, (3, 4), (1, 2), (1, 1), True, True, True),          # stride (1, 2)
        (2, 3, 16, 16, 8, (3, 8), (1, 4), (1, 2), True, True, True),          # stride (1, 4)
        (1, 5, 8, 20, 72, (3, 3), (1, 1), (1, 1), True, True, False),         # pre_split (1, 1)
        (1, 4, 5, 6, 17, (3, 5), (2, 3), (0, 2), True, False, False),         # general stride/kernel
    ]
    for batch, h, wd, cin, cout, k, s, p, transposed, has_bias, has_res in cases:
        x = rng.standard_normal((batch, h, wd, cin)).astype(np.float32)
        w = (rng.standard_normal((cout,) + k + (cin,)) / np.sqrt(k[0] * k[1] * cin)).astype(np.float32)
        b = rng.standard_normal(cout).astype(np.float32) if has_bias else None
        if transposed:
            ho, wo = (lib.qa_conv_transpose_out(n, kk, ss, pp) for n, kk, ss, pp in zip((h, wd), k, s, p))
        else:
            ho, wo = (lib.qa_conv_out(n, kk, pp) for n, kk, pp in zip((h, wd), k, p))
        ref = conv_reference(x, w, b, p, s, transposed, (ho, wo))
        res = None
        if has_res:
            rh, rw = -(-ho // s[0]), -(-wo // s[1])
            res = rng.standard_normal((batch, rh, rw, cout)).astype(np.float32)
            up = res.repeat(s[0], axis=1).repeat(s[1], axis=2)[:, :ho, :wo]
            ref = ref + up
        xb, wb = dev.upload(x), dev.upload(w)
        bb = dev.upload(b) if has_bias else NONE
        rb = dev.upload(res) if has_res else NONE
        yb = dev.empty((batch, ho, wo, cout))
        conv = Conv(wb, bb, cin, cout, k[0], k[1], s[0], s[1], p[0], p[1])
        fn = lib.qa_conv_transpose2d if transposed else lib.qa_conv2d
        def record(ops):
            return fn(ops, Tensor(xb, batch, h, wd, cin), ct.byref(conv), rb,
                      Tensor(yb, batch, ho, wo, cout))

        for fast in (False, True):
            shape = (batch, h, wd, cin, cout, k, s, p, transposed, fast)
            dev.run(record, shape, fast=fast)
            got = dev.read(yb, (batch, ho, wo, cout))
            if fast and cin % 16 == 0 and cout % 64 == 0:
                ref = conv_reference(x.astype(np.float16), w.astype(np.float16),
                                     b, p, s, transposed, (ho, wo))
                if has_res:
                    ref += up
            err = np.abs(got - ref).max() / np.abs(ref).max()
            assert np.isfinite(got).all() and err < 1e-5, (shape, err)
            worst = max(worst, err)
    # Rejected shapes record nothing.
    ops = Ops()
    bad = Conv(0, NONE, 3, 4, 3, 3, 1, 1, 1, 1)
    assert lib.qa_conv2d(ct.byref(ops), Tensor(0, 1, 4, 4, 5), ct.byref(bad), NONE, Tensor(0, 1, 4, 4, 4)) != 0
    assert ops.count == 0
    print(f"conv: {len(cases)} ordinary/transposed shapes within {worst:.2e} (relative to peak) of float64")


def check_activations(dev, rng):
    lib = dev.lib
    worst = 0.0
    x = (rng.standard_normal((3, 5, 7, 6)) * 3).astype(np.float32)
    xd = x.astype(np.float64)
    alpha = rng.uniform(0.3, 2.0, 7).astype(np.float32)
    beta = rng.uniform(0.1, 1.5, 7).astype(np.float32)
    cases = [
        (0, 6, 7, 0.0, xd + beta[:, None] * np.sin(xd * alpha[:, None]) ** 2),  # per frequency bin
        (1, 0, 0, 0.0, xd / (1 + np.exp(-xd))),
        (2, 0, 0, 0.0, 0.5 * xd * (1 + np.tanh(np.sqrt(2 / np.pi) * (xd + 0.044715 * xd ** 3)))),
        (3, 0, 0, 0.0, np.tanh(xd)),
        (4, 0, 0, 0.1, np.where(xd >= 0, xd, 0.1 * xd)),
        (5, 0, 0, 1.3, np.where(xd > 0, xd, 1.3 * np.expm1(xd))),
    ]
    xb, ab, bb = dev.upload(x), dev.upload(alpha), dev.upload(beta)
    for kind, inner, period, scalar, ref in cases:
        yb = dev.empty(x.shape)
        a, b = (ab, bb) if kind == 0 else (NONE, NONE)
        dev.run(lambda ops: lib.qa_activation(ops, kind, xb, yb, x.size, a, b, inner, period, scalar))
        got = dev.read(yb, x.shape)
        err = np.abs(got - ref).max() / np.abs(ref).max()
        assert err < 2e-6, (kind, err)
        worst = max(worst, err)
    # Per channel, in place.
    alpha6, beta6 = alpha[:6].copy(), beta[:6].copy()
    a6, b6 = dev.upload(alpha6), dev.upload(beta6)
    yb = dev.upload(x)
    dev.run(lambda ops: lib.qa_activation(ops, 0, yb, yb, x.size, a6, b6, 1, 6, 0.0))
    ref = xd + beta6 * np.sin(xd * alpha6) ** 2
    err = np.abs(dev.read(yb, x.shape) - ref).max() / np.abs(ref).max()
    assert err < 2e-6, err
    print(f"activations: snake (per bin, per channel in place), SiLU, GELU-tanh, tanh, leaky ReLU, "
          f"ELU within {max(worst, err):.2e}")


def check_swap(dev, rng):
    lib = dev.lib
    for shape in ((3, 16, 8, 1), (1, 40, 2, 24), (2, 3, 5, 7)):
        x = rng.standard_normal(shape).astype(np.float32)
        xb, yb = dev.upload(x), dev.empty(shape)
        dev.run(lambda ops: lib.qa_swap_axes(ops, xb, yb, *shape))
        got = dev.read(yb, (shape[0], shape[2], shape[1], shape[3]))
        assert (got == x.transpose(0, 2, 1, 3)).all(), shape
    print("swap axes: exact on 3 shapes")


def main():
    lib = library(sys.argv[1])
    mode = sys.argv[2]
    if mode == "cpu":
        check_signatures(lib)
        check_istft(lib)
    else:
        dev = Device(lib, sys.argv[3])
        rng = np.random.default_rng(3)
        check_conv(dev, rng)
        check_activations(dev, rng)
        check_swap(dev, rng)
        print(f"gpu buffers: {dev.bytes / 1048576:.1f} MiB")
        lib.stage_close()


if __name__ == "__main__":
    main()
