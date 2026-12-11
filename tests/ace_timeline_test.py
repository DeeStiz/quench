import ctypes as C
import random
import sys

import numpy as np
from ace_ref import upstream


class Window(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ("start", "end", "overlap", "redo", "locked",
                                           "stable_pcm_end")] + [("final", C.c_bool)]


lib = C.CDLL(sys.argv[1])
next_window = lib.ace_next_window
next_window.argtypes = [C.c_uint64, C.c_uint64, C.c_bool, C.c_bool, C.c_bool, C.c_uint,
                        C.POINTER(Window)]
reference = upstream("timeline")
rng = random.Random(991)
cases = 0
for fixed in (False, True):
    for redo in (12, 16, 32):
        for length in [0, 1, 255, 256, 257, 511, 512, 767, 768, 769, 1279, 1280, 1281,
                       *[rng.randrange(15001) for _ in range(80)]]:
            for retake in (False, True):
                tl = reference.Timeline(redo, fixed_window=fixed)
                tl.retake = retake
                previous = min(length, rng.randrange(0, 1000, 2)) if retake else 0
                for available in sorted({previous, length, *[rng.randint(previous, length)
                                                              for _ in range(5)]}):
                    closed = available == length
                    while True:
                        tl.latent = np.empty((previous, 0))
                        exp = tl.next_window(available, closed)
                        out = Window()
                        n = next_window(previous, available, closed, fixed, tl.retake, redo,
                                        C.byref(out))
                        cases += 1
                        assert n == (exp is not None), (length, previous, available)
                        if not n:
                            break
                        assert all(getattr(out, key) == getattr(exp, key)
                                   for key, _ in Window._fields_), (previous, available, exp)
                        previous = out.end
                        tl.retake = False
                assert previous == length
assert next_window(100, 99, True, True, False, 16, C.byref(Window())) == 0
assert next_window(0, 1, True, False, False, 0, C.byref(Window())) == -1
assert next_window(0, 2**64 - 1, True, True, False, 16, C.byref(Window())) == -1
print(f"timeline: {cases} window decisions match upstream; boundary errors checked")

# ace_song: Timeline.accept / finish (PCM cross-fade and publication) against upstream on
# random latents and PCM, windows decided while the tokens arrive and at EOS.
SPF = 1920
FP = C.POINTER(C.c_float)
song_init = lib.ace_song_init
song_init.argtypes = [C.c_void_p, C.c_uint, C.c_bool]
song_next = lib.ace_song_next
song_next.argtypes = [C.c_void_p, C.c_uint64, C.c_bool, C.POINTER(Window)]
song_accept = lib.ace_song_accept
song_accept.argtypes = [C.c_void_p, C.POINTER(Window), FP, FP, C.c_uint64, C.c_uint64, C.c_uint32,
                        C.POINTER(C.c_uint64), C.POINTER(FP), C.POINTER(C.c_uint64)]
song_finish = lib.ace_song_finish
song_finish.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(FP), C.POINTER(C.c_uint64)]
song_free = lib.ace_song_free
song_free.argtypes = [C.c_void_p]


def fp(a):
    return a.ctypes.data_as(FP)


def published(begin, ptr, count):
    return begin.value, np.ctypeslib.as_array(ptr, shape=(count.value * 2,)).reshape(-1, 2).copy() \
        if count.value else np.empty((0, 2), np.float32)


nprng = np.random.default_rng(5)
accepted = 0
for length, redo, fixed, tail in [(200, 16, False, 0), (256, 16, False, 0), (400, 16, False, 0),
                                  (768, 12, False, 0), (1300, 32, False, 0), (2000, 16, False, 480),
                                  (900, 16, True, 0), (1600, 12, True, 480)]:
    ref = reference.Timeline(redo, fixed_window=fixed)
    song = C.create_string_buffer(512)
    assert song_init(song, redo, fixed) == 0
    expected_pcm, got_pcm = [], []
    available = 0
    while True:
        available = min(length, available + int(nprng.integers(1, 400)))
        closed = available == length
        while True:
            exp = ref.next_window(available, closed)
            w = Window()
            n = song_next(song, available, closed, C.byref(w))
            assert n == (exp is not None)
            if not n:
                if closed:
                    b0, p0 = ref.finish()
                    b, ptr, cnt = C.c_uint64(), FP(), C.c_uint64()
                    assert song_finish(song, C.byref(b), C.byref(ptr), C.byref(cnt)) == 0
                    got = published(b, ptr, cnt)
                    assert got[0] == b0 and np.array_equal(got[1], p0)
                    expected_pcm.append(p0)
                    got_pcm.append(got[1])
                break
            frames = w.end - w.start
            latent = nprng.normal(size=(frames, 128)).astype(np.float32)
            latent[: w.locked] = ref.reference(exp)[: w.locked]
            pcm_start = ref.committed - w.start * SPF
            pcm = nprng.normal(size=(frames * SPF - tail - pcm_start, 2)).astype(np.float32)
            b0, p0 = ref.accept(exp, latent, pcm, pcm_start=pcm_start, codec_tail=tail)
            b, ptr, cnt = C.c_uint64(), FP(), C.c_uint64()
            assert song_accept(song, C.byref(w), fp(latent), fp(pcm), len(pcm), pcm_start, tail,
                               C.byref(b), C.byref(ptr), C.byref(cnt)) == 0
            got = published(b, ptr, cnt)
            assert got[0] == b0 and np.array_equal(got[1], p0), (length, w.start, w.end)
            expected_pcm.append(p0)
            got_pcm.append(got[1])
            accepted += 1
        if closed:
            break
    # A changed locked row and a stale window are refused.
    assert np.array_equal(np.concatenate(got_pcm), np.concatenate(expected_pcm))
    song_free(song)
bad = C.create_string_buffer(512)
assert song_init(bad, 16, False) == 0
w = Window()
assert song_next(bad, 300, True, C.byref(w)) == 1
lat = np.zeros((w.end - w.start, 128), np.float32)
pcm = np.zeros(((w.end - w.start) * SPF, 2), np.float32)
b, ptr, cnt = C.c_uint64(), FP(), C.c_uint64()
assert song_accept(bad, C.byref(w), fp(lat), fp(pcm), len(pcm) - 1, 0, 0, C.byref(b), C.byref(ptr), C.byref(cnt)) == -1
assert song_accept(bad, C.byref(w), fp(lat), fp(pcm), len(pcm), 0, 0, C.byref(b), C.byref(ptr), C.byref(cnt)) == 0
w2 = Window()
assert song_next(bad, 300, True, C.byref(w2)) == 1 and w2.locked == 240
lat2 = np.ones((w2.end - w2.start, 128), np.float32)
pcm2 = np.zeros(((w2.end - w2.start) * SPF, 2), np.float32)
assert song_accept(bad, C.byref(w2), fp(lat2), fp(pcm2), len(pcm2), 0, 0, C.byref(b), C.byref(ptr), C.byref(cnt)) == -1
assert song_accept(bad, C.byref(w), fp(lat), fp(pcm), len(pcm), 0, 0, C.byref(b), C.byref(ptr), C.byref(cnt)) == -1
song_free(bad)
print(f"song timeline: {accepted} accepted windows publish upstream's PCM bit for bit; refusals checked")
