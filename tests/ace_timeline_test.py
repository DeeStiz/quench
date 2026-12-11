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
