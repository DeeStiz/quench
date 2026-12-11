import ctypes as C
from pathlib import Path
import sys
import tempfile

import numpy as np
from ace_ref import upstream

lib = C.CDLL(sys.argv[1])
f = C.c_float
D = C.c_double
z = C.c_size_t
p = C.c_void_p
B = C.c_bool
velocity = C.CFUNCTYPE(C.c_int, p, p, p, D, z, B)
lib.qf_times.argtypes = [C.POINTER(D), z, f]
lib.qf_solve.argtypes = [C.c_int, C.POINTER(D), z, z, p, C.POINTER(p), velocity, p, p, p]
lib.qf_apg.argtypes = [p, p, p, p, p, p, z, z, f, f, f, f]
lib.qf_cfg.argtypes = [p, p, p, p, z, z, f]
lib.qf_guidance_active.argtypes = [z, z, D, D, f]
lib.qf_guidance_active.restype = B
lib.qf_noise_normal.argtypes = [p, z, C.c_uint64]
lib.qf_noise_read.argtypes = [C.c_char_p, p, z]
solver = upstream("solver")
rng = np.random.default_rng(25)


def addr(x):
    return x.ctypes.data


def view(x, n):
    return np.ctypeslib.as_array((f * n).from_address(x))


trajectories = 0
for method in (0, 1):
    for steps in (1, 2, 3, 15, 16, 50):
        for shift in (.25, 1, 2.7, 5):
            u = np.linspace(1, 0, steps + 1, dtype=np.float32)
            s = np.float32(shift)
            grid = s * u / (1 + (s - 1) * u)
            times = (D * (steps + 1))()
            assert lib.qf_times(times, steps, shift) == 0
            np.testing.assert_array_equal(times, grid)
            initial = rng.normal(size=11).astype("f4")
            actual = initial.copy()
            expected_calls, actual_calls = [], []

            def v(x, time, step, mid):
                expected_calls.append((time, step, mid, x.copy()))
                return np.float32(.25 + time) * x + np.float32(time)

            @velocity
            def cv(ctx, dst, src, time, step, mid):
                x = view(src, len(initial))
                actual_calls.append((time, step, mid, x.copy()))
                view(dst, len(initial))[:] = np.float32(.25 + time) * x + np.float32(time)
                return 0

            def update(state, value, h):
                return state - value * np.float32(h)

            if method:
                expected = solver.ab3(initial, list(times), v, update)
            else:
                expected = initial
                for i, (a, b) in enumerate(zip(times, times[1:])):
                    expected = update(expected, v(expected, a, i, False), a - b)
            scratch = np.empty((5, len(actual)), dtype="f4")
            ptrs = (p * 5)(*(addr(x) for x in scratch))
            assert lib.qf_solve(method, times, steps, len(actual), addr(actual), ptrs,
                                cv, None, None, None) == 0
            np.testing.assert_allclose(expected, actual, rtol=1e-6, atol=1e-7)
            assert len(expected_calls) == len(actual_calls)
            for a, b in zip(expected_calls, actual_calls):
                assert a[:3] == b[:3]
                np.testing.assert_allclose(a[3], b[3], rtol=1e-6, atol=1e-7)
            trajectories += 1

for iteration in range(200):
    rows, channels = rng.integers(1, 9, 2)
    cond, uncond, prev = rng.normal(size=(3, rows, channels)).astype("f4")
    if iteration % 7 == 0:
        cond[:, 0] = 0
    mask = rng.integers(0, 2, rows).astype("f4")
    valid = mask[:, None]
    m, eta, threshold, scale = map(np.float32, [-.75, .4, iteration % 3, 2.3])
    delta = ((cond - uncond) + m * prev) * valid
    value = delta
    direction = cond * valid
    if threshold > 0:
        value = delta * np.minimum(1, threshold / np.maximum(np.linalg.norm(delta, axis=0), 1e-12))
    unit = direction / np.maximum(np.linalg.norm(direction, axis=0), 1e-12)
    parallel = np.sum(value * unit, axis=0) * unit
    expected = (cond + (scale - 1) * ((value - parallel) + eta * parallel)) * valid
    out = np.empty_like(cond)
    nxt = np.empty_like(cond)
    lib.qf_apg(addr(out), addr(nxt), addr(cond), addr(uncond), addr(prev), addr(mask),
               rows, channels, m, eta, threshold, scale)
    np.testing.assert_allclose(out, expected, rtol=2e-6, atol=7e-7)
    np.testing.assert_array_equal(nxt, delta)
    lib.qf_apg(addr(out), addr(prev), addr(cond), addr(uncond), addr(prev), addr(mask),
               rows, channels, m, eta, threshold, scale)
    np.testing.assert_array_equal(prev, delta)
    lib.qf_cfg(addr(out), addr(cond), addr(uncond), addr(mask), rows, channels, scale)
    np.testing.assert_array_equal(out, (uncond + scale * (cond - uncond)) * valid)
assert [lib.qf_guidance_active(i, 4, .25, .75, 2) for i in range(4)] == [0, 1, 1, 0]
assert not lib.qf_guidance_active(1, 4, .25, .75, 1)
noise = np.empty(8193, dtype="<f4")
lib.qf_noise_normal(addr(noise), len(noise), 1234)
copy = np.empty_like(noise)
lib.qf_noise_normal(addr(copy), len(noise), 1234)
np.testing.assert_array_equal(copy, noise)
lib.qf_noise_normal(addr(copy), len(noise), 1235)
assert np.all(copy != noise) and abs(noise.mean()) < .04 and abs(noise.std() - 1) < .04
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "noise.f32"
    path.write_bytes(noise.tobytes())
    assert lib.qf_noise_read(bytes(path), addr(copy), len(copy)) == 0
    np.testing.assert_array_equal(copy, noise)
    assert lib.qf_noise_read(bytes(path), addr(copy), len(copy) - 1) == -1
    assert lib.qf_noise_read(bytes(path), addr(copy), len(copy) + 1) == -1
    path.write_bytes(np.array([np.nan], dtype="<f4").tobytes())
    assert lib.qf_noise_read(bytes(path), addr(copy), 1) == -1
print(f"flow: {trajectories} trajectories, 200 APG/CFG arrays, guidance endpoints and noise replay")
