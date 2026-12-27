"""Offline group-64 fitting. Export ordinary MLX codes, F16 scales and F16 biases."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parents[1] / "build" / "affine_fit.dylib"


@lru_cache
def _solver():
    lib = ct.CDLL(str(LIBRARY))
    f32, u32, u16 = (np.ctypeslib.ndpointer(t, flags=("C_CONTIGUOUS", "ALIGNED"))
                     for t in (np.float32, np.uint32, np.uint16))
    u = ct.c_uint
    lib.qf_fit.argtypes = [f32, f32, u, u, u, ct.c_int, u,
                           u32, u16, u16, ct.POINTER(ct.c_double), f32]
    lib.qf_fit.restype = ct.c_int
    lib.qf_round.argtypes = [f32, f32, f32, u, u, u, u32, u16, f32, f32]
    lib.qf_round.restype = ct.c_int
    return lib


def fit(weights, importance, bits, steps=8):
    """Pack an output-row block. Also return its FP32 residual before bias correction."""
    n, k = weights.shape
    if (bits not in (4, 5, 6, 8) or k % 64 or importance.shape != (k,) or
            not 0 < n < 2**32 or not 0 < k < 2**32 or not 0 <= steps <= 32):
        raise ValueError("unsupported affine dimensions or precision")
    w = np.require(weights, dtype=np.float32, requirements=["C", "A"])
    h = np.require(importance, dtype=np.float32, requirements=["C", "A"])
    q = np.empty((n, k * bits // 32), np.uint32)
    s = np.empty((n, k // 64), np.uint16)
    b = np.empty_like(s)
    residual = np.empty_like(w)
    error = ct.c_double()
    if _solver().qf_fit(w, h, n, k, bits, 1, steps, q, s, b, ct.byref(error), residual):
        raise ValueError("invalid importance or unrepresentable weight group")
    return q, s, b, residual


class BiasCorrection:
    """Fit the remaining error across groups sharing a projection input.

    D is the diagonal of the input second moment. P contains the leading
    directions of a sample, scaled by their singular values. For each
    weight residual e we solve for a shift per group, minimizing
    ||(e - shift) sqrt(D)||² + strength * ||(e - shift) P||².
    The same shift applies to all 64 channels in a group. It goes in the
    existing bias table. No extra weights or operations at inference.
    """

    def __init__(self, x, h, rank=32, strength=0.25):
        k = x.shape[1]
        if (k % 64 or h.shape != (k,) or not 0 < rank <= min(x.shape) or
                not np.isfinite(strength) or strength <= 0 or not np.all(h > 0) or
                not np.isfinite(h).all() or not np.isfinite(x).all()):
            raise ValueError("invalid activation moments or samples")
        # h and x must use the same activation units here.
        self.weights = h.reshape(-1, 64)
        denom = self.weights.sum(1)
        _, u = np.linalg.eigh(x @ x.T)
        self.axes = x.T @ u[:, -rank:] / np.sqrt(np.float32(len(x)))
        self.groups = self.axes.reshape(-1, 64, rank).sum(1)
        prior = self.groups.T / denom
        # Woodbury reduces the solve to rank x rank, once per distinct input.
        r = np.eye(rank) / strength + prior @ self.groups
        self.gain = np.linalg.solve(r, prior).astype(np.float32)
        self.weights = self.weights / denom[:, None]
        self.h = np.ascontiguousarray(h, dtype=np.float32)
        self.scaled = np.ascontiguousarray(self.axes * np.sqrt(np.float32(strength)), dtype=np.float32)
        self.diag = self.h + (self.scaled**2).sum(1)

    def apply(self, e, biases):
        """Round to the same F16 format as the solver."""
        if (e.ndim != 2 or e.shape[1] != self.axes.shape[0] or
                biases.shape != (len(e), e.shape[1] // 64) or biases.dtype != np.uint16):
            raise ValueError("bias and residual shapes do not match")
        t = np.einsum("ijk,jk->ij", e.reshape(len(e), -1, 64), self.weights)
        delta = t + (e @ self.axes - t @ self.groups) @ self.gain
        out = (biases.view(np.float16).astype(np.float32) + delta).astype(np.float16)
        if not np.isfinite(out).all():
            raise ValueError("unrepresentable group bias")
        return np.ascontiguousarray(out).view(np.uint16)

    def refine(self, bits, codes, scales, biases, residual):
        """Update the integer codes and residual in place. Return the new biases."""
        n, k = residual.shape
        if (not 0 < n < 2**32 or not 0 < k < 2**32 or k % 64 or self.scaled.shape != (k, 32)
                or bits not in (4, 5, 6, 8) or codes.shape != (n, k * bits // 32)
                or scales.shape != (n, k // 64) or not codes.flags.writeable
                or not residual.flags.writeable or not residual.flags.c_contiguous):
            raise ValueError("unexpected dimensions or immutable output for projected rounding")

        def shift(old):
            new = self.apply(residual, old)
            delta = new.view(np.float16).astype(np.float32) - old.view(np.float16).astype(np.float32)
            residual.reshape(n, -1, 64)[:] -= delta[..., None]
            return new

        biases = shift(biases)
        projected = residual @ self.scaled
        if _solver().qf_round(self.h, self.scaled, self.diag, n, k, bits,
                              codes, scales, residual, projected):
            raise ValueError("invalid projected rounding inputs")
        return shift(biases)
