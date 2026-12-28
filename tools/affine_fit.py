"""Offline MLX affine fitting: group 32/64/128, 3-8 bits, ActOrder GPTQ, CDQuant, AWQ, LUT4."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parents[1] / "build" / "affine_fit.dylib"
VALID_GROUPS = (32, 64, 128)
VALID_BITS_EX = (3, 4, 5, 6, 8)


@lru_cache
def _solver():
    lib = ct.CDLL(str(LIBRARY))
    f32, u32, u16 = (np.ctypeslib.ndpointer(t, flags=("C_CONTIGUOUS", "ALIGNED"))
                     for t in (np.float32, np.uint32, np.uint16))
    u, i = ct.c_uint, ct.c_int
    lib.qf_fit.argtypes = [f32, f32, u, u, u, i, u, u32, u16, u16, ct.POINTER(ct.c_double), f32]
    lib.qf_fit.restype = i
    lib.qf_fit_ex.argtypes = [f32, f32, u, u, u, u, i, u,
                              u32, u16, u16, ct.POINTER(ct.c_double), f32]
    lib.qf_fit_ex.restype = i
    lib.qf_round.argtypes = [f32, f32, f32, u, u, u, u32, u16, f32, f32]
    lib.qf_round.restype = i
    lib.qf_gptq.argtypes = [f32, u32, f32, u, u, u, u, i, u32, u16, u16, f32]
    lib.qf_gptq.restype = i
    lib.qf_cd_hessian.argtypes = [f32, f32, u32, u, u, u, u, i, u, i, u32, u16, u16, f32]
    lib.qf_cd_hessian.restype = i
    lib.qf_cd_hessian_grad.argtypes = [f32, f32, u32, f32, u, u, u, u, i, u, i, u32, u16, u16, f32]
    lib.qf_cd_hessian_grad.restype = i
    lib.qf_fit_lut4.argtypes = [f32, f32, u, u, u, i, u,
                                u32, u16, u16, u16, ct.POINTER(ct.c_double), f32]
    lib.qf_fit_lut4.restype = i
    return lib


def fit(weights, importance, bits, steps=8):
    """Pack an output-row block (group 64, F16 tables). Return FP32 residual too."""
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


def fit_ex(weights, importance, bits, group=64, half=True, steps=8):
    """Pack an output-row block with group in {32, 64, 128} and bits in {3, 4, 5, 6, 8}."""
    n, k = weights.shape
    if (group not in VALID_GROUPS or bits not in VALID_BITS_EX or k % group or
            importance.shape != (k,) or not 0 < n < 2**32 or not 0 < k < 2**32 or
            not 0 <= steps <= 32):
        raise ValueError("unsupported affine dimensions, group size, or precision")
    w = np.require(weights, dtype=np.float32, requirements=["C", "A"])
    h = np.require(importance, dtype=np.float32, requirements=["C", "A"])
    q = np.empty((n, k * bits // 32), np.uint32)
    s = np.empty((n, k // group), np.uint16)
    b = np.empty_like(s)
    residual = np.empty_like(w)
    error = ct.c_double()
    if _solver().qf_fit_ex(w, h, n, k, group, bits, 1 if half else 0, steps,
                           q, s, b, ct.byref(error), residual):
        raise ValueError("invalid importance or unrepresentable weight group")
    return q, s, b, residual


def fit_lut4(weights, importance, group=64, half=True, steps=6):
    """Fit a shared 16-entry non-uniform codebook + per-group (scale, bias) in 4 bits."""
    n, k = weights.shape
    if (group not in VALID_GROUPS or k % group or importance.shape != (k,) or
            not 0 < n < 2**32 or not 0 < k < 2**32 or not 0 <= steps <= 32):
        raise ValueError("unsupported LUT4 dimensions or group size")
    w = np.require(weights, dtype=np.float32, requirements=["C", "A"])
    h = np.require(importance, dtype=np.float32, requirements=["C", "A"])
    q = np.empty((n, k // 8), np.uint32)
    s = np.empty((n, k // group), np.uint16)
    b = np.empty_like(s)
    lut = np.empty(16, np.uint16)
    residual = np.empty_like(w)
    error = ct.c_double()
    if _solver().qf_fit_lut4(w, h, n, k, group, 1 if half else 0, steps,
                             q, s, b, lut, ct.byref(error), residual):
        raise ValueError("invalid LUT4 fitting inputs")
    return q, s, b, lut, residual


def _table_to_f32(u16, half):
    if half:
        return u16.view(np.float16).astype(np.float32)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequantize_affine(codes, scales, biases, bits, group=64, half=True):
    """Pure NumPy dequantization matching MLX affine (supports 3/4/5/6/8 bits, g32/64/128)."""
    n, words = codes.shape
    k = words * 32 // bits
    top = (1 << bits) - 1
    bit_idx = np.arange(k, dtype=np.int64) * bits
    word_idx = bit_idx // 32
    shift = (bit_idx % 32).astype(np.uint32)
    c64 = codes.astype(np.uint64)
    lo = c64[:, word_idx] >> shift
    need_hi = (shift + bits) > 32
    if np.any(need_hi):
        hi_idx = np.minimum(word_idx + 1, words - 1)
        hi = c64[:, hi_idx] << (32 - shift)
        lo = np.where(need_hi, lo | hi, lo)
    q = (lo & top).astype(np.float32)
    s = _table_to_f32(scales, half).repeat(group, axis=1)
    b = _table_to_f32(biases, half).repeat(group, axis=1)
    return q * s + b


def dequantize_lut4(codes, scales, biases, lut, group=64, half=True):
    """Pure NumPy dequantization for 4-bit LUT4 matrices."""
    n, words = codes.shape
    k = words * 8
    shifts = np.arange(8, dtype=np.uint32) * 4
    q = ((codes[:, :, None] >> shifts[None, None, :]) & 15).reshape(n, k)
    table = _table_to_f32(lut, half)
    s = _table_to_f32(scales, half).repeat(group, axis=1)
    b = _table_to_f32(biases, half).repeat(group, axis=1)
    return table[q] * s + b


class HessianQuantizer:
    """Full-rank damped Hessian ActOrder GPTQ + CDQuant + joint (scale, bias) refit.

    Given H = (1/T) X^T X, builds H_d = H + damp * mean(diag(H)) * I in float64,
    precomputes the ActOrder permutation and upper-triangular Cholesky factor U
    such that U^T U = H_perm^{-1}, and optionally applies sequential error
    compensation W_eff = (W @ cross_XX + lambda * W) @ H_d^{-1} when quantized
    inputs X_q differ from teacher inputs X_fp.
    """

    def __init__(self, hessian, damp=0.01, cross_xx=None):
        h = np.asarray(hessian, dtype=np.float64)
        if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.isfinite(h).all():
            raise ValueError("hessian must be a finite square matrix")
        k = h.shape[0]
        h = 0.5 * (h + h.T)
        diag = np.diag(h)
        mean_diag = float(np.mean(np.maximum(diag, 0.0)))
        if not np.isfinite(mean_diag) or mean_diag <= 0.0:
            mean_diag = 1.0
        base_lam = max(float(damp) * mean_diag, 1e-6 * mean_diag)
        # Escalate damping automatically if H is near-singular.
        perm = np.argsort(-diag, kind="stable").astype(np.uint32)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(k, dtype=np.uint32)
        h_d = None
        chol_inv = None
        h_inv_full = None
        lam = base_lam
        for _ in range(8):
            cand = h.copy()
            cand[np.arange(k), np.arange(k)] += lam
            hp = cand[np.ix_(perm, perm)]
            try:
                l_hp = np.linalg.cholesky(hp)
                eye = np.eye(k, dtype=np.float64)
                hp_inv = np.linalg.solve(l_hp.T, np.linalg.solve(l_hp, eye))
                hp_inv = 0.5 * (hp_inv + hp_inv.T)
                u_inv = np.linalg.cholesky(hp_inv).T
                h_d = cand
                chol_inv = np.ascontiguousarray(u_inv, dtype=np.float32)
                if cross_xx is not None:
                    h_inv_full = hp_inv[np.ix_(inv_perm, inv_perm)]
                break
            except np.linalg.LinAlgError:
                lam *= 4.0
        if h_d is None:
            raise ValueError("failed to regularize Hessian for Cholesky factorization")
        self.k = k
        self.lam = lam
        self.hessian = np.ascontiguousarray(h_d, dtype=np.float32)
        self.diag = np.ascontiguousarray(np.diag(h_d), dtype=np.float32)
        self.perm = np.ascontiguousarray(perm, dtype=np.uint32)
        self.inv_chol = chol_inv
        self._comp_matrix = None
        if cross_xx is not None:
            cxx = np.asarray(cross_xx, dtype=np.float64)
            if cxx.shape != (k, k) or not np.isfinite(cxx).all():
                raise ValueError("cross_xx must match Hessian shape")
            # W_eff = (W @ cross_xx + lam * W) @ H_d^{-1} = W @ ((cross_xx + lam*I) @ H_d^{-1})
            rhs = cxx.copy()
            rhs[np.arange(k), np.arange(k)] += lam
            self._comp_matrix = np.ascontiguousarray(rhs @ h_inv_full, dtype=np.float32)

    def effective_weights(self, weights):
        """Return sequentially compensated target weights W_eff when cross_xx was supplied."""
        w = np.require(weights, dtype=np.float32, requirements=["C", "A"])
        if self._comp_matrix is None:
            return w
        return np.ascontiguousarray(w @ self._comp_matrix, dtype=np.float32)

    def objective(self, residual):
        """Exact quadratic loss Tr(E H_d E^T) in float64."""
        e = np.asarray(residual, dtype=np.float64)
        h = self.hessian.astype(np.float64)
        return float(np.sum((e @ h) * e))

    def quantize(self, weights, bits, group=64, half=True, steps=8,
                 use_gptq=True, cd_sweeps=3, refit_tables=True):
        """Run multi-start init -> ActOrder GPTQ -> ActOrder CDQuant + joint (s, b) refit."""
        w_eff = self.effective_weights(weights)
        n, k = w_eff.shape
        if k != self.k:
            raise ValueError(f"weight width {k} does not match Hessian width {self.k}")
        mean = float(np.mean(self.diag, dtype=np.float64))
        importance = np.maximum(self.diag / mean, 0.01).astype(np.float32)
        q, s, b, residual = fit_ex(w_eff, importance, bits, group=group, half=half, steps=steps)
        half_i = 1 if half else 0
        if use_gptq:
            q_g = np.empty_like(q)
            res_g = np.empty_like(residual)
            if _solver().qf_gptq(w_eff, self.perm, self.inv_chol, n, k, group, bits, half_i,
                                 q_g, s, b, res_g):
                raise ValueError("qf_gptq failed")
            # Keep GPTQ result only when it improves or matches initial loss (row-wise).
            h32 = self.hessian
            loss_init = np.sum((residual @ h32) * residual, axis=1)
            loss_gptq = np.sum((res_g @ h32) * res_g, axis=1)
            better = loss_gptq <= loss_init
            if np.any(better):
                q[better] = q_g[better]
                residual[better] = res_g[better]
        if cd_sweeps > 0:
            refit_i = 1 if refit_tables else 0
            for _ in range(cd_sweeps):
                grad = np.ascontiguousarray(residual @ self.hessian, dtype=np.float32)
                if _solver().qf_cd_hessian_grad(
                        w_eff, self.hessian, self.perm, grad, n, k, group, bits, half_i,
                        1, refit_i, q, s, b, residual):
                    raise ValueError("qf_cd_hessian_grad failed")
        return q, s, b, residual


def fold_norm_scales(norm_weight, scales, centered=False):
    """Absorb input channel scales s (x -> x / s) into preceding RMSNorm weights."""
    w = np.asarray(norm_weight, dtype=np.float32)
    s = np.asarray(scales, dtype=np.float32)
    if centered:
        return ((1.0 + w) / s - 1.0).astype(np.float32)
    return (w / s).astype(np.float32)


def fold_up_down_scales(w_up, w_down, scales):
    """Absorb channel scales s into (up_proj, down_proj): up /= s, down *= s."""
    s = np.asarray(scales, dtype=np.float32)
    return (np.asarray(w_up, dtype=np.float32) / s[:, None],
            np.asarray(w_down, dtype=np.float32) * s[None, :])


def awq_search_scales(weights_list, inputs, bits, group=64, half=True,
                      alphas=(0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9),
                      max_rows=512, steps=2, clip=(0.15, 6.0)):
    """Find zero-overhead per-channel AWQ/SmoothQuant scales minimizing output MSE.

    Always evaluates the unscaled baseline (s = 1) so the returned scale vector
    strictly improves or matches quantized output error on `inputs`.
    """
    x = np.asarray(inputs, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("inputs must be a nonempty 2D array [tokens, K]")
    k = x.shape[1]
    if k % group:
        raise ValueError("input width must be divisible by group size")
    sampled_w = []
    for w in weights_list:
        arr = np.asarray(w, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != k:
            raise ValueError("all weights must have shape [N, K] matching inputs")
        if arr.shape[0] > max_rows:
            idx = np.linspace(0, arr.shape[0] - 1, max_rows, dtype=np.int64)
            arr = arr[idx]
        sampled_w.append(arr)
    w_cat = np.ascontiguousarray(np.vstack(sampled_w), dtype=np.float32)
    act_scale = np.maximum(np.mean(np.abs(x), axis=0), 1e-4)
    w_scale = np.maximum(np.mean(np.abs(w_cat), axis=0), 1e-4)
    h_base = np.maximum(np.mean(x * x, axis=0), 1e-8).astype(np.float32)

    def score(s_vec):
        ws = np.ascontiguousarray(w_cat * s_vec[None, :], dtype=np.float32)
        xs = np.ascontiguousarray(x / s_vec[None, :], dtype=np.float32)
        hs = h_base / (s_vec * s_vec)
        hs = np.maximum(hs / float(np.mean(hs)), 0.01).astype(np.float32)
        _, _, _, err = fit_ex(ws, hs, bits, group=group, half=half, steps=steps)
        # Actual output error ||(W*s - Q(W*s)) (X/s)^T||_F^2 = ||err @ xs.T||_F^2
        diff = err @ xs.T
        return float(np.mean(diff * diff, dtype=np.float64))

    best_s = np.ones(k, dtype=np.float32)
    best_loss = score(best_s)
    best_alpha = None
    for alpha in alphas:
        raw = (act_scale ** float(alpha)) / (w_scale ** (1.0 - float(alpha)))
        # Geometric-mean normalize and clamp to keep norm/weight magnitudes safe in BF16/F16.
        geom = float(np.exp(np.mean(np.log(np.maximum(raw, 1e-8)))))
        cand = np.clip(raw / geom, clip[0], clip[1]).astype(np.float32)
        loss = score(cand)
        if loss < best_loss:
            best_loss = loss
            best_s = cand
            best_alpha = float(alpha)
    return best_s, best_alpha, best_loss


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
