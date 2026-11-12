"""CUDA kernels mirroring the numba CPU kernels in ``spektrafilm.utils``.

Per-pixel maths is shared with the CPU path wherever the CPU helper is a
plain ``@njit`` function (numba-cuda compiles those as device functions);
only the random-number helpers and the LUT interpolators, which use host
features (np.random, np.empty, ufuncs), are re-implemented here.
"""
from __future__ import annotations

import math

import numpy as np

if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack  # type: ignore[attr-defined]

import cupy as cp
from cupyx.scipy.ndimage import gaussian_filter as _cp_gaussian_filter
from numba import cuda
from numba.cuda.random import (
    create_xoroshiro128p_states,
    xoroshiro128p_normal_float64,
    xoroshiro128p_uniform_float64,
)

from spektrafilm.utils.fast_cam16ucs import _MATRIX_16, _MATRIX_INVERSE_16, _cam16ucs_compress_pixel

TPB = 256
_RNG_THREADS = 256 * 256
_RNG_STATES = {}

_F64_MAX = 1.7976931348623157e308


def _blocks(n):
    return (n + TPB - 1) // TPB


def _flat3(x):
    """(n, C) C-contiguous view of an (..., C) array."""
    x = cp.ascontiguousarray(x)
    return x.reshape(-1, x.shape[-1])


def _coef(value, c):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.full(c, arr[0])
    return cp.asarray(arr, dtype=cp.float64)


def _rng_states():
    dev = cp.cuda.Device().id
    st = _RNG_STATES.get(dev)
    if st is None:
        st = create_xoroshiro128p_states(_RNG_THREADS, seed=np.random.randint(0, 2**31 - 1))
        _RNG_STATES[dev] = st
    return st


# ---------------------------------------------------------------------------
# Elementwise colour / maths kernels
# ---------------------------------------------------------------------------

@cuda.jit(cache=True)
def _k_matrix3(data, M, out):
    i = cuda.grid(1)
    if i < data.shape[0]:
        a = np.float64(data[i, 0]); b = np.float64(data[i, 1]); c = np.float64(data[i, 2])
        out[i, 0] = M[0, 0] * a + M[0, 1] * b + M[0, 2] * c
        out[i, 1] = M[1, 0] * a + M[1, 1] * b + M[1, 2] * c
        out[i, 2] = M[2, 0] * a + M[2, 1] * b + M[2, 2] * c


def apply_matrix_3x3(data, M):
    flat = _flat3(data)
    out = cp.empty_like(flat)
    _k_matrix3[_blocks(flat.shape[0]), TPB](flat, cp.asarray(M, dtype=cp.float64), out)
    return out.reshape(data.shape)


@cuda.jit(cache=True)
def _k_rgb_to_tc_b(rgb, M, tc, b):
    i = cuda.grid(1)
    if i < rgb.shape[0]:
        r = np.float64(rgb[i, 0]); g = np.float64(rgb[i, 1]); bl = np.float64(rgb[i, 2])
        X = M[0, 0] * r + M[0, 1] * g + M[0, 2] * bl
        Y = M[1, 0] * r + M[1, 1] * g + M[1, 2] * bl
        Z = M[2, 0] * r + M[2, 1] * g + M[2, 2] * bl
        s = X + Y + Z
        d = max(s, 1e-10)
        tx = X / d
        ty = Y / d
        y = ty / max(1.0 - tx, 1e-10)
        x = (1.0 - tx) * (1.0 - tx)
        if x < 0.0:
            x = 0.0
        elif x > 1.0:
            x = 1.0
        if y < 0.0:
            y = 0.0
        elif y > 1.0:
            y = 1.0
        tc[i, 0] = x
        tc[i, 1] = y
        if math.isnan(s):
            s = 0.0
        elif s == math.inf:
            s = _F64_MAX
        elif s == -math.inf:
            s = -_F64_MAX
        b[i] = s


def rgb_to_tc_b_matrix(rgb, M):
    flat = _flat3(rgb)
    tc = cp.empty((flat.shape[0], 2), dtype=flat.dtype)
    b = cp.empty(flat.shape[0], dtype=flat.dtype)
    _k_rgb_to_tc_b[_blocks(flat.shape[0]), TPB](flat, cp.asarray(M, dtype=cp.float64), tc, b)
    return tc.reshape(rgb.shape[:-1] + (2,)), b.reshape(rgb.shape[:-1])


@cuda.jit(cache=True)
def _k_srgb_encode(data, out):
    i = cuda.grid(1)
    if i < data.shape[0]:
        L = np.float64(data[i])
        if L <= 0.0031308:
            out[i] = L * 12.92
        else:
            out[i] = 1.055 * L ** (1.0 / 2.4) - 0.055


def encode_srgb(rgb):
    flat = cp.ascontiguousarray(rgb).ravel()
    out = cp.empty_like(flat)
    _k_srgb_encode[_blocks(flat.shape[0]), TPB](flat, out)
    return out.reshape(rgb.shape)


@cuda.jit(cache=True)
def _k_pow10_scaled(log_x, scale, out):
    i = cuda.grid(1)
    if i < log_x.shape[0]:
        for k in range(log_x.shape[1]):
            out[i, k] = 10.0 ** np.float64(log_x[i, k]) * scale[k]


def pow10_scaled(log_x, scale=1.0):
    flat = _flat3(log_x)
    out = cp.empty_like(flat)
    _k_pow10_scaled[_blocks(flat.shape[0]), TPB](flat, _coef(scale, flat.shape[1]), out)
    return out.reshape(log_x.shape)


@cuda.jit(cache=True)
def _k_log10_floor(x, floor):
    i = cuda.grid(1)
    if i < x.shape[0]:
        for k in range(x.shape[1]):
            v = np.float64(x[i, k])
            if not v > 0.0:
                v = 0.0
            x[i, k] = math.log10(v + floor)


def log10_floor_inplace(x, floor=1e-10):
    x = cp.ascontiguousarray(x)
    flat = x.reshape(-1, x.shape[-1])
    _k_log10_floor[_blocks(flat.shape[0]), TPB](flat, float(floor))
    return x


@cuda.jit(cache=True)
def _k_affine(data, offset, scale, out):
    i = cuda.grid(1)
    if i < data.shape[0]:
        for k in range(data.shape[1]):
            out[i, k] = (np.float64(data[i, k]) - offset[k]) * scale[k]


def normalize_range(data, xmin, xmax):
    flat = _flat3(data)
    c = flat.shape[1]
    offset = np.asarray(xmin, dtype=np.float64).reshape(-1)
    span = np.asarray(xmax, dtype=np.float64).reshape(-1) - offset
    out = cp.empty_like(flat)
    _k_affine[_blocks(flat.shape[0]), TPB](flat, _coef(offset, c), _coef(1.0 / span, c), out)
    return out.reshape(data.shape)


@cuda.jit(cache=True)
def _k_axpby(out, x, a, b):
    i = cuda.grid(1)
    if i < out.shape[0]:
        for k in range(out.shape[1]):
            out[i, k] = a[k] * np.float64(out[i, k]) + b[k] * np.float64(x[i, k])


def axpby_inplace(out, x, a, b):
    """out = a * out + b * x per channel, in place (out must be C-contiguous)."""
    c = out.shape[-1] if out.ndim == 3 else 1
    o = out.reshape(-1, c)
    xx = cp.ascontiguousarray(x).reshape(-1, c)
    _k_axpby[_blocks(o.shape[0]), TPB](o, xx, _coef(a, c), _coef(b, c))
    return out


@cuda.jit(cache=True)
def _k_boost(x, y, inv_max_raw, a, raw_x0, boost_scale):
    i = cuda.grid(1)
    if i < x.shape[0]:
        for ch in range(x.shape[1]):
            xv = np.float64(x[i, ch])
            if xv <= raw_x0:
                y[i, ch] = xv
            else:
                dx = (xv - raw_x0) * inv_max_raw
                y[i, ch] = xv + boost_scale * (math.exp(a * dx) - a * dx - 1.0)


def boost_curve(x, y, inv_max_raw, a, raw_x0, boost_scale):
    fx = x.reshape(-1, x.shape[-1]); fy = y.reshape(-1, y.shape[-1])
    _k_boost[_blocks(fx.shape[0]), TPB](fx, fy, float(inv_max_raw), float(a), float(raw_x0), float(boost_scale))
    return y


@cuda.jit(cache=True)
def _k_add_outer(xyz, field, vec, out):
    i = cuda.grid(1)
    if i < xyz.shape[0]:
        g = np.float64(field[i])
        for k in range(xyz.shape[1]):
            out[i, k] = np.float64(xyz[i, k]) + g * vec[k]


def add_outer(xyz, field, vec):
    flat = _flat3(xyz)
    out = cp.empty_like(flat)
    _k_add_outer[_blocks(flat.shape[0]), TPB](flat, cp.ascontiguousarray(field).ravel(), cp.asarray(vec, dtype=cp.float64).ravel(), out)
    return out.reshape(xyz.shape)


# ---------------------------------------------------------------------------
# 1-D interpolation (density curves) and sublayer interpolation
# ---------------------------------------------------------------------------

@cuda.jit(device=True, inline=True)
def _dev_searchsorted_right(xa, c, K, x):
    lo = 0
    hi = K
    while lo < hi:
        mid = (lo + hi) // 2
        if xa[mid, c] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@cuda.jit(cache=True)
def _k_interp1d(image, x_axis, inv_dx, y_vals, out):
    i = cuda.grid(1)
    if i < image.shape[0]:
        K = x_axis.shape[0]
        for c in range(3):
            x = np.float64(image[i, c])
            if x <= x_axis[0, c]:
                out[i, c] = y_vals[0, c]
            elif x >= x_axis[K - 1, c]:
                out[i, c] = y_vals[K - 1, c]
            else:
                low = _dev_searchsorted_right(x_axis, c, K, x) - 1
                t = (x - x_axis[low, c]) * inv_dx[low, c]
                out[i, c] = y_vals[low, c] + t * (y_vals[low + 1, c] - y_vals[low, c])


def _inv_dx(x_axis):
    dx = np.diff(x_axis, axis=0)
    with np.errstate(divide="ignore"):
        inv = np.where(dx != 0, 1.0 / dx, 0.0)
    return inv


def fast_interp(image, x_axis, y_vals):
    x_axis = np.asarray(x_axis, dtype=np.float64)
    if x_axis.ndim == 1:
        x_axis = np.repeat(x_axis[:, None], 3, axis=1)
    flat = _flat3(image)
    out = cp.empty_like(flat)
    _k_interp1d[_blocks(flat.shape[0]), TPB](
        flat, cp.asarray(x_axis), cp.asarray(_inv_dx(x_axis)), cp.asarray(np.asarray(y_vals, dtype=np.float64)), out)
    return out.reshape(image.shape)


@cuda.jit(cache=True)
def _k_interp_layers(density, x_axis, inv_dx, y_layers, sign, out):
    i = cuda.grid(1)
    if i < density.shape[0]:
        K = x_axis.shape[0]
        S = y_layers.shape[1]
        for c in range(3):
            x = sign * np.float64(density[i, c])
            if x <= x_axis[0, c]:
                for sl in range(S):
                    out[i, sl, c] = y_layers[0, sl, c]
            elif x >= x_axis[K - 1, c]:
                for sl in range(S):
                    out[i, sl, c] = y_layers[K - 1, sl, c]
            else:
                low = _dev_searchsorted_right(x_axis, c, K, x) - 1
                t = (x - x_axis[low, c]) * inv_dx[low, c]
                for sl in range(S):
                    y0 = y_layers[low, sl, c]
                    out[i, sl, c] = y0 + t * (y_layers[low + 1, sl, c] - y0)


def interp_density_cmy_layers(density_cmy, x_axis, y_layers, sign):
    flat = _flat3(density_cmy)
    S = y_layers.shape[1]
    out = cp.empty((flat.shape[0], S, 3), dtype=flat.dtype)
    x_axis = np.asarray(x_axis, dtype=np.float64)
    _k_interp_layers[_blocks(flat.shape[0]), TPB](
        flat, cp.asarray(x_axis), cp.asarray(_inv_dx(x_axis)), cp.asarray(np.asarray(y_layers, dtype=np.float64)), float(sign), out)
    return out.reshape(density_cmy.shape[:-1] + (S, 3))


# ---------------------------------------------------------------------------
# LUT interpolation (PCHIP 3-D, Mitchell cubic 2-D)
# ---------------------------------------------------------------------------

@cuda.jit(device=True, inline=True)
def _dev_base_fraction(coord, L):
    if coord <= 0.0:
        coord = 0.0
    upper = float(L - 1)
    if coord >= upper:
        return L - 2, 1.0
    base = int(math.floor(coord))
    return base, coord - base


@cuda.jit(device=True, inline=True)
def _dev_hermite(y0, y1, m0, m1, t):
    t2 = t * t
    t3 = t2 * t
    return (2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * y1 + (t3 - t2) * m1


@cuda.jit(device=True, inline=True)
def _dev_mix(v0, v1, t):
    return v0 + t * (v1 - v0)


@cuda.jit(cache=True)
def _k_pchip3d(lut, sx, sy, sz, cmin, cmax, image, out):
    p = cuda.grid(1)
    if p < image.shape[0]:
        size = lut.shape[0]
        scale = size - 1
        i, tr = _dev_base_fraction(np.float64(image[p, 0]) * scale, size)
        j, tg = _dev_base_fraction(np.float64(image[p, 1]) * scale, size)
        k, tb = _dev_base_fraction(np.float64(image[p, 2]) * scale, size)
        for c in range(3):
            v000 = _dev_hermite(lut[i, j, k, c], lut[i + 1, j, k, c], sx[i, j, k, c], sx[i + 1, j, k, c], tr)
            v010 = _dev_hermite(lut[i, j + 1, k, c], lut[i + 1, j + 1, k, c], sx[i, j + 1, k, c], sx[i + 1, j + 1, k, c], tr)
            v001 = _dev_hermite(lut[i, j, k + 1, c], lut[i + 1, j, k + 1, c], sx[i, j, k + 1, c], sx[i + 1, j, k + 1, c], tr)
            v011 = _dev_hermite(lut[i, j + 1, k + 1, c], lut[i + 1, j + 1, k + 1, c], sx[i, j + 1, k + 1, c], sx[i + 1, j + 1, k + 1, c], tr)
            sy00 = _dev_mix(sy[i, j, k, c], sy[i + 1, j, k, c], tr)
            sy10 = _dev_mix(sy[i, j + 1, k, c], sy[i + 1, j + 1, k, c], tr)
            sy01 = _dev_mix(sy[i, j, k + 1, c], sy[i + 1, j, k + 1, c], tr)
            sy11 = _dev_mix(sy[i, j + 1, k + 1, c], sy[i + 1, j + 1, k + 1, c], tr)
            vz0 = _dev_hermite(v000, v010, sy00, sy10, tg)
            vz1 = _dev_hermite(v001, v011, sy01, sy11, tg)
            sz0 = _dev_mix(_dev_mix(sz[i, j, k, c], sz[i + 1, j, k, c], tr), _dev_mix(sz[i, j + 1, k, c], sz[i + 1, j + 1, k, c], tr), tg)
            sz1 = _dev_mix(_dev_mix(sz[i, j, k + 1, c], sz[i + 1, j, k + 1, c], tr), _dev_mix(sz[i, j + 1, k + 1, c], sz[i + 1, j + 1, k + 1, c], tr), tg)
            v = _dev_hermite(vz0, vz1, sz0, sz1, tb)
            lo = cmin[i, j, k, c]
            hi = cmax[i, j, k, c]
            if v < lo:
                v = lo
            elif v > hi:
                v = hi
            out[p, c] = v


_PCHIP_CACHE = {}


def apply_lut_pchip_3d(prepared, image):
    """prepared: tuple from fast_interp_lut.prepare_lut_pchip_3d (host arrays)."""
    key = id(prepared[0])
    dev = _PCHIP_CACHE.get(key)
    if dev is None or dev[0] is not prepared[0]:
        dev = (prepared[0],) + tuple(cp.asarray(a) for a in prepared)
        _PCHIP_CACHE.clear()
        _PCHIP_CACHE[key] = dev
    lut, sx, sy, sz, cmin, cmax = dev[1:]
    flat = _flat3(image)
    out = cp.empty_like(flat)
    _k_pchip3d[_blocks(flat.shape[0]), TPB](lut, sx, sy, sz, cmin, cmax, flat, out)
    return out.reshape(image.shape)


@cuda.jit(device=True, inline=True)
def _dev_mitchell(t):
    B = 1.0 / 3.0
    C = 1.0 / 3.0
    x = abs(t)
    if x < 1:
        return (1 / 6) * ((12 - 9 * B - 6 * C) * x ** 3 + (-18 + 12 * B + 6 * C) * x ** 2 + (6 - 2 * B))
    elif x < 2:
        return (1 / 6) * ((-B - 6 * C) * x ** 3 + (6 * B + 30 * C) * x ** 2 + (-12 * B - 48 * C) * x + (8 * B + 24 * C))
    return 0.0


@cuda.jit(device=True, inline=True)
def _dev_safe_index(idx, L):
    if idx < 0:
        return -idx
    elif idx >= L:
        return 2 * (L - 1) - idx
    return idx


@cuda.jit(cache=True)
def _k_cubic2d(lut, image, out):
    p = cuda.grid(1)
    if p < image.shape[0]:
        L = lut.shape[0]
        scale = L - 1
        xb, xf = _dev_base_fraction(np.float64(image[p, 0]) * scale, L)
        yb, yf = _dev_base_fraction(np.float64(image[p, 1]) * scale, L)
        wx = cuda.local.array(4, dtype=np.float64)
        wy = cuda.local.array(4, dtype=np.float64)
        for q in range(4):
            wx[q] = _dev_mitchell(xf + 1 - q)
            wy[q] = _dev_mitchell(yf + 1 - q)
        o0 = 0.0
        o1 = 0.0
        o2 = 0.0
        wsum = 0.0
        for a in range(4):
            xi = _dev_safe_index(xb - 1 + a, L)
            for bq in range(4):
                yj = _dev_safe_index(yb - 1 + bq, L)
                w = wx[a] * wy[bq]
                wsum += w
                o0 += w * lut[xi, yj, 0]
                o1 += w * lut[xi, yj, 1]
                o2 += w * lut[xi, yj, 2]
        if wsum != 0.0:
            o0 /= wsum
            o1 /= wsum
            o2 /= wsum
        out[p, 0] = o0
        out[p, 1] = o1
        out[p, 2] = o2


def apply_lut_cubic_2d(lut, image):
    flat = cp.ascontiguousarray(image).reshape(-1, 2)
    out = cp.empty((flat.shape[0], 3), dtype=flat.dtype)
    _k_cubic2d[_blocks(flat.shape[0]), TPB](cp.asarray(np.ascontiguousarray(lut, dtype=np.float64)), flat, out)
    return out.reshape(image.shape[:-1] + (3,))


# ---------------------------------------------------------------------------
# CAM16-UCS gamut compression (shares the per-pixel njit helper)
# ---------------------------------------------------------------------------

@cuda.jit(cache=True)
def _k_cam16(rgb, out, m_rgb_to_xyz, m_xyz_to_rgb, m16, m16_inv, vp,
             Jp_white, light_on, light_t, light_l, light_p, knee_t, knee_l, knee_p,
             L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, table):
    i = cuda.grid(1)
    if i < rgb.shape[0]:
        o0, o1, o2 = _cam16ucs_compress_pixel(
            np.float64(rgb[i, 0]), np.float64(rgb[i, 1]), np.float64(rgb[i, 2]),
            m_rgb_to_xyz, m_xyz_to_rgb, m16, m16_inv, vp,
            Jp_white, light_on, light_t, light_l, light_p, knee_t, knee_l, knee_p,
            L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, table)
        out[i, 0] = o0
        out[i, 1] = o1
        out[i, 2] = o2


def compress_cam16ucs(rgb, *, matrix_rgb_to_xyz, matrix_xyz_to_rgb, viewing_parameters, Jp_white,
                      lightness_compression, knee, c_max_table):
    flat = _flat3(rgb)
    out = cp.empty_like(flat)
    L_grid, h_grid, table = c_max_table
    if lightness_compression is None:
        light_on, (light_t, light_l, light_p) = False, (0.0, 1.0, 1.0)
    else:
        light_on, (light_t, light_l, light_p) = True, tuple(float(v) for v in lightness_compression)
    knee_t, knee_l, knee_p = (float(v) for v in knee)
    _k_cam16[_blocks(flat.shape[0]), TPB](
        flat, out,
        cp.asarray(matrix_rgb_to_xyz, dtype=cp.float64), cp.asarray(matrix_xyz_to_rgb, dtype=cp.float64),
        cp.asarray(_MATRIX_16), cp.asarray(_MATRIX_INVERSE_16), cp.asarray(viewing_parameters, dtype=cp.float64),
        float(Jp_white), light_on, light_t, light_l, light_p, knee_t, knee_l, knee_p,
        float(L_grid[0]), float(L_grid[-1]), int(len(L_grid)), float(h_grid[0]), float(h_grid[1] - h_grid[0]), int(len(h_grid)),
        cp.asarray(table, dtype=cp.float64))
    return out.reshape(rgb.shape)


# ---------------------------------------------------------------------------
# Random kernels (grain, clumping, glare)
# ---------------------------------------------------------------------------

@cuda.jit(device=True, inline=True)
def _dev_poisson(lam, states, tid):
    if lam <= 0.0:
        return 0
    if lam < 30.0:
        L = math.exp(-lam)
        p = 1.0
        k = 0
        while p > L:
            k += 1
            p *= xoroshiro128p_uniform_float64(states, tid)
        return k - 1
    v = int(round(lam + math.sqrt(lam) * xoroshiro128p_normal_float64(states, tid)))
    if v < 0:
        v = 0
    return v


@cuda.jit(cache=True)
def _k_grain_layers(density, dmax, npp, unif, out, states):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    n = density.shape[0]
    S = density.shape[1]
    C = density.shape[2]
    for i in range(tid, n, stride):
        for ch in range(C):
            acc = 0.0
            for sl in range(S):
                p = np.float64(density[i, sl, ch]) / dmax[sl, ch]
                if p < 1e-6:
                    p = 1e-6
                elif p > 1.0 - 1e-6:
                    p = 1.0 - 1e-6
                sat = 1.0 - p * unif[ch] * (1.0 - 1e-6)
                developed = _dev_poisson(npp[sl, ch] / sat * p, states, tid)
                acc += developed * (dmax[sl, ch] / npp[sl, ch]) * sat
            out[i, ch] = acc


def grain_layers(density_layers, density_max_layers, n_particles, uniformity):
    """density_layers: (H, W, S, C) -> (H, W, C) summed grain."""
    H, W, S, C = density_layers.shape
    flat = cp.ascontiguousarray(density_layers).reshape(-1, S, C)
    out = cp.empty((flat.shape[0], C), dtype=flat.dtype)
    _k_grain_layers[_RNG_THREADS // TPB, TPB](
        flat, cp.asarray(density_max_layers, dtype=cp.float64), cp.asarray(n_particles, dtype=cp.float64),
        cp.asarray(uniformity, dtype=cp.float64), out, _rng_states())
    return out.reshape(H, W, C)


@cuda.jit(cache=True)
def _k_grain_layer_single(density, sl, ch, dmax, npp, unif, out, states):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(tid, density.shape[0], stride):
        p = np.float64(density[i, sl, ch]) / dmax
        if p < 1e-6:
            p = 1e-6
        elif p > 1.0 - 1e-6:
            p = 1.0 - 1e-6
        sat = 1.0 - p * unif * (1.0 - 1e-6)
        developed = _dev_poisson(npp / sat * p, states, tid)
        out[i] = developed * (dmax / npp) * sat


def grain_layer_single(density_layers, sl, ch, density_max, n_particles, uniformity):
    """Grain of one (sublayer, channel) as an (H, W) array."""
    H, W, S, C = density_layers.shape
    flat = cp.ascontiguousarray(density_layers).reshape(-1, S, C)
    out = cp.empty(flat.shape[0], dtype=flat.dtype)
    _k_grain_layer_single[_RNG_THREADS // TPB, TPB](
        flat, int(sl), int(ch), float(density_max), float(n_particles), float(uniformity), out, _rng_states())
    return out.reshape(H, W)


@cuda.jit(cache=True)
def _k_lognormal(flat, mu, sigma, multiply, states):
    tid = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(tid, flat.shape[0], stride):
        v = math.exp(mu + sigma * xoroshiro128p_normal_float64(states, tid))
        if multiply:
            flat[i] = np.float64(flat[i]) * v
        else:
            flat[i] = v


def _lognormal_params(mean, std):
    sigma2 = math.log(1.0 + (std * std) / (mean * mean))
    return math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)


def lognormal_multiply_inplace(data, std):
    mu, sigma = _lognormal_params(1.0, float(std))
    flat = data.reshape(-1)
    _k_lognormal[_RNG_THREADS // TPB, TPB](flat, mu, sigma, True, _rng_states())
    return data


def lognormal_const(shape, mean, std, dtype=cp.float64):
    out = cp.empty(shape, dtype=dtype)
    mean = float(mean); std = float(std)
    if mean <= 0:
        out.fill(1.0); return out
    mu, sigma = _lognormal_params(mean, std)
    if sigma < 1e-6:
        out.fill(math.exp(mu)); return out
    _k_lognormal[_RNG_THREADS // TPB, TPB](out.reshape(-1), mu, sigma, False, _rng_states())
    return out


# ---------------------------------------------------------------------------
# Gaussian filter (cupyx separable FIR, truncate 3 like the CPU FIR path)
# ---------------------------------------------------------------------------

def gaussian_filter(image, sigma, truncate=3.0):
    image = cp.ascontiguousarray(image)
    if image.ndim == 2:
        s = float(np.ravel(sigma)[0])
        return _cp_gaussian_filter(image, s, truncate=truncate, mode="reflect") if s > 0 else image.copy()
    c = image.shape[2]
    sigmas = np.full(c, float(sigma)) if np.ndim(sigma) == 0 else np.asarray(sigma, dtype=np.float64).ravel()
    if np.all(sigmas == sigmas[0]):
        s = float(sigmas[0])
        return _cp_gaussian_filter(image, (s, s, 0.0), truncate=truncate, mode="reflect") if s > 0 else image.copy()
    out = cp.empty_like(image)
    for ch in range(c):
        s = float(sigmas[ch])
        out[:, :, ch] = _cp_gaussian_filter(image[:, :, ch], s, truncate=truncate, mode="reflect") if s > 0 else image[:, :, ch]
    return out
