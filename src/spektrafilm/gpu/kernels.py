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
from numba import cuda
from numba.cuda.random import (
    create_xoroshiro128p_states,
    xoroshiro128p_normal_float32,
    xoroshiro128p_normal_float64,
    xoroshiro128p_uniform_float32,
    xoroshiro128p_uniform_float64,
)

from spektrafilm.utils.fast_cam16ucs import (
    _MATRIX_16,
    _MATRIX_INVERSE_16,
    _cam16ucs_compress_pixel,
    _cam16ucs_compress_pixel_float32,
)

TPB = 256
_RNG_THREADS = 256 * 256
_RNG_STATES = {}

_F32 = np.dtype(np.float32)
_F64 = np.dtype(np.float64)


def _blocks(n):
    return (n + TPB - 1) // TPB


def _flat3(x):
    """(n, C) C-contiguous view of an (..., C) array."""
    x = cp.ascontiguousarray(x)
    return x.reshape(-1, x.shape[-1])


def _coef(value, c, dtype=_F64):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.full(c, arr[0])
    return cp.asarray(arr, dtype=dtype)


# ---------------------------------------------------------------------------
# Arithmetic precision
#
# A kernel calculates in the precision of the buffer it works on: float32
# buffers get float32 arithmetic, float64 buffers float64. Double precision
# is several times slower than single on most GPUs (10-20x on the pow / log
# kernels of a workstation card), and a float32 buffer rounds every result to
# 24 bits anyway. Kernels listed under _precisions are written against a float
# constructor ``f`` and built once per precision; every constant and scalar
# goes through ``f`` because a bare Python float would promote the expression
# to float64.
# ---------------------------------------------------------------------------

def _precisions(make):
    return {dtype: cuda.jit(cache=True)(make(dtype.type)) for dtype in (_F32, _F64)}


def _precision(x):
    return _F32 if x.dtype == np.float32 else _F64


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

def _make_matrix3(f):
    def _k_matrix3(data, M, out):
        i = cuda.grid(1)
        if i < data.shape[0]:
            a = f(data[i, 0]); b = f(data[i, 1]); c = f(data[i, 2])
            out[i, 0] = M[0, 0] * a + M[0, 1] * b + M[0, 2] * c
            out[i, 1] = M[1, 0] * a + M[1, 1] * b + M[1, 2] * c
            out[i, 2] = M[2, 0] * a + M[2, 1] * b + M[2, 2] * c
    return _k_matrix3


_K_MATRIX3 = _precisions(_make_matrix3)


def apply_matrix_3x3(data, M):
    flat = _flat3(data)
    out = cp.empty_like(flat)
    dtype = _precision(flat)
    _K_MATRIX3[dtype][_blocks(flat.shape[0]), TPB](flat, cp.asarray(M, dtype=dtype), out)
    return out.reshape(data.shape)


def _make_rgb_to_tc_b(f):
    # np.nan_to_num's stand-in for an infinity. The float32 build rounds it
    # back to an infinity, as the CPU kernel does when storing to float32.
    largest = float(np.finfo(np.float64).max)

    def _k_rgb_to_tc_b(rgb, M, tc, b):
        i = cuda.grid(1)
        if i < rgb.shape[0]:
            r = f(rgb[i, 0]); g = f(rgb[i, 1]); bl = f(rgb[i, 2])
            X = M[0, 0] * r + M[0, 1] * g + M[0, 2] * bl
            Y = M[1, 0] * r + M[1, 1] * g + M[1, 2] * bl
            Z = M[2, 0] * r + M[2, 1] * g + M[2, 2] * bl
            s = X + Y + Z
            d = max(s, f(1e-10))
            tx = X / d
            ty = Y / d
            y = ty / max(f(1.0) - tx, f(1e-10))
            x = (f(1.0) - tx) * (f(1.0) - tx)
            if x < f(0.0):
                x = f(0.0)
            elif x > f(1.0):
                x = f(1.0)
            if y < f(0.0):
                y = f(0.0)
            elif y > f(1.0):
                y = f(1.0)
            tc[i, 0] = x
            tc[i, 1] = y
            if math.isnan(s):
                s = f(0.0)
            elif s == f(math.inf):
                s = f(largest)
            elif s == f(-math.inf):
                s = f(-largest)
            b[i] = s
    return _k_rgb_to_tc_b


_K_RGB_TO_TC_B = _precisions(_make_rgb_to_tc_b)


def rgb_to_tc_b_matrix(rgb, M):
    flat = _flat3(rgb)
    tc = cp.empty((flat.shape[0], 2), dtype=flat.dtype)
    b = cp.empty(flat.shape[0], dtype=flat.dtype)
    dtype = _precision(flat)
    _K_RGB_TO_TC_B[dtype][_blocks(flat.shape[0]), TPB](flat, cp.asarray(M, dtype=dtype), tc, b)
    return tc.reshape(rgb.shape[:-1] + (2,)), b.reshape(rgb.shape[:-1])


def _make_srgb_encode(f):
    def _k_srgb_encode(data, out):
        i = cuda.grid(1)
        if i < data.shape[0]:
            L = f(data[i])
            if L <= f(0.0031308):
                out[i] = L * f(12.92)
            else:
                out[i] = f(1.055) * L ** f(1.0 / 2.4) - f(0.055)
    return _k_srgb_encode


_K_SRGB_ENCODE = _precisions(_make_srgb_encode)


def encode_srgb(rgb):
    flat = cp.ascontiguousarray(rgb).ravel()
    out = cp.empty_like(flat)
    _K_SRGB_ENCODE[_precision(flat)][_blocks(flat.shape[0]), TPB](flat, out)
    return out.reshape(rgb.shape)


def _make_srgb_decode(f):
    def _k_srgb_decode(data, out):
        i = cuda.grid(1)
        if i < data.shape[0]:
            V = f(data[i])
            if V <= f(0.0031308 * 12.92):
                out[i] = V / f(12.92)
            else:
                out[i] = ((V + f(0.055)) / f(1.055)) ** f(2.4)
    return _k_srgb_decode


_K_SRGB_DECODE = _precisions(_make_srgb_decode)


def decode_srgb(rgb):
    flat = cp.ascontiguousarray(rgb).ravel()
    out = cp.empty_like(flat)
    _K_SRGB_DECODE[_precision(flat)][_blocks(flat.shape[0]), TPB](flat, out)
    return out.reshape(rgb.shape)


def _make_pow10_scaled(f):
    def _k_pow10_scaled(log_x, scale, out):
        i = cuda.grid(1)
        if i < log_x.shape[0]:
            for k in range(log_x.shape[1]):
                out[i, k] = f(10.0) ** f(log_x[i, k]) * scale[k]
    return _k_pow10_scaled


_K_POW10_SCALED = _precisions(_make_pow10_scaled)


def pow10_scaled(log_x, scale=1.0):
    flat = _flat3(log_x)
    out = cp.empty_like(flat)
    dtype = _precision(flat)
    _K_POW10_SCALED[dtype][_blocks(flat.shape[0]), TPB](flat, _coef(scale, flat.shape[1], dtype), out)
    return out.reshape(log_x.shape)


def _make_log10_floor(f):
    def _k_log10_floor(x, floor):
        i = cuda.grid(1)
        if i < x.shape[0]:
            for k in range(x.shape[1]):
                v = f(x[i, k])
                if not v > f(0.0):
                    v = f(0.0)
                x[i, k] = math.log10(v + floor)
    return _k_log10_floor


_K_LOG10_FLOOR = _precisions(_make_log10_floor)


def log10_floor_inplace(x, floor=1e-10):
    x = cp.ascontiguousarray(x)
    flat = x.reshape(-1, x.shape[-1])
    dtype = _precision(flat)
    _K_LOG10_FLOOR[dtype][_blocks(flat.shape[0]), TPB](flat, dtype.type(floor))
    return x


def _make_affine(f):
    def _k_affine(data, offset, scale, out):
        i = cuda.grid(1)
        if i < data.shape[0]:
            for k in range(data.shape[1]):
                out[i, k] = (f(data[i, k]) - offset[k]) * scale[k]
    return _k_affine


_K_AFFINE = _precisions(_make_affine)


def normalize_range(data, xmin, xmax):
    flat = _flat3(data)
    c = flat.shape[1]
    offset = np.asarray(xmin, dtype=np.float64).reshape(-1)
    span = np.asarray(xmax, dtype=np.float64).reshape(-1) - offset
    out = cp.empty_like(flat)
    dtype = _precision(flat)
    _K_AFFINE[dtype][_blocks(flat.shape[0]), TPB](flat, _coef(offset, c, dtype), _coef(1.0 / span, c, dtype), out)
    return out.reshape(data.shape)


def _make_axpby(f):
    def _k_axpby(out, x, a, b):
        i = cuda.grid(1)
        if i < out.shape[0]:
            for k in range(out.shape[1]):
                out[i, k] = a[k] * f(out[i, k]) + b[k] * f(x[i, k])
    return _k_axpby


_K_AXPBY = _precisions(_make_axpby)


def axpby_inplace(out, x, a, b):
    """out = a * out + b * x per channel, in place (out must be C-contiguous)."""
    c = out.shape[-1] if out.ndim == 3 else 1
    o = out.reshape(-1, c)
    xx = cp.ascontiguousarray(x).reshape(-1, c)
    dtype = _precision(o)
    _K_AXPBY[dtype][_blocks(o.shape[0]), TPB](o, xx, _coef(a, c, dtype), _coef(b, c, dtype))
    return out


def _make_boost(f):
    def _k_boost(x, y, inv_max_raw, a, raw_x0, boost_scale):
        i = cuda.grid(1)
        if i < x.shape[0]:
            for ch in range(x.shape[1]):
                xv = f(x[i, ch])
                if xv <= raw_x0:
                    y[i, ch] = xv
                else:
                    t = a * ((xv - raw_x0) * inv_max_raw)
                    # exp(t) - t - 1; expm1 keeps the small-t digits that
                    # float32 would lose in exp(t) - 1.
                    y[i, ch] = xv + boost_scale * (math.expm1(t) - t)
    return _k_boost


_K_BOOST = _precisions(_make_boost)


def boost_curve(x, y, inv_max_raw, a, raw_x0, boost_scale):
    fx = x.reshape(-1, x.shape[-1]); fy = y.reshape(-1, y.shape[-1])
    f = _precision(fx).type
    _K_BOOST[_precision(fx)][_blocks(fx.shape[0]), TPB](fx, fy, f(inv_max_raw), f(a), f(raw_x0), f(boost_scale))
    return y


def _make_add_outer(f):
    def _k_add_outer(xyz, field, vec, out):
        i = cuda.grid(1)
        if i < xyz.shape[0]:
            g = f(field[i])
            for k in range(xyz.shape[1]):
                out[i, k] = f(xyz[i, k]) + g * vec[k]
    return _k_add_outer


_K_ADD_OUTER = _precisions(_make_add_outer)


def add_outer(xyz, field, vec):
    flat = _flat3(xyz)
    out = cp.empty_like(flat)
    dtype = _precision(flat)
    _K_ADD_OUTER[dtype][_blocks(flat.shape[0]), TPB](
        flat, cp.ascontiguousarray(field).ravel(), cp.asarray(vec, dtype=dtype).ravel(), out)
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


def _make_interp1d(f):
    def _k_interp1d(image, x_axis, inv_dx, y_vals, out):
        i = cuda.grid(1)
        if i < image.shape[0]:
            K = x_axis.shape[0]
            for c in range(3):
                x = f(image[i, c])
                if x <= x_axis[0, c]:
                    out[i, c] = y_vals[0, c]
                elif x >= x_axis[K - 1, c]:
                    out[i, c] = y_vals[K - 1, c]
                else:
                    low = _dev_searchsorted_right(x_axis, c, K, x) - 1
                    t = (x - x_axis[low, c]) * inv_dx[low, c]
                    out[i, c] = y_vals[low, c] + t * (y_vals[low + 1, c] - y_vals[low, c])
    return _k_interp1d


_K_INTERP1D = _precisions(_make_interp1d)


def _axis_on_device(x_axis, dtype):
    """Knots and reciprocal knot spacings in the kernel's precision. The
    spacings are those of the rounded knots, so a sample at a knot still
    lands on it."""
    knots = np.asarray(x_axis, dtype=np.float64).astype(dtype)
    dx = np.diff(knots.astype(np.float64), axis=0)
    with np.errstate(divide="ignore"):
        inv = np.where(dx != 0, 1.0 / dx, 0.0)
    return cp.asarray(knots), cp.asarray(inv, dtype=dtype)


def fast_interp(image, x_axis, y_vals):
    x_axis = np.asarray(x_axis, dtype=np.float64)
    if x_axis.ndim == 1:
        x_axis = np.repeat(x_axis[:, None], 3, axis=1)
    flat = _flat3(image)
    out = cp.empty_like(flat)
    dtype = _precision(flat)
    _K_INTERP1D[dtype][_blocks(flat.shape[0]), TPB](
        flat, *_axis_on_device(x_axis, dtype), cp.asarray(np.asarray(y_vals, dtype=np.float64), dtype=dtype), out)
    return out.reshape(image.shape)


def _make_sublayer_helpers(f):
    """Device functions locating a density on its curve and reading a sublayer curve there."""

    def _dev_curve_position(density, x_axis, inv_dx, sign, i, c):
        # (knot, fraction); the knot is -1 below the curve and K - 1 above it
        K = x_axis.shape[0]
        x = sign * f(density[i, c])
        if x <= x_axis[0, c]:
            return -1, f(0.0)
        if x >= x_axis[K - 1, c]:
            return K - 1, f(0.0)
        low = _dev_searchsorted_right(x_axis, c, K, x) - 1
        return low, (x - x_axis[low, c]) * inv_dx[low, c]

    def _dev_sublayer_density(y_layers, offset, low, t, sl, c):
        if low < 0:
            return y_layers[0, sl, c] + offset[sl, c]
        if low >= y_layers.shape[0] - 1:
            return y_layers[low, sl, c] + offset[sl, c]
        y0 = y_layers[low, sl, c]
        return y0 + t * (y_layers[low + 1, sl, c] - y0) + offset[sl, c]

    jit = cuda.jit(device=True, inline=True)
    return jit(_dev_curve_position), jit(_dev_sublayer_density)


_SUBLAYER_HELPERS = {dtype: _make_sublayer_helpers(dtype.type) for dtype in (_F32, _F64)}


def _make_interp_layers(f):
    curve_position, sublayer_density = _SUBLAYER_HELPERS[np.dtype(f)]

    def _k_interp_layers(density, x_axis, inv_dx, y_layers, sign, offset, out):
        i = cuda.grid(1)
        if i < density.shape[0]:
            for c in range(3):
                low, t = curve_position(density, x_axis, inv_dx, sign, i, c)
                for sl in range(y_layers.shape[1]):
                    out[i, sl, c] = sublayer_density(y_layers, offset, low, t, sl, c)
    return _k_interp_layers


_K_INTERP_LAYERS = _precisions(_make_interp_layers)


class SublayerDensities:
    """The (H, W, S, 3) sublayer densities of an (H, W, 3) density image, not stored.

    Every sublayer density is ``offset + `` the sublayer curve read where the
    pixel sits on the total curve of its channel. The grain kernels evaluate
    that per pixel, so the array, S times the size of the image, never has to
    exist; ``materialize`` builds it for whoever does want it.
    """

    def __init__(self, density_cmy, x_axis, y_layers, sign):
        self._flat = _flat3(density_cmy)
        self.dtype = _precision(self._flat)
        self._axis = _axis_on_device(x_axis, self.dtype)
        self._y_layers = cp.asarray(np.asarray(y_layers, dtype=np.float64), dtype=self.dtype)
        self._sign = self.dtype.type(sign)
        self._offset = np.zeros(self._y_layers.shape[1:])
        self.shape = density_cmy.shape[:-1] + self._y_layers.shape[1:]

    def __iadd__(self, offset):
        """Add a per-(sublayer, channel) offset to every pixel."""
        self._offset = self._offset + np.asarray(cp.asnumpy(offset), dtype=np.float64)
        return self

    def kernel_args(self):
        return (self._flat, *self._axis, self._y_layers, self._sign, cp.asarray(self._offset, dtype=self.dtype))

    def materialize(self):
        out = cp.empty((self._flat.shape[0],) + self.shape[-2:], dtype=self._flat.dtype)
        _K_INTERP_LAYERS[self.dtype][_blocks(self._flat.shape[0]), TPB](*self.kernel_args(), out)
        return out.reshape(self.shape)


def interp_density_cmy_layers(density_cmy, x_axis, y_layers, sign):
    return SublayerDensities(density_cmy, x_axis, y_layers, sign).materialize()


# ---------------------------------------------------------------------------
# LUT interpolation (PCHIP 3-D, Mitchell cubic 2-D)
# ---------------------------------------------------------------------------

# Mitchell-Netravali (B = C = 1/3) polynomial coefficients.
_MITCHELL_B = 1.0 / 3.0
_MITCHELL_C = 1.0 / 3.0
_MITCHELL_NEAR = (
    12 - 9 * _MITCHELL_B - 6 * _MITCHELL_C,
    -18 + 12 * _MITCHELL_B + 6 * _MITCHELL_C,
    6 - 2 * _MITCHELL_B,
)
_MITCHELL_FAR = (
    -_MITCHELL_B - 6 * _MITCHELL_C,
    6 * _MITCHELL_B + 30 * _MITCHELL_C,
    -12 * _MITCHELL_B - 48 * _MITCHELL_C,
    8 * _MITCHELL_B + 24 * _MITCHELL_C,
)


def _make_lut_helpers(f):
    near3, near2, near0 = _MITCHELL_NEAR
    far3, far2, far1, far0 = _MITCHELL_FAR

    def _dev_base_fraction(coord, L):
        if coord <= f(0.0):
            coord = f(0.0)
        upper = f(L - 1)
        if coord >= upper:
            return L - 2, f(1.0)
        base = int(math.floor(coord))
        return base, coord - f(base)

    def _dev_hermite(y0, y1, m0, m1, t):
        t2 = t * t
        t3 = t2 * t
        return ((f(2.0) * t3 - f(3.0) * t2 + f(1.0)) * y0 + (t3 - f(2.0) * t2 + t) * m0
                + (f(-2.0) * t3 + f(3.0) * t2) * y1 + (t3 - t2) * m1)

    def _dev_mitchell(t):
        x = abs(t)
        if x < f(1.0):
            return f(1 / 6) * (f(near3) * (x * x * x) + f(near2) * (x * x) + f(near0))
        elif x < f(2.0):
            return f(1 / 6) * (f(far3) * (x * x * x) + f(far2) * (x * x) + f(far1) * x + f(far0))
        return f(0.0)

    device = cuda.jit(device=True, inline=True)
    return device(_dev_base_fraction), device(_dev_hermite), device(_dev_mitchell)


_LUT_HELPERS = {dtype: _make_lut_helpers(dtype.type) for dtype in (_F32, _F64)}


@cuda.jit(device=True, inline=True)
def _dev_mix(v0, v1, t):
    return v0 + t * (v1 - v0)


def _make_pchip3d(f):
    base_fraction, hermite, _ = _LUT_HELPERS[np.dtype(f)]

    def _k_pchip3d(lut, sx, sy, sz, cmin, cmax, image, out):
        p = cuda.grid(1)
        if p < image.shape[0]:
            size = lut.shape[0]
            scale = f(size - 1)
            i, tr = base_fraction(f(image[p, 0]) * scale, size)
            j, tg = base_fraction(f(image[p, 1]) * scale, size)
            k, tb = base_fraction(f(image[p, 2]) * scale, size)
            for c in range(3):
                v000 = hermite(lut[i, j, k, c], lut[i + 1, j, k, c], sx[i, j, k, c], sx[i + 1, j, k, c], tr)
                v010 = hermite(lut[i, j + 1, k, c], lut[i + 1, j + 1, k, c], sx[i, j + 1, k, c], sx[i + 1, j + 1, k, c], tr)
                v001 = hermite(lut[i, j, k + 1, c], lut[i + 1, j, k + 1, c], sx[i, j, k + 1, c], sx[i + 1, j, k + 1, c], tr)
                v011 = hermite(lut[i, j + 1, k + 1, c], lut[i + 1, j + 1, k + 1, c], sx[i, j + 1, k + 1, c], sx[i + 1, j + 1, k + 1, c], tr)
                sy00 = _dev_mix(sy[i, j, k, c], sy[i + 1, j, k, c], tr)
                sy10 = _dev_mix(sy[i, j + 1, k, c], sy[i + 1, j + 1, k, c], tr)
                sy01 = _dev_mix(sy[i, j, k + 1, c], sy[i + 1, j, k + 1, c], tr)
                sy11 = _dev_mix(sy[i, j + 1, k + 1, c], sy[i + 1, j + 1, k + 1, c], tr)
                vz0 = hermite(v000, v010, sy00, sy10, tg)
                vz1 = hermite(v001, v011, sy01, sy11, tg)
                sz0 = _dev_mix(_dev_mix(sz[i, j, k, c], sz[i + 1, j, k, c], tr), _dev_mix(sz[i, j + 1, k, c], sz[i + 1, j + 1, k, c], tr), tg)
                sz1 = _dev_mix(_dev_mix(sz[i, j, k + 1, c], sz[i + 1, j, k + 1, c], tr), _dev_mix(sz[i, j + 1, k + 1, c], sz[i + 1, j + 1, k + 1, c], tr), tg)
                v = hermite(vz0, vz1, sz0, sz1, tb)
                lo = cmin[i, j, k, c]
                hi = cmax[i, j, k, c]
                if v < lo:
                    v = lo
                elif v > hi:
                    v = hi
                out[p, c] = v
    return _k_pchip3d


_K_PCHIP3D = _precisions(_make_pchip3d)
_PCHIP_CACHE = {}


def apply_lut_pchip_3d(prepared, image):
    """prepared: tuple from fast_interp_lut.prepare_lut_pchip_3d (host arrays)."""
    flat = _flat3(image)
    dtype = _precision(flat)
    key = (id(prepared[0]), dtype)
    dev = _PCHIP_CACHE.get(key)
    if dev is None or dev[0] is not prepared[0]:
        dev = (prepared[0],) + tuple(cp.asarray(a, dtype=dtype) for a in prepared)
        _PCHIP_CACHE.clear()
        _PCHIP_CACHE[key] = dev
    lut, sx, sy, sz, cmin, cmax = dev[1:]
    out = cp.empty_like(flat)
    _K_PCHIP3D[dtype][_blocks(flat.shape[0]), TPB](lut, sx, sy, sz, cmin, cmax, flat, out)
    return out.reshape(image.shape)


@cuda.jit(device=True, inline=True)
def _dev_safe_index(idx, L):
    if idx < 0:
        return -idx
    elif idx >= L:
        return 2 * (L - 1) - idx
    return idx


def _make_cubic2d(f):
    base_fraction, _, mitchell = _LUT_HELPERS[np.dtype(f)]

    def _k_cubic2d(lut, image, out):
        p = cuda.grid(1)
        if p < image.shape[0]:
            L = lut.shape[0]
            scale = f(L - 1)
            xb, xf = base_fraction(f(image[p, 0]) * scale, L)
            yb, yf = base_fraction(f(image[p, 1]) * scale, L)
            wx = cuda.local.array(4, dtype=f)
            wy = cuda.local.array(4, dtype=f)
            for q in range(4):
                wx[q] = mitchell(xf + f(1 - q))
                wy[q] = mitchell(yf + f(1 - q))
            o0 = f(0.0)
            o1 = f(0.0)
            o2 = f(0.0)
            wsum = f(0.0)
            for a in range(4):
                xi = _dev_safe_index(xb - 1 + a, L)
                for bq in range(4):
                    yj = _dev_safe_index(yb - 1 + bq, L)
                    w = wx[a] * wy[bq]
                    wsum += w
                    o0 += w * lut[xi, yj, 0]
                    o1 += w * lut[xi, yj, 1]
                    o2 += w * lut[xi, yj, 2]
            if wsum != f(0.0):
                o0 /= wsum
                o1 /= wsum
                o2 /= wsum
            out[p, 0] = o0
            out[p, 1] = o1
            out[p, 2] = o2
    return _k_cubic2d


_K_CUBIC2D = _precisions(_make_cubic2d)


def apply_lut_cubic_2d(lut, image):
    flat = cp.ascontiguousarray(image).reshape(-1, 2)
    out = cp.empty((flat.shape[0], 3), dtype=flat.dtype)
    dtype = _precision(flat)
    _K_CUBIC2D[dtype][_blocks(flat.shape[0]), TPB](cp.asarray(np.ascontiguousarray(lut, dtype=dtype)), flat, out)
    return out.reshape(image.shape[:-1] + (3,))


# ---------------------------------------------------------------------------
# CAM16-UCS gamut compression (shares the per-pixel njit helper)
# ---------------------------------------------------------------------------

_CAM16_PIXEL = {_F32: _cam16ucs_compress_pixel_float32, _F64: _cam16ucs_compress_pixel}


def _make_cam16(f):
    compress_pixel = _CAM16_PIXEL[np.dtype(f)]

    def _k_cam16(rgb, out, m_rgb_to_xyz, m_xyz_to_rgb, m16, m16_inv, vp,
                 Jp_white, light_on, light_t, light_l, light_p, knee_t, knee_l, knee_p,
                 L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, table):
        i = cuda.grid(1)
        if i < rgb.shape[0]:
            o0, o1, o2 = compress_pixel(
                f(rgb[i, 0]), f(rgb[i, 1]), f(rgb[i, 2]),
                m_rgb_to_xyz, m_xyz_to_rgb, m16, m16_inv, vp,
                Jp_white, light_on, light_t, light_l, light_p, knee_t, knee_l, knee_p,
                L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, table)
            out[i, 0] = o0
            out[i, 1] = o1
            out[i, 2] = o2
    return _k_cam16


_K_CAM16 = _precisions(_make_cam16)


def compress_cam16ucs(rgb, *, matrix_rgb_to_xyz, matrix_xyz_to_rgb, viewing_parameters, Jp_white,
                      lightness_compression, knee, c_max_table):
    flat = _flat3(rgb)
    out = cp.empty_like(flat)
    dtype = _precision(flat)
    f = dtype.type
    L_grid, h_grid, table = c_max_table
    if lightness_compression is None:
        light_on, (light_t, light_l, light_p) = False, (0.0, 1.0, 1.0)
    else:
        light_on, (light_t, light_l, light_p) = True, tuple(float(v) for v in lightness_compression)
    knee_t, knee_l, knee_p = (float(v) for v in knee)
    _K_CAM16[dtype][_blocks(flat.shape[0]), TPB](
        flat, out,
        cp.asarray(matrix_rgb_to_xyz, dtype=dtype), cp.asarray(matrix_xyz_to_rgb, dtype=dtype),
        cp.asarray(_MATRIX_16, dtype=dtype), cp.asarray(_MATRIX_INVERSE_16, dtype=dtype),
        cp.asarray(viewing_parameters, dtype=dtype),
        f(Jp_white), light_on, f(light_t), f(light_l), f(light_p), f(knee_t), f(knee_l), f(knee_p),
        f(L_grid[0]), f(L_grid[-1]), int(len(L_grid)), f(h_grid[0]), f(h_grid[1] - h_grid[0]), int(len(h_grid)),
        cp.asarray(table, dtype=dtype))
    return out.reshape(rgb.shape)


# ---------------------------------------------------------------------------
# Random kernels (grain, clumping, glare)
# ---------------------------------------------------------------------------

_RANDOM = {
    _F32: (xoroshiro128p_uniform_float32, xoroshiro128p_normal_float32),
    _F64: (xoroshiro128p_uniform_float64, xoroshiro128p_normal_float64),
}


def _make_poisson(f):
    uniform, normal = _RANDOM[np.dtype(f)]

    def _dev_poisson(lam, states, tid):
        if lam <= f(0.0):
            return 0
        if lam < f(30.0):
            L = math.exp(-lam)
            p = f(1.0)
            k = 0
            while p > L:
                k += 1
                p *= uniform(states, tid)
            return k - 1
        v = int(round(lam + math.sqrt(lam) * normal(states, tid)))
        if v < 0:
            v = 0
        return v
    return cuda.jit(device=True, inline=True)(_dev_poisson)


def _make_grain_sample(f):
    poisson = _make_poisson(f)

    def _dev_grain_sample(density, dmax, npp, unif, states, tid):
        p = density / dmax
        if p < f(1e-6):
            p = f(1e-6)
        elif p > f(1.0 - 1e-6):
            p = f(1.0 - 1e-6)
        sat = f(1.0) - p * unif * f(1.0 - 1e-6)
        developed = poisson(npp / sat * p, states, tid)
        return f(developed) * (dmax / npp) * sat
    return cuda.jit(device=True, inline=True)(_dev_grain_sample)


def _make_grain_layers(f):
    curve_position, sublayer_density = _SUBLAYER_HELPERS[np.dtype(f)]
    grain_sample = _make_grain_sample(f)

    def _k_grain_layers(density, x_axis, inv_dx, y_layers, sign, offset, dmax, npp, unif, slot,
                        out, separate, states):
        tid = cuda.grid(1)
        stride = cuda.gridsize(1)
        for i in range(tid, density.shape[0], stride):
            for ch in range(3):
                low, t = curve_position(density, x_axis, inv_dx, sign, i, ch)
                acc = f(0.0)
                for sl in range(y_layers.shape[1]):
                    grain = grain_sample(sublayer_density(y_layers, offset, low, t, sl, ch),
                                         dmax[sl, ch], npp[sl, ch], unif[ch], states, tid)
                    k = slot[sl, ch]
                    if k < 0:
                        acc += grain
                    else:
                        separate[k, i] = grain
                out[i, ch] = acc
    return _k_grain_layers


_K_GRAIN_LAYERS = _precisions(_make_grain_layers)


def grain_layers(layers, density_max_layers, n_particles, uniformity, separate=(), out=None):
    """Grain of every (sublayer, channel) of a `SublayerDensities`, in one pass.

    Returns ``(summed, planes)``: the (H, W, 3) sum over the sublayers, written
    to ``out`` when given, and one (H, W) array for each ``(sublayer, channel)``
    listed in ``separate``. Those are left out of the sum, for the caller to
    filter before adding them.
    """
    args = layers.kernel_args()
    n = args[0].shape[0]
    dtype = layers.dtype
    if out is None:
        out = cp.empty_like(args[0])
    slot = np.full(layers.shape[-2:], -1, dtype=np.int32)
    for k, (sl, ch) in enumerate(separate):
        slot[sl, ch] = k
    planes = cp.empty((max(len(separate), 1), n if separate else 1), dtype=args[0].dtype)
    _K_GRAIN_LAYERS[dtype][_RNG_THREADS // TPB, TPB](
        *args, cp.asarray(density_max_layers, dtype=dtype), cp.asarray(n_particles, dtype=dtype),
        cp.asarray(uniformity, dtype=dtype), cp.asarray(slot),
        out.reshape(n, 3), planes, _rng_states())
    shape = layers.shape[:-2]
    return out.reshape(shape + (3,)), [planes[k].reshape(shape) for k in range(len(separate))]


def _make_lognormal(f):
    normal = _RANDOM[np.dtype(f)][1]

    def _k_lognormal(flat, mu, sigma, multiply, states):
        tid = cuda.grid(1)
        stride = cuda.gridsize(1)
        for i in range(tid, flat.shape[0], stride):
            v = math.exp(mu + sigma * normal(states, tid))
            if multiply:
                flat[i] = f(flat[i]) * v
            else:
                flat[i] = v
    return _k_lognormal


_K_LOGNORMAL = _precisions(_make_lognormal)


def _lognormal_params(mean, std):
    sigma2 = math.log(1.0 + (std * std) / (mean * mean))
    return math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)


def lognormal_multiply_inplace(data, std):
    mu, sigma = _lognormal_params(1.0, float(std))
    flat = data.reshape(-1)
    dtype = _precision(flat)
    _K_LOGNORMAL[dtype][_RNG_THREADS // TPB, TPB](flat, dtype.type(mu), dtype.type(sigma), True, _rng_states())
    return data


def lognormal_const(shape, mean, std, dtype=cp.float64):
    out = cp.empty(shape, dtype=dtype)
    mean = float(mean); std = float(std)
    if mean <= 0:
        out.fill(1.0); return out
    mu, sigma = _lognormal_params(mean, std)
    if sigma < 1e-6:
        out.fill(math.exp(mu)); return out
    dtype = _precision(out)
    _K_LOGNORMAL[dtype][_RNG_THREADS // TPB, TPB](out.reshape(-1), dtype.type(mu), dtype.type(sigma), False, _rng_states())
    return out


# ---------------------------------------------------------------------------
# Gaussian blurs
#
# A blur chain is a sequence of stages, each one
#     y = identity * x + sum_k coef_k * G(sigma_k) x
# with G the truncated separable Gaussian (radius int(truncate * sigma + 0.5),
# scipy 'reflect' boundary), i.e. what cupyx.scipy.ndimage.gaussian_filter
# computes. The Gaussians of a stage are evaluated in one of two ways:
#
# * FIR: one separable pass pair per Gaussian, the second pass adding the
#   result straight into the stage's accumulator. The taps are passed to the
#   kernel as data, so a single compiled kernel serves every sigma and image
#   size (cupyx bakes the tap count into the generated source and recompiles
#   for each new one).
# * FFT: all the wide Gaussians of the stage together, as one transfer
#   function between a single rfft2 / irfft2 pair of the symmetrically padded
#   image. The transfer function is built from the same truncated taps, which
#   keeps both evaluations equal up to rounding, and the cost does not depend
#   on how many Gaussians there are or how wide.
#
# Narrow Gaussians always take the FIR route. The rounding noise of a float32
# FFT scales with the RMS of the whole frame instead of the local value, which
# deep shadows next to bright highlights would notice; the transfer function
# of a wide Gaussian removes nearly all of it (a factor 2 sqrt(pi) sigma),
# that of a narrow one lets it through.
# ---------------------------------------------------------------------------

_FIR_SOURCE = r"""
extern "C" __global__
void fir_pass(const REAL* x, REAL* y, const REAL* taps, const int* radius,
              int H, int W, int C, int axis,
              const REAL* base, const REAL* gain, const REAL* base_gain, int blend)
{
    // y = G x along one axis; with blend, y = gain * G x + base_gain * base
    // (base may be y itself).
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= (long long)H * W) return;
    int n = axis == 0 ? H : W;
    int pos = axis == 0 ? (int)(p / W) : (int)(p % W);
    long long stride = axis == 0 ? (long long)W * C : (long long)C;
    int offset = 0;
    for (int c = 0; c < C; ++c) {
        int r = radius[c];
        const REAL* t = taps + offset + r;   // centre tap of this channel
        const REAL* centre = x + p * C + c;
        REAL acc = 0;
        if (pos >= r && pos < n - r) {
            for (int k = -r; k <= r; ++k) acc += t[k] * centre[k * stride];
        } else {
            int period = 2 * n;
            for (int k = -r; k <= r; ++k) {
                int q = (pos + k) % period;               // scipy 'reflect'
                if (q < 0) q += period;
                if (q >= n) q = period - 1 - q;
                acc += t[k] * centre[(long long)(q - pos) * stride];
            }
        }
        y[p * C + c] = blend ? gain[c] * acc + base_gain[c] * base[p * C + c] : acc;
        offset += 2 * r + 1;
    }
}
"""

_TRANSFER_SOURCE = r"""
extern "C" __global__
void apply_transfer(REAL* spectrum, const REAL* rows, const REAL* cols,
                    int n_terms, int HP, int WF)
{
    // spectrum: (HP, WF) complex, interleaved. rows / cols: (term, HP) and
    // (term, WF) real 1D transfer functions, coefficient folded into rows.
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= (long long)HP * WF) return;
    int u = (int)(p / WF), v = (int)(p % WF);
    REAL gain = 0;
    for (long long k = 0; k < n_terms; ++k)
        gain += rows[k * HP + u] * cols[k * WF + v];
    spectrum[2 * p] *= gain;
    spectrum[2 * p + 1] *= gain;
}
"""

_RAW_KERNELS = {}

# Gaussians narrower than this never go through the FFT (see above).
_FFT_MIN_SIGMA = 4.0
# The FFT evaluation costs about as much as this many FIR taps on every padded
# pixel (measured on 16 MP float32 frames); the FIR evaluation costs its taps.
_FFT_COST_IN_TAPS = 70.0


def _raw_kernel(source, name, dtype):
    key = (name, np.dtype(dtype).char)
    kernel = _RAW_KERNELS.get(key)
    if kernel is None:
        real = "float" if np.dtype(dtype) == np.float32 else "double"
        kernel = cp.RawKernel(source.replace("REAL", real), name)
        _RAW_KERNELS[key] = kernel
    return kernel


def _per_channel(value, c):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(c, arr[0])
    if arr.size != c:
        raise ValueError("value of length {} does not match channel count {}".format(arr.size, c))
    return arr


def _gaussian_taps(sigma, truncate):
    """Normalised taps and radius of the truncated Gaussian; a unit tap when it degenerates."""
    sigma = float(sigma)
    radius = int(truncate * sigma + 0.5) if sigma > 0 else 0
    if radius == 0:
        return np.ones(1), 0
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    taps = np.exp(-0.5 / (sigma * sigma) * x * x)
    return taps / taps.sum(), radius


class _Gaussian:
    """One term of a stage: per-channel coefficient, sigma and FIR taps."""

    def __init__(self, coef, sigma, c, truncate):
        self.coef = _per_channel(coef, c)
        self.sigma = _per_channel(sigma, c)
        taps = [_gaussian_taps(s, truncate) for s in self.sigma]
        self.weights = [weights for weights, _ in taps]
        self.radii = np.array([radius for _, radius in taps], dtype=np.int32)

    @property
    def taps_per_channel(self):
        return float(np.mean(2 * self.radii + 1))


def _fir_blur(x, term, out=None, gain=None, base=None, base_gain=None):
    """``G x`` for one Gaussian per channel of an (H, W, C) array.

    With ``base`` the result is ``gain * G x + base_gain * base`` instead,
    written to ``out`` (which may be ``base``). ``out`` may also be ``x``:
    the second pass no longer reads it, apart from a ``base`` at the pixel
    being written.
    """
    h, w, c = x.shape
    weights = cp.asarray(np.concatenate(term.weights), dtype=x.dtype)
    radii = cp.asarray(term.radii)
    kernel = _raw_kernel(_FIR_SOURCE, "fir_pass", x.dtype)
    grid = (_blocks(h * w),)
    dims = (np.int32(h), np.int32(w), np.int32(c))
    tmp = cp.empty_like(x)
    if out is None:
        out = cp.empty_like(x)
    kernel(grid, (TPB,), (x, tmp, weights, radii) + dims + (np.int32(0), x, weights, weights, np.int32(0)))
    if base is None:
        blend = (x, weights, weights, np.int32(0))
    else:
        blend = (base, cp.asarray(gain, dtype=x.dtype), cp.asarray(base_gain, dtype=x.dtype), np.int32(1))
    kernel(grid, (TPB,), (tmp, out, weights, radii) + dims + (np.int32(1),) + blend)
    return out


def _cyclic_transfer(taps, radius, n, half):
    """Transfer function of a symmetric kernel centred at index 0 of a cyclic axis of length n."""
    kernel = np.zeros(n)
    kernel[:radius + 1] = taps[radius:]
    if radius:
        kernel[n - radius:] = taps[:radius]
    return np.fft.rfft(kernel).real if half else np.fft.fft(kernel).real


def _fft_shape(h, w, pad):
    from cupyx.scipy.fft import next_fast_len
    return next_fast_len(h + 2 * pad, real=True), next_fast_len(w + 2 * pad, real=True)


def _memory_is_limited():
    """Whether the CuPy pool has a size limit (``CUPY_GPU_MEMORY_LIMIT`` or ``set_limit``)."""
    return cp.get_default_memory_pool().get_limit() > 0


def _fft_blur(x, identity, terms):
    """``identity * x + sum(coef * G x for the terms)`` of an (H, W, C) array."""
    import cupyx.scipy.fft as cfft

    h, w, c = x.shape
    pad = int(max(term.radii.max() for term in terms))
    hp, wp = _fft_shape(h, w, pad)
    wf = wp // 2 + 1
    transfer = _raw_kernel(_TRANSFER_SOURCE, "apply_transfer", x.dtype)
    out = cp.empty_like(x)
    forward = inverse = None
    # Each plan holds a work area the size of the plane. They are reused for
    # every channel, unless memory is limited: then one is dropped before the
    # other is made, which costs a few milliseconds per plan.
    frugal = _memory_is_limited()
    # One channel at a time: the padded plane, its spectrum and the FFT work
    # area are each a third of what a batched transform would hold at once.
    for ch in range(c):
        rows = np.empty((len(terms), hp))
        cols = np.empty((len(terms), wf))
        for k, term in enumerate(terms):
            rows[k] = term.coef[ch] * _cyclic_transfer(term.weights[ch], term.radii[ch], hp, False)
            cols[k] = _cyclic_transfer(term.weights[ch], term.radii[ch], wp, True)
        # Symmetric padding by the widest radius reproduces 'reflect' and
        # keeps the cyclic wrap-around out of the cropped result.
        padded = cp.pad(x[:, :, ch], ((pad, hp - h - pad), (pad, wp - w - pad)), mode="symmetric")
        if forward is None:
            # Plans are made here and dropped after use: CuPy's plan cache
            # would keep the work area of every image size seen.
            forward = cfft.get_fft_plan(padded, value_type="R2C")
        spectrum = cp.ascontiguousarray(cfft.rfft2(padded, overwrite_x=True, plan=forward))
        del padded
        if frugal:
            forward = None
        transfer((_blocks(hp * wf),), (TPB,),
                 (spectrum, cp.asarray(rows, dtype=x.dtype), cp.asarray(cols, dtype=x.dtype),
                  np.int32(len(terms)), np.int32(hp), np.int32(wf)))
        if inverse is None:
            inverse = cfft.get_fft_plan(spectrum, shape=(hp, wp), value_type="C2R")
        filtered = cfft.irfft2(spectrum, s=(hp, wp), overwrite_x=True, plan=inverse)
        del spectrum
        if frugal:
            inverse = None
        out[:, :, ch] = filtered[pad:pad + h, pad:pad + w]
        del filtered
        if identity[ch] != 0.0:
            out[:, :, ch] += x[:, :, ch] * x.dtype.type(identity[ch])
    return out


def _fft_terms(terms, shape, method):
    """The Gaussians of one stage that are worth evaluating through the FFT."""
    if method == "fir":
        return []
    if method == "fft":
        return [term for term in terms if term.radii.any()]
    wide = [term for term in terms if term.sigma.min() >= _FFT_MIN_SIGMA]
    if not wide:
        return []
    h, w, _ = shape
    hp, wp = _fft_shape(h, w, int(max(term.radii.max() for term in wide)))
    fir_cost = sum(term.taps_per_channel for term in wide) * h * w
    return wide if fir_cost > _FFT_COST_IN_TAPS * hp * wp else []


def _blur_stage(x, identity, terms, method, overwrite):
    """One stage of a blur chain; with ``overwrite`` the result may reuse the memory of ``x``."""
    c = x.shape[2]
    through_fft = _fft_terms(terms, x.shape, method)
    fir = [term for term in terms if not any(term is t for t in through_fft)]
    acc = None
    # The FFT part goes first, into the buffer the FIR terms then add to: at
    # most the input, that buffer and one more frame of working memory are
    # alive at any time.
    if through_fft:
        try:
            acc = _fft_blur(x, identity, through_fft)
        except cp.cuda.memory.OutOfMemoryError:
            if method == "fft":
                raise
            cp.get_default_memory_pool().free_all_blocks()   # the FIR passes need less
            fir = terms
    for term in fir:
        if acc is not None:
            _fir_blur(x, term, out=acc, gain=term.coef, base=acc, base_gain=np.ones(c))
        else:
            # A lone Gaussian can be written back over its own input.
            out = x if overwrite and len(fir) == 1 else None
            if identity.any() or np.any(term.coef != 1.0):
                acc = _fir_blur(x, term, out=out, gain=term.coef, base=x, base_gain=identity)
            else:
                acc = _fir_blur(x, term, out=out)
    if acc is None:   # a stage without Gaussians only scales
        acc = x * cp.asarray(identity, dtype=x.dtype)
    return acc


def blur_chain(image, stages, truncate=3.0, method="auto", overwrite=False):
    """Apply a chain of Gaussian-mixture stages to an (H, W) or (H, W, C) array.

    ``stages`` is a sequence of ``(identity, terms)``; each stage computes
    ``identity * x + sum(coef * G(sigma) x for coef, sigma in terms)`` on the
    output of the previous one, where identity, coef and sigma are scalars or
    per-channel sequences. A new array is returned, unless ``overwrite``
    allows the memory of ``image`` to be reused for the result (its contents
    are then undefined, as with scipy's ``overwrite_x``).

    ``method`` is "auto" (FFT for the wide Gaussians of a stage when that is
    cheaper), or "fir" / "fft" to force one evaluation.
    """
    source = image
    image = cp.ascontiguousarray(image, dtype=np.float32 if image.dtype == np.float32 else np.float64)
    x = image[:, :, None] if image.ndim == 2 else image
    c = x.shape[2]
    out = x
    for identity, terms in stages:
        out = _blur_stage(
            out, _per_channel(identity, c),
            [_Gaussian(coef, sigma, c, truncate) for coef, sigma in terms], method,
            # intermediate results, and a private copy of the input, are ours
            overwrite or out is not x or image is not source)
    if out is x and not overwrite:
        out = x.copy()
    return out[:, :, 0] if image.ndim == 2 else out


def gaussian_filter(image, sigma, truncate=3.0, overwrite=False):
    return blur_chain(image, ((0.0, ((1.0, sigma),)),), truncate, overwrite=overwrite)
