"""Fused elementwise kernels for the exposure <-> log-exposure conversions
that every stage performs on full-size images."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from spektrafilm.utils.dtypes import as_image, is_gpu_array


def _per_channel(value, c):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(c, arr[0], dtype=np.float64)
    if arr.size != c:
        raise ValueError("scale length {} does not match channel count {}".format(arr.size, c))
    return np.ascontiguousarray(arr)


@njit(parallel=True, cache=True)
def _pow10_scaled_kernel(log_x, scale, out):
    n, m, c = log_x.shape
    for i in prange(n):
        for j in range(m):
            for k in range(c):
                out[i, j, k] = 10.0 ** np.float64(log_x[i, j, k]) * scale[k]


def pow10_scaled(log_x: np.ndarray, scale=1.0) -> np.ndarray:
    """10 ** log_x * scale (scale scalar or per channel), one pass."""
    if is_gpu_array(log_x):
        from spektrafilm.gpu import kernels as G
        return G.pow10_scaled(log_x, scale)
    log_x = as_image(log_x)
    out = np.empty_like(log_x)
    _pow10_scaled_kernel(log_x, _per_channel(scale, log_x.shape[2]), out)
    return out


@njit(parallel=True, cache=True)
def _log10_floor_kernel(x, floor):
    n, m, c = x.shape
    for i in prange(n):
        for j in range(m):
            for k in range(c):
                v = np.float64(x[i, j, k])
                if not v > 0.0:  # NaN -> 0 matches np.fmax(nan, 0.0)
                    v = 0.0
                x[i, j, k] = np.log10(v + floor)


def log10_floor_inplace(x: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """x = log10(fmax(x, 0) + floor) in place on a C-contiguous float64 array."""
    if is_gpu_array(x):
        from spektrafilm.gpu import kernels as G
        return G.log10_floor_inplace(x, floor)
    x = as_image(x)
    _log10_floor_kernel(x, float(floor))
    return x


@njit(parallel=True, cache=True)
def _affine_kernel(data, offset, scale, out):
    n, m, c = data.shape
    for i in prange(n):
        for j in range(m):
            for k in range(c):
                out[i, j, k] = (np.float64(data[i, j, k]) - offset[k]) * scale[k]


def normalize_range(data: np.ndarray, xmin, xmax) -> np.ndarray:
    """(data - xmin) / (xmax - xmin) per channel in one pass."""
    if is_gpu_array(data):
        from spektrafilm.gpu import kernels as G
        return G.normalize_range(data, xmin, xmax)
    data = as_image(data)
    c = data.shape[2]
    offset = _per_channel(xmin, c)
    scale = 1.0 / (_per_channel(xmax, c) - offset)
    out = np.empty_like(data)
    _affine_kernel(data, offset, scale, out)
    return out


def warmup_fast_math():
    normalize_range(np.random.rand(4, 4, 3), 0.0, np.array([1.0, 2.0, 3.0]))
    a = np.random.rand(4, 4, 3)
    pow10_scaled(a, np.array([1.0, 2.0, 3.0]))
    log10_floor_inplace(a.copy())
