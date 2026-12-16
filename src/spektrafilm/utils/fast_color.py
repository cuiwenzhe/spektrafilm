"""Numba replacements for the per-pixel colour-science conversions used in
the runtime hot path.

colour-science's RGB_to_XYZ / XYZ_to_RGB / RGB_to_RGB are a 3x3 matrix
(optionally composed with a von Kries chromatic adaptation matrix) plus an
optional transfer function. On a multi-megapixel image their generic
``vecmul`` and broadcasting temporaries cost more than the arithmetic. The
helpers here fetch the exact composed matrix from colour-science once (by
probing the linear map on the identity basis), cache it, and apply it with
a fused parallel kernel.
"""
from __future__ import annotations

import colour
import numpy as np
from colour.models.rgb.transfer_functions.srgb import eotf_inverse_sRGB, eotf_sRGB
from colour.utilities import domain_range_scale
from numba import njit, prange

from spektrafilm.utils.dtypes import as_image, is_gpu_array

_MATRIX_CACHE: dict[tuple, np.ndarray] = {}


def _key(*parts):
    out = []
    for part in parts:
        if isinstance(part, np.ndarray):
            out.append(tuple(np.asarray(part, dtype=float).ravel().tolist()))
        elif isinstance(part, (list, tuple)):
            out.append(tuple(float(v) for v in part))
        else:
            out.append(part)
    return tuple(out)


def matrix_rgb_to_xyz_adapted(color_space: str, illuminant_xy, transform: str | None = "CAT02") -> np.ndarray:
    """Composed RGB->XYZ matrix equal to colour.RGB_to_XYZ(..., illuminant=illuminant_xy)."""
    key = ("rgb_to_xyz", color_space, _key(illuminant_xy), transform)
    M = _MATRIX_CACHE.get(key)
    if M is None:
        basis = colour.RGB_to_XYZ(
            np.eye(3),
            colourspace=color_space,
            illuminant=np.asarray(illuminant_xy, dtype=float),
            chromatic_adaptation_transform=transform,
            apply_cctf_decoding=False,
        )
        M = np.ascontiguousarray(np.asarray(basis, dtype=np.float64).T)
        _MATRIX_CACHE[key] = M
    return M


def matrix_xyz_to_rgb_adapted(color_space: str, illuminant_xy, transform: str | None = "CAT02") -> np.ndarray:
    """Composed XYZ->RGB matrix equal to colour.XYZ_to_RGB(..., illuminant=illuminant_xy)."""
    key = ("xyz_to_rgb", color_space, _key(illuminant_xy), transform)
    M = _MATRIX_CACHE.get(key)
    if M is None:
        basis = colour.XYZ_to_RGB(
            np.eye(3),
            colourspace=color_space,
            illuminant=np.asarray(illuminant_xy, dtype=float),
            chromatic_adaptation_transform=transform,
            apply_cctf_encoding=False,
        )
        M = np.ascontiguousarray(np.asarray(basis, dtype=np.float64).T)
        _MATRIX_CACHE[key] = M
    return M


@njit(parallel=True, cache=True)
def _matrix3_kernel(data, M, out):
    n = data.shape[0]
    for i in prange(n):
        a = np.float64(data[i, 0])
        b = np.float64(data[i, 1])
        c = np.float64(data[i, 2])
        out[i, 0] = M[0, 0] * a + M[0, 1] * b + M[0, 2] * c
        out[i, 1] = M[1, 0] * a + M[1, 1] * b + M[1, 2] * c
        out[i, 2] = M[2, 0] * a + M[2, 1] * b + M[2, 2] * c


def apply_matrix_3x3(data: np.ndarray, M: np.ndarray) -> np.ndarray:
    """out[..., :] = M @ data[..., :]  (same as colour.algebra.vecmul(M, data))."""
    if is_gpu_array(data):
        from spektrafilm.gpu import kernels as G
        return G.apply_matrix_3x3(data, M)
    data = as_image(data)
    flat = data.reshape(-1, 3)
    out = np.empty_like(flat)
    _matrix3_kernel(flat, np.ascontiguousarray(M, dtype=np.float64), out)
    return out.reshape(data.shape)


@njit(parallel=True, cache=True)
def _rgb_to_tc_b_kernel(rgb, M, tc, b):
    # Mirrors spectral_upsampling._rgb_to_tc_b + _tri2quad, including the
    # 1e-10 guards, the [0, 1] clips (NaN passes through like np.clip) and
    # np.nan_to_num on b.
    n = rgb.shape[0]
    huge = np.finfo(np.float64).max
    for i in prange(n):
        r = np.float64(rgb[i, 0])
        g = np.float64(rgb[i, 1])
        bl = np.float64(rgb[i, 2])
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
        if np.isnan(s):
            s = 0.0
        elif s == np.inf:
            s = huge
        elif s == -np.inf:
            s = -huge
        b[i] = s


def rgb_to_tc_b_matrix(rgb: np.ndarray, M: np.ndarray):
    """(tc, b) for the hanatos2025 LUT lookup, given the composed RGB->XYZ matrix."""
    if is_gpu_array(rgb):
        from spektrafilm.gpu import kernels as G
        return G.rgb_to_tc_b_matrix(rgb, M)
    rgb = as_image(rgb)
    flat = rgb.reshape(-1, 3)
    tc = np.empty((flat.shape[0], 2), dtype=rgb.dtype)
    b = np.empty(flat.shape[0], dtype=rgb.dtype)
    _rgb_to_tc_b_kernel(flat, np.ascontiguousarray(M, dtype=np.float64), tc, b)
    return tc.reshape(rgb.shape[:-1] + (2,)), b.reshape(rgb.shape[:-1])


@njit(parallel=True, cache=True)
def _srgb_encode_kernel(data, out):
    n = data.shape[0]
    p = 1.0 / 2.4
    for i in prange(n):
        L = np.float64(data[i])
        if L <= 0.0031308:
            out[i] = L * 12.92
        else:
            out[i] = 1.055 * L ** p - 0.055


def encode_rgb_cctf(rgb: np.ndarray, color_space: str) -> np.ndarray:
    """Equivalent of colour.RGB_to_RGB(rgb, color_space, color_space,
    apply_cctf_encoding=True).

    colour composes matrix_XYZ_to_RGB @ matrix_RGB_to_XYZ even for identical
    spaces. For spaces whose matrices are the rounded values published in
    their standard (sRGB, ProPhoto RGB, Adobe RGB) that product is not the
    identity, differing by up to ~1e-3. The same matrix is applied here so
    the output is bit-compatible with the previous colour-science path.
    """
    cs = colour.RGB_COLOURSPACES[color_space]
    key = ("rgb_to_rgb_same", color_space)
    M = _MATRIX_CACHE.get(key)
    if M is None:
        M = np.ascontiguousarray(colour.matrix_RGB_to_RGB(cs, cs), dtype=np.float64)
        _MATRIX_CACHE[key] = M
    rgb = apply_matrix_3x3(rgb, M)
    cctf = cs.cctf_encoding
    if cctf is None:
        return rgb
    if is_gpu_array(rgb):
        if cctf is eotf_inverse_sRGB:
            from spektrafilm.gpu import kernels as G
            return G.encode_srgb(rgb)
        import cupy as cp
        with domain_range_scale("ignore"):
            return cp.asarray(cctf(cp.asnumpy(rgb)))
    if cctf is eotf_inverse_sRGB:
        data = as_image(rgb)
        flat = data.ravel()
        out = np.empty_like(flat)
        _srgb_encode_kernel(flat, out)
        return out.reshape(data.shape)
    with domain_range_scale("ignore"):
        return cctf(rgb)


def decode_rgb_cctf(rgb: np.ndarray, color_space: str) -> np.ndarray:
    """Undo ``color_space``'s transfer function, on whichever device ``rgb``
    lives. On the CPU this is colour's own decoding. colour cannot take a GPU
    array, so there the sRGB curve (sRGB, Display P3) runs in a kernel and any
    other curve makes a round trip through host memory.
    """
    cctf = colour.RGB_COLOURSPACES[color_space].cctf_decoding
    if cctf is None:
        return rgb
    if is_gpu_array(rgb):
        if cctf is eotf_sRGB:
            from spektrafilm.gpu import kernels as G
            return G.decode_srgb(rgb)
        import cupy as cp
        with domain_range_scale("ignore"):
            return cp.asarray(cctf(cp.asnumpy(rgb)), dtype=rgb.dtype)
    with domain_range_scale("ignore"):
        return cctf(rgb)


@njit(parallel=True, cache=True)
def _srgb_decode_kernel(data, out):
    # colour.models.eotf_sRGB: linear below eotf_inverse_sRGB(0.0031308).
    n = data.shape[0]
    threshold = 0.0031308 * 12.92
    for i in prange(n):
        V = np.float64(data[i])
        if V <= threshold:
            out[i] = V / 12.92
        else:
            out[i] = ((V + 0.055) / 1.055) ** 2.4


def _rgb_colourspace(name: str):
    # colour.RGB_to_RGB reports an unknown colourspace as a ValueError.
    try:
        return colour.RGB_COLOURSPACES[name]
    except KeyError as exc:
        raise ValueError(f'"{name}" is not a known RGB colourspace') from exc


def rgb_to_rgb(
    rgb: np.ndarray,
    input_color_space: str,
    output_color_space: str,
    *,
    apply_cctf_decoding: bool = False,
    apply_cctf_encoding: bool = False,
) -> np.ndarray:
    """Equivalent of colour.RGB_to_RGB(rgb, input_color_space,
    output_color_space, apply_cctf_decoding=..., apply_cctf_encoding=...)
    for an (..., 3) CPU array. Returns float64 like colour does.

    The composed matrix comes from colour, so the result matches it to
    rounding. The sRGB transfer functions run in fused parallel kernels;
    any other transfer function falls back to colour's implementation.
    """
    cs_in = _rgb_colourspace(input_color_space)
    cs_out = _rgb_colourspace(output_color_space)
    data = np.ascontiguousarray(rgb)
    shape = data.shape

    decoding = cs_in.cctf_decoding if apply_cctf_decoding else None
    if decoding is eotf_sRGB:
        out = np.empty(data.size, dtype=np.float64)
        _srgb_decode_kernel(data.ravel(), out)
        data = out.reshape(shape)
    elif decoding is not None:
        with domain_range_scale("ignore"):
            data = decoding(data)
    data = np.ascontiguousarray(data, dtype=np.float64)

    key = ("rgb_to_rgb", input_color_space, output_color_space)
    M = _MATRIX_CACHE.get(key)
    if M is None:
        M = np.ascontiguousarray(colour.matrix_RGB_to_RGB(cs_in, cs_out), dtype=np.float64)
        _MATRIX_CACHE[key] = M
    data = apply_matrix_3x3(data, M)

    encoding = cs_out.cctf_encoding if apply_cctf_encoding else None
    if encoding is eotf_inverse_sRGB:
        flat = data.ravel()
        out = np.empty_like(flat)
        _srgb_encode_kernel(flat, out)
        data = out.reshape(shape)
    elif encoding is not None:
        with domain_range_scale("ignore"):
            data = encoding(data)
    return data


def warmup_fast_color():
    rgb = np.random.rand(8, 8, 3)
    M = np.eye(3)
    apply_matrix_3x3(rgb, M)
    rgb_to_tc_b_matrix(rgb, M)
    encode_rgb_cctf(rgb, "sRGB")
    rgb_to_rgb(rgb.astype(np.float32), "sRGB", "sRGB", apply_cctf_decoding=True, apply_cctf_encoding=True)
