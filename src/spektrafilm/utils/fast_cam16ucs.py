"""Numba implementation of the CAM16-UCS output gamut compression.

This is a per-pixel re-implementation of the math that
``spektrafilm.utils.gamut_compression.compress_rgb_cam16ucs_chroma``
performs through colour-science (``XYZ_to_CAM16UCS`` /
``CAM16UCS_to_XYZ`` with the Li et al. 2017 CAM16 model and the
Luo et al. 2006 "UCS" coefficients). The formulas follow colour-science
step by step, including its safe-division semantics ("ignore zero
conversion": a division whose result is not finite yields 0) and its
sign-preserving power ``spow``. The reference numpy path stays in
``gamut_compression.py`` and the test-suite pins this kernel against it.

Viewing-condition scalars (degree of adaptation, F_L, N_bb, z, A_w, ...)
depend only on the output whitepoint and the fixed viewing conditions,
so they are computed once in numpy by :func:`cam16_viewing_parameters`
and passed into the kernel as plain floats.
"""

from __future__ import annotations

import math

import numpy as np

from spektrafilm.utils.dtypes import as_image, is_gpu_array
from numba import njit, prange

# CAT16 matrix (colour.adaptation.CAT_CAT16) and its inverse.
_MATRIX_16 = np.array(
    [
        [0.401288, 0.650173, -0.051461],
        [-0.250268, 1.204414, 0.045854],
        [-0.002079, 0.048952, 0.953127],
    ],
    dtype=np.float64,
)
_MATRIX_INVERSE_16 = np.linalg.inv(_MATRIX_16)

# Luo et al. (2006) CAM02-UCS coefficients, reused by CAM16-UCS.
_UCS_C1 = 0.007
_UCS_C2 = 0.0228

# "Average" surround induction factors (F, c, N_c).
_SURROUND_F = 1.0
_SURROUND_C = 0.69
_SURROUND_N_C = 1.0

_EPSILON = float(np.finfo(np.double).eps)


def cam16_viewing_parameters(xyz_w: np.ndarray, L_A: float, Y_b: float) -> np.ndarray:
    """Scalars shared by every pixel for a given whitepoint and viewing
    conditions, packed as a float64 vector:

    ``[D_R, D_G, D_B, F_L, N_bb, N_cb, z, n, c, N_c, A_w]``

    ``xyz_w`` is the whitepoint at ``Y = 1`` (domain-1 convention, as
    passed to ``colour.XYZ_to_CAM16UCS`` in the reference path); it is
    scaled to 100 here like colour-science does internally.
    """
    xyz_w = np.asarray(xyz_w, dtype=np.float64) * 100.0
    Y_w = xyz_w[1]
    RGB_w = _MATRIX_16 @ xyz_w

    D = _SURROUND_F * (1.0 - (1.0 / 3.6) * np.exp((-L_A - 42.0) / 92.0))
    D = float(np.clip(D, 0.0, 1.0))

    n = Y_b / Y_w
    k = 1.0 / (5.0 * L_A + 1.0)
    k4 = k ** 4
    F_L = 0.2 * k4 * (5.0 * L_A) + 0.1 * (1.0 - k4) ** 2 * (5.0 * L_A) ** (1.0 / 3.0)
    N_bb = N_cb = 0.725 * (1.0 / n) ** 0.2
    z = 1.48 + np.sqrt(n)

    D_RGB = D * Y_w / RGB_w + 1.0 - D
    RGB_wc = D_RGB * RGB_w
    F_L_RGB = (F_L * np.abs(RGB_wc) / 100.0) ** 0.42
    RGB_aw = (400.0 * np.sign(RGB_wc) * F_L_RGB) / (27.13 + F_L_RGB) + 0.1
    A_w = (2.0 * RGB_aw[0] + RGB_aw[1] + RGB_aw[2] / 20.0 - 0.305) * N_bb

    return np.array(
        [D_RGB[0], D_RGB[1], D_RGB[2], F_L, N_bb, N_cb, z, n,
         _SURROUND_C, _SURROUND_N_C, A_w],
        dtype=np.float64,
    )


def _make_cam16ucs_compress_pixel(f):
    """Build the per-pixel CAM16-UCS compression for the float type ``f``.

    The CPU kernel uses the float64 build; the CUDA kernels use the build
    matching the image buffer, since most GPUs are several times slower in
    double precision. Every constant goes through ``f``: a bare Python float
    would promote the expression it appears in to float64.
    """
    ucs_c1 = f(_UCS_C1)
    ucs_c2 = f(_UCS_C2)
    epsilon = f(_EPSILON)

    @njit(inline="always", cache=True)
    def _spow(a, p):
        # colour.algebra.spow: sign-preserving power.
        if a > f(0.0):
            return a ** p
        if a < f(0.0):
            return -((-a) ** p)
        return f(0.0)

    @njit(inline="always", cache=True)
    def _sdiv(a, b):
        # colour.algebra.sdiv in "Ignore Zero Conversion" mode: non-finite
        # results (0/0, x/0) become 0.
        if b == f(0.0):
            return f(0.0)
        c = a / b
        if not math.isfinite(c):
            return f(0.0)
        return c

    @njit(inline="always", cache=True)
    def _reinhard_knee(d, threshold, limit, power):
        # Identity below threshold, smooth asymptote at limit above it.
        if d > threshold:
            scale = limit - threshold
            x = (d - threshold) / scale
            y = x / (f(1.0) + x ** power) ** (f(1.0) / power)
            return threshold + scale * y
        return d

    @njit(inline="always", cache=True)
    def _c_max_bilinear(L, h, L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, table):
        # Mirrors gamut_compression._c_max_lookup.
        if L < L_grid0:
            L = L_grid0
        elif L > L_grid1:
            L = L_grid1
        h_idx = (h - h_grid0) / h_step
        h_floor = math.floor(h_idx)
        h_lo = int(h_floor) % n_h
        h_hi = (h_lo + 1) % n_h
        h_frac = h_idx - h_floor

        L_idx = (L - L_grid0) / (L_grid1 - L_grid0) * f(n_L - 1)
        L_lo = int(math.floor(L_idx))
        if L_lo < 0:
            L_lo = 0
        elif L_lo > n_L - 2:
            L_lo = n_L - 2
        L_hi = L_lo + 1
        L_frac = L_idx - f(L_lo)

        v00 = table[L_lo, h_lo]
        v01 = table[L_lo, h_hi]
        v10 = table[L_hi, h_lo]
        v11 = table[L_hi, h_hi]
        return (
            v00 * (f(1.0) - L_frac) * (f(1.0) - h_frac)
            + v01 * (f(1.0) - L_frac) * h_frac
            + v10 * L_frac * (f(1.0) - h_frac)
            + v11 * L_frac * h_frac
        )

    @njit(inline="always", cache=True, error_model="numpy")
    def _cam16ucs_compress_pixel(
        r, g, b_,
        m_rgb_to_xyz, m_xyz_to_rgb, m16, m16_inv,
        vp,
        Jp_white, light_on, light_t, light_l, light_p,
        knee_t, knee_l, knee_p,
        L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, c_max_table,
    ):
        """CAM16-UCS gamut compression of one linear RGB pixel. Shared by the
        CPU (prange) and CUDA kernels; returns the compressed (r, g, b).
        Arrays and scalars must already be of type ``f``."""
        D_R = vp[0]
        D_G = vp[1]
        D_B = vp[2]
        F_L = vp[3]
        N_bb = vp[4]
        N_cb = vp[5]
        z = vp[6]
        n = vp[7]
        c = vp[8]
        N_c = vp[9]
        A_w = vp[10]

        cz = c * z
        inv_cz = f(1.0) / cz
        chroma_scale = _spow(f(1.64) - f(0.29) ** n, f(0.73))
        F_L_quarter = F_L ** f(0.25)
        k_t = f(50000.0 / 13.0) * N_c * N_cb
        deg = f(180.0 / math.pi)
        rad = f(math.pi / 180.0)
        inv_c2 = f(1.0) / ucs_c2

        # RGB -> XYZ (domain 100).
        X = (m_rgb_to_xyz[0, 0] * r + m_rgb_to_xyz[0, 1] * g + m_rgb_to_xyz[0, 2] * b_) * f(100.0)
        Y = (m_rgb_to_xyz[1, 0] * r + m_rgb_to_xyz[1, 1] * g + m_rgb_to_xyz[1, 2] * b_) * f(100.0)
        Z = (m_rgb_to_xyz[2, 0] * r + m_rgb_to_xyz[2, 1] * g + m_rgb_to_xyz[2, 2] * b_) * f(100.0)

        # ---- CAM16 forward ----
        R = m16[0, 0] * X + m16[0, 1] * Y + m16[0, 2] * Z
        G = m16[1, 0] * X + m16[1, 1] * Y + m16[1, 2] * Z
        B = m16[2, 0] * X + m16[2, 1] * Y + m16[2, 2] * Z

        Rc = D_R * R
        Gc = D_G * G
        Bc = D_B * B

        fR = (F_L * abs(Rc) / f(100.0)) ** f(0.42)
        fG = (F_L * abs(Gc) / f(100.0)) ** f(0.42)
        fB = (F_L * abs(Bc) / f(100.0)) ** f(0.42)
        sR = f(1.0) if Rc > f(0.0) else (f(-1.0) if Rc < f(0.0) else f(0.0))
        sG = f(1.0) if Gc > f(0.0) else (f(-1.0) if Gc < f(0.0) else f(0.0))
        sB = f(1.0) if Bc > f(0.0) else (f(-1.0) if Bc < f(0.0) else f(0.0))
        Ra = (f(400.0) * sR * fR) / (f(27.13) + fR) + f(0.1)
        Ga = (f(400.0) * sG * fG) / (f(27.13) + fG) + f(0.1)
        Ba = (f(400.0) * sB * fB) / (f(27.13) + fB) + f(0.1)

        a = Ra - f(12.0) * Ga / f(11.0) + Ba / f(11.0)
        bb = (Ra + Ga - f(2.0) * Ba) / f(9.0)

        h = (math.atan2(bb, a) * deg) % f(360.0)
        e_t = f(0.25) * (math.cos(f(2.0) + h * rad) + f(3.8))

        A = (f(2.0) * Ra + Ga + Ba / f(20.0) - f(0.305)) * N_bb
        J = f(100.0) * _spow(_sdiv(A, A_w), cz)

        t = k_t * _sdiv(e_t * math.sqrt(a * a + bb * bb), Ra + Ga + f(21.0) * Ba / f(20.0))
        C = _spow(t, f(0.9)) * _spow(J / f(100.0), f(0.5)) * chroma_scale
        M = C * F_L_quarter

        # ---- CAM16 -> UCS (Luo 2006 coefficients) ----
        Jp = ((f(1.0) + f(100.0) * ucs_c1) * J) / (f(1.0) + ucs_c1 * J)
        Mp = inv_c2 * math.log1p(ucs_c2 * M)
        hr = h * rad
        ap = Mp * math.cos(hr)
        bp = Mp * math.sin(hr)

        # ---- lightness roll-off ----
        if light_on:
            L_norm = Jp / Jp_white
            Jp = _reinhard_knee(L_norm, light_t, light_l, light_p) * Jp_white

        # ---- chroma knee against C_max(Jp, hp) ----
        Cp = math.hypot(ap, bp)
        hp = math.atan2(bp, ap)
        Cp_max = _c_max_bilinear(Jp, hp, L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, c_max_table)
        if Cp_max < f(1e-9):
            Cp_max = f(1e-9)
        d_norm = Cp / Cp_max
        Cp_new = _reinhard_knee(d_norm, knee_t, knee_l, knee_p) * Cp_max
        ap_new = Cp_new * math.cos(hp)
        bp_new = Cp_new * math.sin(hp)

        # ---- UCS -> CAM16 ----
        J2 = -Jp / (ucs_c1 * Jp - f(1.0) - f(100.0) * ucs_c1)
        Mp2 = math.hypot(ap_new, bp_new)
        h2 = (math.atan2(bp_new, ap_new) * deg) % f(360.0)
        M2 = math.expm1(Mp2 * ucs_c2) / ucs_c2

        # ---- CAM16 inverse (from J, M, h) ----
        C2 = M2 / F_L_quarter
        J_prime = J2 if J2 > epsilon else epsilon
        t2 = _spow(C2 / (math.sqrt(J_prime / f(100.0)) * chroma_scale), f(1.0 / 0.9))
        e_t2 = f(0.25) * (math.cos(f(2.0) + h2 * rad) + f(3.8))
        A2 = A_w * _spow(J2 / f(100.0), inv_cz)

        P_1 = _sdiv(k_t * e_t2, t2)
        P_2 = A2 / N_bb + f(0.305)
        P_3 = f(21.0 / 20.0)

        hr2 = h2 * rad
        sin_hr = math.sin(hr2)
        cos_hr = math.cos(hr2)
        cos_hr_sin_hr = _sdiv(cos_hr, sin_hr)
        sin_hr_cos_hr = _sdiv(sin_hr, cos_hr)
        P_4 = _sdiv(P_1, sin_hr)
        P_5 = _sdiv(P_1, cos_hr)
        n_ = P_2 * (f(2.0) + P_3) * f(460.0 / 1403.0)

        if abs(sin_hr) >= abs(cos_hr):
            b2 = n_ / (
                P_4
                + (f(2.0) + P_3) * f(220.0 / 1403.0) * cos_hr_sin_hr
                - f(27.0 / 1403.0)
                + P_3 * f(6300.0 / 1403.0)
            )
            a2 = b2 * cos_hr_sin_hr
        else:
            a2 = n_ / (
                P_5
                + (f(2.0) + P_3) * f(220.0 / 1403.0)
                - (f(27.0 / 1403.0) - P_3 * f(6300.0 / 1403.0)) * sin_hr_cos_hr
            )
            b2 = a2 * sin_hr_cos_hr
        if t2 == f(0.0):
            a2 = f(0.0)
            b2 = f(0.0)

        Ra2 = (f(460.0) * P_2 + f(451.0) * a2 + f(288.0) * b2) / f(1403.0)
        Ga2 = (f(460.0) * P_2 - f(891.0) * a2 - f(261.0) * b2) / f(1403.0)
        Ba2 = (f(460.0) * P_2 - f(220.0) * a2 - f(6300.0) * b2) / f(1403.0)

        dR = Ra2 - f(0.1)
        dG = Ga2 - f(0.1)
        dB = Ba2 - f(0.1)
        sR2 = f(1.0) if dR > f(0.0) else (f(-1.0) if dR < f(0.0) else f(0.0))
        sG2 = f(1.0) if dG > f(0.0) else (f(-1.0) if dG < f(0.0) else f(0.0))
        sB2 = f(1.0) if dB > f(0.0) else (f(-1.0) if dB < f(0.0) else f(0.0))
        Rc2 = sR2 * f(100.0) / F_L * _spow((f(27.13) * abs(dR)) / (f(400.0) - abs(dR)), f(1.0 / 0.42))
        Gc2 = sG2 * f(100.0) / F_L * _spow((f(27.13) * abs(dG)) / (f(400.0) - abs(dG)), f(1.0 / 0.42))
        Bc2 = sB2 * f(100.0) / F_L * _spow((f(27.13) * abs(dB)) / (f(400.0) - abs(dB)), f(1.0 / 0.42))

        R2 = Rc2 / D_R
        G2 = Gc2 / D_G
        B2 = Bc2 / D_B

        X2 = (m16_inv[0, 0] * R2 + m16_inv[0, 1] * G2 + m16_inv[0, 2] * B2) / f(100.0)
        Y2 = (m16_inv[1, 0] * R2 + m16_inv[1, 1] * G2 + m16_inv[1, 2] * B2) / f(100.0)
        Z2 = (m16_inv[2, 0] * R2 + m16_inv[2, 1] * G2 + m16_inv[2, 2] * B2) / f(100.0)

        o0 = m_xyz_to_rgb[0, 0] * X2 + m_xyz_to_rgb[0, 1] * Y2 + m_xyz_to_rgb[0, 2] * Z2
        o1 = m_xyz_to_rgb[1, 0] * X2 + m_xyz_to_rgb[1, 1] * Y2 + m_xyz_to_rgb[1, 2] * Z2
        o2 = m_xyz_to_rgb[2, 0] * X2 + m_xyz_to_rgb[2, 1] * Y2 + m_xyz_to_rgb[2, 2] * Z2
        return o0, o1, o2

    return _cam16ucs_compress_pixel


_cam16ucs_compress_pixel = _make_cam16ucs_compress_pixel(np.float64)
# The CUDA backend picks the build matching its buffers.
_cam16ucs_compress_pixel_float32 = _make_cam16ucs_compress_pixel(np.float32)


@njit(parallel=True, cache=True, error_model="numpy")
def _compress_cam16ucs_kernel(
    rgb, out,
    m_rgb_to_xyz, m_xyz_to_rgb, m16, m16_inv,
    vp,
    Jp_white, light_on, light_t, light_l, light_p,
    knee_t, knee_l, knee_p,
    L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, c_max_table,
):
    n_px = rgb.shape[0]
    for i in prange(n_px):
        o0, o1, o2 = _cam16ucs_compress_pixel(
            np.float64(rgb[i, 0]), np.float64(rgb[i, 1]), np.float64(rgb[i, 2]),
            m_rgb_to_xyz, m_xyz_to_rgb, m16, m16_inv, vp,
            Jp_white, light_on, light_t, light_l, light_p,
            knee_t, knee_l, knee_p,
            L_grid0, L_grid1, n_L, h_grid0, h_step, n_h, c_max_table,
        )
        out[i, 0] = o0
        out[i, 1] = o1
        out[i, 2] = o2


def compress_rgb_cam16ucs_fast(
    rgb: np.ndarray,
    *,
    matrix_rgb_to_xyz: np.ndarray,
    matrix_xyz_to_rgb: np.ndarray,
    viewing_parameters: np.ndarray,
    Jp_white: float,
    lightness_compression: tuple[float, float, float] | None,
    knee: tuple[float, float, float],
    c_max_table: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Run the CAM16-UCS chroma (and optional lightness) compression on
    an ``(..., 3)`` linear RGB array. Returns a new float64 array of the
    same shape.
    """
    if is_gpu_array(rgb):
        from spektrafilm.gpu import kernels as G
        return G.compress_cam16ucs(
            rgb, matrix_rgb_to_xyz=matrix_rgb_to_xyz, matrix_xyz_to_rgb=matrix_xyz_to_rgb,
            viewing_parameters=viewing_parameters, Jp_white=Jp_white,
            lightness_compression=lightness_compression, knee=knee, c_max_table=c_max_table)
    rgb = as_image(rgb)
    shape = rgb.shape
    flat = rgb.reshape(-1, 3)
    out = np.empty_like(flat)

    L_grid, h_grid, table = c_max_table
    if lightness_compression is None:
        light_on = False
        light_t, light_l, light_p = 0.0, 1.0, 1.0
    else:
        light_on = True
        light_t, light_l, light_p = (float(v) for v in lightness_compression)
    knee_t, knee_l, knee_p = (float(v) for v in knee)

    _compress_cam16ucs_kernel(
        flat, out,
        np.ascontiguousarray(matrix_rgb_to_xyz, dtype=np.float64),
        np.ascontiguousarray(matrix_xyz_to_rgb, dtype=np.float64),
        _MATRIX_16, _MATRIX_INVERSE_16,
        np.ascontiguousarray(viewing_parameters, dtype=np.float64),
        float(Jp_white), light_on, light_t, light_l, light_p,
        knee_t, knee_l, knee_p,
        float(L_grid[0]), float(L_grid[-1]), int(len(L_grid)),
        float(h_grid[0]), float(h_grid[1] - h_grid[0]), int(len(h_grid)),
        np.ascontiguousarray(table, dtype=np.float64),
    )
    return out.reshape(shape)


def warmup_fast_cam16ucs() -> None:
    """Trigger JIT compilation of the kernel on a tiny input."""
    rgb = np.array([[[0.2, 0.3, 0.4], [1.2, -0.1, 0.5]]], dtype=np.float64)
    eye = np.eye(3)
    vp = cam16_viewing_parameters(np.array([0.95047, 1.0, 1.08883]), 64.0, 20.0)
    L_grid = np.linspace(1.0, 110.0, 8)
    h_grid = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    table = np.full((8, 8), 50.0)
    compress_rgb_cam16ucs_fast(
        rgb,
        matrix_rgb_to_xyz=eye, matrix_xyz_to_rgb=eye,
        viewing_parameters=vp, Jp_white=100.0,
        lightness_compression=(0.7, 1.0, 2.2), knee=(0.0, 1.0, 6.0),
        c_max_table=(L_grid, h_grid, table),
    )
