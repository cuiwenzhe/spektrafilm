import numpy as np
from numba import njit, prange

from spektrafilm.utils.dtypes import as_image, image_dtype, is_gpu_array

from spektrafilm.utils.fast_stats import fast_lognormal_const
from spektrafilm.utils.fast_gaussian_filter import fast_gaussian_filter


@njit(parallel=True, cache=True)
def _add_outer_kernel(xyz, field, vec, out):
    n, m, c = xyz.shape
    for i in prange(n):
        for j in range(m):
            g = field[i, j]
            for k in range(c):
                out[i, j, k] = np.float64(xyz[i, j, k]) + g * vec[k]


def add_glare(xyz: np.ndarray, illuminant_xyz: np.ndarray, glare) -> np.ndarray:
    if glare is not None and glare.active and glare.percent > 0:
        glare_amount = compute_random_glare_amount(
            glare.percent,
            glare.roughness,
            glare.blur,
            xyz.shape[:2],
            like=xyz,
        )
        # xyz + glare_amount[:, :, None] * illuminant_xyz, one pass
        if is_gpu_array(xyz):
            from spektrafilm.gpu import kernels as G
            return G.add_outer(xyz, glare_amount, np.asarray(illuminant_xyz, dtype=np.float64))
        xyz = as_image(xyz)
        out = np.empty_like(xyz)
        _add_outer_kernel(xyz, np.ascontiguousarray(glare_amount),
                          np.ascontiguousarray(illuminant_xyz, dtype=np.float64).reshape(-1), out)
        return out
    return xyz

def compute_random_glare_amount(amount, roughness, blur, shape, like=None):
    if like is not None and is_gpu_array(like):
        from spektrafilm.gpu import kernels as G
        # in the precision of the image it is added to, like the other GPU buffers
        random_glare = G.lognormal_const(shape, amount, roughness * amount, dtype=image_dtype(like))
    else:
        random_glare = fast_lognormal_const(shape, amount, roughness * amount)
    random_glare = fast_gaussian_filter(random_glare, blur, overwrite=True)
    random_glare /= 100
    return random_glare


def warmup_glare():
    _add_outer_kernel(np.ones((2, 2, 3)), np.ones((2, 2)), np.ones(3), np.empty((2, 2, 3)))
