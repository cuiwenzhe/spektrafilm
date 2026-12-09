"""Image buffer dtype helpers.

The pipeline stores full-size image buffers either as float64 (default) or
float32 (``settings.compute_dtype = "float32"``). The CPU kernels keep their
arithmetic in float64 and only round when storing, so float32 costs one
24-bit rounding per stage boundary while halving memory traffic. The CUDA
kernels calculate in the precision of the buffer instead (see
``spektrafilm.gpu.kernels``): double precision is several times slower than
single on most GPUs.
"""
from __future__ import annotations

import numpy as np

_FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))


def image_dtype(x) -> np.dtype:
    """float32 if ``x`` is float32, else float64."""
    dt = getattr(x, "dtype", None)
    if dt is not None and np.dtype(dt) == np.float32:
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def as_image(x) -> np.ndarray:
    """C-contiguous float array preserving float32, promoting anything else to float64.
    CuPy arrays stay on the device."""
    if is_gpu_array(x):
        import cupy as cp
        return cp.ascontiguousarray(x, dtype=image_dtype(x))
    return np.ascontiguousarray(x, dtype=image_dtype(x))


def is_gpu_array(x) -> bool:
    mod = type(x).__module__
    return mod is not None and mod.startswith("cupy")


def like(small, ref):
    """Move a small host array to the device of ``ref`` when ``ref`` is a CuPy array."""
    if is_gpu_array(ref):
        import cupy as cp
        return cp.asarray(small)
    return small


def resolve_compute_dtype(name) -> np.dtype:
    if name is None:
        return np.dtype(np.float64)
    dt = np.dtype(name)
    if dt not in _FLOAT_DTYPES:
        raise ValueError(f"compute_dtype must be float32 or float64, got {name!r}")
    return dt
