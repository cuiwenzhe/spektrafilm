"""Optional CUDA backend (CuPy + numba-cuda).

Nothing here is imported unless ``settings.device == "cuda"`` or a CuPy
array reaches one of the dispatching wrappers in ``spektrafilm.utils``.
"""
from __future__ import annotations

import numpy as np

# numba-cuda 0.30 still references np.row_stack, removed in numpy 2.4.
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack  # type: ignore[attr-defined]

try:
    import cupy as cp  # noqa: F401
    _CUPY_OK = True
except Exception:  # pragma: no cover - cupy missing
    cp = None
    _CUPY_OK = False


def available() -> bool:
    if not _CUPY_OK:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def is_gpu_array(x) -> bool:
    return _CUPY_OK and isinstance(x, cp.ndarray)
