import numpy as np
from numba import njit, prange

from spektrafilm.utils.dtypes import is_gpu_array


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

@njit(cache=True)
def _gaussian_kernel_1d(sigma, truncate):
    radius = int(truncate * sigma + 0.5)
    size = 2 * radius + 1
    kernel = np.empty(size, dtype=np.float64)
    total = 0.0
    for i in range(size):
        x = i - radius
        val = np.exp(-0.5 * (x / sigma) ** 2)
        kernel[i] = val
        total += val
    for i in range(size):
        kernel[i] /= total
    return kernel, radius


@njit(inline='always', cache=True)
def _reflect(i, n):
    # scipy.ndimage mode='reflect': (d c b a | a b c d | d c b a).
    if 0 <= i < n:
        return i
    if -n <= i < 0:
        return -i - 1
    if n <= i < 2 * n:
        return 2 * n - 1 - i
    period = 2 * n
    i = i % period
    if i < 0:
        i += period
    if i >= n:
        i = period - 1 - i
    return i


# ---------------------------------------------------------------------------
# Kernels operate on (n, m, C) C-contiguous arrays and process the channel
# range [c0, c1) with one sigma. Channels sharing a sigma are filtered in a
# single sweep with a contiguous inner loop over c; channels with their own
# sigma are processed one at a time, reading the strided channel in place.
# Either way no per-channel copy of the input or output is made.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Small-sigma path: fused strip-based separable FIR
#
# Strip-fused vertical+horizontal convolution. Each parallel task processes
# a horizontal strip and keeps its intermediate in a per-strip buffer that
# fits in L2, so the input image is read once and the output written once
# per strip — about half the memory traffic of the unfused two-pass version.
# ---------------------------------------------------------------------------

_STRIP_H = 16


@njit(parallel=True, cache=True, fastmath=True)
def _fir_fused(image, output, c0, c1, kernel, radius):
    n, m, _ = image.shape
    nc = c1 - c0
    strip_h = _STRIP_H
    n_strips = (n + strip_h - 1) // strip_h
    for s in prange(n_strips):
        i0 = s * strip_h
        i1 = min(i0 + strip_h, n)
        sn = i1 - i0
        tmp = np.zeros((sn, m, nc), dtype=np.float64)
        # Vertical pass: accumulate image rows weighted by the kernel into tmp.
        for k in range(-radius, radius + 1):
            kw = kernel[k + radius]
            for li in range(sn):
                ii = _reflect(i0 + li + k, n)
                for j in range(m):
                    for c in range(nc):
                        tmp[li, j, c] += image[ii, j, c0 + c] * kw
        # Horizontal pass: split into reflected edges + reflect-free interior.
        if 2 * radius >= m:
            for li in range(sn):
                i = i0 + li
                for j in range(m):
                    for c in range(nc):
                        sval = 0.0
                        for k in range(-radius, radius + 1):
                            jj = _reflect(j + k, m)
                            sval += tmp[li, jj, c] * kernel[k + radius]
                        output[i, j, c0 + c] = sval
        else:
            for li in range(sn):
                i = i0 + li
                for j in range(radius):
                    for c in range(nc):
                        sval = 0.0
                        for k in range(-radius, radius + 1):
                            jj = _reflect(j + k, m)
                            sval += tmp[li, jj, c] * kernel[k + radius]
                        output[i, j, c0 + c] = sval
                for j in range(radius, m - radius):
                    for c in range(nc):
                        sval = 0.0
                        for k in range(-radius, radius + 1):
                            sval += tmp[li, j + k, c] * kernel[k + radius]
                        output[i, j, c0 + c] = sval
                for j in range(m - radius, m):
                    for c in range(nc):
                        sval = 0.0
                        for k in range(-radius, radius + 1):
                            jj = _reflect(j + k, m)
                            sval += tmp[li, jj, c] * kernel[k + radius]
                        output[i, j, c0 + c] = sval


@njit(parallel=True, cache=True)
def _copy_channels(image, output, c0, c1):
    n, m, _ = image.shape
    for i in prange(n):
        for j in range(m):
            for c in range(c0, c1):
                output[i, j, c] = image[i, j, c]


def _filter_small(image, output, c0, c1, sigma, truncate):
    if sigma <= 0.0:
        _copy_channels(image, output, c0, c1)
        return
    kernel, radius = _gaussian_kernel_1d(float(sigma), float(truncate))
    _fir_fused(image, output, c0, c1, kernel, radius)


# ---------------------------------------------------------------------------
# Large-sigma path: Young & van Vliet 2002 IIR Gaussian
#
# Recursive 3rd-order IIR with forward + backward sweep. Cost is O(1) per
# pixel regardless of sigma — for sigma=20 this replaces a 121-tap FIR
# with ~10 multiply-adds per pixel. Edge handling is sample-replication;
# max error vs the analytic Gaussian is around 1e-3.
# ---------------------------------------------------------------------------

def _yvv_coeffs(sigma):
    if sigma >= 2.5:
        q = 0.98711 * sigma - 0.96330
    else:
        q = 3.97156 - 4.14554 * np.sqrt(1.0 - 0.26891 * sigma)
    q2 = q * q
    q3 = q2 * q
    b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3
    b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3
    b2 = -(1.4281 * q2 + 1.26661 * q3)
    b3 = 0.422205 * q3
    B = 1.0 - (b1 + b2 + b3) / b0
    return B, b1 / b0, b2 / b0, b3 / b0


@njit(parallel=True, cache=True, fastmath=True)
def _iir_horizontal(image, output, c0, c1, B, B1, B2, B3):
    n, m, _ = image.shape
    nc = c1 - c0
    for i in prange(n):
        w1 = np.empty(nc, dtype=np.float64)
        w2 = np.empty(nc, dtype=np.float64)
        w3 = np.empty(nc, dtype=np.float64)
        for c in range(nc):
            x0 = image[i, 0, c0 + c]
            w1[c] = x0
            w2[c] = x0
            w3[c] = x0
        for j in range(m):
            for c in range(nc):
                w = B * image[i, j, c0 + c] + B1 * w1[c] + B2 * w2[c] + B3 * w3[c]
                output[i, j, c0 + c] = w
                w3[c] = w2[c]
                w2[c] = w1[c]
                w1[c] = w
        for c in range(nc):
            xn = output[i, m - 1, c0 + c]
            w1[c] = xn
            w2[c] = xn
            w3[c] = xn
        for j in range(m - 1, -1, -1):
            for c in range(nc):
                y = B * output[i, j, c0 + c] + B1 * w1[c] + B2 * w2[c] + B3 * w3[c]
                output[i, j, c0 + c] = y
                w3[c] = w2[c]
                w2[c] = w1[c]
                w1[c] = y


_IIR_COL_CHUNK = 32


@njit(parallel=True, cache=True, fastmath=True)
def _iir_vertical(image, output, c0, c1, B, B1, B2, B3):
    # Process columns in chunks: state vectors carry the per-column
    # recurrence while the inner k-loop iterates contiguously across the
    # chunk so reads/writes touch adjacent memory each row.
    n, m, _ = image.shape
    nc = c1 - c0
    chunk = _IIR_COL_CHUNK
    n_chunks = (m + chunk - 1) // chunk
    for ch in prange(n_chunks):
        j0 = ch * chunk
        j1 = min(j0 + chunk, m)
        cs = j1 - j0
        s1 = np.empty((cs, nc), dtype=np.float64)
        s2 = np.empty((cs, nc), dtype=np.float64)
        s3 = np.empty((cs, nc), dtype=np.float64)
        for k in range(cs):
            for c in range(nc):
                x0 = image[0, j0 + k, c0 + c]
                s1[k, c] = x0
                s2[k, c] = x0
                s3[k, c] = x0
        for i in range(n):
            for k in range(cs):
                for c in range(nc):
                    x = image[i, j0 + k, c0 + c]
                    w = B * x + B1 * s1[k, c] + B2 * s2[k, c] + B3 * s3[k, c]
                    output[i, j0 + k, c0 + c] = w
                    s3[k, c] = s2[k, c]
                    s2[k, c] = s1[k, c]
                    s1[k, c] = w
        for k in range(cs):
            for c in range(nc):
                xn = output[n - 1, j0 + k, c0 + c]
                s1[k, c] = xn
                s2[k, c] = xn
                s3[k, c] = xn
        for i in range(n - 1, -1, -1):
            for k in range(cs):
                for c in range(nc):
                    x = output[i, j0 + k, c0 + c]
                    y = B * x + B1 * s1[k, c] + B2 * s2[k, c] + B3 * s3[k, c]
                    output[i, j0 + k, c0 + c] = y
                    s3[k, c] = s2[k, c]
                    s2[k, c] = s1[k, c]
                    s1[k, c] = y


def _filter_large(image, output, c0, c1, sigma, truncate):
    if sigma <= 0.0:
        _copy_channels(image, output, c0, c1)
        return
    if sigma < 0.5:
        # IIR coefficients are unstable below 0.5 — fall back to direct FIR.
        _filter_small(image, output, c0, c1, sigma, 3.0)
        return
    B, B1, B2, B3 = _yvv_coeffs(float(sigma))
    tmp = np.empty_like(image)
    _iir_horizontal(image, tmp, c0, c1, B, B1, B2, B3)
    _iir_vertical(tmp, output, c0, c1, B, B1, B2, B3)


# ---------------------------------------------------------------------------
# Dispatch + public API
# ---------------------------------------------------------------------------

# At sigma ~3 the FIR (~38 ops/pixel) and IIR (~40 ops/pixel) cross over.
# Above this, IIR is asymptotically free w.r.t. sigma; below, FIR wins on
# its tighter inner loop.
SMALL_SIGMA_MAX = 3.0


def _filter_dispatch(image, output, c0, c1, sigma, truncate):
    s = float(sigma)
    if s >= SMALL_SIGMA_MAX:
        _filter_large(image, output, c0, c1, s, truncate)
    else:
        _filter_small(image, output, c0, c1, s, truncate)


def _apply_per_channel(image, sigma, truncate, filter_fn, overwrite=False):
    if is_gpu_array(image):
        from spektrafilm.gpu import kernels as G
        return G.gaussian_filter(image, sigma, truncate=truncate if truncate > 0 else 3.0, overwrite=overwrite)
    image = np.ascontiguousarray(image)
    if image.ndim == 2:
        image3 = image[:, :, None]
        output = np.empty_like(image3)
        filter_fn(image3, output, 0, 1, float(np.ravel(sigma)[0]), truncate)
        return output[:, :, 0]
    if image.ndim == 3:
        _, _, c = image.shape
        if np.ndim(sigma) == 0:
            sigmas = np.full(c, float(sigma), dtype=np.float64)
        else:
            sigmas = np.asarray(sigma, dtype=np.float64).ravel()
            if sigmas.shape[0] != c:
                raise ValueError(
                    "sigma length {} does not match channel count {}".format(
                        sigmas.shape[0], c
                    )
                )
        output = np.empty_like(image)
        # Group runs of channels that share a sigma into one sweep.
        c0 = 0
        while c0 < c:
            c1 = c0 + 1
            while c1 < c and sigmas[c1] == sigmas[c0]:
                c1 += 1
            filter_fn(image, output, c0, c1, float(sigmas[c0]), truncate)
            c0 = c1
        return output
    raise ValueError("Unsupported image dimension: {}".format(image.ndim))


def fast_gaussian_filter(image, sigma, truncate=3.0, overwrite=False):
    """Per-channel 2D Gaussian filter (mode='reflect').

    Auto-dispatches by sigma: small-sigma fused FIR for sigma < 3, recursive
    IIR (Young-van Vliet) for sigma >= 3. Pass truncate=4.0 for the
    SciPy-equivalent FIR kernel width on the small-sigma path.

    With overwrite=True the caller gives up `image`: the result may reuse its
    memory (the GPU backend does, saving a full-size buffer) and its contents
    are undefined afterwards.
    """
    return _apply_per_channel(image, sigma, truncate, _filter_dispatch, overwrite)


def fast_gaussian_filter_small(image, sigma, truncate=3.0):
    """Direct fused FIR — fastest path when sigma is bounded to ~a few pixels.

    Use for unsharp-mask radii or any blur with sigma roughly <= 3 px.
    Single fused tile pass: half the memory traffic of the unfused
    separable version. Quality matches a SciPy FIR Gaussian at the same
    truncate to within fastmath rounding.
    """
    return _apply_per_channel(image, sigma, truncate, _filter_small)


def fast_gaussian_filter_large(image, sigma):
    """IIR (Young-van Vliet) Gaussian — fastest path for large sigma.

    Use for halation-style blurs or any sigma >= ~3 px. Cost is O(1) per
    pixel regardless of sigma. Max error vs analytic Gaussian ~1e-3, with
    minor edge approximation from sample-replication boundary handling.
    """
    return _apply_per_channel(image, sigma, 0.0, _filter_large)



# ---------------------------------------------------------------------------
# In-place per-channel linear combination: out = a[c] * out + b[c] * x.
# Replaces chains of numpy temporaries (each a full read + write of a
# multi-megapixel array) in the halation / coupler / exponential-filter
# accumulations with a single fused pass.
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _axpby_kernel(out, x, a, b):
    n, m, c = out.shape
    for i in prange(n):
        for j in range(m):
            for k in range(c):
                out[i, j, k] = a[k] * out[i, j, k] + b[k] * x[i, j, k]


def _per_channel(value, c):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(c, arr[0], dtype=np.float64)
    if arr.size != c:
        raise ValueError("coefficient length {} does not match channel count {}".format(arr.size, c))
    return np.ascontiguousarray(arr)


def axpby_inplace(out, x, a, b):
    """out = a * out + b * x, per channel, in place. a and b are scalars or
    length-C sequences. out must be a C-contiguous float64 array; x may be
    the same array as out."""
    if is_gpu_array(out):
        from spektrafilm.gpu import kernels as G
        return G.axpby_inplace(out, x, a, b)
    if out.ndim == 2:
        out3 = out[:, :, None]
        x3 = np.ascontiguousarray(x)[:, :, None]
    else:
        out3 = out
        x3 = np.ascontiguousarray(x)
    c = out3.shape[2]
    _axpby_kernel(out3, x3, _per_channel(a, c), _per_channel(b, c))
    return out


# Gaussian-mixture approximations of a 2D isotropic exponential PSF
# exp(-r/lambda) / (2*pi*lambda**2). Each row is (a_k, sigma_k / lambda);
# amplitudes sum to 1 so total energy is preserved. Placeholder fits, to be
# refined with a least-squares fit against measured film MTFs.
_EXPONENTIAL_GAUSSIAN_FITS: dict[int, np.ndarray] = {
    2: np.array([
        [0.6235, 0.9401],
        [0.3765, 2.5177],
    ], dtype=np.float64),
    3: np.array([
        [0.1633, 0.5360],
        [0.6496, 1.5236],
        [0.1870, 2.7684],
    ], dtype=np.float64),
}


def fast_exponential_filter(image, decay_constant, *, n_gaussians=3, truncate=3.0):
    """Per-channel 2D exponential filter via a Gaussian-mixture surrogate.

    Approximates convolution with an isotropic 2D exponential PSF
    exp(-r / decay_constant) / (2*pi*decay_constant**2) by dispatching to a
    pre-fit sum of N separable Gaussians of fixed amplitude and sigma-to-
    decay ratio. The decay constant is scaled per channel just like the
    sigma in `fast_gaussian_filter`.

    n_gaussians selects the Gaussian-mixture fidelity: 2 is the fast path,
    3 gives a visibly smoother tail at the cost of one extra blur pass.
    """
    if n_gaussians not in _EXPONENTIAL_GAUSSIAN_FITS:
        raise ValueError(
            f"No hardcoded fit for n_gaussians={n_gaussians}; "
            f"available: {sorted(_EXPONENTIAL_GAUSSIAN_FITS)}"
        )
    fit = _EXPONENTIAL_GAUSSIAN_FITS[n_gaussians]
    decay_constant = np.asarray(decay_constant, dtype=np.float64)

    if is_gpu_array(image):
        return fast_blur_chain(
            image,
            [(0.0, exponential_filter_terms(decay_constant, n_gaussians=n_gaussians))],
            truncate=truncate,
        )

    result = None
    for amplitude, sigma_ratio in fit:
        sigma_k = sigma_ratio * decay_constant
        component = fast_gaussian_filter(image, sigma_k, truncate=truncate)
        if result is None:
            result = axpby_inplace(component, component, amplitude, 0.0)
        else:
            axpby_inplace(result, component, 1.0, amplitude)
    return result


def exponential_filter_terms(decay_constant, weight=1.0, *, n_gaussians=3):
    """The Gaussian mixture behind `fast_exponential_filter`, as blur-chain terms.

    Returns a list of (coefficient, sigma) pairs, the coefficients scaled by
    `weight`. `decay_constant` and `weight` are scalars or per-channel arrays.
    """
    if n_gaussians not in _EXPONENTIAL_GAUSSIAN_FITS:
        raise ValueError(
            f"No hardcoded fit for n_gaussians={n_gaussians}; "
            f"available: {sorted(_EXPONENTIAL_GAUSSIAN_FITS)}"
        )
    decay_constant = np.asarray(decay_constant, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    return [
        (weight * amplitude, sigma_ratio * decay_constant)
        for amplitude, sigma_ratio in _EXPONENTIAL_GAUSSIAN_FITS[n_gaussians]
    ]


def fast_blur_chain(image, stages, truncate=3.0):
    """Apply a chain of Gaussian-mixture stages to an (H, W) or (H, W, C) image.

    `stages` is a sequence of `(identity, terms)` and each stage computes

        y = identity * x + sum(coef * G(sigma) x for coef, sigma in terms)

    on the output of the previous one, where G is `fast_gaussian_filter` and
    identity, coef and sigma are scalars or per-channel sequences. A new array
    is returned; `image` is left untouched.

    On the GPU the chain is evaluated as a whole: every stage is linear, so the
    backend can apply all of them as a single transfer function between one
    FFT pair when that is cheaper than filtering Gaussian by Gaussian.
    """
    if is_gpu_array(image):
        from spektrafilm.gpu import kernels as G
        return G.blur_chain(image, stages, truncate=truncate if truncate > 0 else 3.0)
    x = np.ascontiguousarray(image)
    for identity, terms in stages:
        acc = None
        for coef, sigma in terms:
            component = fast_gaussian_filter(x, sigma, truncate=truncate)
            if acc is None:
                acc = axpby_inplace(component, x, coef, identity)
            else:
                axpby_inplace(acc, component, 1.0, coef)
        if acc is None:
            acc = axpby_inplace(x.copy(), x, identity, 0.0)
        x = acc
    return x


def warmup_fast_gaussian_filter():
    dummy2d = np.random.rand(64, 64).astype(np.float64)
    dummy3d = np.random.rand(64, 64, 3).astype(np.float64)
    fast_gaussian_filter(dummy2d, 1.0)
    fast_gaussian_filter(dummy2d, 5.0)
    fast_gaussian_filter(dummy3d, 1.0)
    fast_gaussian_filter(dummy3d, 5.0)
    fast_gaussian_filter(dummy3d, np.array([0.5, 1.0, 1.5]))
    fast_exponential_filter(dummy3d, 5.0)
    fast_exponential_filter(dummy3d, np.array([3.0, 5.0, 7.0]))
    axpby_inplace(dummy3d.copy(), dummy3d, np.array([0.5, 0.5, 0.5]), 0.5)
    axpby_inplace(dummy2d.copy(), dummy2d, 0.5, 0.5)


if __name__ == '__main__':
    import time
    from scipy.ndimage import gaussian_filter

    print("Warming up...")
    warmup_fast_gaussian_filter()

    img2d = np.random.rand(6000, 4000).astype(np.float64)
    img3d = np.random.rand(6000, 4000, 3).astype(np.float64)
    iterations = 3

    def bench(fn, *args):
        # Warm + time
        fn(*args)
        t0 = time.time()
        for _ in range(iterations):
            fn(*args)
        return (time.time() - t0) / iterations

    # ---------- small sigma ----------
    sigma = 1.0
    truncate = 4.0
    fast2d = fast_gaussian_filter_small(img2d, sigma, truncate)
    ref2d = gaussian_filter(img2d, sigma, truncate=truncate, mode='reflect')
    print("Small sigma=%.1f, 2D max err vs SciPy: %.2e" % (sigma, np.abs(fast2d - ref2d).max()))

    t_fast = bench(fast_gaussian_filter_small, img2d, sigma, truncate)
    t_scipy = bench(lambda x: gaussian_filter(x, sigma, truncate=truncate, mode='reflect'), img2d)
    print("  2D  fast_small: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))

    t_fast = bench(fast_gaussian_filter_small, img3d, sigma, truncate)
    def scipy_3d_small(x):
        out = np.empty_like(x)
        for ch in range(x.shape[2]):
            out[:, :, ch] = gaussian_filter(x[:, :, ch], sigma, truncate=truncate, mode='reflect')
        return out
    t_scipy = bench(scipy_3d_small, img3d)
    print("  3D  fast_small: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))

    # ---------- large sigma ----------
    sigma = 20.0
    fast2d = fast_gaussian_filter_large(img2d, sigma)
    ref2d = gaussian_filter(img2d, sigma, truncate=4.0, mode='reflect')
    err = np.abs(fast2d - ref2d).max()
    rel = err / np.abs(ref2d).max()
    print("Large sigma=%.1f, 2D max err vs SciPy: %.2e (rel %.2e)" % (sigma, err, rel))

    t_fast = bench(fast_gaussian_filter_large, img2d, sigma)
    t_scipy = bench(lambda x: gaussian_filter(x, sigma, truncate=4.0, mode='reflect'), img2d)
    print("  2D  fast_large: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))

    t_fast = bench(fast_gaussian_filter_large, img3d, sigma)
    def scipy_3d_large(x):
        out = np.empty_like(x)
        for ch in range(x.shape[2]):
            out[:, :, ch] = gaussian_filter(x[:, :, ch], sigma, truncate=4.0, mode='reflect')
        return out
    t_scipy = bench(scipy_3d_large, img3d)
    print("  3D  fast_large: %.4fs  scipy: %.4fs  speedup: %.2fx" % (t_fast, t_scipy, t_scipy / t_fast))
