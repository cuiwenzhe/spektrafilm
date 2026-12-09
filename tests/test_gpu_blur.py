"""GPU Gaussian blurs (FIR kernel and FFT route) against scipy. Skipped without a CUDA device."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter as scipy_gaussian_filter

from spektrafilm import gpu

pytestmark = pytest.mark.skipif(not gpu.available(), reason="needs CuPy and a CUDA device")

EXPONENTIAL_FIT = ((0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684))
# float32 keeps its arithmetic in float32, so it only matches to rounding.
TOLERANCE = {np.float32: 2e-5, np.float64: 1e-11}


@pytest.fixture(scope="module")
def cp():
    import cupy
    return cupy


@pytest.fixture(scope="module")
def G():
    from spektrafilm.gpu import kernels
    return kernels


def _reference_gaussian(image, sigma, truncate=3.0):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 2:
        sigmas = [float(np.ravel(sigma)[0])]
        channels = image[:, :, None]
    else:
        sigmas = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (image.shape[2],))
        channels = image
    out = np.empty_like(channels)
    for ch, s in enumerate(sigmas):
        out[:, :, ch] = (
            scipy_gaussian_filter(channels[:, :, ch], s, truncate=truncate, mode="reflect")
            if int(truncate * s + 0.5) > 0 else channels[:, :, ch]
        )
    return out.reshape(image.shape)


def _reference_chain(image, stages):
    x = np.asarray(image, dtype=np.float64)
    for identity, terms in stages:
        acc = np.asarray(identity, dtype=np.float64) * x
        for coef, sigma in terms:
            acc = acc + np.asarray(coef, dtype=np.float64) * _reference_gaussian(x, sigma)
        x = acc
    return x


def _image(shape, dtype, seed=0):
    return (np.random.default_rng(seed).random(shape) * 3.0).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(61, 47, 3), (40, 33), (5, 7, 3), (1, 30, 3)])
@pytest.mark.parametrize("sigma", [0.0, 0.2, 0.65, 2.8, 9.1, (0.31, 0.28, 0.22), (0.0, 2.0, 7.5)])
def test_gaussian_filter_matches_scipy(cp, G, dtype, shape, sigma):
    if np.ndim(sigma) and len(shape) == 2:
        pytest.skip("per-channel sigma needs channels")
    image = _image(shape, dtype)
    expected = _reference_gaussian(image, sigma)
    for method in ("auto", "fir", "fft"):
        result = G.blur_chain(cp.asarray(image), [(0.0, [(1.0, sigma)])], method=method)
        assert result.dtype == dtype and result.shape == image.shape
        np.testing.assert_allclose(cp.asnumpy(result), expected, atol=TOLERANCE[dtype], rtol=0, err_msg=method)
    np.testing.assert_allclose(
        cp.asnumpy(G.gaussian_filter(cp.asarray(image), sigma)), expected, atol=TOLERANCE[dtype], rtol=0)


def test_gaussian_filter_honours_truncate(cp, G):
    image = _image((50, 40, 3), np.float64)
    result = G.gaussian_filter(cp.asarray(image), 1.3, truncate=4.0)
    np.testing.assert_allclose(cp.asnumpy(result), _reference_gaussian(image, 1.3, truncate=4.0), atol=1e-11, rtol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["auto", "fir", "fft"])
def test_blur_chain_matches_stage_by_stage_reference(cp, G, dtype, method):
    image = _image((90, 70, 3), dtype, seed=1)
    a_tot = np.array([0.3, 0.15, 0.05])
    scatter = (0.5, [(0.3, (0.31, 0.28, 0.22))] + [(0.2 * a, r * np.array([1.30, 1.36, 1.27])) for a, r in EXPONENTIAL_FIT])
    halation = (1.0 / (1.0 + a_tot), [(a_tot / (1.0 + a_tot) * wk, sk) for wk, sk in ((4 / 7, 4.2), (2 / 7, 5.9), (1 / 7, 7.3))])
    stages = [scatter, halation, (0.0, [(0.7, 2.8)] + [(0.3 * a, r * 3.0) for a, r in EXPONENTIAL_FIT])]
    source = cp.asarray(image)
    result = G.blur_chain(source, stages, method=method)
    np.testing.assert_allclose(cp.asnumpy(result), _reference_chain(image, stages), atol=4 * TOLERANCE[dtype], rtol=0)
    np.testing.assert_array_equal(cp.asnumpy(source), image)   # input left untouched


def test_auto_method_sends_only_wide_gaussians_through_the_fft(cp, G, monkeypatch):
    seen = []
    original = G._fft_blur

    def spy(x, identity, terms):
        seen.append(sorted(float(term.sigma.min()) for term in terms))
        return original(x, identity, terms)

    monkeypatch.setattr(G, "_fft_blur", spy)
    monkeypatch.setattr(G, "_FFT_COST_IN_TAPS", 25.0)
    image = cp.asarray(_image((128, 96, 3), np.float32))
    G.blur_chain(image, [(0.0, [(0.25, 1.0), (0.25, 3.9), (0.25, 6.0), (0.25, 9.0)])])
    assert seen == [[6.0, 9.0]]
    seen.clear()
    G.blur_chain(image, [(0.0, [(0.5, 1.0), (0.5, 4.0)])])   # too few taps to pay for an FFT
    assert seen == []


def test_fft_route_falls_back_to_fir_when_out_of_memory(cp, G, monkeypatch):
    def out_of_memory(x, identity, terms):
        raise cp.cuda.memory.OutOfMemoryError(1, 0, 0)

    image = _image((80, 60, 3), np.float64)
    stages = [(0.5, [(0.2, 1.0), (0.3, 12.0)])]
    monkeypatch.setattr(G, "_fft_blur", out_of_memory)
    monkeypatch.setattr(G, "_FFT_COST_IN_TAPS", 1.0)
    result = G.blur_chain(cp.asarray(image), stages)
    np.testing.assert_allclose(cp.asnumpy(result), _reference_chain(image, stages), atol=1e-11, rtol=0)
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        G.blur_chain(cp.asarray(image), stages, method="fft")


def _exact_cpu_filters(monkeypatch):
    # The CPU path approximates sigma >= 3 with a recursive filter; pin it to the
    # exact FIR so the CPU model code can serve as the reference for the GPU one.
    from spektrafilm.utils import fast_gaussian_filter as module
    monkeypatch.setattr(module, "_filter_dispatch", module._filter_small)


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("pixel_size_um", [7.0, 1.2])
def test_halation_on_gpu_matches_cpu_model(cp, monkeypatch, renormalize, pixel_size_um):
    from spektrafilm.model.diffusion import apply_halation_um
    from spektrafilm.runtime.params_schema import HalationParams

    _exact_cpu_filters(monkeypatch)
    halation = HalationParams(
        scatter_amount=0.8, halation_strength=(0.3, 0.15, 0.05), halation_first_sigma_um=(30.0, 26.0, 22.0),
        halation_renormalize=renormalize)
    raw = _image((120, 90, 3), np.float64, seed=2)
    expected = apply_halation_um(raw, halation, pixel_size_um)
    result = apply_halation_um(cp.asarray(raw), halation, pixel_size_um)
    np.testing.assert_allclose(cp.asnumpy(result), expected, atol=1e-11, rtol=0)


def test_halation_on_gpu_returns_input_when_nothing_is_active(cp):
    from spektrafilm.model.diffusion import apply_halation_um
    from spektrafilm.runtime.params_schema import HalationParams

    raw = cp.asarray(_image((8, 8, 3), np.float32))
    halation = HalationParams(scatter_amount=0.0, halation_amount=0.0)
    assert apply_halation_um(raw, halation, 5.0) is raw


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("tail_weight", [0.0, 0.06])
def test_dir_coupler_correction_on_gpu_matches_cpu_model(cp, monkeypatch, positive, tail_weight):
    from spektrafilm.model.couplers import compute_dir_couplers_matrix, compute_exposure_correction_dir_couplers

    _exact_cpu_filters(monkeypatch)
    rng = np.random.default_rng(3)
    log_raw = rng.uniform(-2.0, 1.0, (100, 80, 3))
    density_cmy = rng.uniform(0.0, 2.0, (100, 80, 3))
    density_max = np.array([2.4, 2.2, 2.0])
    matrix = compute_dir_couplers_matrix()
    args = (density_max, matrix, 2.8, 9.0, tail_weight)
    expected = compute_exposure_correction_dir_couplers(log_raw, density_cmy, *args, positive=positive)
    result = compute_exposure_correction_dir_couplers(cp.asarray(log_raw), cp.asarray(density_cmy), *args, positive=positive)
    np.testing.assert_allclose(cp.asnumpy(result), expected, atol=1e-11, rtol=0)


def test_exponential_filter_on_gpu_matches_cpu(cp, monkeypatch):
    from spektrafilm.utils.fast_gaussian_filter import fast_exponential_filter

    _exact_cpu_filters(monkeypatch)
    image = _image((70, 60, 3), np.float64, seed=4)
    decay = np.array([1.0, 2.5, 4.0])
    expected = fast_exponential_filter(image, decay)
    np.testing.assert_allclose(cp.asnumpy(fast_exponential_filter(cp.asarray(image), decay)), expected, atol=1e-11, rtol=0)


def test_fast_blur_chain_on_cpu_matches_reference(monkeypatch):
    from spektrafilm.utils.fast_gaussian_filter import fast_blur_chain

    _exact_cpu_filters(monkeypatch)
    image = _image((60, 50, 3), np.float64, seed=5)
    stages = [(0.5, [(0.2, 1.0), (0.3, (2.0, 4.0, 6.0))]), ((1.0, 0.9, 0.8), [(0.1, 3.0)])]
    result = fast_blur_chain(image, stages)
    np.testing.assert_allclose(result, _reference_chain(image, stages), atol=1e-11, rtol=0)
