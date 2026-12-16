"""GPU kernels against their CPU counterparts, in both buffer precisions. Skipped without a CUDA device.

The CPU kernels calculate in float64 whatever the buffer; the GPU ones calculate
in the precision of the buffer, so float32 buffers agree to rounding only.
"""
import numpy as np
import pytest

from spektrafilm import gpu

pytestmark = pytest.mark.skipif(not gpu.available(), reason="needs CuPy and a CUDA device")

DTYPES = [np.float32, np.float64]
# Results are O(1); a few float32 ulps, or float64 round-off.
ATOL = {np.float32: 2e-6, np.float64: 1e-12}


@pytest.fixture(scope="module")
def cp():
    import cupy
    return cupy


@pytest.fixture(scope="module")
def G():
    from spektrafilm.gpu import kernels
    return kernels


def _image(dtype, low=0.0, high=1.0, shape=(37, 29, 3), seed=0):
    return np.random.default_rng(seed).uniform(low, high, shape).astype(dtype)


def _check(cp, result, expected, dtype, rtol=0.0):
    assert result.dtype == dtype
    np.testing.assert_allclose(cp.asnumpy(result), expected, atol=ATOL[dtype], rtol=rtol or ATOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_matrix_3x3(cp, dtype):
    from spektrafilm.utils.fast_color import apply_matrix_3x3

    image = _image(dtype, -0.2, 1.5)
    M = np.array([[0.7977, 0.1352, 0.0313], [0.2880, 0.7119, 0.0001], [-0.1, 0.05, 0.8249]])
    _check(cp, apply_matrix_3x3(cp.asarray(image), M), apply_matrix_3x3(image.astype(np.float64), M), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rgb_to_tc_b_matrix(cp, dtype):
    from spektrafilm.utils.fast_color import rgb_to_tc_b_matrix

    image = _image(dtype, 0.01, 2.0)
    image[0, 0] = np.nan
    image[0, 1] = np.inf
    image[0, 2] = 0.0
    M = np.array([[0.7977, 0.1352, 0.0313], [0.2880, 0.7119, 0.0001], [0.01, 0.05, 0.8249]])
    tc, b = rgb_to_tc_b_matrix(cp.asarray(image), M)
    # reference in the buffer precision too: the kernel stores float64 specials into it
    expected_tc, expected_b = rgb_to_tc_b_matrix(image, M)
    assert tc.dtype == dtype and b.dtype == dtype
    np.testing.assert_allclose(cp.asnumpy(tc), expected_tc, atol=20 * ATOL[dtype], rtol=0, equal_nan=True)
    np.testing.assert_allclose(cp.asnumpy(b), expected_b, atol=0, rtol=10 * ATOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_srgb(cp, G, dtype):
    from colour.models import eotf_sRGB

    image = _image(dtype, 0.0, 1.2)
    image[0, 0] = (0.0, 0.0031308 * 12.92, 0.02)
    _check(cp, G.decode_srgb(cp.asarray(image)), eotf_sRGB(image.astype(np.float64)), dtype)


@pytest.mark.parametrize("color_space", ["sRGB", "Display P3", "Adobe RGB (1998)", "ProPhoto RGB", "ITU-R BT.2020", "DCI-P3", "ACES2065-1"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_rgb_cctf_matches_cpu_for_every_input_space(cp, G, dtype, color_space):
    from spektrafilm.utils.fast_color import decode_rgb_cctf

    image = _image(dtype, 0.0, 1.0)
    decoded = decode_rgb_cctf(cp.asarray(image), color_space)

    assert isinstance(decoded, cp.ndarray)
    _check(cp, decoded, decode_rgb_cctf(image.astype(np.float64), color_space), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_encode_srgb(cp, G, dtype):
    from colour.models import eotf_inverse_sRGB

    image = _image(dtype, 0.0, 1.2)
    image[0, 0] = (0.0, 0.0031308, 0.002)
    _check(cp, G.encode_srgb(cp.asarray(image)), eotf_inverse_sRGB(image.astype(np.float64)), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pow10_scaled(cp, dtype):
    from spektrafilm.utils.fast_math import pow10_scaled

    image = _image(dtype, -4.0, 1.0)
    scale = np.array([0.8, 1.0, 1.3])
    expected = pow10_scaled(image.astype(np.float64), scale)
    _check(cp, pow10_scaled(cp.asarray(image), scale), expected, dtype)
    _check(cp, pow10_scaled(cp.asarray(image)), pow10_scaled(image.astype(np.float64)), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_floor_inplace(cp, dtype):
    from spektrafilm.utils.fast_math import log10_floor_inplace

    image = _image(dtype, -0.1, 3.0)
    image[0, 0] = (np.nan, 0.0, 1e-7)
    expected = log10_floor_inplace(image.astype(np.float64))
    source = cp.asarray(image)
    result = log10_floor_inplace(source)
    assert result is source
    _check(cp, result, expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_normalize_range(cp, dtype):
    from spektrafilm.utils.fast_math import normalize_range

    image = _image(dtype, -3.0, 1.0)
    args = ([-3.0, -2.5, -2.0], [1.0, 1.5, 0.5])
    _check(cp, normalize_range(cp.asarray(image), *args), normalize_range(image.astype(np.float64), *args), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_axpby_inplace(cp, dtype):
    from spektrafilm.utils.fast_gaussian_filter import axpby_inplace

    out, x = _image(dtype, seed=1), _image(dtype, seed=2)
    a, b = np.array([0.8, 1.0, 1.3]), -0.25
    expected = axpby_inplace(out.astype(np.float64), x.astype(np.float64), a, b)
    target = cp.asarray(out)
    assert axpby_inplace(target, cp.asarray(x), a, b) is target
    _check(cp, target, expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_boost_highlights(cp, dtype):
    from spektrafilm.utils.numba_boost_hightlights import boost_highlights

    image = _image(dtype, 0.0, 6.0)
    kwargs = dict(boost_ev=3.0, boost_range=0.4, protect_ev=2.0)
    expected = boost_highlights(image.astype(np.float64), **kwargs)
    result = boost_highlights(cp.asarray(image), **kwargs)
    assert result.dtype == dtype
    # relative: boosted highlights reach far above 1
    np.testing.assert_allclose(cp.asnumpy(result), expected, atol=0, rtol=4 * ATOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
def test_add_outer(cp, G, dtype):
    xyz = _image(dtype)
    field = _image(dtype, shape=(37, 29), seed=3)
    vec = np.array([0.95, 1.0, 1.09])
    expected = xyz.astype(np.float64) + field.astype(np.float64)[:, :, None] * vec
    _check(cp, G.add_outer(cp.asarray(xyz), cp.asarray(field), vec), expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_grain_layers_have_the_particle_model_statistics(cp, G, dtype):
    # The developed count is Poisson with mean npp * p / sat and each particle
    # carries dmax / npp * sat of density, so mean = density and
    # variance = density * dmax / npp * sat per sublayer. The particle counts
    # cover both branches of the sampler (below and above 30).
    dmax = np.array([[0.9, 0.8, 0.7], [0.8, 0.8, 0.7], [0.6, 0.6, 0.5]])
    npp = np.array([[4.0, 5.0, 1.5], [40.0, 50.0, 15.0], [400.0, 500.0, 150.0]])
    unif = np.array([0.98, 0.97, 0.99])
    p = 0.4
    # Sublayer curves proportional to the total one, with part of each
    # sublayer density supplied as the offset: every pixel sits at p * dmax.
    total = np.linspace(0.0, 1.0, 9)[:, None] * dmax.sum(axis=0)
    curves = 0.75 * np.linspace(0.0, 1.0, 9)[:, None, None] * dmax
    density = G.SublayerDensities(cp.full((600, 500, 3), 0.4, dtype=dtype) * cp.asarray(dmax.sum(axis=0), dtype=dtype),
                                  total, curves, 1.0)
    density += 0.25 * p * dmax
    np.testing.assert_allclose(cp.asnumpy(density.materialize()), np.broadcast_to(p * dmax, (600, 500, 3, 3)), rtol=1e-5)
    sat = 1.0 - p * unif * (1.0 - 1e-6)

    mean = p * dmax
    variance = p * dmax * dmax / npp * sat

    summed, planes = G.grain_layers(density, dmax, npp, unif)
    assert planes == [] and summed.shape == (600, 500, 3) and summed.dtype == dtype
    summed = cp.asnumpy(summed).astype(np.float64)
    assert np.isfinite(summed).all() and summed.min() >= 0.0
    np.testing.assert_allclose(summed.mean(axis=(0, 1)), mean.sum(axis=0), rtol=5e-3)
    np.testing.assert_allclose(summed.var(axis=(0, 1)), variance.sum(axis=0), rtol=3e-2)

    # Sublayers asked for separately come back on their own and leave the sum.
    separate = [(0, 2), (2, 1)]
    target = cp.empty((600, 500, 3), dtype=dtype)
    summed, planes = G.grain_layers(density, dmax, npp, unif, separate=separate, out=target)
    assert cp.shares_memory(summed, target) and len(planes) == 2
    in_sum = np.ones((3, 3), dtype=bool)
    for (sl, ch), single in zip(separate, planes):
        in_sum[sl, ch] = False
        assert single.dtype == dtype and single.shape == (600, 500)
        single = cp.asnumpy(single).astype(np.float64)
        assert np.isfinite(single).all()
        np.testing.assert_allclose(single.mean(), mean[sl, ch], rtol=5e-3)
        np.testing.assert_allclose(single.var(), variance[sl, ch], rtol=3e-2)
    summed = cp.asnumpy(summed).astype(np.float64)
    np.testing.assert_allclose(summed.mean(axis=(0, 1)), (mean * in_sum).sum(axis=0), rtol=5e-3)
    np.testing.assert_allclose(summed.var(axis=(0, 1)), (variance * in_sum).sum(axis=0), rtol=3e-2)


@pytest.mark.parametrize("dtype", DTYPES)
def test_lognormal_kernels_have_requested_mean_and_std(cp, G, dtype):
    const = cp.asnumpy(G.lognormal_const((700, 600, 3), 2.0, 0.6, dtype=dtype)).astype(np.float64)
    assert np.isfinite(const).all() and const.min() > 0.0
    np.testing.assert_allclose([const.mean(), const.std()], [2.0, 0.6], rtol=5e-3)

    data = cp.full((700, 600, 3), 3.0, dtype=dtype)
    assert G.lognormal_multiply_inplace(data, 0.25) is data
    scaled = cp.asnumpy(data).astype(np.float64) / 3.0
    assert np.isfinite(scaled).all()
    np.testing.assert_allclose([scaled.mean(), scaled.std()], [1.0, 0.25], rtol=5e-3)



@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("per_channel_axis", [False, True])
def test_fast_interp(cp, dtype, per_channel_axis):
    from spektrafilm.utils.fast_interp import fast_interp

    x_axis = np.linspace(-3.0, 1.0, 64)
    y_vals = np.column_stack([np.tanh(x_axis + 0.2 * k) + 1.0 for k in range(3)])
    if per_channel_axis:
        x_axis = np.column_stack([x_axis, x_axis + 0.1, x_axis * 1.1])
    image = _image(dtype, -3.6, 1.4)
    image[0, 0] = x_axis.reshape(64, -1)[[0, 10, -1], 0]   # on knots, as stored in this precision
    expected = fast_interp(image.astype(np.float64), x_axis, y_vals)
    _check(cp, fast_interp(cp.asarray(image), x_axis, y_vals), expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("positive_film", [False, True])
def test_interp_density_cmy_layers(cp, dtype, positive_film):
    from spektrafilm.model.density_curves import interp_density_cmy_layers

    log_exposure = np.linspace(-3.0, 1.0, 64)
    curves = np.column_stack([np.clip(log_exposure + 1.8 - 0.2 * k, 0.0, 2.4) + 0.01 * (log_exposure + 3.0) for k in range(3)])
    layers = np.stack([curves * w for w in (0.5, 0.3, 0.2)], axis=1)
    density = _image(dtype, -0.1, 2.7)
    expected = interp_density_cmy_layers(density.astype(np.float64), curves, layers, positive_film=positive_film)
    result = interp_density_cmy_layers(cp.asarray(density), curves, layers, positive_film=positive_film)
    assert result.shape == density.shape[:2] + (3, 3)
    _check(cp, result, expected, dtype)
    deferred = interp_density_cmy_layers(cp.asarray(density), curves, layers, positive_film=positive_film, deferred=True)
    assert deferred.shape == result.shape and deferred.dtype == dtype
    offset = np.array([[0.01, 0.02, 0.03], [0.0, 0.1, 0.0], [0.3, 0.0, 0.2]])
    deferred += offset
    _check(cp, deferred.materialize(), expected + offset, dtype)


def _smooth_lut_3d(size=17):
    grid = np.linspace(0.0, 1.0, size)
    r, g, b = np.meshgrid(grid, grid, grid, indexing="ij")
    return np.stack([
        0.7 * r ** 0.8 + 0.2 * g + 0.1 * b ** 2,
        0.1 * r + 0.8 * g ** 1.5 + 0.1 * b,
        0.05 * r ** 2 + 0.15 * g + 0.8 * b ** 0.6,
    ], axis=-1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_lut_pchip_3d(cp, dtype):
    from spektrafilm.utils.fast_interp_lut import apply_lut_pchip_3d

    lut = _smooth_lut_3d()
    image = _image(dtype, -0.05, 1.05)
    image[0, 0] = (0.0, 0.5, 1.0)
    expected = apply_lut_pchip_3d(lut, image.astype(np.float64))
    _check(cp, apply_lut_pchip_3d(lut, cp.asarray(image)), expected, dtype, rtol=5e-6 if dtype is np.float32 else 0.0)
    # both precisions of one LUT can be in use back to back
    other = np.float64 if dtype is np.float32 else np.float32
    apply_lut_pchip_3d(lut, cp.asarray(image.astype(other)))
    _check(cp, apply_lut_pchip_3d(lut, cp.asarray(image)), expected, dtype, rtol=5e-6 if dtype is np.float32 else 0.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_lut_cubic_2d(cp, dtype):
    from spektrafilm.utils.fast_interp_lut import apply_lut_cubic_2d

    grid = np.linspace(0.0, 1.0, 48)
    x, y = np.meshgrid(grid, grid, indexing="ij")
    lut = np.stack([np.sin(3 * x) + y, x * y + 0.5, np.cos(2 * y) - 0.3 * x], axis=-1)
    coords = _image(dtype, -0.05, 1.05, shape=(41, 23, 2))
    coords[0, 0] = (0.0, 1.0)
    expected = apply_lut_cubic_2d(lut, coords.astype(np.float64))
    result = apply_lut_cubic_2d(lut, cp.asarray(coords))
    assert result.shape == coords.shape[:2] + (3,)
    _check(cp, result, expected, dtype, rtol=2e-5 if dtype is np.float32 else 0.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lightness_compression", [None, (0.7, 1.0, 2.2)])
def test_compress_cam16ucs(cp, dtype, lightness_compression):
    import colour

    from spektrafilm.utils.fast_cam16ucs import cam16_viewing_parameters, compress_rgb_cam16ucs_fast

    space = colour.RGB_COLOURSPACES["sRGB"]
    white = colour.xy_to_XYZ(space.whitepoint)
    rng = np.random.default_rng(7)
    L_grid = np.linspace(1.0, 110.0, 12)
    h_grid = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    kwargs = dict(
        matrix_rgb_to_xyz=space.matrix_RGB_to_XYZ, matrix_xyz_to_rgb=space.matrix_XYZ_to_RGB,
        viewing_parameters=cam16_viewing_parameters(white, 64.0, 20.0), Jp_white=100.0,
        lightness_compression=lightness_compression, knee=(0.0, 1.0, 6.0),
        c_max_table=(L_grid, h_grid, rng.uniform(20.0, 60.0, (12, 24))),
    )
    image = _image(dtype, 0.002, 1.1, shape=(64, 48, 3))
    image[0, 0] = 0.0
    image[0, 1] = 0.5        # neutral
    image[0, 2] = (0.9, 0.02, 0.02)
    expected = compress_rgb_cam16ucs_fast(image.astype(np.float64), **kwargs)
    result = compress_rgb_cam16ucs_fast(cp.asarray(image), **kwargs)
    assert result.dtype == dtype
    # float32: the model round trip amplifies single-precision rounding
    tolerance = dict(atol=2e-5, rtol=2e-4) if dtype is np.float32 else dict(atol=1e-11, rtol=1e-9)
    np.testing.assert_allclose(cp.asnumpy(result), expected, **tolerance)
