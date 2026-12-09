"""Equivalence tests for the numba kernels that replaced numpy / scipy /
colour-science code in the runtime hot path."""
import colour
import numpy as np
import pytest

from spektrafilm.model import grain as grain_module
from spektrafilm.utils.fast_color import (
    apply_matrix_3x3,
    encode_rgb_cctf,
    matrix_rgb_to_xyz_adapted,
    matrix_xyz_to_rgb_adapted,
    rgb_to_rgb,
)
from spektrafilm.utils.fast_gaussian_filter import fast_exponential_filter, fast_gaussian_filter
from spektrafilm.utils.fast_stats import fast_binomial
from spektrafilm.utils.spectral_upsampling import _illuminant_to_xy, _rgb_to_tc_b, _tri2quad

pytestmark = pytest.mark.unit


class TestFastBinomial:
    @pytest.mark.parametrize("n, p", [(4000, 0.999), (4000, 0.001), (10, 0.9), (200, 0.5), (50, 0.97), (15000, 1 - 1e-6)])
    def test_moments_match_numpy(self, n, p):
        # p close to 1 with large n used to underflow (1-p)**n in the
        # inversion branch, loop n times and return n with zero variance.
        size = 200_000
        sample = fast_binomial(np.full(size, n, dtype=np.int64), np.full(size, p))
        mean, std = n * p, np.sqrt(n * p * (1 - p))
        assert abs(sample.mean() - mean) < 5 * std / np.sqrt(size) + 1e-3
        assert abs(sample.std() - std) < 0.05 * std + 1e-3
        assert sample.min() >= 0 and sample.max() <= n


class TestFusedGrain:
    def test_fused_layers_match_per_layer_statistics(self):
        rng = np.random.default_rng(0)
        dmax = np.array([[1.03, 0.93, 1.13], [0.83, 0.73, 0.93], [0.53, 0.63, 0.43]])
        density = rng.uniform(0.0, 1.0, (300, 300, 3, 3)) * dmax
        npp = np.array([[140.0, 330.0, 670.0], [150.0, 330.0, 660.0], [70.0, 165.0, 340.0]])
        unif = np.array([0.97, 0.99, 0.97])
        fused = np.zeros((300, 300, 3))
        grain_module._grain_layers_fused(np.ascontiguousarray(density), dmax, npp, unif, fused)
        reference = np.zeros((300, 300, 3))
        for ch in range(3):
            for sl in range(3):
                reference[:, :, ch] += grain_module.layer_particle_model(
                    density[:, :, sl, ch], density_max=dmax[sl, ch], n_particles_per_pixel=npp[sl, ch],
                    grain_uniformity=unif[ch], use_fast_stats=True)
        np.testing.assert_allclose(fused.mean(axis=(0, 1)), reference.mean(axis=(0, 1)), rtol=2e-3)
        np.testing.assert_allclose(fused.std(axis=(0, 1)), reference.std(axis=(0, 1)), rtol=2e-2)

    def test_dye_cloud_blur_identity_threshold(self):
        assert grain_module._dye_cloud_blur_is_identity(0.1)
        assert not grain_module._dye_cloud_blur_is_identity(0.2)


class TestGaussianFilterChannels:
    @pytest.fixture
    def image(self):
        return np.random.default_rng(1).random((64, 80, 3))

    @pytest.mark.parametrize("sigma", [0.0, 0.3, 0.8, 2.9, 7.0])
    def test_3d_matches_per_channel_2d(self, image, sigma):
        out = fast_gaussian_filter(image, sigma)
        for ch in range(3):
            np.testing.assert_allclose(out[:, :, ch], fast_gaussian_filter(image[:, :, ch].copy(), sigma), atol=1e-13)

    def test_grouped_sigmas_match_individual(self, image):
        out = fast_gaussian_filter(image, np.array([4.0, 4.0, 1.0]))
        for ch, s in enumerate([4.0, 4.0, 1.0]):
            np.testing.assert_allclose(out[:, :, ch], fast_gaussian_filter(image[:, :, ch].copy(), s), atol=1e-13)

    def test_small_sigma_matches_scipy_reflect(self, image):
        from scipy.ndimage import gaussian_filter
        out = fast_gaussian_filter(image, 1.5, truncate=4.0)
        np.testing.assert_allclose(out, gaussian_filter(image, (1.5, 1.5, 0), truncate=4.0), atol=1e-10)

    def test_exponential_filter_preserves_energy(self, image):
        out = fast_exponential_filter(image, np.array([3.0, 5.0, 7.0]))
        assert out.shape == image.shape
        np.testing.assert_allclose(out.mean(), image.mean(), rtol=2e-2)


class TestFastColor:
    @pytest.fixture
    def rgb(self):
        rgb = np.random.default_rng(2).uniform(-0.2, 3.0, (40, 50, 3))
        rgb[0, 0] = 0.0
        rgb[0, 1] = [-1.0, -1.0, -1.0]
        return rgb

    @pytest.mark.parametrize("color_space", ["ProPhoto RGB", "sRGB", "ITU-R BT.2020", "Adobe RGB (1998)", "Display P3"])
    @pytest.mark.parametrize("illuminant", ["D55", "T"])
    def test_rgb_to_tc_b_matches_colour(self, rgb, color_space, illuminant):
        xy = _illuminant_to_xy(illuminant)
        xyz = colour.RGB_to_XYZ(rgb, colourspace=color_space, apply_cctf_decoding=False,
                                illuminant=xy, chromatic_adaptation_transform="CAT16")
        b = np.sum(xyz, axis=-1)
        tc = _tri2quad(xyz[..., :2] / np.fmax(b[..., None], 1e-10))
        tc_fast, b_fast = _rgb_to_tc_b(rgb, color_space=color_space, apply_cctf_decoding=False, reference_illuminant=illuminant)
        np.testing.assert_allclose(tc_fast, tc, atol=1e-12)
        np.testing.assert_allclose(b_fast, np.nan_to_num(b), atol=1e-12)

    @pytest.mark.parametrize("color_space", ["sRGB", "ProPhoto RGB", "ITU-R BT.2020", "Adobe RGB (1998)", "Display P3"])
    def test_xyz_to_rgb_and_encoding_match_colour(self, rgb, color_space):
        illuminant = np.array([0.3457, 0.3585])
        xyz = np.abs(rgb)
        expected = colour.XYZ_to_RGB(xyz, colourspace=color_space, apply_cctf_encoding=False, illuminant=illuminant)
        actual = apply_matrix_3x3(xyz, matrix_xyz_to_rgb_adapted(color_space, illuminant))
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        encoded_expected = colour.RGB_to_RGB(np.abs(expected), color_space, color_space,
                                             apply_cctf_decoding=False, apply_cctf_encoding=True)
        encoded_actual = encode_rgb_cctf(np.abs(expected), color_space)
        np.testing.assert_allclose(encoded_actual, encoded_expected, atol=1e-13)

    @pytest.mark.parametrize("source, target", [
        ("Display P3", "sRGB"), ("ProPhoto RGB", "sRGB"), ("Adobe RGB (1998)", "sRGB"),
        ("ITU-R BT.2020", "sRGB"), ("ACES2065-1", "sRGB"), ("sRGB", "sRGB"), ("sRGB", "ITU-R BT.2020"),
    ])
    @pytest.mark.parametrize("decode, encode", [(True, True), (True, False), (False, True), (False, False)])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_rgb_to_rgb_matches_colour(self, rgb, source, target, decode, encode, dtype):
        rgb = rgb.astype(dtype)
        expected = colour.RGB_to_RGB(rgb, source, target, apply_cctf_decoding=decode, apply_cctf_encoding=encode)
        actual = rgb_to_rgb(rgb, source, target, apply_cctf_decoding=decode, apply_cctf_encoding=encode)
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, expected, atol=1e-12, equal_nan=True)

    def test_rgb_to_rgb_rejects_unknown_colourspace_like_colour(self, rgb):
        with pytest.raises(ValueError):
            rgb_to_rgb(rgb, "not a colour space", "sRGB")

    def test_matrix_rgb_to_xyz_is_cached_and_square(self):
        M = matrix_rgb_to_xyz_adapted("sRGB", _illuminant_to_xy("D55"), "CAT16")
        assert M.shape == (3, 3)
        assert matrix_rgb_to_xyz_adapted("sRGB", _illuminant_to_xy("D55"), "CAT16") is M


class TestFusedArithmetic:
    def test_axpby_matches_numpy(self):
        from spektrafilm.utils.fast_gaussian_filter import axpby_inplace
        rng = np.random.default_rng(3)
        out = rng.random((20, 30, 3)); x = rng.random((20, 30, 3))
        a = np.array([0.5, 1.0, -2.0]); b = np.array([2.0, 0.0, 0.25])
        expected = a * out + b * x
        np.testing.assert_allclose(axpby_inplace(out, x, a, b), expected, atol=1e-15)
        out2 = rng.random((20, 30))
        np.testing.assert_allclose(axpby_inplace(out2.copy(), out2, 3.0, 0.0), 3.0 * out2, atol=1e-15)

    def test_pow10_and_log10_floor(self):
        from spektrafilm.utils.fast_math import log10_floor_inplace, pow10_scaled
        rng = np.random.default_rng(4)
        log_x = rng.uniform(-3, 2, (10, 12, 3))
        np.testing.assert_allclose(pow10_scaled(log_x, np.array([1.0, 2.0, 0.5])), 10 ** log_x * [1.0, 2.0, 0.5], rtol=1e-15)
        x = rng.uniform(-1, 5, (10, 12, 3)); x[0, 0, 0] = np.nan
        np.testing.assert_allclose(log10_floor_inplace(x.copy()), np.log10(np.fmax(x, 0.0) + 1e-10), rtol=1e-15)

    def test_lognormal_const_moments(self):
        from spektrafilm.utils.fast_stats import fast_lognormal_const
        field = fast_lognormal_const((500, 500), 2.0, 0.6)
        assert abs(field.mean() - 2.0) < 0.01 and abs(field.std() - 0.6) < 0.01

    def test_interp_layers_matches_fast_interp(self):
        from spektrafilm.model.density_curves import interp_density_cmy_layers
        from spektrafilm.utils.fast_interp import fast_interp
        rng = np.random.default_rng(5)
        curves = np.sort(rng.random((12, 3)), axis=0) * 2.0
        layers = rng.random((12, 3, 3))
        density = rng.uniform(-0.2, 2.2, (16, 18, 3))
        for positive in (False, True):
            got = interp_density_cmy_layers(density, curves, layers, positive_film=positive)
            for ch in range(3):
                sign = -1.0 if positive else 1.0
                expected = fast_interp(sign * np.repeat(density[:, :, ch, None], 3, -1), sign * curves[:, ch], layers[:, :, ch])
                np.testing.assert_allclose(got[:, :, :, ch], expected, atol=1e-14)

    def test_block_mean_preview(self):
        from spektrafilm.runtime.params_schema import IOParams
        from spektrafilm.runtime.services.resize import ResizingService
        svc = ResizingService(IOParams(), 35.0)
        image = np.random.default_rng(6).random((100, 130, 3))
        small = svc.small_preview(image, max_size=26)
        assert small.shape == (20, 26, 3)
        np.testing.assert_allclose(small[0, 0], image[:5, :5].mean(axis=(0, 1)), atol=1e-15)
        assert svc.small_preview(image, max_size=200) is image


class TestComputeDtype:
    def test_float32_pipeline_matches_float64(self):
        from spektrafilm import digest_params, init_params
        from spektrafilm.runtime.process import Simulator
        rng = np.random.default_rng(7)
        image = rng.uniform(0.0, 1.0, (48, 64, 3)) ** 2.2
        outputs = {}
        for dtype in ("float64", "float32"):
            p = init_params()
            p.settings.use_enlarger_lut = True
            p.settings.use_scanner_lut = True
            p.settings.use_fast_stats = True
            p.settings.compute_dtype = dtype
            p.print_render.glare.active = False
            p.film_render.grain.active = False
            out = Simulator(digest_params(p)).process(image)
            assert out.dtype == np.dtype(dtype)
            outputs[dtype] = out.astype(np.float64)
        np.testing.assert_allclose(outputs["float32"], outputs["float64"], atol=1e-5)

    def test_invalid_dtype_rejected(self):
        from spektrafilm.utils.dtypes import resolve_compute_dtype
        with pytest.raises(ValueError):
            resolve_compute_dtype("float16")
