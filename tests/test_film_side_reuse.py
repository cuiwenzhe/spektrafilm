"""Reuse of the developed film between runs on the same image (``source_token``)."""
from __future__ import annotations

import numpy as np
import pytest

from spektrafilm.runtime.params_builder import digest_params, init_params
from spektrafilm.runtime.process import Simulator

pytestmark = pytest.mark.integration

FILM_NODES = ("preprocess", "filming.expose", "filming.develop")
REUSED = "film side (reused)"


def _params(configure=None, *, film_profile="kodak_portra_400", stochastic=False):
    params = init_params(film_profile=film_profile, print_profile="kodak_portra_endura")
    params.debug.deactivate_spatial_effects = True
    params.debug.deactivate_stochastic_effects = not stochastic
    params.settings.use_enlarger_lut = False
    params.settings.use_scanner_lut = False
    params.settings.use_fast_stats = True
    params.camera.auto_exposure = False
    if configure is not None:
        configure(params)
    return digest_params(params)


def _image(seed=0, shape=(24, 20, 3)):
    return np.random.default_rng(seed).uniform(0.02, 0.9, shape)


def _reused(simulator):
    timings = simulator.get_timings()
    ran_film_side = [label for label in FILM_NODES if label in timings]
    assert (REUSED in timings) != bool(ran_film_side), timings
    return REUSED in timings


def _fresh(params, image):
    return Simulator(params).process(image)


def test_without_a_token_nothing_is_kept():
    image = _image()
    simulator = Simulator(_params())
    simulator.process(image)
    simulator.process(image)
    assert not _reused(simulator)
    assert simulator._pipeline._film_side_result is None


def test_same_token_and_params_reuses_the_developed_film_grain_included():
    image = _image()
    # glare off: the scan would redraw it, unlike the grain
    simulator = Simulator(_params(lambda p: setattr(p.print_render.glare, "active", False), stochastic=True))
    first = simulator.process(image, source_token=image)
    assert not _reused(simulator)
    second = simulator.process(image, source_token=image)
    assert _reused(simulator)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("configure", [
    lambda p: setattr(p.enlarger, "print_exposure", 1.3),
    lambda p: setattr(p.enlarger, "y_filter_shift", 4.0),
    lambda p: setattr(p.scanner, "unsharp_mask", (1.2, 0.9)),
    lambda p: setattr(p.io, "output_color_space", "Display P3"),
])
def test_print_and_scan_changes_start_from_the_kept_film(configure):
    image = _image()
    simulator = Simulator(_params())
    simulator.process(image, source_token=image)
    kept = simulator._pipeline._film_side_result.cmy_film
    before = np.array(kept, copy=True)

    changed = _params(configure)
    simulator.update_params(changed)
    result = simulator.process(image, source_token=image)
    assert _reused(simulator)
    np.testing.assert_allclose(result, _fresh(changed, image), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(kept), before)   # later stages left it alone


@pytest.mark.parametrize("configure", [
    lambda p: setattr(p.camera, "exposure_compensation_ev", 0.7),
    lambda p: setattr(p.film_render, "density_curve_gamma", 1.1),
    lambda p: setattr(p.film_render.dir_couplers, "amount", 0.4),
    lambda p: setattr(p.io, "input_color_space", "sRGB"),
    lambda p: setattr(p.io, "upscale_factor", 0.5),
    lambda p: setattr(p.io, "scan_film", True),
    lambda p: setattr(p.settings, "compute_dtype", "float32"),
])
def test_film_side_changes_are_recomputed(configure):
    image = _image()
    simulator = Simulator(_params())
    simulator.process(image, source_token=image)

    changed = _params(configure)
    simulator.update_params(changed)
    result = simulator.process(image, source_token=image)
    assert not _reused(simulator)
    np.testing.assert_allclose(result, _fresh(changed, image), rtol=0, atol=1e-12)
    # and the new film is what the next run starts from
    np.testing.assert_array_equal(simulator.process(image, source_token=image), result)
    assert _reused(simulator)


def test_another_image_is_recomputed_even_when_equal():
    image = _image()
    simulator = Simulator(_params())
    simulator.process(image, source_token=image)
    other = _image(seed=1)
    result = simulator.process(other, source_token=other)
    assert not _reused(simulator)
    np.testing.assert_allclose(result, _fresh(_params(), other), rtol=0, atol=1e-12)
    simulator.process(image.copy(), source_token=image.copy())   # equal content, other object
    assert not _reused(simulator)


def test_soft_update_of_a_film_side_value_is_noticed():
    image = _image()
    simulator = Simulator(_params())
    simulator.process(image, source_token=image)
    simulator.soft_update(print_exposure=1.2)
    simulator.process(image, source_token=image)
    assert _reused(simulator)
    simulator.soft_update(exposure_compensation_ev=0.5)
    simulator.process(image, source_token=image)
    assert not _reused(simulator)


def test_reused_film_keeps_the_pixel_size_for_later_stages():
    image = _image()
    simulator = Simulator(_params())
    simulator.process(image, source_token=image)
    pixel_size = simulator._pipeline._resize_service.pixel_size_um
    simulator.update_params(_params(lambda p: setattr(p.enlarger, "print_exposure", 1.3)))
    assert simulator._pipeline._resize_service.pixel_size_um is None   # rebuilt by the update
    simulator.process(image, source_token=image)
    assert _reused(simulator)
    assert simulator._pipeline._resize_service.pixel_size_um == pixel_size


@pytest.mark.parametrize("correction", ["black_correction", "white_correction"])
def test_positive_film_scan_with_level_correction(correction):
    # Here the film exposure itself depends on scanner settings, through the
    # black/white references: a changed level has to redo the film side.
    def base(p):
        p.io.scan_film = True
        setattr(p.scanner, correction, True)

    def changed_level(p):
        base(p)
        p.scanner.white_level = 0.9
        p.scanner.black_level = 0.08

    def changed_sharpening(p):
        base(p)
        p.scanner.unsharp_mask = (1.2, 0.9)

    image = _image()
    simulator = Simulator(_params(base, film_profile="kodak_ektachrome_100"))
    simulator.process(image, source_token=image)

    params = _params(changed_sharpening, film_profile="kodak_ektachrome_100")
    simulator.update_params(params)
    result = simulator.process(image, source_token=image)
    assert _reused(simulator)
    np.testing.assert_allclose(result, _fresh(params, image), rtol=0, atol=1e-12)

    params = _params(changed_level, film_profile="kodak_ektachrome_100")
    simulator.update_params(params)
    result = simulator.process(image, source_token=image)
    assert not _reused(simulator)
    np.testing.assert_allclose(result, _fresh(params, image), rtol=0, atol=1e-12)
