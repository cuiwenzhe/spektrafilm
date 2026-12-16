from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spektrafilm.utils.io import load_image_oiio, save_image_oiio
from spektrafilm_gui import batch


def test_collect_inputs_expands_folders_and_skips_previous_outputs(tmp_path) -> None:
    for name in ('b.tif', 'a.JPG', 'c.nef', 'notes.txt', 'a_spektrafilm.jpg'):
        (tmp_path / name).write_bytes(b'')
    (tmp_path / 'sub').mkdir()
    single = tmp_path / 'elsewhere.png'

    inputs = batch.collect_inputs([str(tmp_path), str(single)])

    assert [path.name for path in inputs] == ['a.JPG', 'b.tif', 'c.nef', 'elsewhere.png']


@pytest.mark.parametrize(
    ('output', 'single', 'expected'),
    [
        (None, True, 'shots/photo_spektrafilm.jpg'),
        ('out', True, 'out/photo_spektrafilm.jpg'),
        ('out/final.tif', True, 'out/final.tif'),
        ('out/final.tif', False, 'out/final.tif/photo_spektrafilm.jpg'),
    ],
)
def test_output_path(output, single, expected) -> None:
    assert batch.output_path(Path('shots/photo.png'), output, 'jpg', single=single) == Path(expected)


def test_select_device_publishes_the_choice(monkeypatch) -> None:
    monkeypatch.delenv('SPEKTRAFILM_DEVICE', raising=False)
    monkeypatch.delenv('SPEKTRAFILM_DTYPE', raising=False)
    monkeypatch.setattr(batch, '_cuda_is_usable', lambda: False)

    assert batch.select_device('auto') == 'cpu'
    assert batch.os.environ['SPEKTRAFILM_DEVICE'] == 'cpu'
    assert 'SPEKTRAFILM_DTYPE' not in batch.os.environ

    monkeypatch.setattr(batch, '_cuda_is_usable', lambda: True)
    monkeypatch.delenv('SPEKTRAFILM_DEVICE')
    assert batch.select_device('auto') == 'cuda'
    assert batch.os.environ['SPEKTRAFILM_DTYPE'] == 'float32'


def test_load_input_reads_the_colour_space_and_widens_grey_images(tmp_path, monkeypatch) -> None:
    path = tmp_path / 'tagged.tif'
    save_image_oiio(str(path), np.full((4, 6, 3), 0.5), color_space='Adobe RGB (1998)', cctf_encoding=True)

    image, color_space, cctf_encoded, _note = batch.load_input(path)

    assert image.shape == (4, 6, 3)
    assert (color_space, cctf_encoded) == ('Adobe RGB (1998)', True)

    import spektrafilm.utils.io as io_module
    monkeypatch.setattr(io_module, 'load_image_oiio', lambda filename: np.full((4, 6, 1), 0.5))
    grey, _color_space, _encoded, _note = batch.load_input(path)
    assert grey.shape == (4, 6, 3)


def test_default_params_are_a_full_scan_of_the_gui_defaults() -> None:
    from spektrafilm_gui.state import DEFAULT_FILM_STOCK, DEFAULT_PRINT_PAPER

    params = batch.default_params(None, None)

    assert params.film.info.stock == DEFAULT_FILM_STOCK
    assert params.print.info.stock == DEFAULT_PRINT_PAPER
    assert params.settings.preview_mode is False


def test_main_simulates_and_saves_next_to_the_input(tmp_path, monkeypatch, capsys) -> None:
    import spektrafilm.runtime.api as api

    seen: dict[str, object] = {}

    class FakeSimulator:
        def __init__(self, params):
            seen['params'] = params

        def process(self, image):
            seen['image'] = image
            return np.clip(image * 0.5, 0.0, 1.0)

    monkeypatch.setattr(api, 'Simulator', FakeSimulator)
    source = tmp_path / 'photo.png'
    save_image_oiio(str(source), np.full((4, 6, 3), 0.8), color_space='sRGB', cctf_encoding=True)

    assert batch.main([str(source), '--device', 'cpu', '--format', 'tif']) == 0

    result = load_image_oiio(str(tmp_path / 'photo_spektrafilm.tif'))
    assert result.shape == (4, 6, 3)
    np.testing.assert_allclose(result, 0.4, atol=1e-2)
    assert seen['params'].io.input_color_space == 'sRGB'
    assert seen['params'].io.input_cctf_decoding is True
    assert seen['image'].dtype == np.float64
    assert 'saved:' in capsys.readouterr().out


def test_main_reports_a_bad_file_and_keeps_going(tmp_path, capsys) -> None:
    missing = tmp_path / 'missing.png'

    assert batch.main([str(missing), '--device', 'cpu']) == 1
    assert 'FAILED' in capsys.readouterr().err


def test_main_rejects_an_unknown_film() -> None:
    with pytest.raises(SystemExit):
        batch.main(['x.png', '--film', 'not_a_film'])
