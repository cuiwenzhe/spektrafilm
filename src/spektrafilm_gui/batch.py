"""Film simulation from the command line, with the GUI's default settings.

    spektrafilm-run photo.jpg                 -> photo_spektrafilm.jpg
    spektrafilm-run a.tif b.nef -o out/       -> out/a_spektrafilm.jpg, ...
    spektrafilm-run shots/ --film kodak_portra_400 --format tif

Each image goes through the same steps as "load, then Scan" in the GUI with
nothing touched: the colour space is read from the file (sRGB when the file
says nothing), RAW files are developed with as-shot white balance, and the
result is saved as sRGB with the source's metadata.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

RAW_EXTENSIONS = frozenset({
    '.3fr', '.arw', '.cr2', '.cr3', '.crw', '.dcr', '.dng', '.erf', '.iiq', '.kdc', '.mef', '.mos', '.mrw',
    '.nef', '.nrw', '.orf', '.pef', '.raf', '.raw', '.rw2', '.rwl', '.sr2', '.srf', '.srw', '.x3f',
})
IMAGE_EXTENSIONS = frozenset({'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.exr'})
OUTPUT_FORMATS = ('jpg', 'png', 'tif', 'exr')
OUTPUT_SUFFIX = '_spektrafilm'
OUTPUT_COLOR_SPACE = 'sRGB'
# RAW files have no colour space of their own; they are developed into this one.
RAW_WORKING_COLOR_SPACE = 'ProPhoto RGB'


def _cuda_is_usable() -> bool:
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no cupy, no driver, no device: all mean "use the CPU"
        return False


def select_device(device: str) -> str:
    """Resolve ``auto`` and publish the choice the way the GUI reads it."""
    if device == 'auto':
        device = os.environ.get('SPEKTRAFILM_DEVICE') or ('cuda' if _cuda_is_usable() else 'cpu')
    os.environ['SPEKTRAFILM_DEVICE'] = device
    if device == 'cuda':
        os.environ.setdefault('SPEKTRAFILM_DTYPE', 'float32')
    return device


def collect_inputs(paths: list[str]) -> list[Path]:
    """Expand directories (not recursively) into the images they hold."""
    known = RAW_EXTENSIONS | IMAGE_EXTENSIONS
    inputs: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            inputs.extend(sorted(
                child for child in path.iterdir()
                if child.is_file() and child.suffix.lower() in known and not child.stem.endswith(OUTPUT_SUFFIX)
            ))
        else:
            inputs.append(path)
    return inputs


def output_path(source: Path, output: str | None, output_format: str, *, single: bool) -> Path:
    name = f'{source.stem}{OUTPUT_SUFFIX}.{output_format}'
    if output is None:
        return source.with_name(name)
    target = Path(output)
    if single and target.suffix.lower() in IMAGE_EXTENSIONS and not target.is_dir():
        return target
    return target / name


def load_input(path: Path) -> tuple[np.ndarray, str, bool, str]:
    """Return the pixels, their colour space, whether they are CCTF encoded,
    and a note on where the colour space came from."""
    if path.suffix.lower() in RAW_EXTENSIONS:
        from spektrafilm.utils.raw_file_processor import load_and_process_raw_file

        image = load_and_process_raw_file(
            str(path), white_balance='as_shot', output_colorspace=RAW_WORKING_COLOR_SPACE, output_cctf_encoding=False,
        )
        return image, RAW_WORKING_COLOR_SPACE, False, 'raw file'

    from spektrafilm.utils.color_space_detect import detect_color_space
    from spektrafilm.utils.io import load_image_oiio

    image = np.asarray(load_image_oiio(str(path)))
    if image.shape[-1] < 3:
        image = np.repeat(image[..., :1], 3, axis=-1)
    detected = detect_color_space(str(path))
    return image[..., :3], detected.color_space, detected.cctf_encoded, detected.note


def default_params(film: str | None, paper: str | None):
    """The parameters a fresh GUI would scan with."""
    from spektrafilm_gui.params_mapper import build_params_from_state
    from spektrafilm_gui.state import DEFAULT_FILM_STOCK, DEFAULT_PRINT_PAPER, build_default_gui_state

    state = build_default_gui_state(
        film_stock=film or DEFAULT_FILM_STOCK,
        print_paper=paper or DEFAULT_PRINT_PAPER,
    )
    params = build_params_from_state(state)
    params.settings.preview_mode = False
    return params


def simulate_file(source: Path, target: Path, *, film: str | None, paper: str | None, simulator=None):
    """Run one image and save it. Returns the simulator, for the next image."""
    from spektrafilm.runtime.api import Simulator, digest_params
    from spektrafilm.utils.io import read_image_metadata, save_image_oiio, write_image_metadata

    image, color_space, cctf_encoded, note = load_input(source)
    params = default_params(film, paper)
    params.io.input_color_space = color_space
    params.io.input_cctf_decoding = cctf_encoded
    params.io.output_color_space = OUTPUT_COLOR_SPACE
    params = digest_params(params)

    if simulator is None:
        simulator = Simulator(params)
    else:
        simulator.update_params(params)
    result = np.asarray(simulator.process(np.double(image)))

    target.parent.mkdir(parents=True, exist_ok=True)
    save_image_oiio(str(target), result, color_space=OUTPUT_COLOR_SPACE, cctf_encoding=True)
    try:
        write_image_metadata(
            str(target), read_image_metadata(str(source)),
            saving_color_space=OUTPUT_COLOR_SPACE, saving_cctf_encoding=True,
        )
    except Exception as exc:  # the picture is saved; metadata is a nicety
        print(f'  metadata not copied: {exc}', file=sys.stderr)

    height, width = result.shape[:2]
    transfer = 'encoded' if cctf_encoded else 'linear'
    print(f'  input: {width}x{height}, {color_space} {transfer} ({note})')
    return simulator


def _stock_names() -> tuple[list[str], list[str]]:
    from spektrafilm.model.stocks import FilmStocks, PrintPapers

    return [stock.value for stock in FilmStocks], [paper.value for paper in PrintPapers]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='spektrafilm-run',
        description='Film simulation of image files with the default settings.',
    )
    parser.add_argument('inputs', nargs='*', help='image or RAW files, or folders of them')
    parser.add_argument('-o', '--output', help='output file (one input) or folder; default: next to each input')
    parser.add_argument('--format', choices=OUTPUT_FORMATS, default='jpg', help='output format (default: jpg)')
    parser.add_argument('--film', help='film stock (default: the GUI default)')
    parser.add_argument('--paper', help='print paper (default: the GUI default)')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='auto uses the GPU when one is usable (default)')
    parser.add_argument('--list-stocks', action='store_true', help='print the film stocks and print papers, then exit')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_stocks:
        films, papers = _stock_names()
        print('film stocks:\n  ' + '\n  '.join(films))
        print('print papers:\n  ' + '\n  '.join(papers))
        return 0

    inputs = collect_inputs(args.inputs)
    if not inputs:
        parser.error('no input images')
    if args.film or args.paper:
        films, papers = _stock_names()
        if args.film and args.film not in films:
            parser.error(f'unknown film stock {args.film!r}; see --list-stocks')
        if args.paper and args.paper not in papers:
            parser.error(f'unknown print paper {args.paper!r}; see --list-stocks')

    device = select_device(args.device)
    print(f'device: {device}')

    simulator = None
    failures = 0
    for source in inputs:
        target = output_path(source, args.output, args.format, single=len(inputs) == 1)
        print(f'{source}')
        started = time.perf_counter()
        try:
            simulator = simulate_file(source, target, film=args.film, paper=args.paper, simulator=simulator)
        except Exception as exc:  # keep going: one bad file must not stop a batch
            failures += 1
            simulator = None
            print(f'  FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
            continue
        print(f'  saved: {target} ({time.perf_counter() - started:.1f} s)')

    if failures:
        print(f'{failures} of {len(inputs)} failed', file=sys.stderr)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
