import importlib.resources as pkg_resources

import numpy as np
import OpenImageIO as oiio
import pytest

from spektrafilm.utils.color_space_detect import (
    SUPPORTED_COLOR_SPACES,
    color_space_from_icc,
    detect_color_space,
)
from spektrafilm.utils.io import save_image_oiio


def _icc(relative_path: str) -> bytes:
    return pkg_resources.files('spektrafilm.data.icc').joinpath(*relative_path.split('/')).read_bytes()


@pytest.mark.parametrize(
    ('relative_path', 'color_space', 'cctf_encoded'),
    [
        ('ellelstone/sRGB-elle-V2-srgbtrc.icc', 'sRGB', True),
        ('ellelstone/sRGB-elle-V4-g10.icc', 'sRGB', False),
        ('saucecontrol/sRGB-v2-nano.icc', 'sRGB', True),
        ('saucecontrol/Rec709-v4.icc', 'sRGB', True),
        ('ellelstone/ClayRGB-elle-V2-g22.icc', 'Adobe RGB (1998)', True),
        ('saucecontrol/AdobeCompat-v4.icc', 'Adobe RGB (1998)', True),
        ('ellelstone/LargeRGB-elle-V2-g18.icc', 'ProPhoto RGB', True),
        ('ellelstone/LargeRGB-elle-V2-g10.icc', 'ProPhoto RGB', False),
        ('saucecontrol/ProPhoto-v4.icc', 'ProPhoto RGB', True),
        ('ellelstone/Rec2020-elle-V2-rec709.icc', 'ITU-R BT.2020', True),
        ('saucecontrol/Rec2020Compat-v2-micro.icc', 'ITU-R BT.2020', True),
        ('ellelstone/ACES-elle-V2-g10.icc', 'ACES2065-1', False),
        ('saucecontrol/DisplayP3-v2-micro.icc', 'Display P3', True),
        ('saucecontrol/DisplayP3Compat-v4.icc', 'Display P3', True),
        ('saucecontrol/DCI-P3-v4.icc', 'DCI-P3', True),
    ],
)
def test_icc_profile_of_a_supported_space_is_recognised(relative_path, color_space, cctf_encoded) -> None:
    detected = color_space_from_icc(_icc(relative_path))

    assert detected is not None
    assert (detected.color_space, detected.cctf_encoded, detected.source) == (color_space, cctf_encoded, 'icc')


@pytest.mark.parametrize(
    'relative_path',
    [
        'ellelstone/ACEScg-elle-V2-g10.icc',       # RGB, but not a space the app offers
        'saucecontrol/Rec601PAL-v4.icc',           # close to sRGB, yet a different space
        'saucecontrol/WideGamutCompat-v2.icc',
        'ellelstone/Gray-elle-V2-g22.icc',         # not RGB
        'saucecontrol/CGATS001Compat-v2-micro.icc',  # CMYK
    ],
)
def test_other_icc_profiles_are_not_matched(relative_path) -> None:
    assert color_space_from_icc(_icc(relative_path)) is None


@pytest.mark.parametrize('garbage', [b'', b'not a profile', bytes(200)])
def test_garbage_is_not_an_icc_profile(garbage) -> None:
    assert color_space_from_icc(garbage) is None


def test_truncated_icc_profile_is_rejected() -> None:
    profile = _icc('ellelstone/sRGB-elle-V2-srgbtrc.icc')
    assert color_space_from_icc(profile[: len(profile) // 2]) is None


@pytest.mark.parametrize('extension', ['tif', 'jpg', 'png'])
@pytest.mark.parametrize(
    ('color_space', 'cctf_encoded'),
    [
        ('sRGB', True),
        ('sRGB', False),
        ('Adobe RGB (1998)', True),
        ('ProPhoto RGB', True),
        ('ProPhoto RGB', False),
        ('ITU-R BT.2020', True),
        ('ACES2065-1', False),
        ('Display P3', True),
        ('DCI-P3', True),
    ],
)
def test_files_saved_by_the_app_are_read_back(tmp_path, extension, color_space, cctf_encoded) -> None:
    path = str(tmp_path / f'image.{extension}')
    save_image_oiio(path, np.full((4, 4, 3), 0.5), bit_depth=16, color_space=color_space, cctf_encoding=cctf_encoded)

    detected = detect_color_space(path)

    assert color_space in SUPPORTED_COLOR_SPACES
    assert (detected.color_space, detected.cctf_encoded, detected.source) == (color_space, cctf_encoded, 'icc')
    assert detected.detected


@pytest.mark.parametrize(
    ('extension', 'bit_depth', 'cctf_encoded'),
    [('tif', 16, True), ('png', 8, True), ('jpg', 8, True), ('tif', 32, False), ('exr', 32, False)],
)
def test_untagged_file_is_srgb_and_linear_only_when_float(tmp_path, extension, bit_depth, cctf_encoded) -> None:
    path = str(tmp_path / f'image.{extension}')
    save_image_oiio(path, np.full((4, 4, 3), 0.5), bit_depth=bit_depth)

    detected = detect_color_space(path)

    assert (detected.color_space, detected.cctf_encoded, detected.source) == ('sRGB', cctf_encoded, 'default')
    assert not detected.detected


def _write(path: str, attributes: dict[str, object], pixel_type: str = 'uint8') -> None:
    spec = oiio.ImageSpec(4, 4, 3, pixel_type)
    for name, value in attributes.items():
        if isinstance(value, tuple):
            type_desc, data = value
            spec.attribute(name, type_desc, data)
        else:
            spec.attribute(name, value)
    output = oiio.ImageOutput.create(path)
    assert output.open(path, spec)
    assert output.write_image(np.full((4, 4, 3), 0.5, dtype=np.float32))
    output.close()


def test_unsupported_icc_profile_falls_back_to_srgb_and_says_why(tmp_path) -> None:
    path = str(tmp_path / 'image.tif')
    profile = np.frombuffer(_icc('ellelstone/ACEScg-elle-V2-g10.icc'), dtype=np.uint8)
    _write(path, {'ICCProfile': (oiio.TypeDesc(f'uint8[{len(profile)}]'), profile)})

    detected = detect_color_space(path)

    assert (detected.color_space, detected.cctf_encoded, detected.source) == ('sRGB', True, 'default')
    assert 'not a supported colour space' in detected.note


def test_exr_chromaticities_are_matched_as_linear(tmp_path) -> None:
    path = str(tmp_path / 'image.exr')
    rec2020 = (0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290)
    _write(path, {'chromaticities': (oiio.TypeDesc('float[8]'), rec2020)}, pixel_type='half')

    detected = detect_color_space(path)

    assert (detected.color_space, detected.cctf_encoded, detected.source) == ('ITU-R BT.2020', False, 'chromaticities')


def test_exif_srgb_tag_is_used_when_there_is_no_profile(tmp_path) -> None:
    path = str(tmp_path / 'image.jpg')
    _write(path, {'Exif:ColorSpace': 1})

    detected = detect_color_space(path)

    assert (detected.color_space, detected.cctf_encoded, detected.source) == ('sRGB', True, 'exif')


def test_exif_adobe_rgb_interoperability_index_is_used(tmp_path) -> None:
    import exiv2

    path = str(tmp_path / 'image.jpg')
    _write(path, {'Exif:ColorSpace': 65535})
    image = exiv2.ImageFactory.open(path)
    image.readMetadata()
    exif = image.exifData()
    exif['Exif.Photo.ColorSpace'] = 65535
    exif['Exif.Iop.InteroperabilityIndex'] = 'R03'
    image.writeMetadata()

    detected = detect_color_space(path)

    assert (detected.color_space, detected.cctf_encoded, detected.source) == ('Adobe RGB (1998)', True, 'exif')


def test_missing_file_falls_back_to_srgb(tmp_path) -> None:
    detected = detect_color_space(str(tmp_path / 'missing.png'))

    assert (detected.color_space, detected.cctf_encoded, detected.source) == ('sRGB', True, 'default')
