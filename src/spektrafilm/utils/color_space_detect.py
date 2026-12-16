"""Guess the RGB colour space of an image file from what the file says.

Pixels alone do not tell which colour space they are in; the file's metadata
does. In order of trust:

1. an embedded ICC profile (primaries and tone curve),
2. OpenEXR ``chromaticities`` (EXR pixels are linear by definition),
3. the EXIF ``ColorSpace`` tag (sRGB, or "uncalibrated" plus the ``R03``
   interoperability index that cameras write for Adobe RGB),
4. nothing: sRGB, the convention for untagged images.

Only the colour spaces the application can process are reported; a profile
that describes anything else (a monitor, a printer, a vendor space) falls back
to sRGB and says so in ``DetectedColorSpace.note``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SUPPORTED_COLOR_SPACES = (
    "sRGB",
    "DCI-P3",
    "Display P3",
    "Adobe RGB (1998)",
    "ITU-R BT.2020",
    "ProPhoto RGB",
    "ACES2065-1",
)
DEFAULT_COLOR_SPACE = "sRGB"

# Largest distance, in CIE xy, between a file's primaries and a known colour
# space's for the two to count as the same. Profiles of one colour space from
# different vendors agree to about 0.002; Rec.601 PAL, the nearest space that
# is not sRGB, is 0.01 from it.
_XY_TOLERANCE = 0.005
# How far a sampled tone curve may stray from the identity and still be linear.
_LINEAR_CURVE_TOLERANCE = 0.01

_ICC_D50_XYZ = np.array([0.9642, 1.0, 0.8249])
_EXIF_COLORSPACE_SRGB = 1
_EXIF_COLORSPACE_UNCALIBRATED = 65535
_FLOAT_FORMATS = ("half", "float", "double")


@dataclass(frozen=True, slots=True)
class DetectedColorSpace:
    """What a file says about its colour space.

    ``source`` is ``'icc'``, ``'chromaticities'``, ``'exif'`` or ``'default'``
    (nothing usable in the file). ``note`` is a short human-readable account.
    """

    color_space: str
    cctf_encoded: bool
    source: str
    note: str

    @property
    def detected(self) -> bool:
        return self.source != "default"


################################################################################
# Known colour spaces
################################################################################


def _xy(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    total = xyz.sum(axis=-1, keepdims=True)
    return xyz[..., :2] / np.where(total == 0.0, 1.0, total)


@lru_cache(maxsize=1)
def _known_primaries() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per colour space: xy of its primaries and white as defined, shape (4, 2),
    and xy of its primaries after Bradford adaptation to the ICC D50 white,
    shape (3, 2), which is what an ICC profile's colorant tags hold."""
    import colour

    known = {}
    for name in SUPPORTED_COLOR_SPACES:
        space = colour.RGB_COLOURSPACES[name]
        native = np.vstack([np.asarray(space.primaries), np.asarray(space.whitepoint)])
        white_xyz = colour.xy_to_XYZ(space.whitepoint)
        adaptation = colour.adaptation.matrix_chromatic_adaptation_VonKries(
            white_xyz, _ICC_D50_XYZ, transform="Bradford"
        )
        to_d50 = adaptation @ np.asarray(space.matrix_RGB_to_XYZ)
        known[name] = (native, _xy(to_d50.T))
    return known


def _closest(points: np.ndarray, index: int) -> tuple[str | None, float]:
    best_name, best_distance = None, np.inf
    for name, references in _known_primaries().items():
        reference = references[index]
        distance = float(np.max(np.linalg.norm(points - reference[: len(points)], axis=-1)))
        if distance < best_distance:
            best_name, best_distance = name, distance
    if best_distance > _XY_TOLERANCE:
        return None, best_distance
    return best_name, best_distance


################################################################################
# ICC profiles
################################################################################


def _icc_tags(profile: bytes) -> dict[bytes, bytes]:
    if len(profile) < 132 or profile[36:40] != b"acsp":
        raise ValueError("not an ICC profile")
    (count,) = struct.unpack_from(">I", profile, 128)
    tags = {}
    for index in range(count):
        signature, offset, size = struct.unpack_from(">4sII", profile, 132 + 12 * index)
        if offset + size > len(profile):
            raise ValueError("truncated ICC profile")
        tags[signature] = profile[offset : offset + size]
    return tags


def _icc_xyz(tag: bytes) -> np.ndarray:
    if tag[:4] != b"XYZ " or len(tag) < 20:
        raise ValueError("not an XYZ tag")
    return np.array(struct.unpack_from(">3i", tag, 8), dtype=np.float64) / 65536.0


def _icc_curve_is_linear(tag: bytes) -> bool:
    kind = tag[:4]
    if kind == b"curv":
        (count,) = struct.unpack_from(">I", tag, 8)
        if count == 0:
            return True
        if count == 1:
            (gamma,) = struct.unpack_from(">H", tag, 12)
            return abs(gamma / 256.0 - 1.0) < _LINEAR_CURVE_TOLERANCE
        samples = np.frombuffer(tag, dtype=">u2", count=count, offset=12) / 65535.0
        identity = np.linspace(0.0, 1.0, count)
        return bool(np.max(np.abs(samples - identity)) < _LINEAR_CURVE_TOLERANCE)
    if kind == b"para":
        (function,) = struct.unpack_from(">H", tag, 8)
        if function != 0:
            return False
        (gamma,) = struct.unpack_from(">i", tag, 12)
        return abs(gamma / 65536.0 - 1.0) < _LINEAR_CURVE_TOLERANCE
    raise ValueError("unknown tone curve type")


def _icc_text(tag: bytes | None) -> str:
    if not tag:
        return ""
    try:
        if tag[:4] == b"desc":
            (length,) = struct.unpack_from(">I", tag, 8)
            return tag[12 : 12 + length].split(b"\x00")[0].decode("ascii", "replace").strip()
        if tag[:4] == b"mluc":
            count, _record = struct.unpack_from(">II", tag, 8)
            if count:
                length, offset = struct.unpack_from(">II", tag, 20)
                return tag[offset : offset + length].decode("utf-16-be", "replace").strip()
    except (struct.error, UnicodeDecodeError):
        pass
    return ""


def color_space_from_icc(profile: bytes) -> DetectedColorSpace | None:
    """Match an ICC profile against the supported colour spaces.

    Returns ``None`` when the profile is not a matrix RGB profile of one of
    them, or cannot be parsed.
    """
    try:
        tags = _icc_tags(bytes(profile))
        if bytes(profile[16:20]) != b"RGB ":
            return None
        colorants = np.array([_icc_xyz(tags[key]) for key in (b"rXYZ", b"gXYZ", b"bXYZ")])
        name, _distance = _closest(_xy(colorants), index=1)
        if name is None:
            return None
        linear = all(_icc_curve_is_linear(tags[key]) for key in (b"rTRC", b"gTRC", b"bTRC"))
    except (KeyError, ValueError, struct.error):
        return None

    description = _icc_text(tags.get(b"desc")) or name
    curve = "linear" if linear else "encoded"
    return DetectedColorSpace(name, not linear, "icc", f"ICC profile '{description}' ({curve})")


def icc_profile_description(profile: bytes) -> str:
    try:
        return _icc_text(_icc_tags(bytes(profile)).get(b"desc"))
    except (ValueError, struct.error):
        return ""


################################################################################
# Files
################################################################################


def _attribute(spec, name: str):
    try:
        return spec.getattribute(name)
    except Exception:  # OpenImageIO raises several unrelated types here
        return None


def _exif_interoperability_index(filename: str) -> str:
    try:
        import exiv2

        image = exiv2.ImageFactory.open(filename)
        image.readMetadata()
        exif = image.exifData()
        datum = exif.findKey(exiv2.ExifKey("Exif.Iop.InteroperabilityIndex"))
        if datum == exif.end():
            return ""
        return str(datum.toString()).strip()
    except Exception:
        return ""


def detect_color_space(filename: str) -> DetectedColorSpace:
    """Read ``filename``'s metadata and report its colour space.

    Never raises for an unreadable or untagged file: the answer is then sRGB
    with ``source == 'default'``. Float files with no tag are reported as
    linear, 8 and 16 bit integer ones as encoded.
    """
    import OpenImageIO as oiio

    image_input = oiio.ImageInput.open(filename)
    if not image_input:
        oiio.geterror()  # clear it, or OpenImageIO complains at exit
        return DetectedColorSpace(DEFAULT_COLOR_SPACE, True, "default", "file could not be inspected")
    try:
        spec = image_input.spec()
        is_float = str(spec.format) in _FLOAT_FORMATS
        is_exr = image_input.format_name() == "openexr"
        icc = _attribute(spec, "ICCProfile")
        chromaticities = _attribute(spec, "chromaticities")
        exif_color_space = _attribute(spec, "Exif:ColorSpace")
    finally:
        image_input.close()

    unknown_profile = ""
    if icc is not None and len(icc):
        profile = np.asarray(icc, dtype=np.uint8).tobytes()
        detected = color_space_from_icc(profile)
        if detected is not None:
            return detected
        unknown_profile = icc_profile_description(profile) or "unnamed"

    if chromaticities is not None and len(chromaticities) == 8:
        name, _distance = _closest(np.asarray(chromaticities, dtype=np.float64).reshape(4, 2), index=0)
        if name is not None:
            return DetectedColorSpace(name, not (is_exr or is_float), "chromaticities", "chromaticities attribute")

    if not unknown_profile:
        if exif_color_space == _EXIF_COLORSPACE_SRGB:
            return DetectedColorSpace("sRGB", True, "exif", "EXIF ColorSpace tag")
        if exif_color_space == _EXIF_COLORSPACE_UNCALIBRATED and _exif_interoperability_index(filename) == "R03":
            return DetectedColorSpace("Adobe RGB (1998)", True, "exif", "EXIF interoperability index R03")

    if unknown_profile:
        note = f"ICC profile '{unknown_profile}' is not a supported colour space"
    else:
        note = "no colour space information in the file"
    return DetectedColorSpace(DEFAULT_COLOR_SPACE, not is_float, "default", note)
