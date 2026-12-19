#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The facts of one image file: its sha256, its size from the header, and its pHash.

The width and the height are as stored. The EXIF orientation is recorded, and not
applied. See ADR 0024.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import re
import struct

import numpy as np
from numpy.typing import NDArray
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

# Bump this when a fact of a file changes for the same bytes, such as the pHash. Every
# file is then read again.
MEDIA_BYTES_VERSION = "1"

EXIF_ORIENTATION_TAG = 274
PHASH_SIZE = 32
PHASH_LOW_FREQUENCIES = 8
# A JPEG decodes at a smaller scale, but at least at this size, for the pHash.
PHASH_DRAFT_SIZE = (128, 128)
# Pillow raises these for a file that it cannot decode. A corrupt file from the web
# raises some of the rarer ones, and must not stop a run over millions of files.
_DECODE_ERRORS = (
    UnidentifiedImageError,
    PILImage.DecompressionBombError,
    OSError,
    ValueError,
    SyntaxError,
    EOFError,
    IndexError,
    KeyError,
    TypeError,
    ZeroDivisionError,
    struct.error,
)


@dataclasses.dataclass(frozen=True)
class ImageFacts:
    sha256: str
    size: int
    width: int | None = None
    height: int | None = None
    format: str | None = None
    exif_orientation: int | None = None
    phash: int | None = None
    error: str | None = None


def read_image_facts(data: bytes) -> ImageFacts:
    """Read the facts of one file. A file that Pillow cannot read gets an error."""
    sha256 = hashlib.sha256(data).hexdigest()
    try:
        image = PILImage.open(io.BytesIO(data))
    except _DECODE_ERRORS as error:
        return ImageFacts(sha256=sha256, size=len(data), error=_describe(error))
    with image:
        header = ImageFacts(
            sha256=sha256,
            size=len(data),
            width=image.width,
            height=image.height,
            format=image.format,
            exif_orientation=_read_exif_orientation(image),
        )
        try:
            phash = compute_phash(image)
        except _DECODE_ERRORS as error:
            return dataclasses.replace(header, error=_describe(error))
    return dataclasses.replace(header, phash=phash)


def compute_phash(image: PILImage.Image) -> int:
    """Return the 64 bit pHash of an image, the first bit the most significant.

    The 32x32 grey image goes through a 2D DCT-II. Each of the 8x8 lowest frequencies
    gives a bit: whether it is above their median.
    """
    if image.format == "JPEG":
        image.draft("L", PHASH_DRAFT_SIZE)
    grey = image.convert("L").resize(
        (PHASH_SIZE, PHASH_SIZE), resample=PILImage.Resampling.LANCZOS
    )
    pixels = np.asarray(grey, dtype=np.float64)
    basis = _dct_basis(PHASH_SIZE)
    frequencies = basis @ pixels @ basis.T
    low = frequencies[:PHASH_LOW_FREQUENCIES, :PHASH_LOW_FREQUENCIES]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def _dct_basis(size: int) -> NDArray[np.float64]:
    """The orthonormal DCT-II matrix: row k holds the k-th cosine."""
    k = np.arange(size)[:, np.newaxis]
    n = np.arange(size)[np.newaxis, :]
    basis = np.sqrt(2 / size) * np.cos(np.pi * (2 * n + 1) * k / (2 * size))
    basis[0, :] = np.sqrt(1 / size)
    return basis


def _read_exif_orientation(image: PILImage.Image) -> int | None:
    try:
        orientation = image.getexif().get(EXIF_ORIENTATION_TAG)
    except (OSError, ValueError, SyntaxError):
        return None
    return (
        orientation if isinstance(orientation, int) and 1 <= orientation <= 8 else None
    )


def _describe(error: Exception) -> str:
    # Pillow names the stream with its address, which differs between runs.
    message = re.sub(pattern=r" ?<[^>]* at 0x[0-9a-f]+>", repl="", string=str(error))
    return f"{type(error).__name__}: {message}"
