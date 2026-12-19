#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The facts of one image file: the sha256, the size from the header, and the pHash."""

import hashlib
import io

import numpy as np
import pytest
from PIL import Image as PILImage

from lakehouse_cv.transforms.image_bytes import read_image_facts

GOLDEN_PHASHES = {
    0: 0xAC4002C72E76FF99,
    1: 0xFE6EB943D4A0005F,
    2: 0x84FA9A386021BFDE,
}


def make_image(seed: int, size: tuple[int, int] = (320, 240)) -> PILImage.Image:
    """A smooth image of random colours, which a seed makes again."""
    rng = np.random.default_rng(seed)
    coarse = (rng.random((6, 8, 3)) * 255).astype(np.uint8)
    return PILImage.fromarray(coarse).resize(size, resample=PILImage.Resampling.BICUBIC)


def encode_image(
    image: PILImage.Image, image_format: str = "PNG", quality: int = 95
) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, quality=quality)
    return buffer.getvalue()


def _hamming(a: int | None, b: int | None) -> int:
    assert a is not None
    assert b is not None
    return (a ^ b).bit_count()


@pytest.mark.parametrize(argnames="seed", argvalues=sorted(GOLDEN_PHASHES))
def test_the_phash_of_a_seeded_image_is_the_golden_value(seed: int) -> None:
    facts = read_image_facts(encode_image(make_image(seed)))

    assert facts.phash == GOLDEN_PHASHES[seed]
    assert (facts.width, facts.height, facts.format) == (320, 240, "PNG")


def test_the_facts_are_the_same_for_the_same_bytes() -> None:
    data = encode_image(make_image(3), image_format="JPEG")

    facts = read_image_facts(data)

    assert facts == read_image_facts(data)
    assert facts.sha256 == hashlib.sha256(data).hexdigest()
    assert facts.size == len(data)


@pytest.mark.parametrize(argnames="seed", argvalues=range(5))
def test_a_recompressed_or_resized_copy_keeps_its_phash(seed: int) -> None:
    image = make_image(seed)
    original = read_image_facts(encode_image(image, image_format="JPEG"))

    recompressed = read_image_facts(
        encode_image(image, image_format="JPEG", quality=60)
    )
    resized = read_image_facts(
        encode_image(image.resize((160, 120)), image_format="JPEG")
    )

    assert _hamming(original.phash, recompressed.phash) <= 4
    assert _hamming(original.phash, resized.phash) <= 4


def test_different_images_differ_in_many_bits() -> None:
    phashes = [
        read_image_facts(encode_image(make_image(seed))).phash for seed in range(5)
    ]

    distances = [
        _hamming(a, b) for i, a in enumerate(phashes) for b in phashes[i + 1 :]
    ]

    assert min(distances) > 20


def test_a_corrupt_file_keeps_its_sha256_and_gets_an_error() -> None:
    data = b"not an image"

    facts = read_image_facts(data)

    assert facts.sha256 == hashlib.sha256(data).hexdigest()
    assert facts.phash is None
    assert facts.width is None
    assert facts.error == "UnidentifiedImageError: cannot identify image file"


def test_a_truncated_file_keeps_its_header_and_gets_an_error() -> None:
    data = encode_image(make_image(0, size=(640, 480)), image_format="JPEG")

    facts = read_image_facts(data[: len(data) // 2])

    assert (facts.width, facts.height) == (640, 480)
    assert facts.phash is None
    assert facts.error is not None


def test_the_exif_orientation_is_read_and_not_applied() -> None:
    image = make_image(0, size=(40, 20))
    exif = PILImage.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)

    facts = read_image_facts(buffer.getvalue())

    assert facts.exif_orientation == 6
    assert (facts.width, facts.height) == (40, 20)
