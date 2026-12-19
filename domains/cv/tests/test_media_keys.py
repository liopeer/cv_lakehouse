#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The keys that tie a silver file to its bytes, and each set to its pixel group."""

import pytest

from lakehouse_cv.contract.media_tables import (
    derive_bronze_file_name,
    derive_bronze_prefix,
)
from lakehouse_cv.contract.pixel_groups import PIXEL_GROUP_BY_IMAGE_SOURCE, PixelGroup
from lakehouse_cv.sources.source_registry import (
    IMAGE_SOURCE_BY_DATASET,
    IMAGE_SOURCES,
    PIXEL_GROUP_BY_DATASET,
    SOURCE_BY_NAME,
)


@pytest.mark.parametrize(
    argnames=("image_root", "bronze_path", "file_name", "expected"),
    argvalues=[
        ("bronze/coco", "bronze/coco", "train2017/1.jpg", "train2017/1.jpg"),
        ("bronze/coco/", "bronze/coco", "a.jpg", "a.jpg"),
        (
            "bronze/wider_face/WIDER_train/images",
            "bronze/wider_face",
            "0--Parade/a.jpg",
            "WIDER_train/images/0--Parade/a.jpg",
        ),
        (
            "s3://datasets/textocr/train_val_images/train_images",
            "s3://datasets/textocr",
            "abc.jpg",
            "train_val_images/train_images/abc.jpg",
        ),
        ("/data/open_images/test", "/data/open_images/", "ccc.jpg", "test/ccc.jpg"),
    ],
)
def test_a_silver_file_name_is_named_under_its_bronze_copy(
    image_root: str, bronze_path: str, file_name: str, expected: str
) -> None:
    assert (
        derive_bronze_file_name(
            image_root=image_root, bronze_path=bronze_path, file_name=file_name
        )
        == expected
    )


def test_an_image_root_outside_the_copy_is_rejected() -> None:
    with pytest.raises(expected_exception=ValueError, match="not under"):
        derive_bronze_prefix(image_root="bronze/cocoa/x", bronze_path="bronze/coco")


def test_every_dataset_reads_an_image_source_with_a_pixel_group() -> None:
    assert set(IMAGE_SOURCE_BY_DATASET) == set(SOURCE_BY_NAME)
    assert set(IMAGE_SOURCES) == set(PIXEL_GROUP_BY_IMAGE_SOURCE)
    assert set(IMAGE_SOURCE_BY_DATASET.values()) <= set(IMAGE_SOURCES)


def test_the_pixel_groups_hold_the_sets_on_the_same_pixels() -> None:
    members: dict[PixelGroup, set[str]] = {}
    for dataset, group in PIXEL_GROUP_BY_DATASET.items():
        members.setdefault(group, set()).add(dataset)
    assert members == {
        PixelGroup.COCO: {"coco", "lvis", "coco_wholebody"},
        PixelGroup.OPEN_IMAGES: {"open_images", "textocr"},
        PixelGroup.HIERTEXT: {"hiertext"},
        PixelGroup.WIDER_FACE: {"wider_face"},
        PixelGroup.PP4AV: {"pp4av"},
    }
