#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The registry of every bronze source."""

from __future__ import annotations

from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.pixel_groups import PIXEL_GROUP_BY_IMAGE_SOURCE, PixelGroup
from lakehouse_cv.sources.base import AnnotationOnlySource, BronzeSource
from lakehouse_cv.sources.coco import CocoSource
from lakehouse_cv.sources.coco_wholebody import CocoWholeBodySource
from lakehouse_cv.sources.hiertext import HierTextSource
from lakehouse_cv.sources.lvis import LvisSource
from lakehouse_cv.sources.objects365 import Objects365Source
from lakehouse_cv.sources.open_images import OpenImagesSource
from lakehouse_cv.sources.pp4av import PP4AVSource
from lakehouse_cv.sources.textocr import TextOcrSource
from lakehouse_cv.sources.wider_face import WiderFaceSource

SOURCE_BY_NAME: dict[str, BronzeSource] = {
    source.spec.name: source
    for source in (
        OpenImagesSource(),
        WiderFaceSource(),
        PP4AVSource(),
        CocoSource(),
        LvisSource(),
        CocoWholeBodySource(),
        TextOcrSource(),
        HierTextSource(),
        Objects365Source(),
    )
}

SPEC_BY_NAME: dict[str, DatasetSpec] = {
    name: source.spec for name, source in SOURCE_BY_NAME.items()
}

# The bronze source that holds the image files of each dataset.
IMAGE_SOURCE_BY_DATASET: dict[str, str] = {
    name: (
        source.image_source_name if isinstance(source, AnnotationOnlySource) else name
    )
    for name, source in SOURCE_BY_NAME.items()
}

IMAGE_SOURCES: tuple[str, ...] = tuple(
    name for name in SOURCE_BY_NAME if IMAGE_SOURCE_BY_DATASET[name] == name
)

PIXEL_GROUP_BY_DATASET: dict[str, PixelGroup] = {
    name: PIXEL_GROUP_BY_IMAGE_SOURCE[image_source]
    for name, image_source in IMAGE_SOURCE_BY_DATASET.items()
}
