#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The pixel groups: the annotation sets on the same pixels. See ADR 0024.

Gold merges the sets of one group. A set reads its pixels in the bronze of its image
source, and the image source decides the group. TextOCR ships the files of Open Images
in its own zips, so it is in the group `open_images`.
"""

from __future__ import annotations

from enum import StrEnum


class PixelGroup(StrEnum):
    COCO = "coco"
    OPEN_IMAGES = "open_images"
    HIERTEXT = "hiertext"
    WIDER_FACE = "wider_face"
    PP4AV = "pp4av"
    OBJECTS365 = "objects365"


PIXEL_GROUP_BY_IMAGE_SOURCE: dict[str, PixelGroup] = {
    "coco": PixelGroup.COCO,
    "open_images": PixelGroup.OPEN_IMAGES,
    "textocr": PixelGroup.OPEN_IMAGES,
    "hiertext": PixelGroup.HIERTEXT,
    "wider_face": PixelGroup.WIDER_FACE,
    "pp4av": PixelGroup.PP4AV,
    "objects365": PixelGroup.OBJECTS365,
}
