#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Objects365 v2: 365 categories of everyday objects on 1.8M Flickr photos.

The terms allow academic use only, and forbid a redistribution of the images.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from typing import Self

import numpy as np
from labelformat.model.object_detection import ObjectDetectionInput
from upath import UPath

from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.sources.base import (
    BoxAttributeSource,
    BronzeSource,
    RawBox,
    RawImage,
)
from lakehouse_cv.sources.coco_json import (
    RawImageObjectDetectionInput,
    build_crowd_coverage,
    build_raw_box,
    iter_coco_items,
)
from lakehouse_cv.sources.objects365_files import (
    ANNOTATION_FILES,
    TEST_IMAGE_FILES,
    TRAIN_IMAGE_FILES,
    VAL_IMAGE_FILES,
)

# The test images ship no labels, so silver never reads them.
SPLITS = ("train", "val")

# The train labels name these images, but no archive holds them.
UNPUBLISHED_IMAGES = frozenset(
    {
        "patch6/objects365_v1_00320532.jpg",
        "patch6/objects365_v1_00320534.jpg",
        "patch16/objects365_v2_00908726.jpg",
    }
)

SPEC = DatasetSpec(
    name="objects365",
    homepage="https://www.objects365.org/",
    license="academic use only, Flickr images under a licence per image",
    commercial_use=False,
    splits=SPLITS,
    split_roles={"train": SplitRole.TRAIN, "val": SplitRole.VAL},
    notes="365 categories of everyday objects, with about 15 boxes per image.",
)


class Objects365Source(BronzeSource, BoxAttributeSource):
    spec = SPEC
    published_files = (
        *ANNOTATION_FILES,
        *TRAIN_IMAGE_FILES,
        *VAL_IMAGE_FILES,
        *TEST_IMAGE_FILES,
    )
    image_archives = tuple(
        file.path for file in (*TRAIN_IMAGE_FILES, *VAL_IMAGE_FILES, *TEST_IMAGE_FILES)
    )

    def image_root(self, bronze_dir: UPath, split: str) -> UPath:
        _check_split(split)
        return bronze_dir / split

    def open_labelformat_reader(
        self, bronze_dir: UPath, split: str
    ) -> ObjectDetectionInput:
        return RawImageObjectDetectionInput(
            read_images=partial(
                self.read_raw_images, bronze_dir=bronze_dir, split=split
            )
        )

    def read_raw_images(self, bronze_dir: UPath, split: str) -> Iterator[RawImage]:
        """Read every published image and every box on it, with its flags.

        `isreflected` stays in bronze, because a reflected object is a real one.
        """
        annotation_file = _annotation_file(bronze_dir=bronze_dir, split=split)
        class_name_by_id = {
            category["id"]: category["name"]
            for category in iter_coco_items(
                path=annotation_file, prefix="categories.item"
            )
        }
        packed_boxes = _PackedBoxes.read(annotation_file)
        for image in iter_coco_items(path=annotation_file, prefix="images.item"):
            file_name = _locate_image(file_name=image["file_name"], split=split)
            if file_name in UNPUBLISHED_IMAGES:
                continue
            boxes = packed_boxes.unpack_image(
                image_id=image["id"], class_name_by_id=class_name_by_id
            )
            yield RawImage(
                file_name=file_name,
                width=int(image["width"]),
                height=int(image["height"]),
                boxes=boxes,
                coverage=build_crowd_coverage(boxes),
            )


@dataclass(frozen=True)
class _PackedBoxes:
    """Every box of a split in arrays, sorted by image.

    Train has 25M boxes. They take about 1 GB here, and 9 GB as Python objects.
    """

    image_ids: np.ndarray
    category_ids: np.ndarray
    xywh: np.ndarray
    is_crowd: np.ndarray
    is_fake: np.ndarray

    @classmethod
    def read(cls, annotation_file: UPath) -> Self:
        image_ids = array("q")
        category_ids = array("h")
        xywh = array("d")
        is_crowd = array("b")
        is_fake = array("b")
        for annotation in iter_coco_items(
            path=annotation_file, prefix="annotations.item"
        ):
            image_ids.append(annotation["image_id"])
            category_ids.append(annotation["category_id"])
            xywh.extend(annotation["bbox"])
            is_crowd.append(annotation["iscrowd"])
            is_fake.append(annotation["isfake"])
        unsorted_ids = np.asarray(image_ids)
        # A stable sort keeps the published order of the boxes, which `box_id` digests.
        order = np.argsort(unsorted_ids, kind="stable")
        return cls(
            image_ids=unsorted_ids[order],
            category_ids=np.asarray(category_ids)[order],
            xywh=np.asarray(xywh).reshape(-1, 4)[order],
            is_crowd=np.asarray(is_crowd)[order],
            is_fake=np.asarray(is_fake)[order],
        )

    def unpack_image(
        self, *, image_id: int, class_name_by_id: dict[int, str]
    ) -> tuple[RawBox, ...]:
        start, end = np.searchsorted(self.image_ids, [image_id, image_id + 1])
        return tuple(
            build_raw_box(
                xywh=self.xywh[index].tolist(),
                source_class=class_name_by_id[int(self.category_ids[index])],
                attrs={
                    "attr_is_group_of": bool(self.is_crowd[index]),
                    # A fake object is a figure, a toy or a picture of one.
                    "attr_is_depiction": bool(self.is_fake[index]),
                },
            )
            for index in range(start, end)
        )


def _locate_image(*, file_name: str, split: str) -> str:
    """Return the path of an image under the image root of its split.

    The labels say `images/v1/patch8/<name>` in both splits. The val archives unpack
    there, but the train archives unpack to `patch8/<name>`.
    """
    if split == "val":
        return file_name
    return "/".join(file_name.rsplit("/", maxsplit=2)[-2:])


def _annotation_file(bronze_dir: UPath, split: str) -> UPath:
    _check_split(split)
    if split == "val":
        return bronze_dir / "val" / "zhiyuan_objv2_val.json"
    return bronze_dir / "train" / "zhiyuan_objv2_train" / "zhiyuan_objv2_train.json"


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"Unknown Objects365 split: {split}")
