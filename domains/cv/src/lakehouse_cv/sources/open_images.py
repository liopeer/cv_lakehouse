#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Open Images V7, every file that its download page links to.

This is the only large box source for both faces and licence plates whose licence allows
commercial use. Annotations are CC-BY-4.0 and the images are CC-BY-2.0.

Bronze holds every annotation file byte for byte and every image tar, unpacked. The
readers here use the box CSVs, the verified image labels and the images. Everything else
waits in bronze for a consumer.
"""

from __future__ import annotations

import csv
import json
from argparse import ArgumentParser
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched, groupby
from operator import itemgetter

import pyarrow as pa
import pyarrow.csv as pa_csv
from labelformat.model.bounding_box import BoundingBox, BoundingBoxFormat
from labelformat.model.category import Category
from labelformat.model.image import Image
from labelformat.model.object_detection import (
    ImageObjectDetection,
    ObjectDetectionInput,
    SingleObjectDetection,
)
from upath import UPath

from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.sources.base import (
    BoxAttributeSource,
    BronzeSource,
    FileImageSizeReader,
    ImageSizeReader,
    ImageSizeSource,
    RawBox,
    RawCoverage,
    RawImage,
    read_image_size,
)
from lakehouse_cv.sources.open_images_files import IMAGE_TARS, OPEN_IMAGES_FILES


def freebase_category(mid: str) -> Category:
    """Name a bronze category by its Freebase id.

    Silver resolves a category by name, so the id here never reaches a file.
    """
    return Category(id=0, name=mid)


BOX_CSV_NAME = {
    "train": "oidv6-train-annotations-bbox.csv",
    "validation": "validation-annotations-bbox.csv",
    "test": "test-annotations-bbox.csv",
}
# The image labels that annotators verified, on the classes with boxes.
HUMAN_LABEL_CSV_NAME = {
    "train": "train-annotations-human-imagelabels-boxable.csv",
    "validation": "validation-annotations-human-imagelabels-boxable.csv",
    "test": "test-annotations-human-imagelabels-boxable.csv",
}
# The CVDF tars shard the train images by the first hex digit of the image id, into
# train_0 to train_f. Validation and test each unpack into one folder.
TRAIN_SHARD_PREFIX = "train_"

SPEC = DatasetSpec(
    name="open_images",
    homepage="https://storage.googleapis.com/openimages/web/index.html",
    license="CC-BY-4.0 annotations, CC-BY-2.0 images",
    commercial_use=True,
    splits=("train", "validation", "test"),
    split_roles={
        "train": SplitRole.TRAIN,
        "validation": SplitRole.VAL,
        "test": SplitRole.TEST,
    },
    notes="Web photography. The only commercially usable source for both classes.",
)


class OpenImagesSource(BronzeSource, BoxAttributeSource, ImageSizeSource):
    spec = SPEC
    published_files = OPEN_IMAGES_FILES
    image_archives = tuple(tar.path for tar in IMAGE_TARS)

    def image_root(self, bronze_dir: UPath, split: str) -> UPath:
        _check_split(split)
        return bronze_dir if split == "train" else bronze_dir / split

    def open_labelformat_reader(
        self, bronze_dir: UPath, split: str
    ) -> ObjectDetectionInput:
        """The labelformat view, which keeps only the single instance boxes.

        labelformat carries no per box flag, so a reader of this cannot tell a crowd
        box from one face. `read_raw_images` keeps every row and reports both flags.
        Silver reads raw images.
        """
        return OpenImagesObjectDetectionInput(
            image_root=self.image_root(bronze_dir=bronze_dir, split=split),
            annotation_file=_annotation_file(bronze_dir=bronze_dir, split=split),
            split=split,
        )

    def read_raw_images(self, bronze_dir: UPath, split: str) -> Iterator[RawImage]:
        """Read every row, with IsGroupOf and IsDepiction alongside the box.

        `is_instance_box` says a consumer decides about these. It now can: silver keeps
        the box and the flag, and its consumer applies the rule.
        """
        return self.read_raw_images_with_sizes(
            bronze_dir=bronze_dir, split=split, image_sizes=FileImageSizeReader()
        )

    def read_raw_images_with_sizes(
        self, *, bronze_dir: UPath, split: str, image_sizes: ImageSizeReader
    ) -> Iterator[RawImage]:
        image_root = self.image_root(bronze_dir=bronze_dir, split=split)
        verified_labels = read_verified_labels(bronze_dir / HUMAN_LABEL_CSV_NAME[split])
        for image_id, rows, size in _read_rows_with_sizes(
            rows_by_image=read_rows_by_image(
                _annotation_file(bronze_dir=bronze_dir, split=split)
            ),
            image_root=image_root,
            split=split,
            image_sizes=image_sizes,
        ):
            if size is None:
                continue
            file_name = build_image_file_name(split=split, image_id=image_id)
            width, height = size
            boxes = tuple(
                _build_raw_box(row=row, width=width, height=height) for row in rows
            )
            yield RawImage(
                file_name=file_name,
                width=width,
                height=height,
                boxes=boxes,
                coverage=(
                    *verified_labels.build_coverage(image_id),
                    *(
                        RawCoverage(
                            source_class=source_class, status=CoverageStatus.PARTIAL
                        )
                        for source_class in sorted(
                            {
                                box.source_class
                                for box in boxes
                                if box.attrs["attr_is_group_of"]
                            }
                        )
                    ),
                ),
            )


# The rows of this many images are held while their sizes are read.
_IMAGES_PER_SIZE_BATCH = 2048


def _read_rows_with_sizes(
    *,
    rows_by_image: Iterable[tuple[str, list[dict[str, str]]]],
    image_root: UPath,
    split: str,
    image_sizes: ImageSizeReader,
) -> Iterator[tuple[str, list[dict[str, str]], tuple[int, int] | None]]:
    for batch in batched(rows_by_image, _IMAGES_PER_SIZE_BATCH):
        sizes = image_sizes.read_sizes(
            [
                image_root / build_image_file_name(split=split, image_id=image_id)
                for image_id, _ in batch
            ]
        )
        for (image_id, rows), size in zip(batch, sizes, strict=True):
            yield image_id, rows, size


class OpenImagesObjectDetectionInput(ObjectDetectionInput):
    """Read an Open Images box CSV against the images that downloaded.

    Coordinates in the CSV are normalised to the image, so every box needs the real
    width and height. Open Images does not publish them, so they come from the file.
    """

    def __init__(
        self, *, image_root: UPath, annotation_file: UPath, split: str
    ) -> None:
        self.image_root = image_root
        self.annotation_file = annotation_file
        self.split = split

    @staticmethod
    def add_cli_arguments(parser: ArgumentParser) -> None:
        raise NotImplementedError

    def get_categories(self) -> Iterable[Category]:
        # A category is a Freebase id that a row names. Listing them reads the CSV.
        return ()

    def get_images(self) -> Iterable[Image]:
        for label in self.get_labels():
            yield label.image

    def get_labels(self) -> Iterable[ImageObjectDetection]:
        index = 0
        for image_id, rows in read_rows_by_image(self.annotation_file):
            file_name = build_image_file_name(split=self.split, image_id=image_id)
            path = self.image_root / file_name
            if not path.exists():
                continue
            width, height = read_image_size(path)
            image = Image(id=index, filename=file_name, width=width, height=height)
            index += 1
            yield ImageObjectDetection(
                image=image,
                objects=[
                    SingleObjectDetection(
                        category=freebase_category(row["LabelName"]),
                        box=BoundingBox.from_format(
                            bbox=[
                                float(row["XMin"]) * width,
                                float(row["YMin"]) * height,
                                float(row["XMax"]) * width,
                                float(row["YMax"]) * height,
                            ],
                            format=BoundingBoxFormat.XYXY,
                        ),
                    )
                    for row in rows
                    if is_instance_box(row)
                ],
            )


def _build_raw_box(row: dict[str, str], width: int, height: int) -> RawBox:
    """Scale one CSV row onto the image. Coordinates in the file are normalised."""
    return RawBox(
        source_class=row["LabelName"],
        xmin=float(row["XMin"]) * width,
        ymin=float(row["YMin"]) * height,
        xmax=float(row["XMax"]) * width,
        ymax=float(row["YMax"]) * height,
        attrs={
            "attr_is_group_of": row["IsGroupOf"] == "1",
            "attr_is_depiction": row["IsDepiction"] == "1",
        },
    )


def read_rows_by_image(
    annotation_file: UPath,
) -> Iterator[tuple[str, list[dict[str, str]]]]:
    """Stream the rows of one image at a time.

    The train CSV holds 14.6M rows, which as dicts outgrow the memory of the code
    server. Every published box CSV is sorted by ImageID, so the rows of one image are
    contiguous.
    """
    seen: set[str] = set()
    with annotation_file.open(newline="") as handle:
        for image_id, rows in groupby(
            csv.DictReader(handle), key=itemgetter("ImageID")
        ):
            if image_id in seen:
                raise ValueError(
                    f"{annotation_file} is not grouped by ImageID: {image_id} repeats"
                )
            seen.add(image_id)
            yield image_id, list(rows)


@dataclass(frozen=True)
class VerifiedLabels:
    """The verified image labels of one split, by image.

    The label CSVs are not sorted by ImageID, so they cannot join the box CSV as a
    stream. Arrow holds them grouped, which is a few hundred MB for train.
    """

    row_by_image_id: Mapping[str, int]
    label_names: pa.ListArray
    confidences: pa.ListArray

    def build_coverage(self, image_id: str) -> Sequence[RawCoverage]:
        """Claim exhaustive for a verified positive label, absent for a negative one."""
        row = self.row_by_image_id.get(image_id)
        if row is None:
            return ()
        return tuple(
            RawCoverage(
                source_class=label_name,
                status=(
                    CoverageStatus.EXHAUSTIVE
                    if confidence >= POSITIVE_CONFIDENCE
                    else CoverageStatus.ABSENT
                ),
            )
            for label_name, confidence in zip(
                self.label_names[row].as_py(),
                self.confidences[row].as_py(),
                strict=True,
            )
        )


# A verified label holds a confidence of 1 when the class is on the image, else 0.
POSITIVE_CONFIDENCE = 0.5


def read_verified_labels(label_file: UPath) -> VerifiedLabels:
    with label_file.open(mode="rb") as handle:
        table = pa_csv.read_csv(
            handle,
            convert_options=pa_csv.ConvertOptions(
                include_columns=["ImageID", "LabelName", "Confidence"],
                column_types={
                    "ImageID": pa.string(),
                    "LabelName": pa.string(),
                    "Confidence": pa.float64(),
                },
            ),
        )
    grouped = table.group_by("ImageID").aggregate(
        [("LabelName", "list"), ("Confidence", "list")]
    )
    return VerifiedLabels(
        row_by_image_id={
            image_id: row
            for row, image_id in enumerate(grouped.column("ImageID").to_pylist())
        },
        label_names=grouped.column("LabelName_list").combine_chunks(),
        confidences=grouped.column("Confidence_list").combine_chunks(),
    )


def build_image_file_name(split: str, image_id: str) -> str:
    """Name an image relative to the image root of its split."""
    if split == "train":
        return f"{TRAIN_SHARD_PREFIX}{image_id[0]}/{image_id}.jpg"
    return f"{image_id}.jpg"


def is_instance_box(row: dict[str, str]) -> bool:
    """Decide whether one CSV row bounds a single real instance.

    A group box covers many instances at once. A depiction is a drawing or a statue of
    the thing. Both change what the box means, so a consumer decides about them. Bronze
    keeps both flags, so a silver rebuild reverses this rule without a download.
    """
    return row["IsGroupOf"] != "1" and row["IsDepiction"] != "1"


def _annotation_file(bronze_dir: UPath, split: str) -> UPath:
    return bronze_dir / BOX_CSV_NAME[split]


def _check_split(split: str) -> None:
    if split not in BOX_CSV_NAME:
        raise ValueError(f"Unknown Open Images split: {split}")


HIERARCHY_FILE = "bbox_labels_600_hierarchy.json"


def read_open_images_groups(bronze_dir: UPath) -> list[tuple[str, str]]:
    """Return each (child, parent) pair of the box hierarchy, as lower case MIDs."""
    # The file also lists `Part` children, such as a laptop as a part of Building. They
    # are too noisy for part_of, so part_of comes from a decision file (ADR 0020).
    pairs: list[tuple[str, str]] = []
    pending = [(json.loads((bronze_dir / HIERARCHY_FILE).read_text()), None)]
    while pending:
        node, parent = pending.pop()
        mid = node["LabelName"].lower()
        if parent is not None:
            pairs.append((mid, parent))
        pending.extend((child, mid) for child in node.get("Subcategory", []))
    return sorted(set(pairs))
