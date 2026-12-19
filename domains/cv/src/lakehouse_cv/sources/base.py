#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The protocol that every CV bronze source implements, and its readers."""

from __future__ import annotations

import posixpath
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import IO, Protocol, cast, runtime_checkable

from labelformat.model.object_detection import ObjectDetectionInput
from PIL import Image as PILImage
from upath import UPath

from lakehouse_core.bronze_manifest import BronzeManifest
from lakehouse_core.published_files import PublishedFile
from lakehouse_core.published_source import Publication, PublishedSource
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.manifests import CvBronzeManifest

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class RawBox:
    """One box as its source publishes it, before any remap or clip.

    Coordinates are XYXY pixels, matching labelformat's `BoundingBox`. `attrs` holds the
    per box columns of `silver_tables.ATTRIBUTE_COLUMNS` that this source knows about. A
    column the dict omits lands as null.
    """

    source_class: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float | None = None
    attrs: Mapping[str, int | bool | None] = field(default_factory=dict)


@dataclass(frozen=True)
class RawCoverage:
    """One claim of the publisher on an image, for a category as it names it."""

    source_class: str
    status: CoverageStatus


@dataclass(frozen=True)
class RawImage:
    """One image, every box its source publishes for it, flagged ones included, and
    the claims of the publisher on it."""

    file_name: str
    width: int
    height: int
    boxes: tuple[RawBox, ...] = ()
    coverage: tuple[RawCoverage, ...] = ()


@runtime_checkable
class BronzeSource(PublishedSource[CvBronzeManifest], Protocol):
    """List the files a dataset publishes, describe its layout, and read its labels.

    Bronze downloads `published_files` and nothing else, so a source holds no download
    code.
    """

    spec: DatasetSpec
    published_files: tuple[PublishedFile, ...]
    # The published paths of the archives that hold the images of the dataset. Other
    # archives hold no image, or images that are not the dataset, such as masks.
    image_archives: tuple[str, ...]

    def image_root(self, bronze_dir: UPath, split: str) -> UPath: ...

    def open_labelformat_reader(
        self, bronze_dir: UPath, split: str
    ) -> ObjectDetectionInput: ...

    @property
    def publication(self) -> Publication:
        return Publication(
            name=self.spec.name,
            homepage=self.spec.homepage,
            license=self.spec.license,
            commercial_use=self.spec.commercial_use,
            description=self.spec.notes,
            published_files=self.published_files,
        )

    def describe_bronze_copy(
        self, *, bronze_dir: UPath, base: BronzeManifest
    ) -> CvBronzeManifest:
        splits = detect_materialized_splits(source=self, bronze_dir=bronze_dir)
        if not splits:
            raise RuntimeError(
                f"No split materialized for {base.dataset} in {bronze_dir}"
            )
        return CvBronzeManifest(
            **base.model_dump(),
            splits=list(splits),
            # Under the location of bronze, so the roots move with the lake.
            image_roots={
                split: _join_location(
                    base.path,
                    self.image_root(bronze_dir=bronze_dir, split=split)
                    .relative_to(bronze_dir)
                    .as_posix(),
                )
                for split in splits
            },
        )


@runtime_checkable
class AnnotationOnlySource(BronzeSource, Protocol):
    """A source that publishes annotations only, over the images of another source.

    Bronze holds the annotations. Silver reads the images in the bronze of
    `image_source_name`, and a file name in the labels is relative to that bronze.
    """

    image_source_name: str
    image_archives: tuple[str, ...] = ()

    def annotation_file(self, bronze_dir: UPath, split: str) -> UPath: ...

    def image_root(self, bronze_dir: UPath, split: str) -> UPath:
        raise TypeError(
            f"{self.spec.name} has no images of its own. Silver reads them in "
            f"bronze/{self.image_source_name}."
        )

    def describe_bronze_copy(
        self, *, bronze_dir: UPath, base: BronzeManifest
    ) -> CvBronzeManifest:
        splits = [
            split
            for split in self.spec.splits
            if self.annotation_file(bronze_dir=bronze_dir, split=split).is_file()
        ]
        if not splits:
            raise RuntimeError(
                f"No split materialized for {base.dataset} in {bronze_dir}"
            )
        return CvBronzeManifest(**base.model_dump(), splits=splits)


def _join_location(location: str, relative: str) -> str:
    # An image root that is bronze itself is ".". S3 refuses a key with "/./" in it.
    return location if relative == "." else posixpath.join(location, relative)


def detect_materialized_splits(
    source: BronzeSource, bronze_dir: UPath
) -> tuple[str, ...]:
    """Report the splits that are really on disk, not the splits the source can make."""
    found = []
    for split in source.spec.splits:
        try:
            root = source.image_root(bronze_dir=bronze_dir, split=split)
        except FileNotFoundError:
            continue
        if root.is_dir():
            found.append(split)
    return tuple(found)


@runtime_checkable
class BoxAttributeSource(Protocol):
    """A source that publishes more per box than labelformat's model can carry.

    labelformat's `SingleObjectDetection` holds a category, a box and a confidence, so a
    source with per box attributes needs a second way out. Inherit this and silver
    reads it instead of `read`. A source without attributes inherits nothing extra.
    """

    def read_raw_images(self, bronze_dir: UPath, split: str) -> Iterable[RawImage]: ...


class ImageSizeReader(Protocol):
    def read_sizes(self, paths: Sequence[UPath]) -> list[tuple[int, int] | None]:
        """Return the size of each image in the order given, or None to skip it."""
        ...


class FileImageSizeReader(ImageSizeReader):
    """Read each size from the header of the file. None names a missing file."""

    def read_sizes(self, paths: Sequence[UPath]) -> list[tuple[int, int] | None]:
        return read_image_sizes(paths)


@runtime_checkable
class ImageSizeSource(Protocol):
    """A source whose labels need the size of each image, which only its file holds.

    Silver passes the sizes that `media/image_files` read, so no image is read twice.
    A reader skips an image whose size is None.
    """

    def read_raw_images_with_sizes(
        self, *, bronze_dir: UPath, split: str, image_sizes: ImageSizeReader
    ) -> Iterable[RawImage]: ...


def read_raw_images(
    *,
    source: BronzeSource,
    bronze_dir: UPath,
    split: str,
    image_sizes: ImageSizeReader | None = None,
) -> Iterable[RawImage]:
    """Read one split as raw images, preferring the attribute carrying path.

    A source that implements `read_raw_images` decides for itself what reaches
    silver, flags included. Every other source is adapted from its labelformat
    reader, with no attrs. Without `image_sizes`, a source reads each size from the
    file.
    """
    if isinstance(source, ImageSizeSource):
        return source.read_raw_images_with_sizes(
            bronze_dir=bronze_dir,
            split=split,
            image_sizes=FileImageSizeReader() if image_sizes is None else image_sizes,
        )
    if image_sizes is not None:
        raise TypeError(f"{source.spec.name} reads no image size.")
    if isinstance(source, BoxAttributeSource):
        return source.read_raw_images(bronze_dir=bronze_dir, split=split)
    return read_labelformat_raw_images(
        source.open_labelformat_reader(bronze_dir=bronze_dir, split=split)
    )


def read_labelformat_raw_images(
    reader: ObjectDetectionInput,
) -> Iterator[RawImage]:
    for label in reader.get_labels():
        image = label.image
        yield RawImage(
            file_name=str(image.filename),
            width=image.width,
            height=image.height,
            boxes=tuple(
                RawBox(
                    source_class=obj.category.name,
                    xmin=obj.box.xmin,
                    ymin=obj.box.ymin,
                    xmax=obj.box.xmax,
                    ymax=obj.box.ymax,
                    confidence=obj.confidence,
                )
                for obj in label.objects
            ),
        )


# An object store reads a file in blocks. A small block fetches the header of an
# image and not the whole file. Pillow asks for more when a header is longer.
IMAGE_HEADER_BLOCK_BYTES = 64 * 1024


def read_image_size(path: UPath) -> tuple[int, int]:
    """Read the width and the height from the header, without decoding the pixels."""
    with (
        path.fs.open(
            path.path, mode="rb", block_size=IMAGE_HEADER_BLOCK_BYTES
        ) as handle,
        PILImage.open(cast(IO[bytes], handle)) as image,
    ):
        return image.width, image.height


# An object store answers each header read after one round trip, so reads overlap.
IMAGE_SIZE_READ_WORKERS = 32


def read_image_sizes(paths: Sequence[UPath]) -> list[tuple[int, int] | None]:
    """Read the size of each image in the order given, or None for a missing file."""
    with ThreadPoolExecutor(max_workers=IMAGE_SIZE_READ_WORKERS) as pool:
        return list(pool.map(_read_image_size_if_present, paths))


def _read_image_size_if_present(path: UPath) -> tuple[int, int] | None:
    if not path.exists():
        return None
    return read_image_size(path)


def iter_image_paths(root: UPath) -> Iterable[UPath]:
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
            yield path
