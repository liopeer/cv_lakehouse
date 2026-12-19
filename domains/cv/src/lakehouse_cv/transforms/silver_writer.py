#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The streaming writer that fills the silver images, boxes and coverage files of one
split."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import pyarrow as pa
from upath import UPath

from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_cv.contract.silver_tables import (
    BOX_SCHEMA,
    COVERAGE_SCHEMA,
    IMAGE_SCHEMA,
    ROWS_PER_ROW_GROUP,
    SilverImage,
    boxes_file,
    coverage_file,
    images_file,
)


class _BatchWriter:
    """Buffer dict rows and flush them as one row group per batch."""

    def __init__(self, path: UPath, schema: pa.Schema) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._schema = schema
        self._writer = open_parquet_writer(path=path, schema=schema)
        self._rows: list[dict[str, object]] = []
        self.count = 0

    def add(self, row: Mapping[str, object]) -> None:
        self._rows.append(dict(row))
        self.count += 1
        if len(self._rows) >= ROWS_PER_ROW_GROUP:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        # from_pylist validates every value against the schema, and fills a column the
        # row omits with null. That is how a source skips an attribute it knows nothing
        # about.
        self._writer.write_batch(
            pa.RecordBatch.from_pylist(mapping=self._rows, schema=self._schema)
        )
        self._rows.clear()

    def close(self) -> None:
        self.flush()
        self._writer.close()


@dataclass(frozen=True)
class SplitCounts:
    num_images: int
    num_boxes: int
    num_claims: int


def write_split(
    *,
    build_dir: UPath,
    dataset: str,
    split: str,
    images: Iterable[SilverImage],
) -> SplitCounts:
    """Write one split's three Parquet files.

    An empty split still writes every file, so a reader never has to tell a missing
    split from an empty one.
    """
    image_writer = _BatchWriter(
        path=images_file(build_dir=build_dir, split=split), schema=IMAGE_SCHEMA
    )
    box_writer = _BatchWriter(
        path=boxes_file(build_dir=build_dir, split=split), schema=BOX_SCHEMA
    )
    coverage_writer = _BatchWriter(
        path=coverage_file(build_dir=build_dir, split=split), schema=COVERAGE_SCHEMA
    )
    try:
        for image in images:
            key = {"dataset": dataset, "split": split, "file_name": image.file_name}
            image_writer.add({**key, "width": image.width, "height": image.height})
            for box in image.boxes:
                box_writer.add(
                    {
                        **key,
                        "box_id": box.box_id,
                        "box_index": box.box_index,
                        "class_name": box.class_name,
                        "source_class": box.source_class,
                        "x": box.x,
                        "y": box.y,
                        "w": box.w,
                        "h": box.h,
                        "confidence": box.confidence,
                        **box.attrs,
                        "origin": box.origin,
                        "is_class_corrected": box.is_class_corrected,
                        "is_geometry_corrected": box.is_geometry_corrected,
                    }
                )
            for claim in image.coverage:
                coverage_writer.add(
                    {**key, "class_name": claim.class_name, "status": claim.status}
                )
    finally:
        image_writer.close()
        box_writer.close()
        coverage_writer.close()
    return SplitCounts(
        num_images=image_writer.count,
        num_boxes=box_writer.count,
        num_claims=coverage_writer.count,
    )
