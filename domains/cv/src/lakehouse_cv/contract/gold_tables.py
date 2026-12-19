#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The Parquet schema that gold writes.

Gold is the union of every silver dataset, one images and one boxes file per dataset
and split. A row carries its ids, its role and its licence, so one scan over every file
answers a question across datasets.

Gold holds no flagged box. Silver keeps a crowd box, a depiction and a region the
annotators rejected, and gold is where they drop out.

Gold holds only the boxes of the target classes, and only the images that hold one of
them. A box carries its target: the nearest target class above its silver synset by
is_a. Silver keeps every synset. See ADR 0018 and ADR 0032.
"""

from __future__ import annotations

import pyarrow as pa
from upath import UPath

from lakehouse_core.table_spec import Layer, TableSpec
from lakehouse_cv.contract.silver_tables import ATTRIBUTE_COLUMNS, EMBEDDING_COLUMN

# A box with one of these set is not in gold, so gold has no column for them.
FLAG_COLUMNS = ("attr_is_group_of", "attr_is_depiction", "attr_invalid")

GOLD_IMAGE_SCHEMA = pa.schema(
    [
        pa.field(name="image_id", type=pa.string(), nullable=False),
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="role", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="width", type=pa.int32(), nullable=False),
        pa.field(name="height", type=pa.int32(), nullable=False),
        # Relative to the lake root.
        pa.field(name="image_path", type=pa.string(), nullable=False),
        pa.field(name="license", type=pa.string(), nullable=False),
        pa.field(name="commercial_use", type=pa.bool_(), nullable=False),
    ]
)

GOLD_BOX_SCHEMA = pa.schema(
    [
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="image_id", type=pa.string(), nullable=False),
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="role", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        # The target synset, such as `person.n.01` for a box of `man.n.01`.
        pa.field(name="class_name", type=pa.string(), nullable=False),
        pa.field(name="source_class", type=pa.string()),
        pa.field(name="x", type=pa.float64(), nullable=False),
        pa.field(name="y", type=pa.float64(), nullable=False),
        pa.field(name="w", type=pa.float64(), nullable=False),
        pa.field(name="h", type=pa.float64(), nullable=False),
        pa.field(name="confidence", type=pa.float64()),
        *(field for field in ATTRIBUTE_COLUMNS if field.name not in FLAG_COLUMNS),
        pa.field(name="origin", type=pa.string(), nullable=False),
        pa.field(name="is_class_corrected", type=pa.bool_(), nullable=False),
        pa.field(name="is_geometry_corrected", type=pa.bool_(), nullable=False),
        pa.field(name="commercial_use", type=pa.bool_(), nullable=False),
    ]
)

# What the gold API serves for a vector. Gold stores none: the rows come from the
# silver embedding files, on the id of the gold row they belong to.
_EMBEDDING_FIELD = pa.field(
    name=EMBEDDING_COLUMN, type=pa.list_(pa.float32()), nullable=False
)
GOLD_EMBEDDING_SCHEMA = pa.schema(
    [pa.field(name="image_id", type=pa.string(), nullable=False), _EMBEDDING_FIELD]
)
GOLD_CROP_EMBEDDING_SCHEMA = pa.schema(
    [pa.field(name="box_id", type=pa.string(), nullable=False), _EMBEDDING_FIELD]
)


GOLD_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="images",
        layer=Layer.GOLD,
        schema=GOLD_IMAGE_SCHEMA,
        key=("image_id",),
        description="One row per image with a box of gold, with its role and licence.",
    ),
    TableSpec(
        name="boxes",
        layer=Layer.GOLD,
        schema=GOLD_BOX_SCHEMA,
        key=("box_id",),
        description="One row per box of a target class. No flagged box is here.",
    ),
    TableSpec(
        name="embeddings",
        layer=Layer.GOLD,
        schema=GOLD_EMBEDDING_SCHEMA,
        key=("image_id",),
        description="One vector per image, served from the silver files.",
    ),
    TableSpec(
        name="crop_embeddings",
        layer=Layer.GOLD,
        schema=GOLD_CROP_EMBEDDING_SCHEMA,
        key=("box_id",),
        description="One vector per box crop, served from the silver files.",
    ),
)


# The gold tables that a gold build writes. The API serves the vectors from silver.
STORED_GOLD_TABLES = tuple(
    table for table in GOLD_TABLES if table.name in ("images", "boxes")
)


def gold_images_file(*, build_dir: UPath, dataset: str, split: str) -> UPath:
    return build_dir / "images" / dataset / f"{split}.parquet"


def gold_boxes_file(*, build_dir: UPath, dataset: str, split: str) -> UPath:
    return build_dir / "boxes" / dataset / f"{split}.parquet"


# The tables of the merge per pixel group. See ADR 0026. One file per table and group.
SOURCE_ROLE_TYPE = pa.struct(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="role", type=pa.string(), nullable=False),
    ]
)

GROUP_IMAGE_SCHEMA = pa.schema(
    [
        # The sha256 of the bytes of the image file.
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="group", type=pa.string(), nullable=False),
        # The strictest role of every silver image on these bytes: test, then val.
        pa.field(name="role", type=pa.string(), nullable=False),
        # Every silver image on these bytes, sorted.
        pa.field(name="source_roles", type=pa.list_(SOURCE_ROLE_TYPE), nullable=False),
        # The bronze source that holds the file, and the file relative to its copy.
        pa.field(name="image_source", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        # Relative to the lake root, or the location of a copy outside the lake.
        pa.field(name="image_path", type=pa.string(), nullable=False),
        pa.field(name="width", type=pa.int32(), nullable=False),
        pa.field(name="height", type=pa.int32(), nullable=False),
        # The licence of the image source.
        pa.field(name="license", type=pa.string(), nullable=False),
        pa.field(name="commercial_use", type=pa.bool_(), nullable=False),
    ]
)

GROUP_MEMBER_TYPE = pa.struct(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
        # The IoU with the winner. The winner has 1.0.
        pa.field(name="iou", type=pa.float64(), nullable=False),
    ]
)

GROUP_BOX_SCHEMA = pa.schema(
    [
        # The silver box id of the winner, whose geometry the box has.
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="image_key", type=pa.string(), nullable=False),
        # The set of the winner.
        pa.field(name="dataset", type=pa.string(), nullable=False),
        # The most specific synset of the members that agree with the winner.
        pa.field(name="class_name", type=pa.string(), nullable=False),
        # The category of the winner in its set.
        pa.field(name="source_class", type=pa.string()),
        pa.field(name="x", type=pa.float64(), nullable=False),
        pa.field(name="y", type=pa.float64(), nullable=False),
        pa.field(name="w", type=pa.float64(), nullable=False),
        pa.field(name="h", type=pa.float64(), nullable=False),
        # A value of `BoxResolution`.
        pa.field(name="resolution", type=pa.string(), nullable=False),
        pa.field(name="members", type=pa.list_(GROUP_MEMBER_TYPE), nullable=False),
        # A more trusted set covers the class on the image and has no box here.
        pa.field(name="contested", type=pa.bool_(), nullable=False),
        *(field for field in ATTRIBUTE_COLUMNS if field.name not in FLAG_COLUMNS),
        pa.field(name="origin", type=pa.string(), nullable=False),
        pa.field(name="is_class_corrected", type=pa.bool_(), nullable=False),
        pa.field(name="is_geometry_corrected", type=pa.bool_(), nullable=False),
        # The licences of the winner, of the set of the class and of the image.
        pa.field(name="commercial_use", type=pa.bool_(), nullable=False),
    ]
)

GROUP_COVERAGE_SCHEMA = pa.schema(
    [
        pa.field(name="image_key", type=pa.string(), nullable=False),
        # The class that a set claims. A claim covers its is_a descendants.
        pa.field(name="class_name", type=pa.string(), nullable=False),
        # A value of `CoverageStatus`.
        pa.field(name="status", type=pa.string(), nullable=False),
    ]
)

GROUP_FINDING_SCHEMA = pa.schema(
    [
        # A value of `FindingCheck`.
        pa.field(name="check", type=pa.string(), nullable=False),
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string()),
        pa.field(name="detail", type=pa.string(), nullable=False),
    ]
)

GOLD_GROUP_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="images",
        layer=Layer.GOLD,
        schema=GROUP_IMAGE_SCHEMA,
        key=("image_key",),
        description="One row per image of the group, by the sha256 of its bytes.",
    ),
    TableSpec(
        name="boxes",
        layer=Layer.GOLD,
        schema=GROUP_BOX_SCHEMA,
        key=("box_id",),
        description="One row per merged box, on the geometry of one silver box.",
    ),
    TableSpec(
        name="coverage",
        layer=Layer.GOLD,
        schema=GROUP_COVERAGE_SCHEMA,
        key=("image_key", "class_name"),
        description=(
            "The union of the claims of every set per image and class. A class "
            "without a row is unknown or partial."
        ),
    ),
    TableSpec(
        name="findings",
        layer=Layer.GOLD,
        schema=GROUP_FINDING_SCHEMA,
        key=("check", "image_key", "detail"),
        description="What the merge found to check, such as a contested box.",
    ),
)


def gold_group_table_file(*, build_dir: UPath, table: str) -> UPath:
    return build_dir / f"{table}.parquet"
