#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The Parquet schema of the reference tables: the classes and their maps.

The rows are CSV files in `lakehouse_cv/reference/`. The asset `reference/classes`
checks them, and writes each as one Parquet file. See ADR 0019.
"""

from __future__ import annotations

from enum import StrEnum

import pyarrow as pa
from upath import UPath

from lakehouse_core.table_spec import Layer, TableSpec

# The class that takes a source category with no row in `source_class_map`.
FALLBACK_CLASS_NAME = "other"


class ClassRelation(StrEnum):
    # The same box at a coarser class: a man is a person.
    IS_A = "is_a"
    # A different box inside the parent box: a face is a part of a head.
    PART_OF = "part_of"


CLASS_SCHEMA = pa.schema(
    [
        pa.field(name="class_name", type=pa.string(), nullable=False),
        # Until a later record decides on the ids, the values of `CanonicalClass`.
        pa.field(name="class_id", type=pa.int32(), nullable=False),
        pa.field(name="description", type=pa.string(), nullable=False),
        pa.field(name="is_target", type=pa.bool_(), nullable=False),
    ]
)

CLASS_EDGE_SCHEMA = pa.schema(
    [
        pa.field(name="child", type=pa.string(), nullable=False),
        pa.field(name="parent", type=pa.string(), nullable=False),
        pa.field(name="relation", type=pa.string(), nullable=False),
    ]
)

SOURCE_CLASS_MAP_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        # Lower case, as the normaliser compares it.
        pa.field(name="source_class", type=pa.string(), nullable=False),
        pa.field(name="class_name", type=pa.string(), nullable=False),
    ]
)


REFERENCE_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="classes",
        layer=Layer.REFERENCE,
        schema=CLASS_SCHEMA,
        key=("class_name",),
        description="One row per class of the vocabulary.",
    ),
    TableSpec(
        name="class_edges",
        layer=Layer.REFERENCE,
        schema=CLASS_EDGE_SCHEMA,
        key=("child", "parent", "relation"),
        description="One row per relation between two classes, is_a or part_of.",
    ),
    TableSpec(
        name="source_class_map",
        layer=Layer.REFERENCE,
        schema=SOURCE_CLASS_MAP_SCHEMA,
        key=("dataset", "source_class"),
        description="The class of each source category. Others fall to other.",
    ),
)


def reference_table_file(*, build_dir: UPath, table: str) -> UPath:
    return build_dir / f"{table}.parquet"
