#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The Parquet schema of the reference tables: the classes and their maps.

A class is a WordNet 3.0 synset, such as `person.n.01`, or a custom class in the same
form. The asset `reference/classes` builds the tables from WordNet, from the category
lists in bronze, and from the decisions in `lakehouse_cv/reference/`. See ADR 0019 and
ADR 0020.
"""

from __future__ import annotations

from enum import StrEnum

import pyarrow as pa
from upath import UPath

from lakehouse_core.table_spec import Layer, TableSpec

# The class that takes a source category with no row in `source_class_map`.
FALLBACK_CLASS_NAME = "other.n.01"


class ClassOrigin(StrEnum):
    WORDNET = "wordnet"
    # A class that WordNet 3.0 lacks, such as LVIS's `stop_sign.n.01`.
    CUSTOM = "custom"


class ClassRelation(StrEnum):
    # The same box at a coarser class, from WordNet or the parent of a custom class: a
    # man is a person.
    IS_A = "is_a"
    # A different box inside the parent box: a face is a part of a head.
    PART_OF = "part_of"
    # A group by use, from a source hierarchy: Open Images puts a knife under Weapon.
    GROUPED_IN = "grouped_in"


class MappedBy(StrEnum):
    # The source names the synset itself, as LVIS does.
    SOURCE = "source"
    # An LVIS category of the same name.
    LVIS_NAME = "lvis_name"
    # The only WordNet sense of the name.
    WORDNET_NAME = "wordnet_name"
    # A person chose the class.
    MANUAL = "manual"


CLASS_SCHEMA = pa.schema(
    [
        pa.field(name="class_name", type=pa.string(), nullable=False),
        pa.field(name="display_name", type=pa.string(), nullable=False),
        pa.field(name="description", type=pa.string(), nullable=False),
        pa.field(name="origin", type=pa.string(), nullable=False),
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
        pa.field(name="mapped_by", type=pa.string(), nullable=False),
    ]
)


REFERENCE_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="classes",
        layer=Layer.REFERENCE,
        schema=CLASS_SCHEMA,
        key=("class_name",),
        description="One row per class, with every WordNet ancestor of a used class.",
    ),
    TableSpec(
        name="class_edges",
        layer=Layer.REFERENCE,
        schema=CLASS_EDGE_SCHEMA,
        key=("child", "parent", "relation"),
        description="One row per relation: is_a, part_of or grouped_in.",
    ),
    TableSpec(
        name="source_class_map",
        layer=Layer.REFERENCE,
        schema=SOURCE_CLASS_MAP_SCHEMA,
        key=("dataset", "source_class"),
        description="The class of each source category. Others fall to other.n.01.",
    ),
)


def reference_table_file(*, build_dir: UPath, table: str) -> UPath:
    return build_dir / f"{table}.parquet"
