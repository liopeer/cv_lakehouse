#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The event files that the LightlyStudio export publishes. See ADR 0028.

An event is the box as a curator left it, a tombstone, or a review of an image. The
lake reads every schema version that the export ever wrote, and upgrades each row to
the latest version.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import pyarrow as pa
from upath import UPath

from lakehouse_core.parquet_files import read_parquet_table
from lakehouse_cv.contract.config_tables import FALLBACK_CLASS_NAME

# The footer key that names the schema version of an event file. A file without it is
# version 1.
EVENT_SCHEMA_VERSION_KEY = b"cv_lakehouse.event_schema"
LATEST_EVENT_SCHEMA_VERSION = 2
# The LightlyStudio dataset of a gold group is `gold.<group>`.
GOLD_STUDIO_DATASET_PREFIX = "gold."

# Version 1: one row per edited box of one dataset of silver, keyed by the split and
# the file name. A tombstone has no label and no box. The box is in whole pixels.
EVENT_SCHEMA_V1 = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="log_sequence", type=pa.int64(), nullable=False),
        pa.field(name="is_deleted", type=pa.bool_(), nullable=False),
        pa.field(name="label_name", type=pa.string()),
        pa.field(name="x", type=pa.float64()),
        pa.field(name="y", type=pa.float64()),
        pa.field(name="w", type=pa.float64()),
        pa.field(name="h", type=pa.float64()),
    ]
)


class EventKind(StrEnum):
    # The box as a curator left it, or a tombstone.
    BOX = "box"
    # A curator marked an image as reviewed, or took the mark back.
    REVIEW = "review"


_STRING_LIST = pa.list_(pa.string())

# Version 2: one row per edited box or reviewed image of one LightlyStudio dataset.
EVENT_SCHEMA_V2 = pa.schema(
    [
        # A value of `EventKind`.
        pa.field(name="kind", type=pa.string(), nullable=False),
        # The LightlyStudio dataset, such as the gold group `coco`.
        pa.field(name="dataset", type=pa.string(), nullable=False),
        # The sha256 of the image bytes. See ADR 0024.
        pa.field(name="image_key", type=pa.string(), nullable=False),
        # The LightlyStudio id of the box. A review holds the id of the image.
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="log_sequence", type=pa.int64(), nullable=False),
        # A tombstone of a box, or a review that the curator took back.
        pa.field(name="is_deleted", type=pa.bool_(), nullable=False),
        pa.field(name="label_name", type=pa.string()),
        # The synset of the label. Null when the label is no synset.
        pa.field(name="class_name", type=pa.string()),
        pa.field(name="x", type=pa.float64()),
        pa.field(name="y", type=pa.float64()),
        pa.field(name="w", type=pa.float64()),
        pa.field(name="h", type=pa.float64()),
        # A box: the lake box ids that the box replaces. Empty for a drawn box.
        pa.field(name="supersedes", type=_STRING_LIST),
        # A review: the classes that the curator saw.
        pa.field(name="classes", type=_STRING_LIST),
        # A review: the boxes of the lake on the image, and the boxes a curator drew.
        pa.field(name="box_ids", type=_STRING_LIST),
        pa.field(name="drawn_box_ids", type=_STRING_LIST),
    ],
    metadata={EVENT_SCHEMA_VERSION_KEY: str(LATEST_EVENT_SCHEMA_VERSION).encode()},
)

# The labels of LightlyStudio before silver wrote synsets. See ADR 0032 rule 5.
LEGACY_LABEL_CLASSES = {
    "face": "face.n.01",
    "license_plate": "license_plate.n.01",
    "head": "head.n.01",
    "person": "person.n.01",
    "text": "word.n.01",
    "other": FALLBACK_CLASS_NAME,
}

_SYNSET_PATTERN = re.compile(r"^\S+\.[nvasr]\.\d{2}$")


@dataclass(frozen=True)
class V1ImageName:
    """The name of an image in a version 1 event: a file of one split of silver."""

    dataset: str
    split: str
    file_name: str


# Return the sha256 of the image, or None when the lake holds no such file.
ImageKeyResolver = Callable[[V1ImageName], str | None]


@dataclass(frozen=True)
class EventTable:
    # The rows in `EVENT_SCHEMA_V2`.
    rows: pa.Table
    schema_version: int
    # The version 1 rows whose image the lake does not hold. They are not in `rows`.
    num_unresolved: int = 0


class EventSchemaError(ValueError):
    pass


def detect_event_schema_version(schema: pa.Schema) -> int:
    version = (schema.metadata or {}).get(EVENT_SCHEMA_VERSION_KEY)
    if version is None:
        return 1
    if not version.isdigit() or not 1 <= int(version) <= LATEST_EVENT_SCHEMA_VERSION:
        raise EventSchemaError(f"Unknown event schema version {version!r}.")
    return int(version)


def derive_label_class_name(label_name: str) -> str | None:
    """Return the synset that a label names, or None for a label that is no synset."""
    name = label_name.lower()
    if _SYNSET_PATTERN.match(name):
        return name
    return LEGACY_LABEL_CLASSES.get(name)


def read_event_table(path: UPath, *, resolve_image_key: ImageKeyResolver) -> EventTable:
    table = read_parquet_table(path)
    version = detect_event_schema_version(table.schema)
    if version == 1:
        return upgrade_v1_events(
            _select_columns(table=table, schema=EVENT_SCHEMA_V1),
            resolve_image_key=resolve_image_key,
        )
    return EventTable(
        rows=_select_columns(table=table, schema=EVENT_SCHEMA_V2), schema_version=2
    )


def upgrade_v1_events(
    table: pa.Table, *, resolve_image_key: ImageKeyResolver
) -> EventTable:
    """Return the rows of a version 1 file in version 2.

    A version 1 event names a silver box by its id, and LightlyStudio held the boxes of
    silver under those ids. So the box replaces the box of its own id.
    """
    rows: list[dict] = []
    num_unresolved = 0
    for row in table.to_pylist():
        image_key = resolve_image_key(
            V1ImageName(
                dataset=row["dataset"], split=row["split"], file_name=row["file_name"]
            )
        )
        if image_key is None:
            num_unresolved += 1
            continue
        label_name = row["label_name"]
        rows.append(
            {
                "kind": EventKind.BOX.value,
                "dataset": row["dataset"],
                "image_key": image_key,
                "box_id": row["box_id"],
                "log_sequence": row["log_sequence"],
                "is_deleted": row["is_deleted"],
                "label_name": label_name,
                "class_name": (
                    None if label_name is None else derive_label_class_name(label_name)
                ),
                "x": row["x"],
                "y": row["y"],
                "w": row["w"],
                "h": row["h"],
                "supersedes": [row["box_id"]],
                "classes": None,
                "box_ids": None,
                "drawn_box_ids": None,
            }
        )
    return EventTable(
        rows=pa.Table.from_pylist(mapping=rows, schema=EVENT_SCHEMA_V2),
        schema_version=1,
        num_unresolved=num_unresolved,
    )


def _select_columns(*, table: pa.Table, schema: pa.Schema) -> pa.Table:
    missing = [name for name in schema.names if name not in table.schema.names]
    if missing:
        raise EventSchemaError(f"The event file has no columns {missing}.")
    return table.select(schema.names).cast(schema)
