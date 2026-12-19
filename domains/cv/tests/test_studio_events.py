#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Read the event files of every schema version, as version 2."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from upath import UPath

from lakehouse_cv.contract.studio_events import (
    EVENT_SCHEMA_V1,
    EVENT_SCHEMA_V2,
    EVENT_SCHEMA_VERSION_KEY,
    EventKind,
    EventSchemaError,
    V1ImageName,
    derive_label_class_name,
    detect_event_schema_version,
    read_event_table,
)

IMAGE_KEY = "a" * 64
V1_MOVED = {
    "dataset": "wider_face",
    "split": "train",
    "file_name": "0--Parade/a.jpg",
    "box_id": "00000000-0000-0000-0000-000000000001",
    "log_sequence": 3,
    "is_deleted": False,
    "label_name": "Face",
    "x": 1.0,
    "y": 2.0,
    "w": 3.0,
    "h": 4.0,
}
V1_DELETED = {
    **V1_MOVED,
    "box_id": "00000000-0000-0000-0000-000000000002",
    "log_sequence": 4,
    "is_deleted": True,
    "label_name": None,
    "x": None,
    "y": None,
    "w": None,
    "h": None,
}
V2_REVIEW = {
    "kind": "review",
    "dataset": "coco",
    "image_key": IMAGE_KEY,
    "box_id": "00000000-0000-0000-0000-0000000000aa",
    "log_sequence": 7,
    "is_deleted": False,
    "label_name": None,
    "class_name": None,
    "x": None,
    "y": None,
    "w": None,
    "h": None,
    "supersedes": None,
    "classes": ["person.n.01", "head.n.01"],
    "box_ids": ["b1"],
    "drawn_box_ids": ["d1"],
}


def _write(*, path: Path, rows: list[dict], schema: pa.Schema) -> UPath:
    pq.write_table(table=pa.Table.from_pylist(mapping=rows, schema=schema), where=path)
    return UPath(path)


def _resolve_parade(image: V1ImageName) -> str | None:
    if image == V1ImageName(
        dataset="wider_face", split="train", file_name="0--Parade/a.jpg"
    ):
        return IMAGE_KEY
    return None


def test_a_file_without_the_version_key_is_version_1(tmp_path: Path) -> None:
    path = _write(
        path=tmp_path / "events.parquet", rows=[V1_MOVED], schema=EVENT_SCHEMA_V1
    )

    assert detect_event_schema_version(pq.read_schema(path)) == 1


def test_a_version_2_file_names_its_version_in_the_footer(tmp_path: Path) -> None:
    path = _write(
        path=tmp_path / "events.parquet", rows=[V2_REVIEW], schema=EVENT_SCHEMA_V2
    )

    assert pq.read_schema(path).metadata[EVENT_SCHEMA_VERSION_KEY] == b"2"
    assert detect_event_schema_version(pq.read_schema(path)) == 2


@pytest.mark.parametrize("version", [b"0", b"3", b"two", b""])
def test_an_unknown_version_fails(version: bytes) -> None:
    schema = EVENT_SCHEMA_V2.with_metadata({EVENT_SCHEMA_VERSION_KEY: version})

    with pytest.raises(EventSchemaError):
        detect_event_schema_version(schema)


def test_a_version_1_box_replaces_the_box_of_its_own_id(tmp_path: Path) -> None:
    path = _write(
        path=tmp_path / "events.parquet",
        rows=[V1_MOVED, V1_DELETED],
        schema=EVENT_SCHEMA_V1,
    )

    events = read_event_table(path, resolve_image_key=_resolve_parade)

    assert events.schema_version == 1
    assert events.num_unresolved == 0
    assert events.rows.schema.equals(EVENT_SCHEMA_V2)
    moved, deleted = events.rows.to_pylist()
    assert moved == {
        "kind": EventKind.BOX.value,
        "dataset": "wider_face",
        "image_key": IMAGE_KEY,
        "box_id": V1_MOVED["box_id"],
        "log_sequence": 3,
        "is_deleted": False,
        "label_name": "Face",
        "class_name": "face.n.01",
        "x": 1.0,
        "y": 2.0,
        "w": 3.0,
        "h": 4.0,
        "supersedes": [V1_MOVED["box_id"]],
        "classes": None,
        "box_ids": None,
        "drawn_box_ids": None,
    }
    assert deleted["is_deleted"]
    assert deleted["class_name"] is None
    assert deleted["supersedes"] == [V1_DELETED["box_id"]]


def test_a_version_1_row_of_an_unknown_image_is_counted_and_left_out(
    tmp_path: Path,
) -> None:
    path = _write(
        path=tmp_path / "events.parquet",
        rows=[V1_MOVED, {**V1_MOVED, "file_name": "gone.jpg"}],
        schema=EVENT_SCHEMA_V1,
    )

    events = read_event_table(path, resolve_image_key=_resolve_parade)

    assert events.rows.num_rows == 1
    assert events.num_unresolved == 1


def test_a_version_2_file_reads_as_written(tmp_path: Path) -> None:
    path = _write(
        path=tmp_path / "events.parquet", rows=[V2_REVIEW], schema=EVENT_SCHEMA_V2
    )

    events = read_event_table(path, resolve_image_key=_resolve_parade)

    assert events.schema_version == 2
    assert events.rows.to_pylist() == [V2_REVIEW]


def test_a_version_2_file_without_a_column_fails(tmp_path: Path) -> None:
    schema = pa.schema(
        [field for field in EVENT_SCHEMA_V2 if field.name != "supersedes"],
        metadata=EVENT_SCHEMA_V2.metadata,
    )
    row = {key: value for key, value in V2_REVIEW.items() if key != "supersedes"}
    path = _write(path=tmp_path / "events.parquet", rows=[row], schema=schema)

    with pytest.raises(EventSchemaError):
        read_event_table(path, resolve_image_key=_resolve_parade)


@pytest.mark.parametrize(
    ("label_name", "class_name"),
    [
        ("person.n.01", "person.n.01"),
        ("Stop_Sign.n.01", "stop_sign.n.01"),
        ("text", "word.n.01"),
        ("other", "other.n.01"),
        ("dog", None),
        ("", None),
    ],
)
def test_a_label_resolves_to_a_synset_or_to_none(
    label_name: str, class_name: str | None
) -> None:
    assert derive_label_class_name(label_name) == class_name
