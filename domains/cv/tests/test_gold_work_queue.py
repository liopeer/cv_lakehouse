#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Order the images with a finding for the curators."""

import duckdb
import pyarrow as pa

from lakehouse_cv.contract.gold_tables import GOLD_WORK_QUEUE_SCHEMA
from lakehouse_cv.contract.merge_vocabulary import FindingCheck
from lakehouse_cv.transforms.gold_work_queue import build_work_queue

_FINDINGS_SCHEMA = pa.schema(
    [
        ("check", pa.string()),
        ("image_key", pa.string()),
        ("box_id", pa.string()),
        ("wanted_classes", pa.list_(pa.string())),
    ]
)


def _image(image_key: str, role: str) -> dict:
    return {"image_key": image_key, "role": role, "image_path": f"bronze/{image_key}"}


def _finding(
    check: FindingCheck,
    image_key: str,
    box_id: str | None = None,
    wanted_classes: list[str] | None = None,
) -> dict:
    return {
        "check": check.value,
        "image_key": image_key,
        "box_id": box_id,
        "wanted_classes": wanted_classes,
    }


def _queue(*, images: list[dict], findings: list[dict]) -> list[dict]:
    connection = duckdb.connect()
    connection.register("images", pa.Table.from_pylist(images))
    connection.register(
        "findings", pa.Table.from_pylist(mapping=findings, schema=_FINDINGS_SCHEMA)
    )
    relation = build_work_queue(
        connection=connection, images="images", findings="findings"
    )
    rows = relation.order("priority").to_arrow_table()
    return (
        rows.select(GOLD_WORK_QUEUE_SCHEMA.names)
        .cast(GOLD_WORK_QUEUE_SCHEMA)
        .to_pylist()
    )


def test_the_queue_takes_the_role_then_the_finding_count_then_the_key() -> None:
    images = [
        _image("a", "train"),
        _image("b", "train"),
        _image("c", "val"),
        _image("d", "test"),
        _image("e", "train"),
    ]
    findings = [
        _finding(FindingCheck.SIZE_MISMATCH, "a"),
        _finding(FindingCheck.SIZE_MISMATCH, "b"),
        _finding(FindingCheck.DUPLICATE_FILE, "b"),
        _finding(FindingCheck.SIZE_MISMATCH, "c"),
        _finding(FindingCheck.SIZE_MISMATCH, "d"),
    ]

    rows = _queue(images=images, findings=findings)

    assert [(row["image_key"], row["priority"]) for row in rows] == [
        ("d", 1),
        ("c", 2),
        ("b", 3),
        ("a", 4),
    ]


def test_a_row_gathers_the_findings_of_its_image() -> None:
    findings = [
        _finding(FindingCheck.PARENT_WITHOUT_PART, "a", "head", ["face.n.01"]),
        _finding(FindingCheck.PART_OUTSIDE_PARENT, "a", "ear", ["head.n.01"]),
        _finding(FindingCheck.CONTESTED, "a", "car", ["car.n.01"]),
        _finding(FindingCheck.CONTESTED, "a", "bus", ["car.n.01"]),
        _finding(FindingCheck.UPLIFT_REJECTED_BY_EMBEDDING, "a", "car"),
        _finding(FindingCheck.SIZE_MISMATCH, "a"),
    ]

    [row] = _queue(images=[_image("a", "val")], findings=findings)

    assert row == {
        "image_key": "a",
        "role": "val",
        "image_path": "bronze/a",
        "checks": [
            FindingCheck.CONTESTED.value,
            FindingCheck.PARENT_WITHOUT_PART.value,
            FindingCheck.PART_OUTSIDE_PARENT.value,
            FindingCheck.SIZE_MISMATCH.value,
            FindingCheck.UPLIFT_REJECTED_BY_EMBEDDING.value,
        ],
        "finding_count": 6,
        "box_ids": ["bus", "car", "ear", "head"],
        "wanted_classes": ["car.n.01", "face.n.01", "head.n.01"],
        "priority": 1,
    }


def test_an_image_without_a_box_or_a_wanted_class_has_empty_lists() -> None:
    [row] = _queue(
        images=[_image("a", "train")],
        findings=[_finding(FindingCheck.DUPLICATE_FILE, "a")],
    )

    assert (row["box_ids"], row["wanted_classes"]) == ([], [])


def test_an_image_without_a_finding_is_not_queued() -> None:
    rows = _queue(
        images=[_image("a", "train"), _image("b", "train")],
        findings=[_finding(FindingCheck.DUPLICATE_FILE, "b")],
    )

    assert [row["image_key"] for row in rows] == ["b"]
