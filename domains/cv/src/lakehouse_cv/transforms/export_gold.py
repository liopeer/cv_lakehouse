#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Read the rows of one gold group that an export can take.

A group holds millions of boxes. DuckDB keeps only the boxes and the claims of the
classes that the export reads, on the images that a source can take. Python reads the
rows of one image only when the sampling reaches it. See ADR 0027.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Self

import duckdb
import pyarrow as pa

from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.gold_tables import gold_group_table_file
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.export_collapse import GoldBox, GoldMember
from lakehouse_cv.transforms.export_sampling import CandidateImage

_CANDIDATES = """
create temp table candidates as
select image_key, role, commercial_use from read_parquet($images)
where (not $commercial_only or commercial_use)
    and (
        not $boxed_only
        or image_key in (
            select image_key from read_parquet($boxes)
            where class_name in (select class_name from targeted_classes)
        )
    )
"""

_BOXES = """
create temp table candidate_boxes as
select
    image_key, box_id, dataset, class_name, x, y, w, h, members, contested,
    commercial_use
from read_parquet($boxes)
where class_name in (select class_name from relevant_classes)
    and image_key in (select image_key from candidates)
"""

_CLAIMS = """
create temp table candidate_claims as
select image_key, class_name, status from read_parquet($coverage)
where class_name in (select class_name from relevant_classes)
    and image_key in (select image_key from candidates)
"""

_IMAGE_ROWS = """
select image_key, role, source_roles, image_path, width, height, license
from read_parquet($images)
where image_key in (select image_key from selected_keys)
order by image_key
"""


@dataclass(frozen=True)
class RowIndex:
    """The rows of each image key in a table sorted by the image key."""

    starts: Mapping[str, tuple[int, int]]

    @classmethod
    def from_counts(cls, counts: Sequence[tuple[str, int]]) -> Self:
        ends = list(accumulate(count for _, count in counts))
        return cls(
            starts={
                image_key: (end - count, count)
                for (image_key, count), end in zip(counts, ends, strict=True)
            }
        )

    def slice_rows(self, *, table: pa.Table, image_key: str) -> list[dict]:
        found = self.starts.get(image_key)
        if found is None:
            return []
        offset, length = found
        return table.slice(offset=offset, length=length).to_pylist()


@dataclass(frozen=True)
class ExportImageRow:
    image_key: str
    role: SplitRole
    source_roles: tuple[Mapping[str, str], ...]
    # Relative to the lake root, as gold holds it.
    image_path: str
    width: int
    height: int
    license: str


@dataclass(frozen=True)
class GroupGold:
    """The rows of one gold build that an export reads, held in memory."""

    group: str
    candidates: tuple[CandidateImage, ...]
    non_commercial_keys: frozenset[str]
    boxes: pa.Table
    box_index: RowIndex
    claims: pa.Table
    claim_index: RowIndex

    def find_boxes(self, image_key: str) -> list[GoldBox]:
        return [
            GoldBox(
                box_id=row["box_id"],
                image_key=image_key,
                dataset=row["dataset"],
                class_name=row["class_name"],
                x=row["x"],
                y=row["y"],
                w=row["w"],
                h=row["h"],
                members=tuple(
                    GoldMember(
                        dataset=member["dataset"],
                        box_id=member["box_id"],
                        iou=member["iou"],
                    )
                    for member in row["members"]
                ),
                contested=row["contested"],
                commercial_use=row["commercial_use"],
            )
            for row in self.box_index.slice_rows(table=self.boxes, image_key=image_key)
        ]

    def find_claims(self, image_key: str) -> dict[str, CoverageStatus]:
        return {
            row["class_name"]: CoverageStatus(row["status"])
            for row in self.claim_index.slice_rows(
                table=self.claims, image_key=image_key
            )
        }


def read_group_gold(
    *,
    connection: duckdb.DuckDBPyConnection,
    paths: CvLakePaths,
    group: str,
    build_id: str,
    relevant_classes: Collection[str],
    targeted_classes: Collection[str],
    commercial_only: bool,
    boxed_only: bool,
) -> GroupGold:
    """Read the candidates of a group, and their boxes and claims of the classes.

    `boxed_only` keeps only the images with a box of a target class. `commercial_only`
    keeps only the images that allow commercial use.
    """
    tables = _locate_tables(paths=paths, group=group, build_id=build_id)
    connection.register("relevant_classes", _class_table(sorted(relevant_classes)))
    connection.register("targeted_classes", _class_table(sorted(targeted_classes)))
    try:
        connection.execute(
            query=_CANDIDATES,
            parameters={
                "images": tables["images"],
                "boxes": tables["boxes"],
                "commercial_only": commercial_only,
                "boxed_only": boxed_only,
            },
        )
        connection.execute(query=_BOXES, parameters={"boxes": tables["boxes"]})
        connection.execute(query=_CLAIMS, parameters={"coverage": tables["coverage"]})
        candidate_rows = connection.execute(
            "select image_key, role, commercial_use from candidates order by image_key"
        ).fetchall()
        boxes, box_index = _read_sorted_rows(
            connection=connection,
            table="candidate_boxes",
            order="image_key, box_id",
        )
        claims, claim_index = _read_sorted_rows(
            connection=connection,
            table="candidate_claims",
            order="image_key, class_name",
        )
    finally:
        for table in ("candidates", "candidate_boxes", "candidate_claims"):
            connection.execute(f"drop table if exists {table}")
        connection.unregister("relevant_classes")
        connection.unregister("targeted_classes")
    return GroupGold(
        group=group,
        candidates=tuple(
            CandidateImage(image_key=image_key, group=group, role=SplitRole(role))
            for image_key, role, _ in candidate_rows
        ),
        non_commercial_keys=frozenset(
            image_key
            for image_key, _, commercial_use in candidate_rows
            if not commercial_use
        ),
        boxes=boxes,
        box_index=box_index,
        claims=claims,
        claim_index=claim_index,
    )


def read_image_rows(
    *,
    connection: duckdb.DuckDBPyConnection,
    paths: CvLakePaths,
    group: str,
    build_id: str,
    image_keys: Collection[str],
) -> Iterator[ExportImageRow]:
    tables = _locate_tables(paths=paths, group=group, build_id=build_id)
    connection.register(
        "selected_keys",
        pa.table({"image_key": pa.array(sorted(image_keys), type=pa.string())}),
    )
    try:
        rows = connection.execute(
            query=_IMAGE_ROWS, parameters={"images": tables["images"]}
        ).fetchall()
    finally:
        connection.unregister("selected_keys")
    for image_key, role, source_roles, image_path, width, height, license in rows:
        yield ExportImageRow(
            image_key=image_key,
            role=SplitRole(role),
            source_roles=tuple(source_roles),
            image_path=image_path,
            width=width,
            height=height,
            license=license,
        )


def _locate_tables(*, paths: CvLakePaths, group: str, build_id: str) -> dict[str, str]:
    build_dir = paths.gold_group_build_dir(group=group, build_id=build_id)
    return {
        table: str(gold_group_table_file(build_dir=build_dir, table=table))
        for table in ("images", "boxes", "coverage")
    }


def _class_table(class_names: Sequence[str]) -> pa.Table:
    return pa.table({"class_name": pa.array(class_names, type=pa.string())})


def _read_sorted_rows(
    *, connection: duckdb.DuckDBPyConnection, table: str, order: str
) -> tuple[pa.Table, RowIndex]:
    # The index holds each image key once, so the table leaves the key out.
    counts = connection.execute(
        f"select image_key, count(*) from {table} group by image_key order by image_key"
    ).fetchall()
    rows = connection.sql(
        f"select * exclude (image_key) from {table} order by {order}"
    ).to_arrow_table()
    return rows, RowIndex.from_counts(counts)
