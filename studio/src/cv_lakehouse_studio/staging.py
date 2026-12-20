#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Copy gold pages into temporary tables, so the merge runs inside Postgres.

A row never passes through an insert statement. The scalar tables go in as CSV, and the
vectors go in as binary rows.
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from hashlib import md5
from uuid import UUID

import numpy as np
import psycopg
import pyarrow as pa
import pyarrow.csv as pa_csv
from pgvector.psycopg import register_vector
from psycopg import sql
from sqlalchemy import text
from sqlmodel import Session

# Every table goes away with the transaction, so a failed run leaves nothing behind.
_CREATE_STAGING_TABLES = (
    "create temp table stage_label (name text, label_id uuid) on commit drop",
    "create temp table stage_tag (name text, tag_id uuid) on commit drop",
    """
    create temp table stage_image (
        image_id uuid, file_name text, width integer, height integer,
        image_path text, role text, image_key text
    ) on commit drop
    """,
    """
    create temp table stage_box (
        box_id uuid, image_id uuid, label text, confidence double precision,
        x integer, y integer, width integer, height integer, origin text,
        gold_box_id text, members text[], gold_box_ids text[]
    ) on commit drop
    """,
    "create temp table stage_image_finding (image_id uuid, tag_id uuid) on commit drop",
)


def create_staging_tables(session: Session) -> None:
    for statement in _CREATE_STAGING_TABLES:
        session.execute(text(statement))


def create_embedding_staging_table(session: Session) -> None:
    session.execute(
        text(
            "create temp table stage_embedding (sample_id uuid, embedding vector) "
            "on commit drop"
        )
    )


def stage_names(session: Session, table: str, ids: dict[str, UUID]) -> None:
    """Fill `stage_label` or `stage_tag`, which map a name onto its id."""
    column = "label_id" if table == "stage_label" else "tag_id"
    # A gold group shows more than 1000 classes, so the names go in one statement.
    session.execute(
        text(
            f"insert into {table} (name, {column}) "
            "select * from unnest(cast(:names as text[]), cast(:values as uuid[]))"
        ),
        {"names": list(ids), "values": list(ids.values())},
    )


def name_gold_namespace(group: str) -> str:
    return f"gold/{group}"


def name_read_only_namespace(dataset: str) -> str:
    return f"READONLY/{dataset}"


def name_export_namespace(spec: str) -> str:
    return f"export/{spec}"


def derive_studio_id(*, namespace: str, key: str) -> str:
    """Return the sample id of an image key or a box id in a namespace.

    A gold group and a read-only silver set each have a namespace, so a sample of one
    Studio dataset never takes the id of a sample of another, nor of the datasets
    before the groups.
    """
    return str(UUID(hex=md5(f"{namespace}/{key}".encode()).hexdigest()))


def derive_studio_ids(*, namespace: str, keys: pa.ChunkedArray | pa.Array) -> pa.Array:
    return pa.array(
        [derive_studio_id(namespace=namespace, key=key) for key in keys.to_pylist()],
        type=pa.string(),
    )


def render_member_arrays(
    members: pa.ChunkedArray | pa.Array, field: str = "box_id"
) -> pa.Array:
    """Render the distinct ids in `field` of the members of each box as a Postgres
    array literal.

    A confirmation repeats a box id under the set `curated`, so the ids are distinct.
    """
    return pa.array(
        [
            "{"
            + ",".join(
                '"' + box_id.replace("\\", "\\\\").replace('"', '\\"') + '"'
                for box_id in sorted({member[field] for member in row or ()})
            )
            + "}"
            for row in members.to_pylist()
        ],
        type=pa.string(),
    )


def stage_images(*, session: Session, namespace: str, page: pa.Table) -> None:
    _copy_as_csv(
        session=session,
        table="stage_image",
        columns={
            "image_id": derive_studio_ids(
                namespace=namespace, keys=page.column("image_key")
            ),
            "file_name": page.column("file_name"),
            "width": page.column("width"),
            "height": page.column("height"),
            "image_path": page.column("image_path"),
            "role": page.column("role"),
            "image_key": page.column("image_key"),
        },
    )


def stage_boxes(*, session: Session, namespace: str, page: pa.Table) -> None:
    _copy_as_csv(
        session=session,
        table="stage_box",
        columns={
            "box_id": derive_studio_ids(
                namespace=namespace, keys=page.column("box_id")
            ),
            "image_id": derive_studio_ids(
                namespace=namespace, keys=page.column("image_key")
            ),
            "label": page.column("class_name"),
            # A merged box has no confidence.
            "confidence": pa.nulls(page.num_rows, type=pa.float64()),
            # LightlyStudio stores whole pixels. Gold keeps the exact float.
            "x": _round_to_pixels(page.column("x")),
            "y": _round_to_pixels(page.column("y")),
            "width": _round_to_pixels(page.column("w")),
            "height": _round_to_pixels(page.column("h")),
            "origin": page.column("origin"),
            "gold_box_id": page.column("box_id"),
            "members": render_member_arrays(page.column("members")),
            # An export box holds the gold boxes of its cluster. A gold box holds none.
            "gold_box_ids": render_member_arrays(
                members=page.column("members"), field="gold_box_id"
            )
            if _has_member_field(page=page, field="gold_box_id")
            else pa.nulls(page.num_rows, type=pa.string()),
        },
    )


def stage_image_findings(
    *,
    session: Session,
    namespace: str,
    work_queue: pa.Table,
    tag_ids: Mapping[str, UUID],
) -> None:
    """Stage one row per image of the work queue and check, with the tag id of the
    check in `tag_ids`.
    """
    pairs = [
        (derive_studio_id(namespace=namespace, key=image_key), str(tag_ids[check]))
        for image_key, checks in zip(
            work_queue.column("image_key").to_pylist(),
            work_queue.column("checks").to_pylist(),
            strict=True,
        )
        for check in checks
    ]
    _copy_as_csv(
        session=session,
        table="stage_image_finding",
        columns={
            "image_id": pa.array([pair[0] for pair in pairs], type=pa.string()),
            "tag_id": pa.array([pair[1] for pair in pairs], type=pa.string()),
        },
    )


def stage_embeddings(*, session: Session, ids: Sequence[str], page: pa.Table) -> None:
    """Copy one page of vectors, each onto the sample id beside it."""
    vectors = (
        page.column("embedding")
        .combine_chunks()
        .values.to_numpy()
        .reshape(len(ids), -1)
    )
    connection = _get_driver_connection(session)
    register_vector(connection)
    with (
        connection.cursor() as cursor,
        cursor.copy(
            "copy stage_embedding (sample_id, embedding) from stdin (format binary)"
        ) as copy,
    ):
        copy.set_types(["uuid", "vector"])
        for sample_id, vector in zip(ids, vectors, strict=True):
            copy.write_row((UUID(sample_id), vector))


def _has_member_field(*, page: pa.Table, field: str) -> bool:
    member_type = page.schema.field("members").type.value_type
    return member_type.get_field_index(field) >= 0


def _round_to_pixels(column: pa.ChunkedArray) -> pa.Array:
    """Round half up, as the DuckDB loader of silver does."""
    return pa.array(np.floor(column.to_numpy() + 0.5).astype(np.int32))


def _copy_as_csv(
    *, session: Session, table: str, columns: dict[str, pa.ChunkedArray | pa.Array]
) -> None:
    sink = io.BytesIO()
    pa_csv.write_csv(
        data=pa.table(columns),
        output_file=sink,
        write_options=pa_csv.WriteOptions(include_header=False),
    )
    with (
        _get_driver_connection(session).cursor() as cursor,
        cursor.copy(
            sql.SQL("copy {} ({}) from stdin (format csv)").format(
                sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns))
            )
        ) as copy,
    ):
        copy.write(sink.getvalue())


def _get_driver_connection(session: Session) -> psycopg.Connection:
    """Return the psycopg connection of the open transaction, which has `COPY`."""
    connection = session.connection().connection.driver_connection
    assert isinstance(connection, psycopg.Connection)
    return connection
