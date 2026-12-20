#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Publish the logged edits and reviews of the curators as immutable event files.

The triggers of `sync_state` log every edit of a curator to a box, and every link and
unlink of the review tag. An event file holds the log entries after the last file of
the dataset: each box as LightlyStudio holds it now, or a tombstone when it is gone,
and each reviewed image as it is now. A file names the range of the log that it covers,
and the file before it. A stored file never changes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq

from cv_lakehouse_studio.sync_state import BOX_KIND, REVIEW_KIND, SYNC_SCHEMA

EVENTS_FILE = "events.parquet"

# The contract with `lakehouse_cv.contract.studio_events`: the footer key that names
# the schema version, and the version that this export writes.
EVENT_SCHEMA_VERSION_KEY = b"cv_lakehouse.event_schema"
EVENT_SCHEMA_VERSION = 2

_STRING_LIST = pa.list_(pa.string())

# Version 2 of the event schema. A tombstone has no label and no box. A review holds
# no label and no box, and a review taken back holds nothing but its image.
EVENT_SCHEMA = pa.schema(
    [
        pa.field(name="kind", type=pa.string(), nullable=False),
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="log_sequence", type=pa.int64(), nullable=False),
        pa.field(name="is_deleted", type=pa.bool_(), nullable=False),
        pa.field(name="label_name", type=pa.string()),
        pa.field(name="class_name", type=pa.string()),
        pa.field(name="x", type=pa.float64()),
        pa.field(name="y", type=pa.float64()),
        pa.field(name="w", type=pa.float64()),
        pa.field(name="h", type=pa.float64()),
        pa.field(name="supersedes", type=_STRING_LIST),
        pa.field(name="classes", type=_STRING_LIST),
        pa.field(name="box_ids", type=_STRING_LIST),
        pa.field(name="drawn_box_ids", type=_STRING_LIST),
    ],
    metadata={EVENT_SCHEMA_VERSION_KEY: str(EVENT_SCHEMA_VERSION).encode()},
)


@dataclass(frozen=True)
class EventFile:
    event_file_id: str
    sequence: int
    parent_event_file_id: str | None
    after_log_sequence: int
    last_log_sequence: int
    created_at: datetime
    row_count: int
    size: int
    sha256: str
    schema_version: int


def read_chain_id(connection: psycopg.Connection) -> str:
    row = connection.execute(
        f"select chain_id from {SYNC_SCHEMA}.event_chain"
    ).fetchone()
    if row is None:
        raise RuntimeError("The sync has not created the event chain yet.")
    return row[0]


def publish_event_file_if_new(
    connection: psycopg.Connection, dataset: str
) -> EventFile | None:
    """Store a new event file when the log holds an edit after the last file."""
    with connection.transaction():
        # The lock waits for every transaction that writes the log, and holds the next
        # ones until this one ends. Every entry up to the last one has then committed,
        # so no later file skips an entry that commits late.
        connection.execute(f"lock table {SYNC_SCHEMA}.edit_log in exclusive mode")
        files = list_event_files(connection=connection, dataset=dataset)
        latest = files[-1] if files else None
        after = 0 if latest is None else latest.last_log_sequence
        last = _read_last_log_sequence(connection)
        events = read_events(
            connection=connection,
            dataset=dataset,
            after_log_sequence=after,
            last_log_sequence=last,
        )
        if events.num_rows == 0:
            return None
        content = _serialize_events(events)
        sha256 = hashlib.sha256(content).hexdigest()
        sequence = 1 if latest is None else latest.sequence + 1
        event_file = EventFile(
            event_file_id=f"{sequence:06d}-{sha256[:12]}",
            sequence=sequence,
            parent_event_file_id=None if latest is None else latest.event_file_id,
            after_log_sequence=after,
            last_log_sequence=last,
            created_at=datetime.now(tz=UTC),
            row_count=events.num_rows,
            size=len(content),
            sha256=sha256,
            schema_version=EVENT_SCHEMA_VERSION,
        )
        connection.execute(
            f"""
            insert into {SYNC_SCHEMA}.event_file
                (dataset, sequence, event_file_id, parent_event_file_id,
                 after_log_sequence, last_log_sequence, created_at, row_count, size,
                 sha256, schema_version, content)
            values (%(dataset)s, %(sequence)s, %(event_file_id)s,
                    %(parent_event_file_id)s, %(after_log_sequence)s,
                    %(last_log_sequence)s, %(created_at)s, %(row_count)s, %(size)s,
                    %(sha256)s, %(schema_version)s, %(content)s)
            """,
            {"dataset": dataset, "content": content, **event_file.__dict__},
        )
    return event_file


def read_events(
    *,
    connection: psycopg.Connection,
    dataset: str,
    after_log_sequence: int,
    last_log_sequence: int,
) -> pa.Table:
    """Return the edited boxes and the reviewed images of a part of the log.

    The rows come in the order of the log.
    """
    parameters = {
        "dataset": dataset,
        "after": after_log_sequence,
        "last": last_log_sequence,
        "box_kind": BOX_KIND,
        "review_kind": REVIEW_KIND,
    }
    rows = sorted(
        [
            *connection.execute(_BOX_EVENT_QUERY, parameters).fetchall(),
            *connection.execute(_REVIEW_EVENT_QUERY, parameters).fetchall(),
        ],
        key=lambda row: (row[4], row[3]),
    )
    columns = list(zip(*rows, strict=True)) or [[] for _ in EVENT_SCHEMA]
    return pa.table(
        [
            pa.array(list(column), type=field.type)
            for column, field in zip(columns, EVENT_SCHEMA, strict=True)
        ],
        schema=EVENT_SCHEMA,
    )


def list_event_files(connection: psycopg.Connection, dataset: str) -> list[EventFile]:
    rows = connection.execute(
        f"""
        select event_file_id, sequence, parent_event_file_id, after_log_sequence,
               last_log_sequence, created_at, row_count, size, sha256, schema_version
        from {SYNC_SCHEMA}.event_file
        where dataset = %(dataset)s
        order by sequence
        """,
        {"dataset": dataset},
    ).fetchall()
    return [
        EventFile(
            event_file_id=row[0],
            sequence=row[1],
            parent_event_file_id=row[2],
            after_log_sequence=row[3],
            last_log_sequence=row[4],
            created_at=row[5],
            row_count=row[6],
            size=row[7],
            sha256=row[8],
            schema_version=row[9],
        )
        for row in rows
    ]


def read_event_file_content(
    *, connection: psycopg.Connection, dataset: str, event_file_id: str
) -> bytes | None:
    row = connection.execute(
        f"""
        select content from {SYNC_SCHEMA}.event_file
        where dataset = %(dataset)s and event_file_id = %(event_file_id)s
        """,
        {"dataset": dataset, "event_file_id": event_file_id},
    ).fetchone()
    return None if row is None else bytes(row[0])


def _read_last_log_sequence(connection: psycopg.Connection) -> int:
    row = connection.execute(
        f"select coalesce(max(sequence), 0) from {SYNC_SCHEMA}.edit_log"
    ).fetchone()
    return 0 if row is None else int(row[0])


def _serialize_events(events: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table=events, where=sink)
    return sink.getvalue().to_pybytes()


# A label that is a WordNet synset, such as `person.n.01`, is its own class.
_SYNSET_PATTERN = r"^\S+\.[nvasr]\.[0-9]{2}$"

# Every logged box, with the image of the box as the log or LightlyStudio names it. A
# box of the sync carries the member box ids of its gold box in `supersedes`. A drawn
# box supersedes nothing. A label of `dataset_label`, such as a target of an export,
# takes the synset there. Any other label that is a synset is its own class.
_BOX_EVENT_QUERY = f"""
with logged as (
    select sample_id, max(sequence) as log_sequence,
           (array_agg(image_id order by sequence desc)
               filter (where image_id is not null))[1] as image_id
    from {SYNC_SCHEMA}.edit_log
    where sequence > %(after)s and sequence <= %(last)s and kind = %(box_kind)s
    group by sample_id
),
box as (
    select base.sample_id, base.parent_sample_id as image_id,
           label.annotation_label_name as label,
           detection.x, detection.y, detection.width, detection.height
    from annotation_base base
    join object_detection_annotation detection on detection.sample_id = base.sample_id
    join annotation_label label
        on label.annotation_label_id = base.annotation_label_id
),
edited as (
    select logged.sample_id, logged.log_sequence, image.dataset,
           image.file_name as image_key
    from logged
    left join box on box.sample_id = logged.sample_id
    join {SYNC_SCHEMA}.loaded_image image
        on image.image_id = coalesce(box.image_id, logged.image_id)
    -- An annotation that is no box, such as a classification, is no event.
    where box.sample_id is not null
       or not exists (
           select from annotation_base other where other.sample_id = logged.sample_id
       )
)
select %(box_kind)s, edited.dataset, edited.image_key, edited.sample_id::text,
       edited.log_sequence, box.sample_id is null, box.label,
       coalesce(
           label.class_name,
           case when lower(box.label) ~ '{_SYNSET_PATTERN}' then lower(box.label) end
       ),
       box.x::float8, box.y::float8, box.width::float8, box.height::float8,
       coalesce(member.members, '{{}}'::text[]), null::text[], null::text[],
       null::text[]
from edited
left join box on box.sample_id = edited.sample_id
left join {SYNC_SCHEMA}.box_member member on member.sample_id = edited.sample_id
left join {SYNC_SCHEMA}.dataset_label label
    on label.dataset = edited.dataset and label.label_name = box.label
where edited.dataset = %(dataset)s
"""

# Every image whose review tag a curator linked or unlinked, as it is now. A linked
# image is a review: the classes that its dataset shows, the gold box ids of the boxes
# of the sync on it, and the LightlyStudio ids of the boxes that a curator drew there.
# An export box gives the id of every gold box in it. An unlinked image takes the review
# back. A box of the sync that a curator edited gives its LightlyStudio id, as
# `silver/curated` keys the curated box by that id.
_REVIEW_EVENT_QUERY = f"""
with logged as (
    select sample_id as image_id, max(sequence) as log_sequence
    from {SYNC_SCHEMA}.edit_log
    where sequence > %(after)s and sequence <= %(last)s and kind = %(review_kind)s
    group by sample_id
),
reviewed as (
    select logged.image_id, logged.log_sequence, image.dataset,
           image.file_name as image_key,
           exists (
               select from sampletaglinktable link
               join {SYNC_SCHEMA}.review_tag tag using (tag_id)
               where link.sample_id = logged.image_id
           ) as is_linked
    from logged
    join {SYNC_SCHEMA}.loaded_image image on image.image_id = logged.image_id
    where image.dataset = %(dataset)s
),
image_box as (
    select base.parent_sample_id as image_id, base.sample_id, ids.box_id,
           loaded.sample_id is null and exported.sample_id is null as is_drawn
    from annotation_base base
    join object_detection_annotation detection using (sample_id)
    left join {SYNC_SCHEMA}.loaded_group_box loaded using (sample_id)
    left join {SYNC_SCHEMA}.loaded_export_box exported using (sample_id)
    cross join lateral unnest(
        case
            when exists (
                select from {SYNC_SCHEMA}.edit_log edit
                where edit.sample_id = base.sample_id and edit.kind = %(box_kind)s
            ) then array[base.sample_id::text]
            when loaded.sample_id is not null then array[loaded.box_id]
            when exported.sample_id is not null then exported.gold_box_ids
            else array[base.sample_id::text]
        end
    ) as ids (box_id)
    where base.parent_sample_id in (select image_id from reviewed)
)
select %(review_kind)s, reviewed.dataset, reviewed.image_key,
       reviewed.image_id::text, reviewed.log_sequence, not reviewed.is_linked,
       null::text, null::text, null::float8, null::float8, null::float8, null::float8,
       null::text[],
       case when reviewed.is_linked then coalesce(classes.class_names, '{{}}') end,
       case when reviewed.is_linked then coalesce(
           (select array_agg(distinct box_id order by box_id) from image_box
            where image_box.image_id = reviewed.image_id and not is_drawn),
           '{{}}'
       ) end,
       case when reviewed.is_linked then coalesce(
           (select array_agg(sample_id::text order by sample_id) from image_box
            where image_box.image_id = reviewed.image_id and is_drawn),
           '{{}}'
       ) end
from reviewed
left join {SYNC_SCHEMA}.view_classes classes on classes.dataset = reviewed.dataset
"""
