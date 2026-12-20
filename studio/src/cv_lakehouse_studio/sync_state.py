#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The tables and the triggers that the sync and the export add to LightlyStudio.

LightlyStudio records no change. So triggers log every write of a curator to a box in
`edit_log`, and every link and unlink of the review tag, and the export publishes the
logged boxes and reviews as event files. The sync marks its
own writes with `lakehouse.origin`, and the triggers skip them.

The triggers also guard a box that a curator edited after the last edit that gold
holds. A write of the sync to such a box does nothing, also when the curator edits
while the sync runs.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlmodel import Session

SYNC_SCHEMA = "lakehouse_sync"

# The setting that marks a write of the sync, and the setting that names the last log
# entry that gold holds. Both hold for one transaction.
ORIGIN_SETTING = "lakehouse.origin"
SYNC_ORIGIN = "sync"
GOLD_LOG_SEQUENCE_SETTING = "lakehouse.gold_log_sequence"

# The tables of LightlyStudio that hold a box. A relabel writes `annotation_base`, and a
# move writes `object_detection_annotation`.
BOX_TABLES = ("annotation_base", "object_detection_annotation")
# The table of LightlyStudio that links a tag to a sample.
TAG_LINK_TABLE = "sampletaglinktable"
# The kinds of a log entry: a write to a box, or a link or unlink of the review tag.
BOX_KIND = "box"
REVIEW_KIND = "review"

_STATEMENTS = (
    f"create schema if not exists {SYNC_SCHEMA}",
    # How a gold dataset maps onto Studio datasets. A row is written once, so a later
    # count never moves an image into another Studio dataset.
    f"""
    create table if not exists {SYNC_SCHEMA}.studio_dataset (
        studio_dataset text primary key,
        dataset text not null,
        split text,
        shard integer,
        num_shards integer
    )
    """,
    # How a gold group maps onto Studio datasets. The sync no longer writes the table
    # above, which mapped a silver dataset.
    f"""
    create table if not exists {SYNC_SCHEMA}.studio_group_dataset (
        studio_dataset text primary key,
        gold_group text not null,
        shard integer,
        num_shards integer
    )
    """,
    # The gold box of every box sample of a group dataset. Its sample id is a digest
    # of the group and the box id, so only this table leads back.
    f"""
    create table if not exists {SYNC_SCHEMA}.loaded_group_box (
        sample_id uuid primary key,
        gold_group text not null,
        box_id text not null
    )
    """,
    # How a silver set maps onto its read-only Studio datasets. A row is written once.
    f"""
    create table if not exists {SYNC_SCHEMA}.studio_read_only_dataset (
        studio_dataset text primary key,
        silver_set text not null,
        shard integer,
        num_shards integer
    )
    """,
    # The member box ids of every box sample of a group dataset. The export writes them
    # in `supersedes`. A box with an edit after gold keeps the members that the curator
    # saw.
    f"""
    create table if not exists {SYNC_SCHEMA}.box_member (
        sample_id uuid primary key,
        dataset text not null,
        members text[] not null
    )
    """,
    # A sample that a vector load asked for and got no vector, with the model and the
    # gold build that it read. The sync asks again only for another source. A pending
    # load writes a source of its own, so a failed load asks again.
    f"""
    create table if not exists {SYNC_SCHEMA}.vector_request (
        sample_id uuid primary key,
        vector_source text not null
    )
    """,
    f"""
    create index if not exists vector_request_vector_source
    on {SYNC_SCHEMA}.vector_request (vector_source)
    """,
    # The classes that each dataset shows, by the dataset of `loaded_image`. A review
    # holds the classes that the curator could see.
    f"""
    create table if not exists {SYNC_SCHEMA}.view_classes (
        dataset text primary key,
        class_names text[] not null
    )
    """,
    # The tag `lakehouse/reviewed` of each group dataset. A curator links it to an image
    # to review the image.
    f"""
    create table if not exists {SYNC_SCHEMA}.review_tag (
        tag_id uuid primary key,
        collection_id uuid not null
    )
    """,
    # How an export maps onto Studio datasets. A row is written once.
    f"""
    create table if not exists {SYNC_SCHEMA}.studio_export_dataset (
        studio_dataset text primary key,
        spec text not null,
        shard integer,
        num_shards integer
    )
    """,
    # The synset that each label of a dataset stands for, by the dataset of
    # `loaded_image`. A label of an export names a target, and an edit takes the root
    # synset of the target.
    f"""
    create table if not exists {SYNC_SCHEMA}.dataset_label (
        dataset text not null,
        label_name text not null,
        class_name text not null,
        primary key (dataset, label_name)
    )
    """,
    # The gold boxes of every box sample of an export dataset. A review confirms them.
    f"""
    create table if not exists {SYNC_SCHEMA}.loaded_export_box (
        sample_id uuid primary key,
        dataset text not null,
        gold_box_ids text[] not null
    )
    """,
    # The gold identity of every image that the sync wrote. The export names the image
    # of an event with it. An image of a group dataset has the dataset `gold.<group>`,
    # its role as the split, and its image key as the file name.
    f"""
    create table if not exists {SYNC_SCHEMA}.loaded_image (
        image_id uuid primary key,
        dataset text not null,
        split text not null,
        file_name text not null
    )
    """,
    # The record of what the sync last wrote, and of the gold it last read. A full
    # overwrite needs neither.
    f"drop table if exists {SYNC_SCHEMA}.loaded_box",
    f"drop table if exists {SYNC_SCHEMA}.synced_dataset",
    # The snapshots of ADR 0009. Silver reads the event files only.
    f"drop table if exists {SYNC_SCHEMA}.snapshot",
    # One row per database. A new database starts a new chain of event files.
    f"""
    create table if not exists {SYNC_SCHEMA}.event_chain (
        chain_id text primary key,
        created_at timestamptz not null default now()
    )
    """,
    f"""
    insert into {SYNC_SCHEMA}.event_chain (chain_id)
    select gen_random_uuid()::text
    where not exists (select from {SYNC_SCHEMA}.event_chain)
    """,
    # One row per write of a curator to a box. `image_id` is the image of the box, when
    # the trigger can tell it.
    f"""
    create table if not exists {SYNC_SCHEMA}.edit_log (
        sequence bigserial primary key,
        sample_id uuid not null,
        image_id uuid,
        logged_at timestamptz not null default now()
    )
    """,
    f"""
    create index if not exists edit_log_sample_id
    on {SYNC_SCHEMA}.edit_log (sample_id, sequence)
    """,
    # A review entry names the image as its sample. An entry before reviews is a box.
    f"""
    alter table {SYNC_SCHEMA}.edit_log
    add column if not exists kind text not null default '{BOX_KIND}'
    """,
    # An event file never changes. The bytes that the lake pinned stay the bytes that
    # the export serves.
    f"""
    create table if not exists {SYNC_SCHEMA}.event_file (
        dataset text not null,
        sequence integer not null,
        event_file_id text not null,
        parent_event_file_id text,
        after_log_sequence bigint not null,
        last_log_sequence bigint not null,
        created_at timestamptz not null,
        row_count integer not null,
        size integer not null,
        sha256 text not null,
        content bytea not null,
        primary key (dataset, sequence)
    )
    """,
    # The version of the event schema of each file. A file before version 2 is 1.
    f"""
    alter table {SYNC_SCHEMA}.event_file
    add column if not exists schema_version integer not null default 1
    """,
    # A curator write: log it. A box that a curator moves loses its vector, as the
    # vector shows the old crop. The sync loads the new vector once gold holds the move.
    f"""
    create or replace function {SYNC_SCHEMA}.log_curator_edit() returns trigger
    language plpgsql as $$
    declare
        edited record;
        image uuid;
    begin
        if tg_op = 'DELETE' then edited := old; else edited := new; end if;
        if tg_table_name = 'annotation_base' then
            image := edited.parent_sample_id;
        else
            select parent_sample_id into image from annotation_base
            where sample_id = edited.sample_id;
        end if;
        insert into {SYNC_SCHEMA}.edit_log (sample_id, image_id)
        values (edited.sample_id, image);
        -- PL/pgSQL resolves every field of a condition, so the table comes first.
        if tg_table_name = 'object_detection_annotation' and tg_op = 'UPDATE' then
            if (old.x, old.y, old.width, old.height)
                is distinct from (new.x, new.y, new.width, new.height)
            then
                delete from sample_embedding where sample_id = new.sample_id;
            end if;
        end if;
        return null;
    end $$
    """,
    # A sync write to a box that a curator edited after the gold of the sync: skip it.
    # Each query of a trigger takes a new snapshot, so it sees an edit that committed
    # while the statement of the sync waited for the row.
    f"""
    create or replace function {SYNC_SCHEMA}.guard_curator_edit() returns trigger
    language plpgsql as $$
    declare
        edited record;
    begin
        if tg_op = 'DELETE' then edited := old; else edited := new; end if;
        if exists (
            select from {SYNC_SCHEMA}.edit_log
            where sample_id = edited.sample_id
              and kind = '{BOX_KIND}'
              and sequence > current_setting('{GOLD_LOG_SEQUENCE_SETTING}')::bigint
        ) then
            return null;
        end if;
        return edited;
    end $$
    """,
    # A curator links or unlinks the review tag of a dataset: log a review of the
    # image. The export reads the state of the link when it publishes.
    f"""
    create or replace function {SYNC_SCHEMA}.log_review_tag() returns trigger
    language plpgsql as $$
    declare
        linked record;
    begin
        if tg_op = 'DELETE' then linked := old; else linked := new; end if;
        if exists (
            select from {SYNC_SCHEMA}.review_tag where tag_id = linked.tag_id
        ) then
            insert into {SYNC_SCHEMA}.edit_log (sample_id, image_id, kind)
            values (linked.sample_id, linked.sample_id, '{REVIEW_KIND}');
        end if;
        return null;
    end $$
    """,
    f"""
    create or replace trigger lakehouse_log_review_tag
    after insert or delete on {TAG_LINK_TABLE}
    for each row
    when (current_setting('{ORIGIN_SETTING}', true) is distinct from '{SYNC_ORIGIN}')
    execute function {SYNC_SCHEMA}.log_review_tag()
    """,
    *(
        statement
        for table in BOX_TABLES
        for statement in (
            f"""
            create or replace trigger lakehouse_log_curator_edit
            after insert or update or delete on {table}
            for each row
            when (current_setting('{ORIGIN_SETTING}', true)
                  is distinct from '{SYNC_ORIGIN}')
            execute function {SYNC_SCHEMA}.log_curator_edit()
            """,
            f"""
            create or replace trigger lakehouse_guard_curator_edit
            before update or delete on {table}
            for each row
            when (current_setting('{ORIGIN_SETTING}', true) = '{SYNC_ORIGIN}')
            execute function {SYNC_SCHEMA}.guard_curator_edit()
            """,
        )
    ),
)


def create_sync_schema(session: Session) -> None:
    for statement in _STATEMENTS:
        session.execute(text(statement))
    session.commit()


def read_chain_id(session: Session) -> str:
    return session.execute(
        text(f"select chain_id from {SYNC_SCHEMA}.event_chain")
    ).scalar_one()
