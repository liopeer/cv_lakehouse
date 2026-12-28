#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Overwrite one Studio dataset with its slice of a gold group, a silver set or an
export.

Every run writes every image and every box of the view, by ids that digest the keys of
the lake. A row that exists is updated in place, so a rerun changes nothing. The lake
owns the annotations, so a box that the view does not hold is deleted. The sync keeps
no record of what it wrote.

The sync writes a view in batches of images, one transaction each. A batch is a shard
of the slice, so it holds every box of its images. A gold group of millions of boxes
then takes no single transaction, and no more memory than one batch (ADR 0038).

A gold dataset shows every class of its group under its synset, and has no review tag.
Only an export dataset takes a review (ADR 0038). An image of a gold dataset carries the
tag `finding/<check>` of each check in the work queue of gold (ADR 0039).

An edit of a curator in a gold dataset wins until gold holds it. The triggers of
`sync_state` log every edit, and the sync leaves a box that has an edit after the last
one that gold holds. A read-only dataset of a silver set takes no edit: each run writes
it in full, and erases every edit (ADR 0028 rule 33).

An export dataset shows the latest build of an export with `studio: true`, and takes
edits as a gold dataset does. A new build samples other images, so an image that the
build lacks leaves, unless the log holds an entry of it after the last event that the
export holds (ADR 0029).
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import cast
from uuid import UUID, uuid4

import pyarrow as pa
from sqlalchemy import CursorResult, text
from sqlmodel import Session

from cv_lakehouse_studio.gold_client import (
    EventMarker,
    GoldClient,
    GoldGroup,
    GoldSlice,
    ServedExport,
    ViewSlice,
)
from cv_lakehouse_studio.scaffolding import (
    DatasetScaffold,
    get_or_create_dataset_scaffold,
    get_or_create_default_embedding_model,
    get_or_create_sample_tags,
)
from cv_lakehouse_studio.staging import (
    create_embedding_staging_table,
    create_staging_tables,
    derive_studio_ids,
    name_export_namespace,
    name_gold_namespace,
    name_read_only_namespace,
    stage_boxes,
    stage_embeddings,
    stage_image_findings,
    stage_images,
    stage_names,
)
from cv_lakehouse_studio.studio_datasets import (
    StudioDataset,
    name_export_dataset,
    name_group_dataset,
    name_read_only_dataset,
)
from cv_lakehouse_studio.sync_state import (
    BOX_KIND,
    GOLD_LOG_SEQUENCE_SETTING,
    ORIGIN_SETTING,
    SYNC_ORIGIN,
    SYNC_SCHEMA,
    read_chain_id,
)

# The largest statement of a healthy first sync runs for minutes. A bad plan runs for
# hours.
DEFAULT_STATEMENT_TIMEOUT_SECONDS = 1800.0
ROLE_TAGS = ("role/train", "role/val", "role/test")
# A curator links this tag to an image of an export dataset to review it. The sync never
# links it.
REVIEW_TAG = "lakehouse/reviewed"
# The lake links `finding/<check>` to an image of a gold dataset, and owns these links.
FINDING_TAG_PREFIX = "finding/"
# A batch of this many images holds about 400000 boxes of Open Images.
DEFAULT_IMAGES_PER_BATCH = 50_000
# The log sequence of a read-only dataset: every edit is older, so the sync overwrites
# it.
READ_ONLY_LOG_SEQUENCE = 2**63 - 1


class ViewKind(StrEnum):
    GOLD = "gold"
    READ_ONLY = "read_only"
    EXPORT = "export"


@dataclass(frozen=True)
class StudioView:
    """What the sync writes into the Studio datasets of one gold group, silver set or
    export.
    """

    # The dataset of `loaded_image`, such as `gold.coco`, `lvis_READONLY` or
    # `person_head_EXPORT`. Every shard shares it.
    loaded_dataset: str
    namespace: str
    kind: ViewKind
    # The gold group, or None for a read-only view and an export.
    gold_group: str | None
    # The last edit that the lake holds. A read-only view holds every edit, as it
    # erases them.
    last_event: EventMarker | None
    # The labels of the boxes.
    class_names: Sequence[str]
    embedding_model: str | None
    # The synset of each label that is no synset itself, such as a target of an export.
    label_classes: Mapping[str, str] = field(default_factory=dict)
    # The synsets that a review of an image states. Empty for a view without reviews.
    review_class_names: Sequence[str] = ()
    # The model and the gold build of the vectors. A sample that a load of this source
    # left without a vector waits for another source.
    vector_source: str | None = None

    @property
    def is_read_only(self) -> bool:
        return self.kind == ViewKind.READ_ONLY

    @property
    def takes_reviews(self) -> bool:
        return self.kind == ViewKind.EXPORT


@dataclass(frozen=True)
class SyncReport:
    studio_dataset: str
    num_images: int
    num_new_boxes: int
    num_updated_boxes: int
    num_removed_boxes: int
    num_embeddings: int
    num_removed_images: int = 0
    num_batches: int = 1


def find_gold_log_sequence(session: Session, last_event: EventMarker | None) -> int:
    """Return the last log entry of this database that gold holds, or 0 for none.

    Gold of another database holds no edit of this one.
    """
    if last_event is None or last_event.chain_id != read_chain_id(session):
        return 0
    return last_event.log_sequence


def sync_group(
    *,
    client: GoldClient,
    group: GoldGroup,
    studio_dataset: StudioDataset,
    class_names: Sequence[str],
    embedding_model: str | None,
    image_base: str,
    statement_timeout_seconds: float,
    images_per_batch: int = DEFAULT_IMAGES_PER_BATCH,
) -> SyncReport:
    """Overwrite the Studio dataset of a gold group, with every class of the group."""
    view = StudioView(
        loaded_dataset=name_group_dataset(group.group),
        namespace=name_gold_namespace(group.group),
        kind=ViewKind.GOLD,
        gold_group=group.group,
        last_event=group.last_event,
        class_names=class_names,
        embedding_model=embedding_model,
        vector_source=None
        if embedding_model is None
        else f"{embedding_model}/{group.build_id}",
    )
    return sync_view(
        client=client,
        view=view,
        studio_dataset=studio_dataset,
        image_base=image_base,
        statement_timeout_seconds=statement_timeout_seconds,
        images_per_batch=images_per_batch,
    )


def sync_read_only_set(
    *,
    client: GoldClient,
    dataset: str,
    studio_dataset: StudioDataset,
    class_names: Sequence[str],
    image_base: str,
    statement_timeout_seconds: float,
    images_per_batch: int = DEFAULT_IMAGES_PER_BATCH,
) -> SyncReport:
    """Overwrite one read-only Studio dataset of a silver set, with its own classes."""
    view = StudioView(
        loaded_dataset=name_read_only_dataset(dataset),
        namespace=name_read_only_namespace(dataset),
        kind=ViewKind.READ_ONLY,
        gold_group=None,
        last_event=None,
        class_names=class_names,
        embedding_model=None,
    )
    return sync_view(
        client=client,
        view=view,
        studio_dataset=studio_dataset,
        image_base=image_base,
        statement_timeout_seconds=statement_timeout_seconds,
        images_per_batch=images_per_batch,
    )


def sync_export(
    *,
    client: GoldClient,
    export: ServedExport,
    studio_dataset: StudioDataset,
    image_base: str,
    statement_timeout_seconds: float,
    images_per_batch: int = DEFAULT_IMAGES_PER_BATCH,
) -> SyncReport:
    """Overwrite one Studio dataset of an export, with its targets as the labels.

    A review states every synset of every target, so it claims each whole target.
    """
    view = StudioView(
        loaded_dataset=name_export_dataset(export.spec),
        namespace=name_export_namespace(export.spec),
        kind=ViewKind.EXPORT,
        gold_group=None,
        last_event=export.last_event,
        class_names=[item.label for item in export.classes],
        embedding_model=None,
        label_classes={item.label: item.class_name for item in export.classes},
        review_class_names=sorted(
            {
                synset
                for item in export.classes
                for synset in (item.synsets or [item.class_name])
            }
        ),
    )
    return sync_view(
        client=client,
        view=view,
        studio_dataset=studio_dataset,
        image_base=image_base,
        statement_timeout_seconds=statement_timeout_seconds,
        images_per_batch=images_per_batch,
    )


def split_into_batches(*, view_slice: ViewSlice, num_batches: int) -> list[ViewSlice]:
    """Split a slice into shards of the gold API that hold it together.

    Batch j of shard k of N is shard k + N * j of N * M. An image is in shard k of N
    exactly when its shard of N * M is one of these.
    """
    if num_batches == 1:
        return [view_slice]
    shard = view_slice.shard or 0
    num_shards = view_slice.num_shards or 1
    return [
        view_slice.model_copy(
            update={
                "shard": shard + num_shards * batch,
                "num_shards": num_shards * num_batches,
            }
        )
        for batch in range(num_batches)
    ]


def sync_view(
    *,
    client: GoldClient,
    view: StudioView,
    studio_dataset: StudioDataset,
    image_base: str,
    statement_timeout_seconds: float,
    images_per_batch: int = DEFAULT_IMAGES_PER_BATCH,
) -> SyncReport:
    name = studio_dataset.name
    # The resolvers commit, and a commit drops the staging tables, so every resolver
    # call comes before the first staging statement.
    scaffold = get_or_create_dataset_scaffold(
        dataset=name,
        class_names=view.class_names,
        tag_names=(*ROLE_TAGS, REVIEW_TAG) if view.takes_reviews else ROLE_TAGS,
    )
    session = scaffold.session
    gold_log_sequence = (
        READ_ONLY_LOG_SEQUENCE
        if view.is_read_only
        else find_gold_log_sequence(session=session, last_event=view.last_event)
    )
    parameters: dict[str, object] = {
        "dataset": view.loaded_dataset,
        "group": view.gold_group,
        "is_gold": view.kind == ViewKind.GOLD,
        "is_export": view.kind == ViewKind.EXPORT,
        "is_editable": not view.is_read_only,
        "takes_reviews": view.takes_reviews,
        "review_class_names": list(view.review_class_names),
        "review_tag_name": REVIEW_TAG,
        "labels": list(view.label_classes),
        "label_classes": list(view.label_classes.values()),
        "review_tag": scaffold.tag_ids.get(REVIEW_TAG),
        "image_base": image_base.rstrip("/"),
        "collection": scaffold.collection_id,
        "annotations": scaffold.annotation_collection_id,
        "now": datetime.now(tz=UTC).replace(tzinfo=None),
        "model_name": view.embedding_model,
        "dataset_id": scaffold.dataset_id,
        "vector_source": view.vector_source,
    }
    _begin_sync_transaction(
        session=session,
        statement_timeout_seconds=statement_timeout_seconds,
        gold_log_sequence=gold_log_sequence,
    )
    for statement in _VIEW_STATEMENTS:
        session.execute(text(statement), parameters)
    session.commit()

    count = client.count_images(studio_dataset.view_slice)
    batches = split_into_batches(
        view_slice=studio_dataset.view_slice,
        num_batches=max(1, math.ceil(count / images_per_batch)),
    )
    totals = Counter[str]()
    for batch in batches:
        totals.update(
            _sync_batch(
                client=client,
                view=view,
                scaffold=scaffold,
                batch=batch,
                parameters=parameters,
                statement_timeout_seconds=statement_timeout_seconds,
                gold_log_sequence=gold_log_sequence,
            )
        )
    return SyncReport(
        studio_dataset=name,
        num_images=totals["images"],
        num_new_boxes=totals["new_boxes"],
        num_updated_boxes=totals["changed_box_table"],
        num_removed_boxes=totals["removed_box_samples"],
        num_embeddings=totals["embeddings"],
        num_removed_images=totals["removed_images"],
        num_batches=len(batches),
    )


def _sync_batch(
    *,
    client: GoldClient,
    view: StudioView,
    scaffold: DatasetScaffold,
    batch: ViewSlice,
    parameters: Mapping[str, object],
    statement_timeout_seconds: float,
    gold_log_sequence: int,
) -> Counter[str]:
    """Write one batch in one transaction, then its vectors in another."""
    session = scaffold.session
    # The resolvers commit, so the finding tags exist before the transaction.
    work_queue = client.read_work_queue(batch) if isinstance(batch, GoldSlice) else None
    finding_tag_ids = (
        {}
        if work_queue is None
        else _get_or_create_finding_tags(scaffold=scaffold, work_queue=work_queue)
    )
    _begin_sync_transaction(
        session=session,
        statement_timeout_seconds=statement_timeout_seconds,
        gold_log_sequence=gold_log_sequence,
    )
    create_staging_tables(session)
    stage_names(session=session, table="stage_label", ids=scaffold.label_ids)
    # The role tags only: the review tag belongs to the curators.
    stage_names(
        session=session,
        table="stage_tag",
        ids={name: scaffold.tag_ids[name] for name in ROLE_TAGS},
    )
    for page in client.iter_pages(table="images", view_slice=batch):
        stage_images(session=session, namespace=view.namespace, page=page)
    # Without a class, every box leaves, as no box has a label.
    if view.class_names:
        for page in client.iter_pages(table="boxes", view_slice=batch):
            stage_boxes(session=session, namespace=view.namespace, page=page)
    if work_queue is not None:
        stage_image_findings(
            session=session,
            namespace=view.namespace,
            work_queue=work_queue,
            tag_ids=finding_tag_ids,
        )
    # Autovacuum never analyzes a temp table. Without statistics, the planner guesses
    # the size of each staging table.
    session.execute(
        text(
            "analyze stage_label, stage_tag, stage_image, stage_box, "
            "stage_image_finding"
        )
    )

    batch_parameters = {
        **parameters,
        "shard": batch.shard,
        "num_shards": batch.num_shards,
        "pending_source": f"pending/{uuid4()}",
        # A gold build before the work queue tells no finding, so the links stay.
        "tags_findings": work_queue is not None,
    }
    counts = Counter[str](
        {
            key: cast(
                CursorResult, session.execute(text(statement), batch_parameters)
            ).rowcount
            for key, statement in _MERGE_STATEMENTS
        }
    )
    requests_vectors = (
        view.embedding_model is not None
        and cast(
            CursorResult,
            session.execute(text(_REQUEST_VECTORS_STATEMENT), batch_parameters),
        ).rowcount
        > 0
    )
    session.commit()

    if requests_vectors:
        counts["embeddings"] = _load_vectors(
            client=client,
            scaffold=scaffold,
            namespace=view.namespace,
            embedding_model=view.embedding_model,
            view_slice=batch,
            class_names=view.class_names,
            statement_timeout_seconds=statement_timeout_seconds,
            gold_log_sequence=gold_log_sequence,
        )
        _begin_sync_transaction(
            session=session,
            statement_timeout_seconds=statement_timeout_seconds,
            gold_log_sequence=gold_log_sequence,
        )
        for statement in _SETTLE_VECTOR_REQUESTS_STATEMENTS:
            session.execute(text(statement), batch_parameters)
        session.commit()
    return counts


def _get_or_create_finding_tags(
    *, scaffold: DatasetScaffold, work_queue: pa.Table
) -> dict[str, UUID]:
    """Return the tag id of each check in the work queue, by the check."""
    checks = sorted(
        {
            check
            for checks in work_queue.column("checks").to_pylist()
            for check in checks
        }
    )
    tag_ids = get_or_create_sample_tags(
        scaffold=scaffold,
        tag_names=[f"{FINDING_TAG_PREFIX}{check}" for check in checks],
    )
    return {check: tag_ids[f"{FINDING_TAG_PREFIX}{check}"] for check in checks}


def _begin_sync_transaction(
    *, session: Session, statement_timeout_seconds: float, gold_log_sequence: int
) -> None:
    """Mark the transaction as the sync. The settings end with the transaction."""
    session.execute(
        text(
            "select set_config('statement_timeout', :timeout, true), "
            "set_config(:origin_setting, :origin, true), "
            "set_config(:gold_setting, :gold_log_sequence, true)"
        ),
        {
            "timeout": f"{statement_timeout_seconds * 1000:.0f}",
            "origin_setting": ORIGIN_SETTING,
            "origin": SYNC_ORIGIN,
            "gold_setting": GOLD_LOG_SEQUENCE_SETTING,
            "gold_log_sequence": str(gold_log_sequence),
        },
    )


def _load_vectors(
    *,
    client: GoldClient,
    scaffold: DatasetScaffold,
    namespace: str,
    embedding_model: str | None,
    view_slice: ViewSlice,
    class_names: Sequence[str],
    statement_timeout_seconds: float,
    gold_log_sequence: int,
) -> int:
    """Load every vector of the slice, and return how many samples took one.

    The sync runs this only when a sample lacks a vector that it did not ask the same
    source for, as it reads every vector of the slice. A vector replaces the one in
    place.
    """
    pages = _iter_embedding_pages(
        client=client,
        namespace=namespace,
        view_slice=view_slice,
        class_names=class_names,
    )
    first_page = next(pages, None)
    if first_page is None or embedding_model is None:
        return 0
    # The first page tells the dimension, which the model row needs. The resolver
    # commits, so it comes before the staging table.
    model_id = get_or_create_default_embedding_model(
        scaffold=scaffold,
        name=embedding_model,
        dimension=len(first_page[1].column("embedding")[0]),
    )
    session = scaffold.session
    _begin_sync_transaction(
        session=session,
        statement_timeout_seconds=statement_timeout_seconds,
        gold_log_sequence=gold_log_sequence,
    )
    create_embedding_staging_table(session)
    for ids, page in itertools.chain([first_page], pages):
        stage_embeddings(session=session, ids=ids, page=page)
    session.execute(text("analyze stage_embedding"))
    count = cast(
        CursorResult,
        session.execute(
            text(_LOAD_VECTORS_STATEMENT),
            {"model": model_id, "gold_log_sequence": gold_log_sequence},
        ),
    ).rowcount
    session.commit()
    return count


def _iter_embedding_pages(
    *,
    client: GoldClient,
    namespace: str,
    view_slice: ViewSlice,
    class_names: Sequence[str],
) -> Iterator[tuple[list[str], pa.Table]]:
    """Yield the sample ids and the page of every page that holds a vector.

    An image and a box are both a LightlyStudio sample, so the two tables go into one
    staging table. Without a class, the sync writes no box, and asks for no crop
    vector.
    """
    tables = [("embeddings", "image_key")]
    if class_names:
        tables.append(("crop_embeddings", "box_id"))
    for table, key in tables:
        for page in client.iter_pages(table=table, view_slice=view_slice):
            if page.num_rows:
                ids = derive_studio_ids(namespace=namespace, keys=page.column(key))
                yield ids.to_pylist(), page


# A box with a log entry after the last one that gold holds. A curator edited it, and
# gold does not hold the edit yet.
_LATER_EDIT = f"""
exists (
    select from {SYNC_SCHEMA}.edit_log edit
    where edit.sample_id = {{box_id}}
      and edit.kind = '{BOX_KIND}'
      and edit.sequence > current_setting('{GOLD_LOG_SEQUENCE_SETTING}')::bigint
)
"""

# The rows of a whole view, once per run, before its batches.
_VIEW_STATEMENTS: tuple[str, ...] = (
    f"""
    insert into {SYNC_SCHEMA}.view_classes (dataset, class_names)
    select :dataset, cast(:review_class_names as text[])
    where :takes_reviews
    on conflict (dataset) do update
        set class_names = excluded.class_names
        where view_classes.class_names is distinct from excluded.class_names
    """,
    f"""
    delete from {SYNC_SCHEMA}.view_classes
    where dataset = :dataset and not :takes_reviews
    """,
    f"""
    insert into {SYNC_SCHEMA}.dataset_label (dataset, label_name, class_name)
    select :dataset, label, class_name
    from unnest(cast(:labels as text[]), cast(:label_classes as text[]))
        as given (label, class_name)
    on conflict (dataset, label_name) do update
        set class_name = excluded.class_name
        where dataset_label.class_name <> excluded.class_name
    """,
    f"""
    insert into {SYNC_SCHEMA}.review_tag (tag_id, collection_id)
    select cast(:review_tag as uuid), :collection
    where cast(:review_tag as uuid) is not null
    on conflict (tag_id) do nothing
    """,
    # A gold dataset of an older sync holds the review tag. The tag goes, with its
    # links. The sync writes, so the trigger logs no review taken back.
    f"""
    delete from {SYNC_SCHEMA}.review_tag
    where collection_id = :collection and not :takes_reviews
    """,
    """
    delete from sampletaglinktable link
    using tag
    where link.tag_id = tag.tag_id
      and tag.collection_id = :collection
      and tag.name = :review_tag_name
      and not :takes_reviews
    """,
    """
    delete from tag
    where collection_id = :collection and name = :review_tag_name
      and not :takes_reviews
    """,
)

# The image key is in the batch, by the rule of the gold API: its first 32 bits, modulo
# the number of shards. Postgres can apply this before it filters on the collection, so
# the `case` keeps the file name of a read-only image away from the cast.
_IN_BATCH = """(
    cast(:num_shards as bigint) is null
    or case when {image_key} ~ '^[0-9a-f]{{8}}'
        then ('x' || lpad(left({image_key}, 8), 16, '0'))::bit(64)::bigint
            % cast(:num_shards as bigint) = cast(:shard as bigint)
        else false
    end
)"""

# Each statement with the count that the report takes from it. They run in this order,
# in one transaction.
_MERGE_STATEMENTS: tuple[tuple[str, str], ...] = (
    (
        "image_samples",
        """
        insert into sample (collection_id, sample_id, created_at, updated_at)
        select :collection, image_id, :now, :now from stage_image
        on conflict (sample_id) do nothing
        """,
    ),
    (
        # The path follows the image base, so a lake that moves needs no reload. A
        # linked copy outside the lake has an absolute path or a URL in gold, and keeps
        # it.
        "images",
        """
        insert into image
            (file_name, width, height, file_path_abs, sample_id, created_at, updated_at)
        select file_name, width, height,
               case
                   when image_path like '/%' or image_path ~ '^[a-z][a-z0-9+.-]*://'
                       then image_path
                   else :image_base || '/' || image_path
               end,
               image_id, :now, :now
        from stage_image
        on conflict (sample_id) do update
            set file_path_abs = excluded.file_path_abs, updated_at = excluded.updated_at
            where image.file_path_abs <> excluded.file_path_abs
        """,
    ),
    (
        # A gold build can give an image a stricter role. The old role tag goes.
        "stale_image_tags",
        """
        delete from sampletaglinktable link
        using stage_image image, stage_tag tag
        where link.sample_id = image.image_id
          and link.tag_id = tag.tag_id
          and tag.name <> 'role/' || image.role
        """,
    ),
    (
        # The lake writes its own tags. A tag that a curator changes stays in
        # LightlyStudio, and the lake never reads it.
        "image_tags",
        """
        insert into sampletaglinktable (sample_id, tag_id)
        select image.image_id, tag.tag_id
        from stage_image image
        join stage_tag tag on tag.name = 'role/' || image.role
        on conflict do nothing
        """,
    ),
    (
        # A finding that the work queue no longer holds. Only a tag with the prefix
        # leaves, so the review tag and the tags of a curator stay.
        "removed_finding_tags",
        f"""
        delete from sampletaglinktable link
        using stage_image image, tag
        where :tags_findings
          and link.sample_id = image.image_id
          and tag.tag_id = link.tag_id
          and tag.name like '{FINDING_TAG_PREFIX}%'
          and not exists (
                select from stage_image_finding finding
                where finding.image_id = link.sample_id
                  and finding.tag_id = link.tag_id
            )
        """,
    ),
    (
        # A gold build between the images and the queue can name another image.
        "finding_tags",
        """
        insert into sampletaglinktable (sample_id, tag_id)
        select finding.image_id, finding.tag_id
        from stage_image_finding finding
        join stage_image image using (image_id)
        on conflict do nothing
        """,
    ),
    (
        # An image with no box is covered too: the lake says that it holds none.
        "coverage",
        """
        insert into annotation_collection_coverage
            (annotation_collection_id, parent_sample_id)
        select :annotations, image_id from stage_image
        on conflict do nothing
        """,
    ),
    (
        "loaded_images",
        f"""
        insert into {SYNC_SCHEMA}.loaded_image (image_id, dataset, split, file_name)
        select image_id, :dataset, role, image_key from stage_image
        on conflict (image_id) do update
            set split = excluded.split
            where loaded_image.split <> excluded.split
        """,
    ),
    (
        # A read-only box takes no edit, so nothing leads back from it.
        "loaded_boxes",
        f"""
        insert into {SYNC_SCHEMA}.loaded_group_box (sample_id, gold_group, box_id)
        select box_id, :group, gold_box_id from stage_box
        where :is_gold
        on conflict (sample_id) do nothing
        """,
    ),
    (
        # The gold boxes of an export box stay with a box that has an edit after the
        # export.
        "loaded_export_boxes",
        f"""
        insert into {SYNC_SCHEMA}.loaded_export_box (sample_id, dataset, gold_box_ids)
        select box_id, :dataset, gold_box_ids from stage_box
        where :is_export
        on conflict (sample_id) do update
            set gold_box_ids = excluded.gold_box_ids
            where loaded_export_box.gold_box_ids is distinct from excluded.gold_box_ids
              and not {_LATER_EDIT.format(box_id="loaded_export_box.sample_id")}
        """,
    ),
    (
        # The members that the curator sees stay with a box that has an edit after gold.
        "box_members",
        f"""
        insert into {SYNC_SCHEMA}.box_member (sample_id, dataset, members)
        select box_id, :dataset, members from stage_box
        where :is_editable
        on conflict (sample_id) do update
            set members = excluded.members
            where box_member.members is distinct from excluded.members
              and not {_LATER_EDIT.format(box_id="box_member.sample_id")}
        """,
    ),
    (
        # A box that LightlyStudio holds with another label or another geometry.
        "changed_box_table",
        f"""
        create temp table changed_box on commit drop as
        select staged.*,
               (detection.x, detection.y, detection.width, detection.height)
                   is distinct from (staged.x, staged.y, staged.width, staged.height)
                   as is_moved
        from stage_box staged
        join annotation_base base on base.sample_id = staged.box_id
        join object_detection_annotation detection
            on detection.sample_id = staged.box_id
        join annotation_label label
            on label.annotation_label_id = base.annotation_label_id
        where (label.annotation_label_name, detection.x, detection.y, detection.width,
               detection.height)
              is distinct from
              (staged.label, staged.x, staged.y, staged.width, staged.height)
          and not {_LATER_EDIT.format(box_id="staged.box_id")}
        """,
    ),
    (
        "changed_detections",
        """
        update object_detection_annotation detection
        set x = changed.x, y = changed.y, width = changed.width, height = changed.height
        from changed_box changed
        where detection.sample_id = changed.box_id and changed.is_moved
        """,
    ),
    (
        # The vector of a moved box shows the old crop. The sync loads the new one.
        "moved_vectors",
        """
        delete from sample_embedding
        where sample_id in (select box_id from changed_box where is_moved)
        """,
    ),
    (
        "changed_labels",
        """
        update annotation_base base
        set annotation_label_id = stage_label.label_id
        from changed_box changed
        join stage_label on stage_label.name = changed.label
        where base.sample_id = changed.box_id
          and base.annotation_label_id <> stage_label.label_id
        """,
    ),
    (
        # A box that a curator deleted, and that gold still holds, stays deleted. A
        # box of a class that the dataset lacks comes with the next run: a gold build
        # between the classes and the boxes added the class.
        "new_box_table",
        f"""
        create temp table new_box on commit drop as
        select staged.* from stage_box staged
        where not exists (
                select from annotation_base base where base.sample_id = staged.box_id
            )
          and exists (select from stage_label label where label.name = staged.label)
          and not {_LATER_EDIT.format(box_id="staged.box_id")}
        """,
    ),
    (
        "box_samples",
        """
        insert into sample (collection_id, sample_id, created_at, updated_at)
        select :annotations, box_id, :now, :now from new_box
        on conflict (sample_id) do nothing
        """,
    ),
    (
        "new_boxes",
        """
        insert into annotation_base
            (created_at, sample_id, annotation_type, annotation_label_id, confidence,
             parent_sample_id, object_track_id)
        select :now, new_box.box_id, 'OBJECT_DETECTION', stage_label.label_id,
               new_box.confidence, new_box.image_id, null
        from new_box
        join stage_label on stage_label.name = new_box.label
        on conflict (sample_id) do nothing
        """,
    ),
    (
        "box_detections",
        """
        insert into object_detection_annotation (sample_id, x, y, width, height)
        select box_id, x, y, width, height from new_box
        on conflict (sample_id) do nothing
        """,
    ),
    (
        # An image of the batch in an export dataset that the latest build lacks, with
        # no log entry after the export.
        "removed_image_table",
        f"""
        create temp table removed_image on commit drop as
        select image.sample_id as image_id
        from image
        join sample using (sample_id)
        join {SYNC_SCHEMA}.loaded_image loaded on loaded.image_id = image.sample_id
        where :is_export
          and sample.collection_id = :collection
          and {_IN_BATCH.format(image_key="loaded.file_name")}
          and not exists (
                select from stage_image staged where staged.image_id = image.sample_id
            )
          and not exists (
                select from {SYNC_SCHEMA}.edit_log edit
                where edit.image_id = image.sample_id
                  and edit.sequence
                      > current_setting('{GOLD_LOG_SEQUENCE_SETTING}')::bigint
            )
        """,
    ),
    (
        # A box on an image of the slice that gold does not hold, and that no curator
        # edited after gold. Every box of a removed image goes too.
        "removed_box_table",
        f"""
        create temp table removed_box on commit drop as
        select base.sample_id as box_id, base.parent_sample_id as image_id
        from annotation_base base
        join object_detection_annotation detection using (sample_id)
        join (
            select image_id from stage_image
            union all
            select image_id from removed_image
        ) image on image.image_id = base.parent_sample_id
        where not exists (
                select from stage_box staged where staged.box_id = base.sample_id
            )
          and not {_LATER_EDIT.format(box_id="base.sample_id")}
        """,
    ),
    (
        # The evaluation results of a box go with it, as LightlyStudio removes them.
        "removed_evaluation_runs",
        """
        create temp table removed_evaluation_run on commit drop as
        select distinct evaluation_run_id from evaluation_annotation_metric
        where pred_annotation_id in (select box_id from removed_box)
           or gt_annotation_id in (select box_id from removed_box)
        """,
    ),
    (
        "removed_annotation_metrics",
        """
        delete from evaluation_annotation_metric
        where pred_annotation_id in (select box_id from removed_box)
           or gt_annotation_id in (select box_id from removed_box)
        """,
    ),
    (
        "removed_sample_metrics",
        """
        delete from evaluation_sample_metric
        where evaluation_run_id in (
                select evaluation_run_id from removed_evaluation_run
            )
          and sample_id in (select image_id from removed_box)
        """,
    ),
    (
        "removed_detections",
        """
        delete from object_detection_annotation
        where sample_id in (select box_id from removed_box)
        """,
    ),
    (
        # The guard of `sync_state` keeps a box that a curator edited meanwhile. The
        # rest of the deletion follows the boxes that went.
        "removed_annotations",
        """
        with removed as (
            delete from annotation_base
            where sample_id in (select box_id from removed_box)
            returning sample_id
        )
        delete from removed_box
        where box_id not in (select sample_id from removed)
        """,
    ),
    (
        "removed_box_tags",
        """
        delete from sampletaglinktable
        where sample_id in (select box_id from removed_box)
        """,
    ),
    (
        "removed_box_vectors",
        """
        delete from sample_embedding
        where sample_id in (select box_id from removed_box)
        """,
    ),
    (
        "removed_box_samples",
        """
        delete from sample where sample_id in (select box_id from removed_box)
        """,
    ),
    (
        "removed_box_members",
        f"""
        delete from {SYNC_SCHEMA}.box_member
        where sample_id in (select box_id from removed_box)
        """,
    ),
    (
        "removed_vector_requests",
        f"""
        delete from {SYNC_SCHEMA}.vector_request
        where sample_id in (select box_id from removed_box)
        """,
    ),
    (
        "removed_export_boxes",
        f"""
        delete from {SYNC_SCHEMA}.loaded_export_box
        where sample_id in (select box_id from removed_box)
        """,
    ),
    (
        # An image that still holds an annotation or a caption stays.
        "kept_images",
        """
        delete from removed_image removed
        where exists (
                select from annotation_base base
                where base.parent_sample_id = removed.image_id
            )
           or exists (
                select from caption where caption.parent_sample_id = removed.image_id
            )
        """,
    ),
    (
        "removed_image_tags",
        """
        delete from sampletaglinktable
        where sample_id in (select image_id from removed_image)
        """,
    ),
    (
        "removed_image_coverage",
        """
        delete from annotation_collection_coverage
        where parent_sample_id in (select image_id from removed_image)
        """,
    ),
    (
        "removed_image_vectors",
        """
        delete from sample_embedding
        where sample_id in (select image_id from removed_image)
        """,
    ),
    (
        "removed_image_metrics",
        """
        delete from evaluation_sample_metric
        where sample_id in (select image_id from removed_image)
        """,
    ),
    (
        "removed_image_metadata",
        """
        delete from metadata where sample_id in (select image_id from removed_image)
        """,
    ),
    (
        "removed_image_rows",
        """
        delete from image where sample_id in (select image_id from removed_image)
        """,
    ),
    (
        "removed_images",
        """
        delete from sample where sample_id in (select image_id from removed_image)
        """,
    ),
    (
        "removed_loaded_images",
        f"""
        delete from {SYNC_SCHEMA}.loaded_image
        where image_id in (select image_id from removed_image)
        """,
    ),
)

# A sample of the slice that LightlyStudio holds, with no vector of the gold model, and
# that no load of the same source left without one. A box without a vector in the lake
# then costs no read of the whole batch on every run. The load marks it as asked.
_REQUEST_VECTORS_STATEMENT = f"""
insert into {SYNC_SCHEMA}.vector_request (sample_id, vector_source)
select staged.sample_id, :pending_source
from (
    select image_id as sample_id from stage_image
    union all
    select box_id from stage_box
) staged
join sample on sample.sample_id = staged.sample_id
where not exists (
        select from sample_embedding embedding
        join embedding_model model using (embedding_model_id)
        where embedding.sample_id = staged.sample_id
          and model.name = :model_name
          and model.dataset_id = :dataset_id
    )
  and not exists (
        select from {SYNC_SCHEMA}.vector_request request
        where request.sample_id = staged.sample_id
          and request.vector_source = :vector_source
    )
on conflict (sample_id) do update set vector_source = excluded.vector_source
"""

# After a load, a sample that took a vector leaves the requests. A sample that took
# none is asked of the source.
_SETTLE_VECTOR_REQUESTS_STATEMENTS: tuple[str, ...] = (
    f"""
    delete from {SYNC_SCHEMA}.vector_request request
    where request.vector_source = :pending_source
      and exists (
            select from sample_embedding embedding
            join embedding_model model using (embedding_model_id)
            where embedding.sample_id = request.sample_id
              and model.name = :model_name
              and model.dataset_id = :dataset_id
        )
    """,
    f"""
    update {SYNC_SCHEMA}.vector_request
    set vector_source = :vector_source
    where vector_source = :pending_source
    """,
)

# A vector of the lake replaces the one in place. A sample that LightlyStudio does not
# hold, such as a box that a curator deleted, gets none. Nor does a box that a curator
# edited after gold: its vector shows the crop of gold.
_LOAD_VECTORS_STATEMENT = f"""
insert into sample_embedding (sample_id, embedding_model_id, embedding)
select staged.sample_id, :model, staged.embedding
from stage_embedding staged
join sample on sample.sample_id = staged.sample_id
where not exists (
    select from {SYNC_SCHEMA}.edit_log edit
    where edit.sample_id = staged.sample_id
      and edit.kind = '{BOX_KIND}'
      and edit.sequence > :gold_log_sequence
)
on conflict (sample_id, embedding_model_id) do update
    set embedding = excluded.embedding
"""
