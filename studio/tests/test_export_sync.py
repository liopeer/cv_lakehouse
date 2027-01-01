#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Sync the latest build of a studio export into its editable dataset. See ADR 0029."""

from uuid import UUID

import pytest
from lightly_studio.database import db_manager
from sqlalchemy import text

from cv_lakehouse_studio import sync
from cv_lakehouse_studio.gold_client import EventMarker
from cv_lakehouse_studio.sync_loop import sync_every_group
from tests import curator
from tests.fakes import (
    DATASET,
    GOLD_BOX_1,
    GOLD_IMAGE_A,
    FakeExport,
    FakeGoldClient,
    derive_export_sample_id,
    derive_key,
    derive_sample_id,
    make_export_box,
    make_image,
    select_shard,
)

IMAGE_BASE = "/lake"
SPEC = "person_head"
EXPORT_DATASET = "person_head_EXPORT"

pytestmark = pytest.mark.usefixtures("database_url")

KEEP = make_image(file_name="keep.jpg", role="train", image_path="bronze/oi/keep.jpg")
DROP = make_image(file_name="drop.jpg", role="test", image_path="bronze/oi/drop.jpg")
EXPORT_BOX_KEEP = derive_key("keep.jpg#person")
EXPORT_BOX_DROP = derive_key("drop.jpg#head")


def _make_client() -> FakeGoldClient:
    return FakeGoldClient(
        exports={
            SPEC: FakeExport(
                images=[KEEP, DROP],
                boxes=[
                    make_export_box(
                        box_id=EXPORT_BOX_KEEP,
                        target="person",
                        image_key=KEEP["image_key"],
                        gold_box_ids=[EXPORT_BOX_KEEP, EXPORT_BOX_KEEP, "lvis-gold"],
                        member_ids=[EXPORT_BOX_KEEP, "oi-man", "lvis-man"],
                    ),
                    make_export_box(
                        box_id=EXPORT_BOX_DROP,
                        target="head",
                        image_key=DROP["image_key"],
                        gold_box_ids=[EXPORT_BOX_DROP],
                        member_ids=[EXPORT_BOX_DROP],
                    ),
                ],
            )
        }
    )


def _sync(client: FakeGoldClient, max_images: int = 500_000):
    return sync_every_group(client=client, image_base=IMAGE_BASE, max_images=max_images)


def _fetch(query: str) -> list[tuple]:
    session = db_manager.persistent_session()
    rows = [tuple(row) for row in session.execute(text(query))]
    session.commit()
    return rows


def _sample(key: str) -> str:
    return derive_export_sample_id(spec=SPEC, key=key)


def _fetch_export_labels() -> dict[str, str]:
    rows = _fetch(
        f"""
        select base.sample_id, label.annotation_label_name
        from annotation_base base
        join annotation_label label using (annotation_label_id)
        join lakehouse_sync.loaded_image image on image.image_id = base.parent_sample_id
        where image.dataset = '{EXPORT_DATASET}'
        """
    )
    return {str(sample_id): label for sample_id, label in rows}


def _fetch_export_images() -> set[str]:
    rows = _fetch(
        f"""
        select image.sample_id from image
        join lakehouse_sync.loaded_image loaded on loaded.image_id = image.sample_id
        where loaded.dataset = '{EXPORT_DATASET}'
        """
    )
    return {str(image_id) for (image_id,) in rows}


def _drop_image_from_the_build(client: FakeGoldClient) -> None:
    export = client.exports[SPEC]
    export.images = [KEEP]
    export.boxes = export.boxes[:1]


def _hold_every_edit(client: FakeGoldClient) -> None:
    ((chain_id, log_sequence),) = _fetch(
        """
        select chain.chain_id, coalesce(max(edit.sequence), 0)
        from lakehouse_sync.event_chain chain
        left join lakehouse_sync.edit_log edit on true
        group by chain.chain_id
        """
    )
    client.exports[SPEC].last_event = EventMarker(
        chain_id=chain_id, log_sequence=log_sequence
    )


def test_an_export_syncs_into_its_dataset_with_the_targets_as_labels() -> None:
    client = _make_client()

    reports = _sync(client)

    assert [report.studio_dataset for report in reports] == [DATASET, EXPORT_DATASET]
    assert _fetch_export_labels() == {
        _sample(EXPORT_BOX_KEEP): "person",
        _sample(EXPORT_BOX_DROP): "head",
    }
    labels = _fetch(
        f"""
        select label.annotation_label_name from annotation_label label
        join collection on collection.dataset_id = label.dataset_id
        where collection.name = '{EXPORT_DATASET}'
        order by 1
        """
    )
    assert labels == [("head",), ("person",)]
    tags = _fetch(
        """
        select image.file_name, tag.name from sampletaglinktable link
        join tag using (tag_id)
        join image using (sample_id)
        where image.file_name in ('keep.jpg', 'drop.jpg')
        order by 1
        """
    )
    assert tags == [("drop.jpg", "role/test"), ("keep.jpg", "role/train")]
    assert "exports/person_head/boxes" in client.requested_tables
    assert not any(
        table.startswith("exports/") and table.endswith("embeddings")
        for table in client.requested_tables
    )


def test_an_export_sample_never_takes_the_id_of_a_gold_sample() -> None:
    assert _sample(GOLD_IMAGE_A) != derive_sample_id(GOLD_IMAGE_A)
    assert _sample(GOLD_BOX_1) != derive_sample_id(GOLD_BOX_1)


def test_an_export_box_stores_its_members_and_its_gold_boxes() -> None:
    _sync(_make_client())

    members = dict(
        _fetch(
            "select sample_id::text, members from lakehouse_sync.box_member "
            f"where dataset = '{EXPORT_DATASET}'"
        )
    )
    assert members[_sample(EXPORT_BOX_KEEP)] == sorted(
        [EXPORT_BOX_KEEP, "oi-man", "lvis-man"]
    )
    gold_boxes = dict(
        _fetch(
            "select sample_id::text, gold_box_ids from lakehouse_sync.loaded_export_box"
        )
    )
    assert gold_boxes == {
        _sample(EXPORT_BOX_KEEP): sorted([EXPORT_BOX_KEEP, "lvis-gold"]),
        _sample(EXPORT_BOX_DROP): [EXPORT_BOX_DROP],
    }
    # An export box leads back through its gold boxes, not through a gold group.
    assert (UUID(_sample(EXPORT_BOX_KEEP)),) not in _fetch(
        "select sample_id from lakehouse_sync.loaded_group_box"
    )


def test_an_export_stores_the_root_synset_of_each_label() -> None:
    _sync(_make_client())

    assert _fetch(
        "select label_name, class_name from lakehouse_sync.dataset_label "
        f"where dataset = '{EXPORT_DATASET}' order by 1"
    ) == [("head", "head.n.01"), ("person", "person.n.01")]
    assert _fetch(
        "select class_names from lakehouse_sync.view_classes "
        f"where dataset = '{EXPORT_DATASET}'"
    ) == [(["head.n.01", "person.n.01"],)]


def test_a_second_sync_of_the_same_build_changes_nothing() -> None:
    client = _make_client()
    _sync(client)

    reports = _sync(client)

    export_report = reports[-1]
    assert (
        export_report.num_new_boxes,
        export_report.num_updated_boxes,
        export_report.num_removed_boxes,
        export_report.num_removed_images,
    ) == (0, 0, 0, 0)


def test_an_image_that_the_build_lacks_leaves_the_dataset() -> None:
    client = _make_client()
    _sync(client)
    _drop_image_from_the_build(client)

    report = _sync(client)[-1]

    assert report.num_removed_images == 1
    assert _fetch_export_images() == {_sample(KEEP["image_key"])}
    assert _fetch_export_labels() == {_sample(EXPORT_BOX_KEEP): "person"}
    dropped = _sample(DROP["image_key"])
    for query in (
        f"select count(*) from sample where sample_id = '{dropped}'",
        f"select count(*) from sampletaglinktable where sample_id = '{dropped}'",
        "select count(*) from lakehouse_sync.loaded_export_box "
        f"where sample_id = '{_sample(EXPORT_BOX_DROP)}'",
        "select count(*) from lakehouse_sync.box_member "
        f"where sample_id = '{_sample(EXPORT_BOX_DROP)}'",
    ):
        assert _fetch(query) == [(0,)]


def test_an_image_that_the_build_lacks_leaves_a_dataset_synced_in_batches() -> None:
    client = _make_client()
    _sync(client)
    _drop_image_from_the_build(client)

    reports = sync_every_group(client=client, image_base=IMAGE_BASE, images_per_batch=1)

    assert (reports[-1].num_batches, reports[-1].num_removed_images) == (1, 1)
    assert _fetch_export_images() == {_sample(KEEP["image_key"])}

    more = [
        make_image(file_name=f"more{n}.jpg", role="train", image_path=f"t/{n}.jpg")
        for n in range(4)
    ]
    client.exports[SPEC].images = [KEEP, *more[:3]]
    sync_every_group(client=client, image_base=IMAGE_BASE, images_per_batch=1)
    client.exports[SPEC].images = [KEEP, *more[1:]]

    reports = sync_every_group(client=client, image_base=IMAGE_BASE, images_per_batch=1)

    # A batch removes only the images of its own shard.
    assert (reports[-1].num_batches, reports[-1].num_removed_images) == (4, 1)
    assert _fetch_export_images() == {
        _sample(image["image_key"]) for image in [KEEP, *more[1:]]
    }


def test_a_file_name_of_a_read_only_set_is_in_no_batch() -> None:
    _sync(_make_client())
    condition = sync._IN_BATCH.format(image_key="'train/keep.jpg'")
    query = text(f"select {condition}")

    session = db_manager.persistent_session()
    row = session.execute(query, {"shard": 0, "num_shards": 2}).one()
    session.rollback()

    assert row == (False,)


def test_an_image_with_an_edit_after_the_export_stays_until_the_export_holds_it() -> (
    None
):
    client = _make_client()
    _sync(client)
    curator.move_box(box_id=_sample(EXPORT_BOX_DROP), x=5, y=5, width=9, height=9)
    _drop_image_from_the_build(client)

    _sync(client)

    assert _sample(DROP["image_key"]) in _fetch_export_images()
    assert _sample(EXPORT_BOX_DROP) in _fetch_export_labels()
    _hold_every_edit(client)

    _sync(client)

    assert _fetch_export_images() == {_sample(KEEP["image_key"])}


def test_an_image_with_a_review_after_the_export_stays() -> None:
    client = _make_client()
    _sync(client)
    curator.tag_image(_sample(DROP["image_key"]), dataset=EXPORT_DATASET)
    _drop_image_from_the_build(client)

    _sync(client)

    assert _sample(DROP["image_key"]) in _fetch_export_images()


def test_a_drawn_box_keeps_its_image_until_the_export_holds_it() -> None:
    client = _make_client()
    _sync(client)
    curator.draw_box(
        image_id=_sample(DROP["image_key"]),
        label_name="person",
        x=1,
        y=1,
        width=5,
        height=5,
        dataset=EXPORT_DATASET,
    )
    _drop_image_from_the_build(client)

    _sync(client)

    assert _sample(DROP["image_key"]) in _fetch_export_images()
    _hold_every_edit(client)

    _sync(client)

    assert _fetch_export_images() == {_sample(KEEP["image_key"])}


def test_an_export_that_the_api_no_longer_serves_keeps_its_dataset() -> None:
    client = _make_client()
    _sync(client)
    del client.exports[SPEC]

    reports = _sync(client)

    assert [report.studio_dataset for report in reports] == [DATASET]
    assert len(_fetch_export_images()) == 2


def test_an_export_over_the_cap_syncs_into_one_dataset_per_shard() -> None:
    client = _make_client()
    client.exports[SPEC].images.extend(
        make_image(file_name=f"more{n}.jpg", role="train", image_path=f"t/{n}.jpg")
        for n in range(4)
    )

    reports = _sync(client, max_images=2)

    names = sorted(
        report.studio_dataset
        for report in reports
        if report.studio_dataset.startswith(EXPORT_DATASET)
    )
    assert names == [f"{EXPORT_DATASET}.{k}-of-3" for k in range(1, 4)]
    rows = _fetch(
        f"""
        select collection.name, loaded.file_name from image
        join sample using (sample_id)
        join collection using (collection_id)
        join lakehouse_sync.loaded_image loaded on loaded.image_id = image.sample_id
        where loaded.dataset = '{EXPORT_DATASET}'
        """
    )
    assert len(rows) == 6
    for name, image_key in rows:
        shard = int(name.rsplit(".", 1)[1].split("-")[0]) - 1
        assert select_shard(image_key=image_key, num_shards=3) == shard
    # A second run with the same build removes no image of another shard.
    assert all(report.num_removed_images == 0 for report in _sync(client, max_images=2))
