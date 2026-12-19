#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Sync an in memory gold into a real LightlyStudio database on Postgres."""

from uuid import UUID

import pyarrow as pa
import pytest
from lightly_studio.database import db_manager
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlmodel import Session

from cv_lakehouse_studio import sync
from cv_lakehouse_studio.gold_client import EventMarker
from cv_lakehouse_studio.sync_loop import sync_every_group
from cv_lakehouse_studio.sync_state import create_sync_schema
from tests import curator
from tests.fakes import (
    BOX_1,
    BOX_2,
    DATASET,
    GOLD_BOX_1,
    GOLD_BOX_2,
    GROUP,
    IMAGE_A,
    IMAGE_B,
    FakeGoldClient,
    FakeSilverSet,
    derive_key,
    derive_read_only_sample_id,
    derive_sample_id,
    make_box,
    make_image,
    select_shard,
)

IMAGE_BASE = "/lake"

pytestmark = pytest.mark.usefixtures("database_url")


def _sync(client: FakeGoldClient, image_base: str = IMAGE_BASE):
    return sync_every_group(client=client, image_base=image_base)


def _fetch(query: str) -> list[tuple]:
    session = db_manager.persistent_session()
    rows = [tuple(row) for row in session.execute(text(query))]
    session.commit()
    return rows


def _fetch_boxes() -> dict[str, tuple]:
    """Every box in LightlyStudio as (label, x, y, width, height), by its id."""
    rows = _fetch(
        """
        select base.sample_id, label.annotation_label_name,
               detection.x, detection.y, detection.width, detection.height
        from annotation_base base
        join object_detection_annotation detection using (sample_id)
        join annotation_label label using (annotation_label_id)
        """
    )
    return {str(row[0]): row[1:] for row in rows}


def _count_vectors(sample_id: str) -> int:
    ((count,),) = _fetch(
        f"select count(*) from sample_embedding where sample_id = '{sample_id}'"
    )
    return count


def _let_gold_hold_every_edit(client: FakeGoldClient) -> None:
    """Act as the lake once it folded every logged edit into gold."""
    ((chain_id, log_sequence),) = _fetch(
        """
        select chain.chain_id, coalesce(max(edit.sequence), 0)
        from lakehouse_sync.event_chain chain
        left join lakehouse_sync.edit_log edit on true
        group by chain.chain_id
        """
    )
    client.last_event = EventMarker(chain_id=chain_id, log_sequence=log_sequence)


def test_the_first_sync_loads_gold() -> None:
    (report,) = _sync(FakeGoldClient())

    assert (report.num_images, report.num_new_boxes) == (2, 2)
    # LightlyStudio stores whole pixels, so 10.4 and 20.5 round.
    assert _fetch_boxes() == {
        BOX_1: ("face", 10, 21, 30, 40),
        BOX_2: ("license_plate", 1, 2, 3, 4),
    }
    assert _fetch("select name from collection where parent_collection_id is null") == [
        (DATASET,)
    ]
    assert sorted(_fetch("select file_name, file_path_abs from image")) == [
        ("a.jpg", "/lake/bronze/faces/train/a.jpg"),
        ("b.jpg", "/lake/bronze/faces/validation/b.jpg"),
    ]
    # Two images and two boxes, one vector each.
    assert _fetch("select count(*) from sample_embedding") == [(4,)]
    assert report.num_embeddings == 4


def test_an_image_carries_its_role_as_a_tag() -> None:
    _sync(FakeGoldClient())
    tags = _fetch(
        """
        select image.file_name, tag.name from sampletaglinktable link
        join tag using (tag_id)
        join image using (sample_id)
        order by 1, 2
        """
    )
    assert tags == [("a.jpg", "role/train"), ("b.jpg", "role/val")]


def test_a_new_role_replaces_the_role_tag_and_the_loaded_split() -> None:
    client = FakeGoldClient()
    _sync(client)
    client.image_roles = ("train", "test")

    _sync(client)

    tags = _fetch(
        """
        select image.file_name, tag.name from sampletaglinktable link
        join tag using (tag_id)
        join image using (sample_id)
        order by 1, 2
        """
    )
    assert tags == [("a.jpg", "role/train"), ("b.jpg", "role/test")]
    assert _fetch(
        f"select split from lakehouse_sync.loaded_image where image_id = '{IMAGE_B}'"
    ) == [("test",)]


def test_a_new_role_keeps_the_review_tag_of_a_curator() -> None:
    client = FakeGoldClient()
    _sync(client)
    session = db_manager.persistent_session()
    session.execute(
        text(
            """
            insert into sampletaglinktable (sample_id, tag_id)
            select :image, tag_id from lakehouse_sync.review_tag
            """
        ),
        {"image": IMAGE_B},
    )
    session.commit()
    client.image_roles = ("train", "test")

    _sync(client)

    tags = _fetch(
        f"""
        select tag.name from sampletaglinktable link
        join tag using (tag_id)
        where link.sample_id = '{IMAGE_B}'
        order by 1
        """
    )
    assert tags == [(sync.REVIEW_TAG,), ("role/test",)]


def test_the_crop_vectors_come_for_the_studio_classes_only() -> None:
    client = FakeGoldClient()
    _sync(client)

    assert ("crop_embeddings", tuple(client.class_names)) in (
        client.requested_collapse_to
    )


def test_a_second_sync_of_the_same_gold_changes_nothing() -> None:
    client = FakeGoldClient()
    _sync(client)
    client.requested_tables.clear()

    (report,) = _sync(client)

    assert (report.num_images, report.num_new_boxes) == (0, 0)
    assert (report.num_updated_boxes, report.num_removed_boxes) == (0, 0)
    assert _fetch("select count(*) from sample") == [(4,)]
    # Every sample holds a vector, so the sync reads none.
    assert client.requested_tables == ["images", "boxes"]
    assert report.num_embeddings == 0


def test_the_sync_writes_no_log_entry() -> None:
    _sync(FakeGoldClient())
    assert _fetch("select count(*) from lakehouse_sync.edit_log") == [(0,)]


def test_a_box_that_gold_changed_follows_gold() -> None:
    client = FakeGoldClient()
    _sync(client)
    client.boxes[0] = make_box(
        box_id=GOLD_BOX_1, class_name="other", x=50.0, y=20.0, w=30.0, h=40.0
    )

    (report,) = _sync(client)

    assert report.num_updated_boxes == 1
    assert _fetch_boxes()[BOX_1] == ("other", 50, 20, 30, 40)
    # The move made the old vector wrong, so the sync loads the new one.
    assert _count_vectors(BOX_1) == 1
    assert report.num_embeddings == 4


def test_a_box_that_a_curator_moved_stays_until_gold_holds_the_move() -> None:
    client = FakeGoldClient()
    _sync(client)
    curator.move_box(box_id=BOX_1, x=77, y=21, width=30, height=40)
    client.boxes[0] = make_box(
        box_id=GOLD_BOX_1, class_name="other", x=50.0, y=20.0, w=30.0, h=40.0
    )

    (report,) = _sync(client)

    assert report.num_updated_boxes == 0
    assert _fetch_boxes()[BOX_1] == ("face", 77, 21, 30, 40)
    # The vector showed the old crop, and gold has none for the new one yet.
    assert _count_vectors(BOX_1) == 0

    # The lake folds the move into gold. Gold then follows the curator.
    client.boxes[0] = make_box(
        box_id=GOLD_BOX_1, class_name="face", x=77.0, y=21.0, w=30.0, h=40.0
    )
    _let_gold_hold_every_edit(client)
    (report,) = _sync(client)

    assert report.num_updated_boxes == 0
    assert _fetch_boxes()[BOX_1] == ("face", 77, 21, 30, 40)
    assert _count_vectors(BOX_1) == 1


def test_a_box_that_a_curator_relabelled_stays_until_gold_holds_the_edit() -> None:
    client = FakeGoldClient()
    _sync(client)
    curator.relabel_box(box_id=BOX_1, label_name="other")
    client.boxes[0] = make_box(
        box_id=GOLD_BOX_1, class_name="face", x=50.0, y=20.0, w=30.0, h=40.0
    )

    (report,) = _sync(client)

    assert report.num_updated_boxes == 0
    assert _fetch_boxes()[BOX_1] == ("other", 10, 21, 30, 40)


def test_gold_of_another_database_holds_no_edit_of_this_one() -> None:
    client = FakeGoldClient()
    _sync(client)
    curator.relabel_box(box_id=BOX_1, label_name="other")
    client.last_event = EventMarker(chain_id="another database", log_sequence=10**6)

    _sync(client)

    assert _fetch_boxes()[BOX_1][0] == "other"


def test_a_sync_over_its_statement_timeout_fails_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stage_boxes_slowly(*, session: Session, namespace: str, page: pa.Table) -> None:
        session.execute(text("select pg_sleep(0.1)"))

    monkeypatch.setattr(sync, "stage_boxes", stage_boxes_slowly)
    with pytest.raises(OperationalError, match="statement timeout"):
        sync_every_group(
            client=FakeGoldClient(),
            image_base=IMAGE_BASE,
            statement_timeout_seconds=0.01,
        )
    db_manager.persistent_session().rollback()

    assert _fetch("select count(*) from image") == [(0,)]


def test_a_box_that_a_curator_deleted_is_not_loaded_again() -> None:
    client = FakeGoldClient()
    _sync(client)
    curator.delete_box(BOX_1)

    (report,) = _sync(client)

    assert report.num_new_boxes == 0
    assert set(_fetch_boxes()) == {BOX_2}


def test_a_box_that_gold_dropped_leaves_lightly_studio() -> None:
    client = FakeGoldClient()
    _sync(client)
    del client.boxes[1]

    (report,) = _sync(client)

    assert report.num_removed_boxes == 1
    assert set(_fetch_boxes()) == {BOX_1}
    assert _fetch(f"select count(*) from sample where sample_id = '{BOX_2}'") == [(0,)]


def test_a_box_that_gold_dropped_stays_when_a_curator_moved_it() -> None:
    client = FakeGoldClient()
    _sync(client)
    curator.move_box(box_id=BOX_2, x=9, y=2, width=3, height=4)
    del client.boxes[1]

    (report,) = _sync(client)

    assert report.num_removed_boxes == 0
    assert set(_fetch_boxes()) == {BOX_1, BOX_2}


def test_a_box_that_a_curator_drew_stays_until_gold_holds_it() -> None:
    client = FakeGoldClient()
    _sync(client)
    drawn = curator.draw_box(
        image_id=IMAGE_B, label_name="face", x=1, y=2, width=3, height=4
    )

    _sync(client)

    assert drawn in _fetch_boxes()


def test_a_new_gold_box_is_added() -> None:
    client = FakeGoldClient()
    _sync(client)
    gold_box = derive_key("a.jpg#2")
    new_box = derive_sample_id(gold_box)
    client.boxes.append(
        make_box(box_id=gold_box, class_name="face", x=5.0, y=5.0, w=5.0, h=5.0)
    )

    (report,) = _sync(client)

    assert report.num_new_boxes == 1
    assert _fetch_boxes()[new_box] == ("face", 5, 5, 5, 5)
    assert _fetch(
        f"select parent_sample_id from annotation_base where sample_id = '{new_box}'"
    ) == [(UUID(IMAGE_A),)]


def test_a_new_image_base_moves_every_path() -> None:
    client = FakeGoldClient()
    _sync(client)

    _sync(client=client, image_base="s3://bucket/lake/")

    assert sorted(_fetch("select file_path_abs from image")) == [
        ("s3://bucket/lake/bronze/faces/train/a.jpg",),
        ("s3://bucket/lake/bronze/faces/validation/b.jpg",),
    ]


def test_a_path_of_a_linked_copy_keeps_its_location() -> None:
    client = FakeGoldClient(
        image_paths=(
            "s3://datasets/faces/train/a.jpg",
            "/mnt/datasets/faces/validation/b.jpg",
        )
    )

    _sync(client=client, image_base="s3://bucket/lake")

    assert sorted(_fetch("select file_path_abs from image")) == [
        ("/mnt/datasets/faces/validation/b.jpg",),
        ("s3://datasets/faces/train/a.jpg",),
    ]


def test_a_gold_with_no_embedding_model_loads_no_vector() -> None:
    _sync(FakeGoldClient(embedding_model=None))
    assert _fetch("select count(*) from sample_embedding") == [(0,)]
    assert _fetch("select count(*) from embedding_model") == [(0,)]


def test_the_guard_skips_a_sync_write_to_a_box_edited_after_gold() -> None:
    """A curator who edits while the sync runs keeps the edit."""
    _sync(FakeGoldClient())
    curator.relabel_box(box_id=BOX_1, label_name="other")
    session = db_manager.persistent_session()
    session.execute(
        text(
            "select set_config('lakehouse.origin', 'sync', true), "
            "set_config('lakehouse.gold_log_sequence', '0', true)"
        )
    )

    for box_id in (BOX_1, BOX_2):
        session.execute(
            text("update object_detection_annotation set x = 0 where sample_id = :box"),
            {"box": UUID(box_id)},
        )
    session.commit()

    boxes = _fetch_boxes()
    assert (boxes[BOX_1][1], boxes[BOX_2][1]) == (10, 0)


def _make_sharded_client() -> FakeGoldClient:
    """The group holds eight images, so a cap of two gives four shards."""
    more_images = [
        make_image(file_name=f"{n}.jpg", role="train", image_path=f"t/{n}.jpg")
        for n in range(6)
    ]
    boxes = [
        make_box(
            box_id=derive_key(f"{image['file_name']}#0"),
            image_key=image["image_key"],
            class_name="face",
            x=1.0,
            y=1.0,
            w=2.0,
            h=2.0,
        )
        for image in more_images
    ]
    return FakeGoldClient(more_images=more_images, boxes=[*_DEFAULT_BOXES, *boxes])


_DEFAULT_BOXES = FakeGoldClient().boxes


def _fetch_images_by_studio_dataset() -> dict[str, set[str]]:
    """The image key of every image, by the name of its Studio dataset."""
    rows = _fetch(
        """
        select collection.name, loaded.file_name
        from image
        join sample using (sample_id)
        join collection using (collection_id)
        join lakehouse_sync.loaded_image loaded on loaded.image_id = image.sample_id
        """
    )
    images: dict[str, set[str]] = {}
    for name, image_id in rows:
        images.setdefault(name, set()).add(str(image_id))
    return images


def test_a_group_over_the_cap_syncs_into_one_studio_dataset_per_shard() -> None:
    client = _make_sharded_client()
    reports = sync_every_group(client=client, image_base=IMAGE_BASE, max_images=2)

    names = [f"{DATASET}.{k}-of-4" for k in range(1, 5)]
    assert sorted(report.studio_dataset for report in reports) == names
    images = _fetch_images_by_studio_dataset()
    assert sum(len(keys) for keys in images.values()) == 8
    for shard in range(4):
        assert all(
            select_shard(image_key=image_key, num_shards=4) == shard
            for image_key in images.get(f"{DATASET}.{shard + 1}-of-4", set())
        )
    assert len(_fetch_boxes()) == 8


def test_a_shard_keeps_the_boxes_of_another_shard() -> None:
    client = _make_sharded_client()
    sync_every_group(client=client, image_base=IMAGE_BASE, max_images=2)

    reports = sync_every_group(client=client, image_base=IMAGE_BASE, max_images=2)

    assert all(report.num_removed_boxes == 0 for report in reports)
    assert len(_fetch_boxes()) == 8


def test_a_stored_plan_stays_when_gold_grows() -> None:
    client = _make_sharded_client()
    sync_every_group(client=client, image_base=IMAGE_BASE, max_images=2)
    client.more_images.extend(
        make_image(file_name=f"new{n}.jpg", role="train", image_path=f"t/new{n}.jpg")
        for n in range(4)
    )

    sync_every_group(client=client, image_base=IMAGE_BASE, max_images=2)

    names = _fetch("select name from collection where parent_collection_id is null")
    assert sorted(name for (name,) in names) == [
        f"{DATASET}.{k}-of-4" for k in range(1, 5)
    ]
    images = _fetch_images_by_studio_dataset()
    assert sum(len(ids) for ids in images.values()) == 12


def test_the_schema_drops_the_record_of_the_last_write() -> None:
    session = db_manager.persistent_session()
    for statement in (
        "create schema lakehouse_sync",
        "create table lakehouse_sync.loaded_box (box_id uuid primary key)",
        "create table lakehouse_sync.synced_dataset (studio_dataset text)",
    ):
        session.execute(text(statement))
    session.commit()

    create_sync_schema(session)

    tables = _fetch(
        """
        select table_name from information_schema.tables
        where table_schema = 'lakehouse_sync'
        order by 1
        """
    )
    assert [name for (name,) in tables] == [
        "box_member",
        "dataset_label",
        "edit_log",
        "event_chain",
        "event_file",
        "loaded_export_box",
        "loaded_group_box",
        "loaded_image",
        "review_tag",
        "studio_dataset",
        "studio_export_dataset",
        "studio_group_dataset",
        "studio_read_only_dataset",
        "view_classes",
    ]


def test_a_box_of_a_class_outside_the_studio_classes_is_left_out() -> None:
    client = FakeGoldClient(class_names=["face"])

    (report,) = _sync(client)

    assert report.num_new_boxes == 1
    assert set(_fetch_boxes()) == {BOX_1}
    assert _fetch("select annotation_label_name from annotation_label") == [("face",)]


def test_without_studio_classes_the_sync_writes_images_and_no_box() -> None:
    client = FakeGoldClient(class_names=[])

    (report,) = _sync(client)

    assert (report.num_images, report.num_new_boxes) == (2, 0)
    assert "boxes" not in client.requested_tables


def test_every_box_sample_leads_back_to_its_gold_box() -> None:
    _sync(FakeGoldClient())

    rows = _fetch(
        "select sample_id, gold_group, box_id from lakehouse_sync.loaded_group_box"
    )

    assert sorted((str(sample), group, box) for sample, group, box in rows) == sorted(
        [(BOX_1, GROUP, GOLD_BOX_1), (BOX_2, GROUP, GOLD_BOX_2)]
    )


def _fetch_members() -> dict[str, list[str]]:
    rows = _fetch("select sample_id, members from lakehouse_sync.box_member")
    return {str(sample): list(members) for sample, members in rows}


def test_every_box_sample_stores_its_distinct_member_box_ids() -> None:
    client = FakeGoldClient()
    client.boxes[0] = make_box(
        box_id=GOLD_BOX_1,
        class_name="face",
        x=10.4,
        y=20.5,
        w=30.0,
        h=40.0,
        member_ids=[GOLD_BOX_1, 'odd"id', GOLD_BOX_1],
    )

    _sync(client)

    assert _fetch_members() == {
        BOX_1: sorted([GOLD_BOX_1, 'odd"id']),
        BOX_2: [GOLD_BOX_2],
    }


def test_a_box_edited_after_gold_keeps_the_members_that_the_curator_saw() -> None:
    client = FakeGoldClient()
    _sync(client)
    curator.move_box(box_id=BOX_1, x=1, y=1, width=5, height=5)
    client.boxes[0] = {
        **client.boxes[0],
        "members": [{"dataset": "set", "box_id": "new-member", "iou": 1.0}],
    }

    _sync(client)

    assert _fetch_members()[BOX_1] == [GOLD_BOX_1]


def test_a_box_that_gold_dropped_loses_its_members() -> None:
    client = FakeGoldClient()
    _sync(client)
    client.boxes = client.boxes[:1]

    _sync(client)

    assert set(_fetch_members()) == {BOX_1}


def test_a_gold_dataset_stores_its_classes_and_its_review_tag() -> None:
    _sync(FakeGoldClient())

    assert _fetch("select dataset, class_names from lakehouse_sync.view_classes") == [
        (DATASET, ["face", "license_plate", "other"])
    ]
    ((tag_id, name),) = _fetch(
        """
        select tag.tag_id, tag.name from tag
        join lakehouse_sync.review_tag review using (tag_id)
        """
    )
    assert name == sync.REVIEW_TAG
    assert _fetch(
        f"select count(*) from sampletaglinktable where tag_id = '{tag_id}'"
    ) == [(0,)]


def _make_silver_client() -> FakeGoldClient:
    lvis_image = make_image(
        file_name="a.jpg", role="train", image_path="bronze/coco/train2017/a.jpg"
    )
    return FakeGoldClient(
        silver_sets={
            "lvis": FakeSilverSet(
                images=[lvis_image],
                boxes=[
                    make_box(
                        box_id=GOLD_BOX_1,
                        class_name="baby.n.01",
                        x=1.0,
                        y=2.0,
                        w=3.0,
                        h=4.0,
                        image_key=lvis_image["image_key"],
                    )
                ],
            )
        }
    )


def test_a_silver_set_syncs_into_its_read_only_dataset() -> None:
    client = _make_silver_client()

    reports = sync_every_group(
        client=client, image_base=IMAGE_BASE, read_only_sets=None
    )

    assert [report.studio_dataset for report in reports] == [DATASET, "lvis_READONLY"]
    read_only_box = derive_read_only_sample_id(dataset="lvis", key=GOLD_BOX_1)
    assert read_only_box != BOX_1
    assert _fetch_boxes()[read_only_box] == ("baby.n.01", 1, 2, 3, 4)
    assert _fetch(
        "select dataset, split from lakehouse_sync.loaded_image "
        "where dataset = 'lvis_READONLY'"
    ) == [("lvis_READONLY", "train")]
    # A read-only box takes no vector, no member and no way back to gold.
    assert _count_vectors(read_only_box) == 0
    assert read_only_box not in _fetch_members()
    assert (UUID(read_only_box),) not in _fetch(
        "select sample_id from lakehouse_sync.loaded_group_box"
    )
    assert "silver/lvis/boxes" in client.requested_tables


def test_the_settings_limit_the_read_only_sets() -> None:
    client = _make_silver_client()

    reports = sync_every_group(client=client, image_base=IMAGE_BASE, read_only_sets=[])

    assert [report.studio_dataset for report in reports] == [DATASET]


def test_a_read_only_dataset_erases_an_edit_on_the_next_sync() -> None:
    client = _make_silver_client()
    sync_every_group(client=client, image_base=IMAGE_BASE, read_only_sets=None)
    read_only_box = derive_read_only_sample_id(dataset="lvis", key=GOLD_BOX_1)
    curator.move_box(box_id=read_only_box, x=30, y=30, width=5, height=5)
    curator.delete_box(BOX_2)

    sync_every_group(client=client, image_base=IMAGE_BASE, read_only_sets=None)

    boxes = _fetch_boxes()
    assert boxes[read_only_box] == ("baby.n.01", 1, 2, 3, 4)
    curator.delete_box(read_only_box)

    sync_every_group(client=client, image_base=IMAGE_BASE, read_only_sets=None)

    boxes = _fetch_boxes()
    assert boxes[read_only_box] == ("baby.n.01", 1, 2, 3, 4)
    # The gold dataset keeps its edit.
    assert BOX_2 not in boxes
