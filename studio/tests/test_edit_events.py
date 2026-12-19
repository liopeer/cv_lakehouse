#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Log the edits of a curator, and publish them as event files."""

import hashlib
import io

import psycopg
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from cv_lakehouse_studio.edit_events import (
    EVENT_SCHEMA,
    list_event_files,
    publish_event_file_if_new,
)
from cv_lakehouse_studio.export_api import create_export_app
from cv_lakehouse_studio.sync_loop import sync_every_group
from tests import curator
from tests.fakes import (
    BOX_1,
    BOX_2,
    CLASS_NAMES,
    DATASET,
    GOLD_BOX_1,
    GOLD_BOX_2,
    GOLD_IMAGE_A,
    GOLD_IMAGE_B,
    IMAGE_A,
    IMAGE_B,
    FakeGoldClient,
    make_box,
)


@pytest.fixture
def synced(database_url: str) -> FakeGoldClient:
    client = FakeGoldClient()
    sync_every_group(client=client, image_base="/lake")
    return client


def _publish(database_url: str) -> list[dict] | None:
    """Publish an event file, and return its rows without the log entries."""
    with psycopg.connect(database_url) as connection:
        event_file = publish_event_file_if_new(connection=connection, dataset=DATASET)
        if event_file is None:
            return None
        row = connection.execute(
            "select content from lakehouse_sync.event_file where event_file_id = %s",
            (event_file.event_file_id,),
        ).fetchone()
    assert row is not None
    table = pq.read_table(io.BytesIO(bytes(row[0])))
    assert table.schema == EVENT_SCHEMA
    assert table.schema.metadata == EVENT_SCHEMA.metadata
    return [
        {key: value for key, value in event.items() if key != "log_sequence"}
        for event in table.to_pylist()
    ]


def _event(box_id: str, **fields) -> dict:
    return {
        "kind": "box",
        "dataset": DATASET,
        "image_key": GOLD_IMAGE_A,
        "box_id": box_id,
        "is_deleted": False,
        "label_name": "face",
        "class_name": None,
        "x": 10.0,
        "y": 21.0,
        "w": 30.0,
        "h": 40.0,
        "supersedes": [GOLD_BOX_1] if box_id == BOX_1 else [GOLD_BOX_2],
        "classes": None,
        "box_ids": None,
        "drawn_box_ids": None,
        **fields,
    }


def _tombstone(box_id: str) -> dict:
    return _event(
        box_id,
        is_deleted=True,
        label_name=None,
        x=None,
        y=None,
        w=None,
        h=None,
    )


def _review(image_id: str, image_key: str, **fields) -> dict:
    return {
        "kind": "review",
        "dataset": DATASET,
        "image_key": image_key,
        "box_id": image_id,
        "is_deleted": False,
        "label_name": None,
        "class_name": None,
        "x": None,
        "y": None,
        "w": None,
        "h": None,
        "supersedes": None,
        "classes": CLASS_NAMES,
        "box_ids": [],
        "drawn_box_ids": [],
        **fields,
    }


@pytest.mark.usefixtures("synced")
def test_an_untouched_dataset_has_no_event_file(database_url: str) -> None:
    assert _publish(database_url) is None


@pytest.mark.usefixtures("synced")
def test_a_relabelled_box_is_an_event_with_its_whole_box(database_url: str) -> None:
    curator.relabel_box(box_id=BOX_1, label_name="other")
    assert _publish(database_url) == [_event(BOX_1, label_name="other")]


@pytest.mark.usefixtures("synced")
def test_a_moved_box_is_an_event_with_its_whole_box(database_url: str) -> None:
    curator.move_box(box_id=BOX_1, x=11, y=21, width=30, height=40)
    assert _publish(database_url) == [_event(BOX_1, x=11.0)]


@pytest.mark.usefixtures("synced")
def test_a_deleted_box_is_a_tombstone(database_url: str) -> None:
    curator.delete_box(BOX_2)
    assert _publish(database_url) == [_tombstone(BOX_2)]


@pytest.mark.usefixtures("synced")
def test_a_drawn_box_is_an_event_under_its_own_id(database_url: str) -> None:
    drawn = curator.draw_box(
        image_id=IMAGE_B, label_name="face", x=1, y=2, width=3, height=4
    )
    assert _publish(database_url) == [
        _event(
            drawn,
            image_key=GOLD_IMAGE_B,
            x=1.0,
            y=2.0,
            w=3.0,
            h=4.0,
            supersedes=[],
        )
    ]


@pytest.mark.usefixtures("synced")
def test_a_box_edited_twice_is_one_event_of_the_box_as_it_is(database_url: str) -> None:
    curator.move_box(box_id=BOX_1, x=99, y=21, width=30, height=40)
    curator.move_box(box_id=BOX_1, x=10, y=21, width=30, height=40)
    assert _publish(database_url) == [_event(BOX_1)]


@pytest.mark.usefixtures("synced")
def test_an_event_file_is_published_once_per_edit(database_url: str) -> None:
    curator.relabel_box(box_id=BOX_1, label_name="other")
    assert _publish(database_url) is not None
    assert _publish(database_url) is None

    curator.delete_box(BOX_2)
    assert _publish(database_url) == [_tombstone(BOX_2)]

    with psycopg.connect(database_url) as connection:
        first, second = list_event_files(connection=connection, dataset=DATASET)
    assert second.parent_event_file_id == first.event_file_id
    assert second.after_log_sequence == first.last_log_sequence
    assert second.last_log_sequence > first.last_log_sequence


def test_the_sync_publishes_no_event(database_url: str) -> None:
    client = FakeGoldClient()
    sync_every_group(client=client, image_base="/lake")
    del client.boxes[1]
    sync_every_group(client=client, image_base="/lake")

    assert _publish(database_url) is None


@pytest.mark.usefixtures("synced")
def test_the_export_lists_and_serves_what_it_pinned(database_url: str) -> None:
    curator.relabel_box(box_id=BOX_1, label_name="other")
    client = TestClient(create_export_app(database_url=database_url))

    # The listing itself publishes the new edits.
    listing = client.get(f"/v1/datasets/{DATASET}/events").json()
    (listed,) = listing["event_files"]
    content = client.get(f"/{listed['path']}").content

    assert listing["chain_id"]
    assert (listed["sequence"], listed["parent_event_file_id"]) == (1, None)
    assert listed["after_log_sequence"] == 0
    assert (len(content), hashlib.sha256(content).hexdigest()) == (
        listed["size"],
        listed["sha256"],
    )
    table = pq.read_table(io.BytesIO(content))
    assert table.column("label_name").to_pylist() == ["other"]
    # A second listing finds no new edit, so it publishes nothing.
    assert len(client.get(f"/v1/datasets/{DATASET}/events").json()["event_files"]) == 1
    assert (
        client.get(f"/v1/datasets/{DATASET}/events/nope/events.parquet").status_code
        == 404
    )


def test_the_export_answers_503_before_the_first_sync(database_url: str) -> None:
    client = TestClient(create_export_app(database_url=database_url))
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get(f"/v1/datasets/{DATASET}/events").status_code == 503


def test_the_edits_of_a_sharded_group_come_under_the_group_dataset(
    database_url: str,
) -> None:
    sync_every_group(client=FakeGoldClient(), image_base="/lake", max_images=1)
    curator.relabel_box(box_id=BOX_1, label_name="other")
    assert _publish(database_url) == [_event(BOX_1, label_name="other")]


def test_a_label_that_is_a_synset_is_its_own_class(database_url: str) -> None:
    client = FakeGoldClient(class_names=["face", "person.n.01"])
    sync_every_group(client=client, image_base="/lake")
    curator.relabel_box(box_id=BOX_1, label_name="person.n.01")

    (event,) = _publish(database_url) or []
    assert (event["label_name"], event["class_name"]) == ("person.n.01", "person.n.01")


def test_an_edited_box_supersedes_every_member_of_its_gold_box(
    database_url: str,
) -> None:
    client = FakeGoldClient()
    client.boxes[0] = make_box(
        box_id=GOLD_BOX_1,
        class_name="face",
        x=10.4,
        y=20.5,
        w=30.0,
        h=40.0,
        member_ids=[GOLD_BOX_1, "lvis-box"],
    )
    sync_every_group(client=client, image_base="/lake")
    curator.delete_box(BOX_1)

    assert _publish(database_url) == [
        {**_tombstone(BOX_1), "supersedes": sorted([GOLD_BOX_1, "lvis-box"])}
    ]


@pytest.mark.usefixtures("synced")
def test_a_review_holds_the_classes_and_the_boxes_on_the_image(
    database_url: str,
) -> None:
    drawn = curator.draw_box(
        image_id=IMAGE_A, label_name="face", x=1, y=2, width=3, height=4
    )
    assert _publish(database_url) is not None
    curator.tag_image(IMAGE_A)

    assert _publish(database_url) == [
        _review(
            IMAGE_A,
            GOLD_IMAGE_A,
            box_ids=sorted([GOLD_BOX_1, GOLD_BOX_2]),
            drawn_box_ids=[drawn],
        )
    ]


@pytest.mark.usefixtures("synced")
def test_an_untagged_image_takes_the_review_back(database_url: str) -> None:
    curator.tag_image(IMAGE_B)
    assert _publish(database_url) == [_review(IMAGE_B, GOLD_IMAGE_B)]

    curator.untag_image(IMAGE_B)

    assert _publish(database_url) == [
        _review(
            IMAGE_B,
            GOLD_IMAGE_B,
            is_deleted=True,
            classes=None,
            box_ids=None,
            drawn_box_ids=None,
        )
    ]


@pytest.mark.usefixtures("synced")
def test_a_deleted_review_tag_takes_every_review_back(database_url: str) -> None:
    curator.tag_image(IMAGE_B)
    assert _publish(database_url) is not None

    curator.delete_review_tag()

    (event,) = _publish(database_url) or []
    assert (event["kind"], event["box_id"], event["is_deleted"]) == (
        "review",
        IMAGE_B,
        True,
    )


@pytest.mark.usefixtures("synced")
def test_a_review_names_a_box_that_a_curator_edited_by_its_studio_id(
    database_url: str,
) -> None:
    curator.relabel_box(box_id=BOX_1, label_name="other")
    assert _publish(database_url) is not None
    curator.tag_image(IMAGE_A)

    (review,) = _publish(database_url) or []
    assert review["box_ids"] == sorted([BOX_1, GOLD_BOX_2])


@pytest.mark.usefixtures("synced")
def test_a_renamed_review_tag_keeps_the_review(database_url: str) -> None:
    curator.tag_image(IMAGE_B)
    assert _publish(database_url) == [_review(IMAGE_B, GOLD_IMAGE_B)]

    curator.rename_review_tag("checked")
    sync_every_group(client=FakeGoldClient(), image_base="/lake")

    assert _publish(database_url) == [_review(IMAGE_B, GOLD_IMAGE_B)]
    curator.untag_image(IMAGE_B, tag_name="checked")
    (withdrawal,) = _publish(database_url) or []
    assert withdrawal["is_deleted"]


@pytest.mark.usefixtures("synced")
def test_a_curator_tag_other_than_the_review_tag_is_no_event(
    database_url: str,
) -> None:
    curator.tag_image(IMAGE_A, tag_name="role/val")

    assert _publish(database_url) is None


@pytest.mark.usefixtures("synced")
def test_a_review_keeps_the_sync_writing_the_image(database_url: str) -> None:
    curator.tag_image(IMAGE_A)
    client = FakeGoldClient(image_paths=("moved/a.jpg", "moved/b.jpg"))

    sync_every_group(client=client, image_base="/lake")

    with psycopg.connect(database_url) as connection:
        paths = connection.execute(
            "select file_path_abs from image order by file_name"
        ).fetchall()
    assert paths == [("/lake/moved/a.jpg",), ("/lake/moved/b.jpg",)]


@pytest.mark.usefixtures("synced")
def test_the_export_serves_no_event_of_a_dataset_that_is_no_gold_dataset(
    database_url: str,
) -> None:
    client = TestClient(create_export_app(database_url=database_url))

    for name in ("lvis_READONLY", "lvis_READONLY.1-of-2", "coco"):
        assert client.get(f"/v1/datasets/{name}/events").status_code == 404
    curator.relabel_box(box_id=BOX_1, label_name="other")
    (listed,) = client.get(f"/v1/datasets/{DATASET}/events").json()["event_files"]
    assert listed["schema_version"] == 2
