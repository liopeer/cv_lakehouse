#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Publish the edits and reviews of an export dataset. See ADR 0029."""

import io

import psycopg
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from cv_lakehouse_studio.edit_events import publish_event_file_if_new
from cv_lakehouse_studio.export_api import create_export_app
from cv_lakehouse_studio.sync_loop import sync_every_group
from tests import curator
from tests.fakes import (
    DATASET,
    FakeExport,
    FakeGoldClient,
    derive_export_sample_id,
    derive_key,
    make_export_box,
    make_image,
)

SPEC = "person_head"
EXPORT_DATASET = "person_head_EXPORT"
IMAGE = make_image(file_name="e.jpg", role="val", image_path="bronze/oi/e.jpg")
EXPORT_BOX = derive_key("e.jpg#person")
IMAGE_ID = derive_export_sample_id(spec=SPEC, key=IMAGE["image_key"])
BOX_ID = derive_export_sample_id(spec=SPEC, key=EXPORT_BOX)
MEMBERS = sorted([EXPORT_BOX, "oi-man", "lvis-man"])


@pytest.fixture
def synced(database_url: str) -> FakeGoldClient:
    client = FakeGoldClient(
        exports={
            SPEC: FakeExport(
                images=[IMAGE],
                boxes=[
                    make_export_box(
                        box_id=EXPORT_BOX,
                        target="person",
                        image_key=IMAGE["image_key"],
                        gold_box_ids=[EXPORT_BOX, EXPORT_BOX, "lvis-gold"],
                        member_ids=[EXPORT_BOX, "oi-man", "lvis-man"],
                    )
                ],
            )
        }
    )
    sync_every_group(client=client, image_base="/lake")
    return client


def _publish(database_url: str, dataset: str = EXPORT_DATASET) -> list[dict]:
    with psycopg.connect(database_url) as connection:
        event_file = publish_event_file_if_new(connection=connection, dataset=dataset)
        if event_file is None:
            return []
        row = connection.execute(
            "select content from lakehouse_sync.event_file where event_file_id = %s",
            (event_file.event_file_id,),
        ).fetchone()
    assert row is not None
    return [
        {key: value for key, value in event.items() if key != "log_sequence"}
        for event in pq.read_table(io.BytesIO(bytes(row[0]))).to_pylist()
    ]


def _box_event(**fields) -> dict:
    return {
        "kind": "box",
        "dataset": EXPORT_DATASET,
        "image_key": IMAGE["image_key"],
        "box_id": BOX_ID,
        "is_deleted": False,
        "label_name": "person",
        "class_name": "person.n.01",
        "x": 1.0,
        "y": 2.0,
        "w": 3.0,
        "h": 4.0,
        "supersedes": MEMBERS,
        "classes": None,
        "box_ids": None,
        "drawn_box_ids": None,
        **fields,
    }


@pytest.mark.usefixtures("synced")
def test_a_relabelled_export_box_takes_the_root_synset_of_its_target(
    database_url: str,
) -> None:
    curator.relabel_box(box_id=BOX_ID, label_name="head")

    assert _publish(database_url) == [
        _box_event(label_name="head", class_name="head.n.01")
    ]
    # The gold dataset publishes no event of the export.
    assert _publish(database_url=database_url, dataset=DATASET) == []


@pytest.mark.usefixtures("synced")
def test_a_moved_export_box_supersedes_every_silver_member(database_url: str) -> None:
    curator.move_box(box_id=BOX_ID, x=5, y=6, width=7, height=8)

    assert _publish(database_url) == [_box_event(x=5.0, y=6.0, w=7.0, h=8.0)]


@pytest.mark.usefixtures("synced")
def test_a_deleted_export_box_is_a_tombstone_of_its_members(database_url: str) -> None:
    curator.delete_box(BOX_ID)

    assert _publish(database_url) == [
        _box_event(
            is_deleted=True,
            label_name=None,
            class_name=None,
            x=None,
            y=None,
            w=None,
            h=None,
        )
    ]


@pytest.mark.usefixtures("synced")
def test_a_drawn_export_box_takes_the_root_synset_and_supersedes_nothing(
    database_url: str,
) -> None:
    drawn = curator.draw_box(
        image_id=IMAGE_ID,
        label_name="head",
        x=10,
        y=10,
        width=4,
        height=4,
        dataset=EXPORT_DATASET,
    )

    assert _publish(database_url) == [
        _box_event(
            box_id=drawn,
            label_name="head",
            class_name="head.n.01",
            x=10.0,
            y=10.0,
            w=4.0,
            h=4.0,
            supersedes=[],
        )
    ]


@pytest.mark.usefixtures("synced")
def test_a_review_of_an_export_image_confirms_every_gold_box_in_its_boxes(
    database_url: str,
) -> None:
    drawn = curator.draw_box(
        image_id=IMAGE_ID,
        label_name="head",
        x=10,
        y=10,
        width=4,
        height=4,
        dataset=EXPORT_DATASET,
    )
    curator.tag_image(image_id=IMAGE_ID, dataset=EXPORT_DATASET)

    (review,) = [event for event in _publish(database_url) if event["kind"] == "review"]

    assert review["classes"] == ["head.n.01", "person.n.01"]
    assert review["box_ids"] == sorted([EXPORT_BOX, "lvis-gold"])
    assert review["drawn_box_ids"] == [drawn]
    assert (review["dataset"], review["box_id"]) == (EXPORT_DATASET, IMAGE_ID)


def _review_events(database_url: str) -> list[dict]:
    return [event for event in _publish(database_url) if event["kind"] == "review"]


@pytest.mark.usefixtures("synced")
def test_an_untagged_export_image_takes_the_review_back(database_url: str) -> None:
    curator.tag_image(image_id=IMAGE_ID, dataset=EXPORT_DATASET)
    assert len(_review_events(database_url)) == 1

    curator.untag_image(image_id=IMAGE_ID, dataset=EXPORT_DATASET)

    (withdrawal,) = _review_events(database_url)
    assert withdrawal["is_deleted"]
    assert (withdrawal["classes"], withdrawal["box_ids"]) == (None, None)


@pytest.mark.usefixtures("synced")
def test_a_deleted_review_tag_takes_every_review_back(database_url: str) -> None:
    curator.tag_image(image_id=IMAGE_ID, dataset=EXPORT_DATASET)
    assert _review_events(database_url)

    curator.delete_review_tag(EXPORT_DATASET)

    (withdrawal,) = _review_events(database_url)
    assert (withdrawal["box_id"], withdrawal["is_deleted"]) == (IMAGE_ID, True)


@pytest.mark.usefixtures("synced")
def test_a_renamed_review_tag_keeps_the_review(database_url: str) -> None:
    curator.tag_image(image_id=IMAGE_ID, dataset=EXPORT_DATASET)
    assert _review_events(database_url)

    curator.rename_review_tag(new_name="checked", dataset=EXPORT_DATASET)

    assert not any(event["is_deleted"] for event in _review_events(database_url))
    curator.untag_image(image_id=IMAGE_ID, tag_name="checked", dataset=EXPORT_DATASET)
    (withdrawal,) = _review_events(database_url)
    assert withdrawal["is_deleted"]


@pytest.mark.usefixtures("synced")
def test_a_review_names_an_edited_export_box_by_its_studio_id(
    database_url: str,
) -> None:
    curator.move_box(box_id=BOX_ID, x=5, y=6, width=7, height=8)
    assert _publish(database_url)
    curator.tag_image(image_id=IMAGE_ID, dataset=EXPORT_DATASET)

    (review,) = _review_events(database_url)
    assert review["box_ids"] == [BOX_ID]


def test_a_review_states_every_synset_of_each_target(database_url: str) -> None:
    client = FakeGoldClient(
        exports={
            SPEC: FakeExport(
                images=[IMAGE],
                boxes=[],
                synsets={"person": ["person.n.01", "man.n.01"]},
            )
        }
    )
    sync_every_group(client=client, image_base="/lake")
    curator.tag_image(image_id=IMAGE_ID, dataset=EXPORT_DATASET)

    (review,) = _review_events(database_url)
    assert review["classes"] == ["head.n.01", "man.n.01", "person.n.01"]


@pytest.mark.usefixtures("synced")
def test_the_export_lists_the_export_datasets_and_serves_their_events(
    database_url: str,
) -> None:
    client = TestClient(create_export_app(database_url=database_url))
    curator.relabel_box(box_id=BOX_ID, label_name="head")

    assert client.get("/v1/datasets").json() == {
        "gold": [DATASET],
        "exports": [EXPORT_DATASET],
    }
    (listed,) = client.get(f"/v1/datasets/{EXPORT_DATASET}/events").json()[
        "event_files"
    ]
    table = pq.read_table(io.BytesIO(client.get(f"/{listed['path']}").content))
    assert table.column("class_name").to_pylist() == ["head.n.01"]
    # The shards of an export share the events of its dataset.
    for name in (f"{EXPORT_DATASET}.1-of-2", "person_head"):
        assert client.get(f"/v1/datasets/{name}/events").status_code == 404


def test_the_dataset_listing_answers_503_before_the_first_sync(
    database_url: str,
) -> None:
    client = TestClient(create_export_app(database_url=database_url))
    assert client.get("/v1/datasets").status_code == 503
