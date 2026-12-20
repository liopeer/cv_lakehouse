#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Tag the images of a gold dataset with the checks of its work queue (ADR 0039)."""

import pytest
from lightly_studio.database import db_manager
from sqlalchemy import text

from cv_lakehouse_studio.gold_client import GoldSlice
from cv_lakehouse_studio.sync_loop import sync_every_group
from tests import curator
from tests.fakes import (
    GOLD_IMAGE_A,
    GOLD_IMAGE_B,
    IMAGE_A,
    IMAGE_B,
    FakeExport,
    FakeGoldClient,
    derive_sample_id,
    make_image,
)

IMAGE_BASE = "/lake"

pytestmark = pytest.mark.usefixtures("database_url")


def _sync(client: FakeGoldClient, images_per_batch: int = 50_000):
    return sync_every_group(
        client=client, image_base=IMAGE_BASE, images_per_batch=images_per_batch
    )


def _fetch(query: str) -> list[tuple]:
    session = db_manager.persistent_session()
    rows = [tuple(row) for row in session.execute(text(query))]
    session.commit()
    return rows


def _fetch_tags(image_id: str) -> list[str]:
    return [
        name
        for (name,) in _fetch(
            f"""
            select tag.name from sampletaglinktable link
            join tag using (tag_id)
            where link.sample_id = '{image_id}'
            order by 1
            """
        )
    ]


def test_an_image_carries_a_tag_per_check_of_the_work_queue() -> None:
    client = FakeGoldClient(
        work_queue={GOLD_IMAGE_A: ["contested", "parent_without_part"]}
    )

    _sync(client)

    assert _fetch_tags(IMAGE_A) == [
        "finding/contested",
        "finding/parent_without_part",
        "role/train",
    ]
    assert _fetch_tags(IMAGE_B) == ["role/val"]
    # The sync writes under its own origin, so the log holds nothing.
    assert _fetch("select count(*) from lakehouse_sync.edit_log") == [(0,)]


def test_a_finding_that_the_queue_lost_leaves_and_other_tags_stay() -> None:
    client = FakeGoldClient(work_queue={GOLD_IMAGE_A: ["contested", "class_conflict"]})
    _sync(client)
    curator.create_tag("checked")
    curator.tag_image(IMAGE_A, tag_name="checked")
    client.work_queue = {GOLD_IMAGE_A: ["class_conflict"], GOLD_IMAGE_B: ["contested"]}

    _sync(client)

    assert _fetch_tags(IMAGE_A) == ["checked", "finding/class_conflict", "role/train"]
    assert _fetch_tags(IMAGE_B) == ["finding/contested", "role/val"]


def test_a_gold_build_before_the_queue_keeps_the_finding_tags() -> None:
    client = FakeGoldClient(work_queue={GOLD_IMAGE_A: ["contested"]})
    _sync(client)
    client.work_queue = None

    _sync(client)

    assert _fetch_tags(IMAGE_A) == ["finding/contested", "role/train"]


def test_a_curator_who_unlinks_a_finding_tag_logs_no_review() -> None:
    client = FakeGoldClient(work_queue={GOLD_IMAGE_A: ["contested"]})
    _sync(client)

    curator.untag_image(IMAGE_A, tag_name="finding/contested")
    db_manager.persistent_session().commit()

    assert _fetch("select count(*) from lakehouse_sync.edit_log") == [(0,)]
    _sync(client)
    assert _fetch_tags(IMAGE_A) == ["finding/contested", "role/train"]


def test_each_batch_reads_the_work_queue_of_its_own_images() -> None:
    more_images = [
        make_image(file_name=f"{n}.jpg", role="train", image_path=f"t/{n}.jpg")
        for n in range(6)
    ]
    work_queue = {image["image_key"]: ["contested"] for image in more_images}
    client = FakeGoldClient(more_images=more_images, work_queue=work_queue)

    (report,) = _sync(client, images_per_batch=2)

    assert report.num_batches == 4
    assert {
        (work_slice.shard, work_slice.num_shards)
        for work_slice in client.requested_work_queues
    } == {(shard, 4) for shard in range(4)}
    tagged = {
        derive_sample_id(image["image_key"]): ["finding/contested", "role/train"]
        for image in more_images
    }
    assert {image_id: _fetch_tags(image_id) for image_id in tagged} == tagged

    # Another split into batches unlinks no finding of another batch.
    _sync(client, images_per_batch=3)

    assert {image_id: _fetch_tags(image_id) for image_id in tagged} == tagged


def test_an_export_dataset_reads_no_work_queue() -> None:
    export_image = make_image(file_name="e.jpg", role="train", image_path="oi/e.jpg")
    client = FakeGoldClient(
        work_queue={GOLD_IMAGE_A: ["contested"]},
        exports={"person_head": FakeExport(images=[export_image], boxes=[])},
    )

    _sync(client)

    assert all(
        isinstance(work_slice, GoldSlice) for work_slice in client.requested_work_queues
    )
    assert _fetch(
        """
        select collection.name, tag.name from tag
        join collection using (collection_id)
        where tag.name like 'finding/%'
        """
    ) == [("gold.faces", "finding/contested")]
