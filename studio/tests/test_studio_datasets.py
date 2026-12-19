#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#

from cv_lakehouse_studio.gold_client import GoldSlice
from cv_lakehouse_studio.staging import derive_studio_id
from cv_lakehouse_studio.studio_datasets import (
    StudioDataset,
    is_read_only,
    name_read_only_dataset,
    plan_studio_datasets,
)
from tests.fakes import DATASET, GROUP, FakeGoldClient, make_image


def _plan(client: FakeGoldClient, max_images: int) -> list[StudioDataset]:
    (group,) = client.read_meta().groups
    return plan_studio_datasets(client=client, group=group, max_images=max_images)


def test_a_group_at_the_cap_stays_one_studio_dataset() -> None:
    assert _plan(client=FakeGoldClient(), max_images=2) == [
        StudioDataset(name="gold.faces", view_slice=GoldSlice(group=GROUP))
    ]


def test_a_group_over_the_cap_is_split_into_shards() -> None:
    client = FakeGoldClient(
        more_images=[
            make_image(file_name=f"{n}.jpg", role="train", image_path=f"t/{n}.jpg")
            for n in range(4)
        ]
    )
    plan = _plan(client=client, max_images=2)

    assert [studio.name for studio in plan] == [
        f"{DATASET}.1-of-3",
        f"{DATASET}.2-of-3",
        f"{DATASET}.3-of-3",
    ]
    assert plan[1].view_slice == GoldSlice(group=GROUP, shard=1, num_shards=3)


def test_a_sample_id_is_a_digest_of_the_group_and_the_key() -> None:
    first = derive_studio_id(namespace="gold/coco", key="abc")
    assert first == derive_studio_id(namespace="gold/coco", key="abc")
    assert first != derive_studio_id(namespace="gold/open_images", key="abc")
    assert len(first) == 36


def test_a_read_only_dataset_and_its_shards_are_read_only() -> None:
    name = name_read_only_dataset("lvis")
    assert name == "lvis_READONLY"
    assert is_read_only(name)
    assert is_read_only(f"{name}.2-of-4")
    assert not is_read_only("gold.coco")
    assert not is_read_only("gold.open_images.1-of-4")
