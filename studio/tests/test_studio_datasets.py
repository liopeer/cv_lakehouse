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
from cv_lakehouse_studio.sync import split_into_batches
from tests.fakes import GROUP, FakeGoldClient, derive_key, select_shard


def test_a_group_is_one_studio_dataset() -> None:
    (group,) = FakeGoldClient().read_meta().groups
    assert plan_studio_datasets(group) == [
        StudioDataset(name="gold.faces", view_slice=GoldSlice(group=GROUP))
    ]


def test_the_batches_of_a_shard_hold_each_image_of_the_shard_once() -> None:
    shard = GoldSlice(group=GROUP, shard=1, num_shards=3)
    batches = split_into_batches(view_slice=shard, num_batches=4)

    assert [batch.shard for batch in batches] == [1, 4, 7, 10]
    assert {batch.num_shards for batch in batches} == {12}
    for key in (derive_key(str(n)) for n in range(200)):
        holders = [
            batch
            for batch in batches
            if select_shard(image_key=key, num_shards=12) == batch.shard
        ]
        in_shard = select_shard(image_key=key, num_shards=3) == 1
        assert len(holders) == (1 if in_shard else 0)
    assert split_into_batches(view_slice=shard, num_batches=1) == [shard]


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
