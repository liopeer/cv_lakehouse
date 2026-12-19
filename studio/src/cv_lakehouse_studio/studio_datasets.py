#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Map a gold group onto the Studio datasets that hold it.

LightlyStudio holds about 1M images per dataset. A gold group at or under the cap is one
Studio dataset, `gold.<group>`. A larger group is one Studio dataset per shard, such as
`gold.open_images.2-of-4`. A plan is stored once, so an image never moves to another
Studio dataset.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict
from sqlalchemy import text
from sqlmodel import Session

from cv_lakehouse_studio.gold_client import GoldClient, GoldGroup, GoldSlice
from cv_lakehouse_studio.sync_state import SYNC_SCHEMA

DEFAULT_MAX_IMAGES_PER_DATASET = 500_000
GOLD_DATASET_PREFIX = "gold"


class StudioDataset(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    gold_slice: GoldSlice


def name_group_dataset(group: str) -> str:
    return f"{GOLD_DATASET_PREFIX}.{group}"


def read_or_plan_studio_datasets(
    *, session: Session, client: GoldClient, group: GoldGroup, max_images: int
) -> list[StudioDataset]:
    """Return the stored plan of the group, or plan it and store it."""
    stored = _read_studio_datasets(session=session, group=group.group)
    if stored:
        return stored
    planned = plan_studio_datasets(client=client, group=group, max_images=max_images)
    _store_studio_datasets(session=session, studio_datasets=planned)
    return planned


def plan_studio_datasets(
    *, client: GoldClient, group: GoldGroup, max_images: int
) -> list[StudioDataset]:
    whole = GoldSlice(group=group.group)
    count = client.count_images(whole)
    num_shards = max(1, math.ceil(count / max_images))
    name = name_group_dataset(group.group)
    if num_shards == 1:
        return [StudioDataset(name=name, gold_slice=whole)]
    return [
        StudioDataset(
            name=f"{name}.{shard + 1}-of-{num_shards}",
            gold_slice=GoldSlice(group=group.group, shard=shard, num_shards=num_shards),
        )
        for shard in range(num_shards)
    ]


def _read_studio_datasets(session: Session, group: str) -> list[StudioDataset]:
    rows = session.execute(
        text(
            f"""
            select studio_dataset, shard, num_shards
            from {SYNC_SCHEMA}.studio_group_dataset
            where gold_group = :group
            order by shard nulls first
            """
        ),
        {"group": group},
    )
    return [
        StudioDataset(
            name=name,
            gold_slice=GoldSlice(group=group, shard=shard, num_shards=num_shards),
        )
        for name, shard, num_shards in rows
    ]


def _store_studio_datasets(
    session: Session, studio_datasets: list[StudioDataset]
) -> None:
    for studio in studio_datasets:
        session.execute(
            text(
                f"""
                insert into {SYNC_SCHEMA}.studio_group_dataset
                    (studio_dataset, gold_group, shard, num_shards)
                values (:name, :group, :shard, :num_shards)
                """
            ),
            {"name": studio.name, **studio.gold_slice.model_dump()},
        )
    session.commit()
