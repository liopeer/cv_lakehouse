#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Map a gold group, a silver set or an export onto the Studio datasets that hold it.

A gold group is one Studio dataset, `gold.<group>`, whatever its size (ADR 0038). A
silver set is the read-only dataset `<set>_READONLY`, and an export with `studio: true`
the dataset `<spec>_EXPORT`. A silver set or an export over the cap is one Studio
dataset per shard, such as `lvis_READONLY.2-of-4`. A plan is stored once, so an image
never moves to another Studio dataset.
"""

from __future__ import annotations

import logging
import math

from pydantic import BaseModel, ConfigDict
from sqlalchemy import text
from sqlmodel import Session

from cv_lakehouse_studio.gold_client import (
    ExportSlice,
    GoldClient,
    GoldGroup,
    GoldSlice,
    SilverSlice,
    ViewSlice,
)
from cv_lakehouse_studio.sync_state import SYNC_SCHEMA

logger = logging.getLogger(__name__)

DEFAULT_MAX_IMAGES_PER_DATASET = 500_000
GOLD_DATASET_PREFIX = "gold"
READ_ONLY_SUFFIX = "_READONLY"
EXPORT_SUFFIX = "_EXPORT"


class StudioDataset(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    view_slice: ViewSlice


def name_group_dataset(group: str) -> str:
    return f"{GOLD_DATASET_PREFIX}.{group}"


def name_read_only_dataset(dataset: str) -> str:
    return f"{dataset}{READ_ONLY_SUFFIX}"


def name_export_dataset(spec: str) -> str:
    return f"{spec}{EXPORT_SUFFIX}"


def is_read_only(name: str) -> bool:
    """Tell whether a Studio dataset, or a shard of one, shows a silver set."""
    return name.split(".", 1)[0].endswith(READ_ONLY_SUFFIX)


def is_export(name: str) -> bool:
    """Tell whether a dataset of `loaded_image` shows an export."""
    return "." not in name and name.endswith(EXPORT_SUFFIX)


def read_or_plan_studio_datasets(
    *, session: Session, group: GoldGroup
) -> list[StudioDataset]:
    """Return the stored plan of the group, or plan it and store it.

    A sync before ADR 0038 planned shards over the cap. A plan of shards that hold no
    image gives way to one Studio dataset. A plan of shards that hold images stays, so
    no image moves.
    """
    stored = _read_studio_datasets(session=session, group=group.group)
    if len(stored) == 1:
        return stored
    if stored:
        if _holds_images(session=session, group=group.group):
            logger.warning(
                f"The gold group {group.group} keeps the shards of an older plan, as "
                "they hold images. Delete them to load the group as one dataset."
            )
            return stored
        _delete_studio_datasets(session=session, group=group.group)
    planned = plan_studio_datasets(group)
    _store_studio_datasets(session=session, studio_datasets=planned)
    return planned


def plan_studio_datasets(group: GoldGroup) -> list[StudioDataset]:
    return [
        StudioDataset(
            name=name_group_dataset(group.group),
            view_slice=GoldSlice(group=group.group),
        )
    ]


def read_or_plan_read_only_datasets(
    *, session: Session, client: GoldClient, dataset: str, max_images: int
) -> list[StudioDataset]:
    """Return the stored plan of the read-only view of a silver set, or plan it."""
    rows = session.execute(
        text(
            f"""
            select studio_dataset, shard, num_shards
            from {SYNC_SCHEMA}.studio_read_only_dataset
            where silver_set = :dataset
            order by shard nulls first
            """
        ),
        {"dataset": dataset},
    )
    stored = [
        StudioDataset(
            name=name,
            view_slice=SilverSlice(dataset=dataset, shard=shard, num_shards=num_shards),
        )
        for name, shard, num_shards in rows
    ]
    if stored:
        return stored
    planned = _plan_shards(
        client=client,
        name=name_read_only_dataset(dataset),
        whole=SilverSlice(dataset=dataset),
        max_images=max_images,
    )
    for studio in planned:
        assert isinstance(studio.view_slice, SilverSlice)
        session.execute(
            text(
                f"""
                insert into {SYNC_SCHEMA}.studio_read_only_dataset
                    (studio_dataset, silver_set, shard, num_shards)
                values (:name, :dataset, :shard, :num_shards)
                """
            ),
            {"name": studio.name, **studio.view_slice.model_dump()},
        )
    session.commit()
    return planned


def read_or_plan_export_datasets(
    *, session: Session, client: GoldClient, spec: str, max_images: int
) -> list[StudioDataset]:
    """Return the stored plan of the dataset of an export, or plan it."""
    rows = session.execute(
        text(
            f"""
            select studio_dataset, shard, num_shards
            from {SYNC_SCHEMA}.studio_export_dataset
            where spec = :spec
            order by shard nulls first
            """
        ),
        {"spec": spec},
    )
    stored = [
        StudioDataset(
            name=name,
            view_slice=ExportSlice(spec=spec, shard=shard, num_shards=num_shards),
        )
        for name, shard, num_shards in rows
    ]
    if stored:
        return stored
    planned = _plan_shards(
        client=client,
        name=name_export_dataset(spec),
        whole=ExportSlice(spec=spec),
        max_images=max_images,
    )
    for studio in planned:
        assert isinstance(studio.view_slice, ExportSlice)
        session.execute(
            text(
                f"""
                insert into {SYNC_SCHEMA}.studio_export_dataset
                    (studio_dataset, spec, shard, num_shards)
                values (:name, :spec, :shard, :num_shards)
                """
            ),
            {"name": studio.name, **studio.view_slice.model_dump()},
        )
    session.commit()
    return planned


def _plan_shards(
    *, client: GoldClient, name: str, whole: ViewSlice, max_images: int
) -> list[StudioDataset]:
    count = client.count_images(whole)
    num_shards = max(1, math.ceil(count / max_images))
    if num_shards == 1:
        return [StudioDataset(name=name, view_slice=whole)]
    return [
        StudioDataset(
            name=f"{name}.{shard + 1}-of-{num_shards}",
            view_slice=whole.model_copy(
                update={"shard": shard, "num_shards": num_shards}
            ),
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
            view_slice=GoldSlice(group=group, shard=shard, num_shards=num_shards),
        )
        for name, shard, num_shards in rows
    ]


def _holds_images(*, session: Session, group: str) -> bool:
    return session.execute(
        text(
            f"""
            select exists (
                select from {SYNC_SCHEMA}.loaded_image where dataset = :dataset
            )
            """
        ),
        {"dataset": name_group_dataset(group)},
    ).scalar_one()


def _delete_studio_datasets(*, session: Session, group: str) -> None:
    session.execute(
        text(
            f"delete from {SYNC_SCHEMA}.studio_group_dataset where gold_group = :group"
        ),
        {"group": group},
    )


def _store_studio_datasets(
    session: Session, studio_datasets: list[StudioDataset]
) -> None:
    for studio in studio_datasets:
        assert isinstance(studio.view_slice, GoldSlice)
        session.execute(
            text(
                f"""
                insert into {SYNC_SCHEMA}.studio_group_dataset
                    (studio_dataset, gold_group, shard, num_shards)
                values (:name, :group, :shard, :num_shards)
                """
            ),
            {"name": studio.name, **studio.view_slice.model_dump()},
        )
    session.commit()
