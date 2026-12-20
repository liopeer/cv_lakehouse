#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Sync every gold group, every read-only silver set and every studio export into
LightlyStudio, then sleep.

`sync_service` starts this loop beside the export. The LightlyStudio server owns the
schema: it runs the migrations when it starts. This loop only writes while the database
is at the migration that its own LightlyStudio build expects.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import psycopg
from lightly_studio.database import db_manager, db_migrations

from cv_lakehouse_studio.gold_client import GoldClient, HttpGoldClient
from cv_lakehouse_studio.studio_datasets import (
    DEFAULT_MAX_IMAGES_PER_DATASET,
    read_or_plan_export_datasets,
    read_or_plan_read_only_datasets,
    read_or_plan_studio_datasets,
)
from cv_lakehouse_studio.studio_settings import StudioSettings
from cv_lakehouse_studio.sync import (
    DEFAULT_IMAGES_PER_BATCH,
    DEFAULT_STATEMENT_TIMEOUT_SECONDS,
    SyncReport,
    sync_export,
    sync_group,
    sync_read_only_set,
)
from cv_lakehouse_studio.sync_state import create_sync_schema

logger = logging.getLogger(__name__)


class SchemaMismatchError(RuntimeError):
    """The database is not at the migration that this LightlyStudio build expects."""


def reject_schema_mismatch(database_url: str) -> None:
    expected = db_migrations.get_head_revision()
    try:
        # psycopg takes a libpq URL, which names no SQLAlchemy driver.
        libpq_url = database_url.replace("postgresql+psycopg://", "postgresql://")
        with psycopg.connect(libpq_url) as connection:
            row = connection.execute(
                "select version_num from alembic_version"
            ).fetchone()
    except psycopg.Error as error:
        raise SchemaMismatchError(
            f"The LightlyStudio server has not migrated the database yet: {error}"
        ) from error
    found = None if row is None else row[0]
    if found != expected:
        raise SchemaMismatchError(
            f"The database is at migration {found}, and this build expects {expected}."
        )


def sync_every_group(
    *,
    client: GoldClient,
    image_base: str,
    max_images: int = DEFAULT_MAX_IMAGES_PER_DATASET,
    statement_timeout_seconds: float = DEFAULT_STATEMENT_TIMEOUT_SECONDS,
    read_only_sets: Sequence[str] | None = (),
    images_per_batch: int = DEFAULT_IMAGES_PER_BATCH,
) -> list[SyncReport]:
    """Overwrite every Studio dataset of every gold group, then the read-only views,
    then the exports.

    `read_only_sets` names the silver sets to show read-only. None shows every set that
    the API serves. `max_images` caps a read-only dataset and an export dataset, never a
    gold dataset. The caller connects `db_manager` first. The Studio datasets of the
    silver datasets from before the groups stay as they are, and so does the dataset of
    an export that the API no longer serves.
    """
    session = db_manager.persistent_session()
    create_sync_schema(session)
    meta = client.read_meta()
    reports: list[SyncReport] = []
    for group in meta.groups:
        class_names = client.read_group_class_names(group.group)
        for studio_dataset in read_or_plan_studio_datasets(
            session=session, group=group
        ):
            report = sync_group(
                client=client,
                group=group,
                studio_dataset=studio_dataset,
                class_names=class_names,
                embedding_model=meta.embedding_model,
                image_base=image_base,
                statement_timeout_seconds=statement_timeout_seconds,
                images_per_batch=images_per_batch,
            )
            logger.info(f"Synced {report}")
            reports.append(report)
    for silver_set in meta.silver_sets:
        if read_only_sets is not None and silver_set.dataset not in read_only_sets:
            continue
        silver_classes = client.read_silver_class_names(silver_set.dataset)
        for studio_dataset in read_or_plan_read_only_datasets(
            session=session,
            client=client,
            dataset=silver_set.dataset,
            max_images=max_images,
        ):
            report = sync_read_only_set(
                client=client,
                dataset=silver_set.dataset,
                studio_dataset=studio_dataset,
                class_names=silver_classes,
                image_base=image_base,
                statement_timeout_seconds=statement_timeout_seconds,
                images_per_batch=images_per_batch,
            )
            logger.info(f"Synced {report}")
            reports.append(report)
    for export in meta.exports:
        for studio_dataset in read_or_plan_export_datasets(
            session=session, client=client, spec=export.spec, max_images=max_images
        ):
            report = sync_export(
                client=client,
                export=export,
                studio_dataset=studio_dataset,
                image_base=image_base,
                statement_timeout_seconds=statement_timeout_seconds,
                images_per_batch=images_per_batch,
            )
            logger.info(f"Synced {report}")
            reports.append(report)
    return reports


def run_sync_loop(settings: StudioSettings) -> None:
    """Run forever."""
    client = HttpGoldClient(
        base_url=settings.gold_api_url,
        timeout_seconds=settings.request_timeout_seconds,
        rows_per_page=settings.rows_per_page,
        embedding_rows_per_page=settings.embedding_rows_per_page,
    )
    connected = False
    while True:
        try:
            reject_schema_mismatch(settings.database_url)
            if not connected:
                db_manager.connect(db_url=settings.database_url)
                connected = True
            sync_every_group(
                client=client,
                image_base=settings.image_base,
                max_images=settings.max_images_per_dataset,
                statement_timeout_seconds=settings.statement_timeout_seconds,
                read_only_sets=settings.read_only_sets,
                images_per_batch=settings.images_per_batch,
            )
        except Exception:
            # A failed run changes nothing, and the next run starts from gold again.
            logger.exception("The sync failed. The next run tries again.")
            if connected:
                db_manager.persistent_session().rollback()
        time.sleep(settings.sync_interval_seconds)
