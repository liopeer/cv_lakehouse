#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The asset that publishes the val and test rows of gold as a numbered release."""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

from collections.abc import Iterator
from datetime import UTC, datetime

import dagster as dg

from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_cv.contract.gold_tables import GOLD_GROUP_TABLES
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.defs.gold_keys import GOLD_GROUP_KEYS
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import read_upstream_build_id
from lakehouse_cv.transforms.gold_release import (
    IdenticalReleaseError,
    find_changed_release_files,
    list_release_numbers,
    write_eval_release,
)

EVAL_RELEASE_KEY = dg.AssetKey(["gold", "eval_release"])


class EvalReleaseConfig(dg.Config):
    # The gold groups that the release takes. None takes every group. A lake that
    # holds only some groups names them here.
    groups: list[str] | None = None


def build_eval_release_asset() -> dg.AssetsDefinition:
    @dg.asset(
        key=EVAL_RELEASE_KEY,
        deps=list(GOLD_GROUP_KEYS.values()),
        group_name="gold",
        kinds={"gold", "parquet"},
        description=(
            "A frozen copy of the val and test rows of every gold group. A run "
            "publishes the next number, and no run changes an earlier one. A run skips "
            "when the rows are those of the last release. Run it by hand, when a round "
            "of corrections is done."
        ),
        metadata=build_table_schema_metadata(
            [
                table
                for table in GOLD_GROUP_TABLES
                if table.name not in ("findings", "work_queue")
            ]
        ),
        # A gold with the eval rows of the last release skips the step. See ADR 0017.
        output_required=False,
    )
    def _eval_release(
        context: dg.AssetExecutionContext,
        config: EvalReleaseConfig,
        lake: CvLakeResource,
    ) -> Iterator[dg.MaterializeResult]:
        names = [group.value for group in PixelGroup]
        unknown = set(config.groups or []) - set(names)
        if unknown:
            raise dg.Failure(description=f"No such gold group: {sorted(unknown)}")
        selected = [
            group
            for group in PixelGroup
            if config.groups is None or group in config.groups
        ]
        try:
            manifest = write_eval_release(
                store=lake.store,
                paths=lake.paths,
                gold_build_ids={
                    group.value: read_upstream_build_id(
                        context=context, key=GOLD_GROUP_KEYS[group]
                    )
                    for group in selected
                },
                created_at=datetime.now(tz=UTC),
            )
        except IdenticalReleaseError as error:
            context.log.info(str(error))
            return
        yield dg.MaterializeResult(
            metadata={
                "release": manifest.release,
                "groups": {
                    group.group: group.gold_build_id for group in manifest.groups
                },
                "rows_fingerprint": manifest.rows_fingerprint or "",
                "num_files": len(manifest.files),
            }
        )

    return _eval_release


def build_eval_release_checks() -> list[dg.AssetChecksDefinition]:
    @dg.asset_check(
        asset=EVAL_RELEASE_KEY,
        name="releases_are_unchanged",
        description="Every file of every release has the checksum its manifest pins.",
        blocking=True,
    )
    def _releases_are_unchanged(lake: CvLakeResource) -> dg.AssetCheckResult:
        changed = find_changed_release_files(lake.paths)
        return dg.AssetCheckResult(
            passed=not changed,
            metadata={
                "num_releases": len(list_release_numbers(lake.paths)),
                "changed_files": changed[:10],
            },
        )

    return [_releases_are_unchanged]


defs = dg.Definitions(
    assets=[build_eval_release_asset()], asset_checks=build_eval_release_checks()
)
