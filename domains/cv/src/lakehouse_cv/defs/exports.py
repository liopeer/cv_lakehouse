#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The export assets: one partition per export spec. See ADR 0027."""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

from collections.abc import Iterator
from datetime import UTC, datetime

import dagster as dg

from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.defs.config import CONFIG_CLASSES_KEY
from lakehouse_cv.defs.config_settings import (
    EXPORT_SPEC_PARTITIONS,
    EXPORT_SPECS_KEY,
    TRUST_KEY,
)
from lakehouse_cv.defs.gold_keys import GOLD_GROUP_KEYS
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import (
    read_upstream_build_id,
    read_upstream_partition_build_id,
)
from lakehouse_cv.transforms.export_build import (
    ExportInputs,
    build_export,
    list_export_groups,
)
from lakehouse_cv.transforms.export_release import (
    IdenticalExportReleaseError,
    find_changed_export_release_files,
    write_export_release,
)
from lakehouse_cv.transforms.settings_builds import read_settings_build

EXPORT_BUILD_KEY = dg.AssetKey(["exports", "build"])
EXPORT_RELEASE_KEY = dg.AssetKey(["exports", "release"])
# The pool serializes the releases, so that two runs never take the same number. An
# unconfigured pool has no limit: set it with `dagster instance concurrency set`.
EXPORT_RELEASE_POOL = "export_release"

# Bump this when the rules of the export change.
EXPORT_LOGIC_VERSION = "1"


@dg.asset(
    key=EXPORT_BUILD_KEY,
    partitions_def=EXPORT_SPEC_PARTITIONS,
    deps=[EXPORT_SPECS_KEY, CONFIG_CLASSES_KEY, TRUST_KEY, *GOLD_GROUP_KEYS.values()],
    group_name="exports",
    kinds={"exports", "json"},
    code_version=EXPORT_LOGIC_VERSION,
    description=(
        "One COCO JSON file per split of an export spec, with the LVIS fields "
        "neg_category_ids and not_exhaustive_category_ids. Each file_name is relative "
        "to the lake root. See ADR 0027."
    ),
)
def exports_build(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    spec_name = context.partition_key
    spec_build_id = read_upstream_partition_build_id(
        context=context, key=EXPORT_SPECS_KEY, partition=spec_name
    )
    spec = read_settings_build(
        layer_dir=lake.paths.export_spec_dir(spec_name),
        build_id=spec_build_id,
        model=ExportSpec,
    )
    inputs = ExportInputs(
        spec_build_id=spec_build_id,
        classes_build_id=read_upstream_build_id(
            context=context, key=CONFIG_CLASSES_KEY
        ),
        trust_build_id=read_upstream_build_id(context=context, key=TRUST_KEY),
        gold_build_ids={
            group: read_upstream_build_id(
                context=context, key=GOLD_GROUP_KEYS[PixelGroup(group)]
            )
            for group in list_export_groups(spec)
        },
    )
    try:
        build = build_export(
            store=lake.store,
            paths=lake.paths,
            spec=spec,
            inputs=inputs,
            code_version=EXPORT_LOGIC_VERSION,
            built_at=datetime.now(tz=UTC),
        )
    except ValueError as error:
        raise dg.Failure(description=str(error)) from error
    manifest = build.manifest
    return dg.MaterializeResult(
        data_version=dg.DataVersion(manifest.build_id),
        metadata={
            "build_id": manifest.build_id,
            "is_reused": build.is_reused,
            "fingerprint": manifest.fingerprint,
            "spec_build_id": manifest.spec_build_id,
            "gold_build_ids": dg.MetadataValue.json(manifest.gold_build_ids),
            "dagster/row_count": sum(
                counts.images for counts in manifest.splits.values()
            ),
            **{
                f"num_images_{split.value}": counts.images
                for split, counts in manifest.splits.items()
            },
            "split_counts": dg.MetadataValue.json(
                {
                    split.value: counts.model_dump(mode="json")
                    for split, counts in manifest.splits.items()
                }
            ),
        },
    )


@dg.asset(
    key=EXPORT_RELEASE_KEY,
    partitions_def=EXPORT_SPEC_PARTITIONS,
    deps=[EXPORT_BUILD_KEY],
    group_name="exports",
    kinds={"exports", "json"},
    pool=EXPORT_RELEASE_POOL,
    description=(
        "A frozen copy of an export build under exports/<spec>/releases/rNNNN/, with "
        "a diff against the last release. A run skips when the rows are those of the "
        "last release. Run it by hand, before a training run."
    ),
    # A build with the rows of the last release skips the step. See ADR 0017.
    output_required=False,
)
def exports_release(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> Iterator[dg.MaterializeResult]:
    spec_name = context.partition_key
    try:
        manifest = write_export_release(
            paths=lake.paths,
            spec_name=spec_name,
            build_id=read_upstream_partition_build_id(
                context=context, key=EXPORT_BUILD_KEY, partition=spec_name
            ),
            created_at=datetime.now(tz=UTC),
        )
    except IdenticalExportReleaseError as error:
        context.log.info(str(error))
        return
    yield dg.MaterializeResult(
        metadata={
            "release": manifest.release,
            "release_dir": str(
                lake.paths.export_release_dir(spec=spec_name, release=manifest.release)
            ),
            "build_id": manifest.build.build_id,
            "fingerprint": manifest.build.fingerprint,
            "num_files": len(manifest.files),
            **{
                f"num_images_{split.value}": counts.images
                for split, counts in manifest.build.splits.items()
            },
        }
    )


@dg.asset_check(
    asset=EXPORT_RELEASE_KEY,
    name="export_releases_are_unchanged",
    description="Every file of every export release has the checksum that it pins.",
    blocking=True,
)
def export_releases_are_unchanged(lake: CvLakeResource) -> dg.AssetCheckResult:
    changed = find_changed_export_release_files(lake.paths)
    return dg.AssetCheckResult(
        passed=not changed, metadata={"changed_files": changed[:10]}
    )


defs = dg.Definitions(
    assets=[exports_build, exports_release],
    asset_checks=[export_releases_are_unchanged],
)
