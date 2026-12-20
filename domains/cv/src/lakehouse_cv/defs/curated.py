#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The asset `silver/curated`: the edits and reviews of the curators as one annotation
set. See ADR 0028.
"""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

from collections.abc import Mapping, Set

import dagster as dg

from lakehouse_core.bronze_manifest import BRONZE_MANIFEST
from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.manifests import (
    CURATED_MANIFEST,
    CuratedManifest,
    CvBronzeManifest,
    StudioEventsManifest,
    build_dir,
)
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.silver_tables import CURATED_DATASET, CURATED_TABLES
from lakehouse_cv.contract.studio_events import V1ImageName
from lakehouse_cv.defs.config import CONFIG_CLASSES_KEY
from lakehouse_cv.defs.media import build_image_files_key
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.studio_events import (
    EXPORT_EVENTS_KEY,
    EXPORT_EVENTS_NAME,
    NO_EVENT_DATA_VERSION,
    build_studio_events_key,
    derive_events_data_version,
    locate_dataset_events_dir,
    read_export_events_manifest,
    read_studio_events_manifest,
)
from lakehouse_cv.defs.upstream_builds import (
    read_optional_upstream_build_id,
    read_upstream_build_id,
)
from lakehouse_cv.sources.base import AnnotationOnlySource
from lakehouse_cv.sources.source_registry import (
    IMAGE_SOURCE_BY_DATASET,
    IMAGE_SOURCES,
    SOURCE_BY_NAME,
)
from lakehouse_cv.transforms.class_tables import read_built_class_tables
from lakehouse_cv.transforms.curated_set import (
    CuratedSet,
    PinnedEvents,
    V1ImageSource,
    collect_v1_image_names,
    fold_studio_events,
    read_pinned_events,
    resolve_v1_image_keys,
    select_recorded_event_files,
    write_curated_set,
)
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_build_manifest,
    reuse_whole_build,
)

CURATED_KEY = dg.AssetKey(["silver", CURATED_DATASET])

# Bump this when the fold or the columns change.
CURATED_LOGIC_VERSION = "3"

GROUPS: tuple[str, ...] = tuple(sorted(group.value for group in PixelGroup))


def read_recorded_manifests(
    *, lake: CvLakeResource, event_builds: Mapping[str, str]
) -> list[StudioEventsManifest]:
    """Return the pinned files of each group and of each export dataset as of its
    recorded data version.
    """
    return [
        *(
            select_recorded_event_files(
                manifest=read_studio_events_manifest(paths=lake.paths, group=group),
                data_version=event_builds[group],
                digest=derive_events_data_version,
            )
            for group in GROUPS
        ),
        *read_export_events_manifest(
            paths=lake.paths,
            data_version=event_builds.get(EXPORT_EVENTS_NAME, NO_EVENT_DATA_VERSION),
        ).datasets,
    ]


def select_v1_image_sources(
    *, lake: CvLakeResource, names: Set[V1ImageName]
) -> dict[str, V1ImageSource]:
    """Locate the image files of each set that a version 1 event names."""
    sources: dict[str, V1ImageSource] = {}
    for dataset in sorted({name.dataset for name in names}):
        if dataset not in SOURCE_BY_NAME:
            continue
        image_source = IMAGE_SOURCE_BY_DATASET[dataset]
        bronze = read_manifest(
            path=lake.paths.bronze_dir(image_source) / BRONZE_MANIFEST,
            model=CvBronzeManifest,
        )
        sources[dataset] = V1ImageSource(
            image_source=image_source,
            image_roots=(
                None
                if isinstance(SOURCE_BY_NAME[dataset], AnnotationOnlySource)
                else bronze.image_roots
            ),
            bronze_path=bronze.path,
        )
    return sources


def fold_recorded_events(
    *,
    lake: CvLakeResource,
    manifests: list[StudioEventsManifest],
    class_names: Set[str],
    image_files_builds: Mapping[str, str],
) -> tuple[CuratedSet, PinnedEvents]:
    names = {
        name
        for manifest in manifests
        for name in collect_v1_image_names(
            events_dir=locate_dataset_events_dir(
                paths=lake.paths, dataset=manifest.group
            ),
            event_files=manifest.event_files,
        )
    }
    image_keys = (
        resolve_v1_image_keys(
            store=lake.store,
            paths=lake.paths,
            names=names,
            sources=select_v1_image_sources(lake=lake, names=names),
            image_files_builds=image_files_builds,
        )
        if names
        else {}
    )
    pinned = read_pinned_events(
        events_dirs={
            manifest.group: locate_dataset_events_dir(
                paths=lake.paths, dataset=manifest.group
            )
            for manifest in manifests
        },
        manifests=manifests,
        image_keys=image_keys,
    )
    return fold_studio_events(pinned.event_files, class_names=class_names), pinned


def read_class_names(*, lake: CvLakeResource, build_id: str) -> frozenset[str]:
    tables = read_built_class_tables(paths=lake.paths, build_id=build_id)
    return ClassTree.from_tables(
        classes=tables["classes"], class_edges=tables["class_edges"]
    ).names


def _select_image_sources(manifests: list[StudioEventsManifest]) -> list[str]:
    """Return the image sources that the version 1 files can name."""
    if not any(
        event_file.schema_version == 1
        for manifest in manifests
        for event_file in manifest.event_files
    ):
        return []
    return list(IMAGE_SOURCES)


@dg.asset(
    key=CURATED_KEY,
    deps=[
        *(build_studio_events_key(group) for group in GROUPS),
        EXPORT_EVENTS_KEY,
        CONFIG_CLASSES_KEY,
        *(build_image_files_key(source) for source in IMAGE_SOURCES),
    ],
    group_name="silver",
    kinds={"silver", "parquet"},
    code_version=sha256_fingerprint([CURATED_LOGIC_VERSION]),
    description=(
        "The edits and reviews of the curators in the gold and export datasets of "
        "LightlyStudio, as one annotation set keyed by the image key: the boxes, the "
        "boxes of other sets that they replace, the reviewed classes and the kept "
        "boxes."
    ),
    metadata=build_table_schema_metadata(CURATED_TABLES),
)
def silver_curated(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    classes_build_id = read_upstream_build_id(context=context, key=CONFIG_CLASSES_KEY)
    class_names = read_class_names(lake=lake, build_id=classes_build_id)
    event_builds = {
        **{
            group: read_upstream_build_id(
                context=context, key=build_studio_events_key(group)
            )
            for group in GROUPS
        },
        # Before its first run, the asset holds no file.
        EXPORT_EVENTS_NAME: read_optional_upstream_build_id(
            context=context, key=EXPORT_EVENTS_KEY
        )
        or NO_EVENT_DATA_VERSION,
    }
    manifests = read_recorded_manifests(lake=lake, event_builds=event_builds)
    # A media build matters only to a version 1 file, so only such a file reads one.
    image_files_builds = {
        source: read_upstream_build_id(
            context=context, key=build_image_files_key(source)
        )
        for source in _select_image_sources(manifests)
    }
    code_version = sha256_fingerprint([CURATED_LOGIC_VERSION])
    build_id = derive_build_id(
        [
            code_version,
            sha256_fingerprint(sorted(class_names)),
            *(f"{group}={version}" for group, version in sorted(event_builds.items())),
            *(
                f"{source}={build}"
                for source, build in sorted(image_files_builds.items())
            ),
        ]
    )
    curated_dir = lake.paths.silver_dir(CURATED_DATASET)
    manifest_path = curated_dir / CURATED_MANIFEST
    if reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=CuratedManifest
    ):
        context.log.info(f"Build {build_id} is whole, so this run writes nothing.")
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={"build_id": build_id, "is_reused": True},
        )
    curated, pinned = fold_recorded_events(
        lake=lake,
        manifests=manifests,
        class_names=class_names,
        image_files_builds=image_files_builds,
    )
    write_curated_set(
        curated=curated,
        curated_build_dir=build_dir(layer_dir=curated_dir, build_id=build_id),
    )
    publish_build(
        manifest_path=manifest_path,
        manifest=CuratedManifest(
            build_id=build_id,
            code_version=code_version,
            classes_build_id=classes_build_id,
            event_builds=event_builds,
            image_files_builds=image_files_builds,
            last_events={
                manifest.group: manifest.last_event
                for manifest in manifests
                if manifest.last_event is not None
            },
        ),
    )
    return dg.MaterializeResult(
        data_version=dg.DataVersion(build_id),
        metadata={
            "build_id": build_id,
            "is_reused": False,
            "dagster/row_count": len(curated.boxes),
            "num_event_files": len(pinned.event_files),
            "num_supersessions": len(curated.supersessions),
            "num_claims": len(curated.coverage),
            "num_confirmations": len(curated.confirmations),
            "skipped_events": dg.MetadataValue.json(
                {
                    **curated.skipped_events,
                    "unknown_image": pinned.num_unresolved,
                }
            ),
        },
    )


@dg.asset_check(
    asset=CURATED_KEY,
    name="curated_events_are_valid",
    description=(
        "Every event of the build holds a known kind, a synset of config/classes, a "
        "box with an area, and an image of the lake."
    ),
)
def curated_events_are_valid(lake: CvLakeResource) -> dg.AssetCheckResult:
    """Fold the events of the current build again, and report what the fold skipped.

    No skipped event fails the run. A curator relabels a box to a synset that
    `config/classes` lacks, and the next build of the classes can add it.
    """
    manifest = read_build_manifest(
        path=lake.paths.silver_dir(CURATED_DATASET) / CURATED_MANIFEST,
        model=CuratedManifest,
    )
    if manifest is None:
        raise dg.Failure(description="silver/curated has no build. Materialize it.")
    curated, pinned = fold_recorded_events(
        lake=lake,
        manifests=read_recorded_manifests(
            lake=lake, event_builds=manifest.event_builds
        ),
        class_names=read_class_names(lake=lake, build_id=manifest.classes_build_id),
        image_files_builds=manifest.image_files_builds,
    )
    skipped = {**curated.skipped_events}
    if pinned.num_unresolved:
        skipped["unknown_image"] = pinned.num_unresolved
    return dg.AssetCheckResult(
        passed=not skipped,
        severity=dg.AssetCheckSeverity.WARN,
        metadata={
            "num_event_files": len(pinned.event_files),
            "skipped_events": dg.MetadataValue.json(skipped),
        },
    )


defs = dg.Definitions(assets=[silver_curated], asset_checks=[curated_events_are_valid])
