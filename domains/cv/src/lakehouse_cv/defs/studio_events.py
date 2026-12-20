#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The event files of the edits and reviews that curators make in LightlyStudio.

LightlyStudio holds one dataset per gold group, `gold.<group>`. It is outside the
lakehouse. The export names the events of every shard of a group by that name. The
upstream of each asset is an observation of the export, which Dagster never
materializes. The graph stays acyclic, although the curators edit gold. See ADR 0028.

Each export with `studio: true` is the LightlyStudio dataset `<spec>_EXPORT`. A spec
comes and goes in the settings, so one asset, `studio/export_events`, pins the files of
every export dataset that the export lists. See ADR 0029.
"""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

import dagster as dg
import httpx
from upath import UPath

from lakehouse_core.column_schemas import build_column_schema
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.manifest_files import read_manifest, write_manifest
from lakehouse_cv.contract.manifests import (
    EXPORT_EVENTS_MANIFEST,
    STUDIO_EVENTS_MANIFEST,
    ExportEventsManifest,
    StudioEventsManifest,
)
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.studio_events import (
    EVENT_SCHEMA_V2,
    GOLD_STUDIO_DATASET_PREFIX,
)
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.sources.studio_events import (
    fetch_new_event_files,
    read_event_listing,
    read_export_dataset_names,
    reject_changed_pinned_files,
)

NO_EVENT_DATA_VERSION = "none"
EXPORT_EVENTS_NAME = "export_events"
EXPORT_EVENTS_KEY = dg.AssetKey(["studio", EXPORT_EVENTS_NAME])
EXPORT_DATASETS_KEY = dg.AssetKey(["lightlystudio", "export_datasets"])


def name_studio_dataset(group: str) -> str:
    """Name the LightlyStudio dataset of a gold group, as the sync of `studio/` does."""
    return f"{GOLD_STUDIO_DATASET_PREFIX}{group}"


def build_studio_events_key(group: str) -> dg.AssetKey:
    return dg.AssetKey(["studio", f"{group}_events"])


def build_studio_export_key(group: str) -> dg.AssetKey:
    return dg.AssetKey(["lightlystudio", f"{group}_export"])


def read_studio_events_manifest(paths: CvLakePaths, group: str) -> StudioEventsManifest:
    """Return the manifest, or an empty one before the asset ran."""
    path = paths.studio_events_dir(group) / STUDIO_EVENTS_MANIFEST
    if not path.exists():
        return StudioEventsManifest(group=group)
    return read_manifest(path=path, model=StudioEventsManifest)


def derive_events_data_version(manifest: StudioEventsManifest) -> str:
    """Return a digest of every pinned file, or `none` for a group without one."""
    if not manifest.event_files:
        return NO_EVENT_DATA_VERSION
    return sha256_fingerprint(
        sorted(
            f"{event_file.chain_id}/{event_file.event_file_id}"
            for event_file in manifest.event_files
        )
    )


def open_export_client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout, follow_redirects=True)


def build_studio_export_asset(group: str) -> dg.AssetsDefinition:
    @dg.multi_observable_source_asset(
        name=f"observe_{group}_export",
        specs=[
            dg.AssetSpec(
                key=build_studio_export_key(group),
                group_name="lightlystudio",
                kinds={"lightlystudio"},
                description=(
                    "The event files that the LightlyStudio export publishes for the "
                    f"gold group {group}. The data version is the latest event file."
                ),
            )
        ],
    )
    def _studio_export(
        context: dg.AssetExecutionContext, lake: CvLakeResource
    ) -> dg.ObserveResult:
        if lake.studio_export_url is None:
            context.log.warning(
                "CV_LAKEHOUSE_STUDIO_EXPORT_URL is unset, so this observation reads no "
                "export."
            )
            return dg.ObserveResult(data_version=dg.DataVersion(NO_EVENT_DATA_VERSION))
        with open_export_client(lake.request_timeout_seconds) as client:
            listing = read_event_listing(
                client=client,
                export_url=lake.studio_export_url,
                dataset=name_studio_dataset(group),
            )
        latest = listing.event_files[-1] if listing.event_files else None
        return dg.ObserveResult(
            data_version=dg.DataVersion(
                NO_EVENT_DATA_VERSION if latest is None else latest.event_file_id
            )
        )

    return _studio_export


def build_studio_events_asset(group: str) -> dg.AssetsDefinition:
    @dg.asset(
        key=build_studio_events_key(group),
        deps=[build_studio_export_key(group)],
        group_name="studio",
        kinds={"parquet", "lightlystudio"},
        description=(
            f"The edits and reviews that curators made in the LightlyStudio dataset "
            f"of the gold group {group}, as pinned event files. silver/curated folds "
            "them."
        ),
        # An image or a box has one row per edit, so the events have no key.
        metadata={
            "events_schema": dg.MetadataValue.table_schema(
                build_column_schema(EVENT_SCHEMA_V2)
            )
        },
    )
    def _studio_events(
        context: dg.AssetExecutionContext, lake: CvLakeResource
    ) -> dg.MaterializeResult:
        manifest = read_studio_events_manifest(paths=lake.paths, group=group)
        if lake.studio_export_url is None:
            context.log.warning(
                "CV_LAKEHOUSE_STUDIO_EXPORT_URL is unset, so this run fetches no "
                "event file."
            )
        else:
            with open_export_client(lake.request_timeout_seconds) as client:
                manifest = manifest.model_copy(
                    update={
                        "event_files": fetch_new_event_files(
                            client=client,
                            export_url=lake.studio_export_url,
                            dataset=name_studio_dataset(group),
                            events_dir=lake.paths.studio_events_dir(group),
                            stored_files=manifest.event_files,
                            log=context.log,
                        )
                    }
                )
        write_manifest(
            path=lake.paths.studio_events_dir(group) / STUDIO_EVENTS_MANIFEST,
            manifest=manifest,
        )
        latest = manifest.event_files[-1] if manifest.event_files else None
        return dg.MaterializeResult(
            # silver/curated is stale when a new event file lands, and not on every run.
            data_version=dg.DataVersion(derive_events_data_version(manifest)),
            metadata={
                "num_event_files": len(manifest.event_files),
                "latest_event_file": "none" if latest is None else latest.event_file_id,
                "dagster/row_count": sum(
                    event_file.row_count for event_file in manifest.event_files
                ),
            },
        )

    return _studio_events


def locate_export_events_dir(paths: CvLakePaths) -> UPath:
    return paths.studio_dir(EXPORT_EVENTS_NAME)


def locate_dataset_events_dir(*, paths: CvLakePaths, dataset: str) -> UPath:
    """Return the directory of the event files of a gold group or an export dataset."""
    if dataset in {group.value for group in PixelGroup}:
        return paths.studio_events_dir(dataset)
    return locate_export_events_dir(paths) / dataset


def _locate_export_events_version(*, paths: CvLakePaths, data_version: str) -> UPath:
    return locate_export_events_dir(paths) / "versions" / f"{data_version}.json"


def derive_export_events_data_version(manifest: ExportEventsManifest) -> str:
    """Return a digest of every pinned file, or `none` without one."""
    names = sorted(
        f"{dataset.group}/{event_file.chain_id}/{event_file.event_file_id}"
        for dataset in manifest.datasets
        for event_file in dataset.event_files
    )
    return sha256_fingerprint(names) if names else NO_EVENT_DATA_VERSION


def read_export_events_manifest(
    *, paths: CvLakePaths, data_version: str | None = None
) -> ExportEventsManifest:
    """Return the manifest of a data version, or the latest one. Empty before a run.

    Each data version keeps its own copy, so a reader takes the files that its
    upstream run recorded.
    """
    if data_version == NO_EVENT_DATA_VERSION:
        return ExportEventsManifest()
    path = (
        locate_export_events_dir(paths) / EXPORT_EVENTS_MANIFEST
        if data_version is None
        else _locate_export_events_version(paths=paths, data_version=data_version)
    )
    if not path.exists():
        if data_version is None:
            return ExportEventsManifest()
        raise FileNotFoundError(
            f"studio/export_events holds no manifest of data version {data_version}."
        )
    return read_manifest(path=path, model=ExportEventsManifest)


@dg.multi_observable_source_asset(
    name="observe_export_datasets",
    specs=[
        dg.AssetSpec(
            key=EXPORT_DATASETS_KEY,
            group_name="lightlystudio",
            kinds={"lightlystudio"},
            description=(
                "The event files that the LightlyStudio export publishes for the "
                "export datasets. The data version digests the latest file of each."
            ),
        )
    ],
)
def observe_export_datasets(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.ObserveResult:
    if lake.studio_export_url is None:
        context.log.warning(
            "CV_LAKEHOUSE_STUDIO_EXPORT_URL is unset, so this observation reads no "
            "export."
        )
        return dg.ObserveResult(data_version=dg.DataVersion(NO_EVENT_DATA_VERSION))
    latest: list[str] = []
    with open_export_client(lake.request_timeout_seconds) as client:
        for dataset in (
            read_export_dataset_names(client=client, export_url=lake.studio_export_url)
            or []
        ):
            listing = read_event_listing(
                client=client, export_url=lake.studio_export_url, dataset=dataset
            )
            if listing.event_files:
                latest.append(f"{dataset}/{listing.event_files[-1].event_file_id}")
    return dg.ObserveResult(
        data_version=dg.DataVersion(
            sha256_fingerprint(sorted(latest)) if latest else NO_EVENT_DATA_VERSION
        )
    )


@dg.asset(
    key=EXPORT_EVENTS_KEY,
    deps=[EXPORT_DATASETS_KEY],
    group_name="studio",
    kinds={"parquet", "lightlystudio"},
    description=(
        "The edits and reviews that curators made in the LightlyStudio datasets of "
        "the exports, `<spec>_EXPORT`, as pinned event files. silver/curated folds "
        "them."
    ),
    metadata={
        "events_schema": dg.MetadataValue.table_schema(
            build_column_schema(EVENT_SCHEMA_V2)
        )
    },
)
def studio_export_events(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    paths = lake.paths
    manifest = read_export_events_manifest(paths=paths)
    if lake.studio_export_url is None:
        context.log.warning(
            "CV_LAKEHOUSE_STUDIO_EXPORT_URL is unset, so this run fetches no event "
            "file."
        )
    else:
        with open_export_client(lake.request_timeout_seconds) as client:
            names = read_export_dataset_names(
                client=client, export_url=lake.studio_export_url
            )
            if names is None:
                context.log.warning(
                    "The export lists no datasets, so this run fetches no event file. "
                    "Deploy a newer studio image."
                )
            by_name = {dataset.group: dataset for dataset in manifest.datasets}
            # A dataset that the export no longer lists keeps its files.
            for name in sorted(by_name.keys() - set(names or [])):
                reject_changed_pinned_files(
                    events_dir=locate_dataset_events_dir(paths=paths, dataset=name),
                    stored_files=by_name[name].event_files,
                )
            for name in names or []:
                stored = by_name.get(name, StudioEventsManifest(group=name))
                by_name[name] = stored.model_copy(
                    update={
                        "event_files": fetch_new_event_files(
                            client=client,
                            export_url=lake.studio_export_url,
                            dataset=name,
                            events_dir=locate_dataset_events_dir(
                                paths=paths, dataset=name
                            ),
                            stored_files=stored.event_files,
                            log=context.log,
                        )
                    }
                )
        manifest = ExportEventsManifest(
            datasets=[by_name[name] for name in sorted(by_name)]
        )
    data_version = derive_export_events_data_version(manifest)
    if data_version != NO_EVENT_DATA_VERSION:
        write_manifest(
            path=_locate_export_events_version(paths=paths, data_version=data_version),
            manifest=manifest,
        )
    write_manifest(
        path=locate_export_events_dir(paths) / EXPORT_EVENTS_MANIFEST,
        manifest=manifest,
    )
    return dg.MaterializeResult(
        data_version=dg.DataVersion(data_version),
        metadata={
            "datasets": dg.MetadataValue.json(
                {
                    dataset.group: len(dataset.event_files)
                    for dataset in manifest.datasets
                }
            ),
            "dagster/row_count": sum(
                event_file.row_count
                for dataset in manifest.datasets
                for event_file in dataset.event_files
            ),
        },
    )


defs = dg.Definitions(
    assets=[
        *(
            builder(group)
            for group in PixelGroup
            for builder in (build_studio_export_asset, build_studio_events_asset)
        ),
        observe_export_datasets,
        studio_export_events,
    ]
)
