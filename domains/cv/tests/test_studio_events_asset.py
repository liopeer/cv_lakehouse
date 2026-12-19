#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Pin the event files of a gold group from a fake export."""

import dagster as dg
import pyarrow.parquet as pq
import pytest

from lakehouse_cv.contract.manifests import StudioEventsManifest
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.studio_events import EVENT_SCHEMA_V1, EVENT_SCHEMA_V2
from lakehouse_cv.defs import studio_events as studio_events_defs
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.studio_events import (
    build_studio_events_asset,
    build_studio_events_key,
    build_studio_export_asset,
    build_studio_export_key,
    derive_events_data_version,
    name_studio_dataset,
    read_studio_events_manifest,
)
from tests.export_fakes import EXPORT_URL, FakeExportServer
from tests.lake_runs import run_assets

GROUP = "wider_face"
STUDIO_DATASET = name_studio_dataset(GROUP)
MOVED = {
    "dataset": GROUP,
    "split": "train",
    "file_name": "0--Parade/a.jpg",
    "box_id": "00000000-0000-0000-0000-000000000001",
    "is_deleted": False,
    "label_name": "face",
    "x": 1.0,
    "y": 2.0,
    "w": 3.0,
    "h": 4.0,
}
DELETED = {
    "dataset": GROUP,
    "split": "train",
    "file_name": "0--Parade/a.jpg",
    "box_id": "00000000-0000-0000-0000-000000000002",
    "is_deleted": True,
}


@pytest.fixture
def export_server(monkeypatch: pytest.MonkeyPatch) -> FakeExportServer:
    server = FakeExportServer()
    monkeypatch.setattr(
        target=studio_events_defs,
        name="open_export_client",
        value=lambda timeout: server.client(),
    )
    return server


@pytest.fixture
def export_lake(lake: CvLakeResource) -> CvLakeResource:
    return CvLakeResource(
        root=lake.root,
        download_workers=lake.download_workers,
        request_timeout_seconds=lake.request_timeout_seconds,
        studio_export_url=EXPORT_URL,
    )


def _materialize(
    lake: CvLakeResource, raise_on_error: bool = True
) -> dg.ExecuteInProcessResult:
    return run_assets(
        assets=[build_studio_events_asset(GROUP)],
        lake=lake,
        raise_on_error=raise_on_error,
    )


def _read_data_version(result: dg.ExecuteInProcessResult) -> str | None:
    (materialization,) = result.get_asset_materialization_events()
    tags = materialization.materialization.tags or {}
    return tags.get("dagster/data_version")


def _observe(lake: CvLakeResource, instance: dg.DagsterInstance) -> str | None:
    observation_job = dg.define_asset_job(
        name="observe_export", selection=[build_studio_export_key(GROUP)]
    )
    result = (
        dg.Definitions(
            assets=[build_studio_export_asset(GROUP)],
            jobs=[observation_job],
            resources={"lake": lake},
        )
        .resolve_job_def("observe_export")
        .execute_in_process(instance=instance)
    )
    (observation,) = result.get_asset_observation_events()
    tags = observation.asset_observation_data.asset_observation.tags or {}
    return tags.get("dagster/data_version")


def test_an_observation_with_no_export_url_reports_no_event(
    lake: CvLakeResource, dagster_instance: dg.DagsterInstance
) -> None:
    assert _observe(lake=lake, instance=dagster_instance) == "none"


def test_an_observation_of_an_empty_export_reports_no_event(
    export_lake: CvLakeResource,
    export_server: FakeExportServer,
    dagster_instance: dg.DagsterInstance,
) -> None:
    assert _observe(lake=export_lake, instance=dagster_instance) == "none"


def test_an_observation_reports_the_latest_event_file(
    export_lake: CvLakeResource,
    export_server: FakeExportServer,
    dagster_instance: dg.DagsterInstance,
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    latest = export_server.publish(dataset=STUDIO_DATASET, rows=[DELETED])

    assert _observe(lake=export_lake, instance=dagster_instance) == latest


def test_the_events_of_a_dataset_before_the_groups_are_not_fetched(
    export_lake: CvLakeResource,
    export_server: FakeExportServer,
    dagster_instance: dg.DagsterInstance,
) -> None:
    export_server.publish(dataset=GROUP, rows=[DELETED])

    assert STUDIO_DATASET == "gold.wider_face"
    assert _observe(lake=export_lake, instance=dagster_instance) == "none"


def test_the_events_record_the_observed_export(
    export_lake: CvLakeResource,
    export_server: FakeExportServer,
    dagster_instance: dg.DagsterInstance,
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    observed = _observe(lake=export_lake, instance=dagster_instance)

    result = _materialize(export_lake)

    (materialization,) = result.get_asset_materialization_events()
    tags = materialization.materialization.tags or {}
    input_tag = "dagster/input_data_version/lightlystudio/wider_face_export"
    assert tags.get(input_tag) == observed
    manifest = read_studio_events_manifest(paths=export_lake.paths, group=GROUP)
    assert _read_data_version(result) == derive_events_data_version(manifest)


def test_a_lake_with_no_export_url_fetches_nothing(lake: CvLakeResource) -> None:
    result = _materialize(lake)

    assert result.success
    assert read_studio_events_manifest(paths=lake.paths, group=GROUP).event_files == []
    assert _read_data_version(result) == "none"


def _find_event_file(
    lake: CvLakeResource, server: FakeExportServer, event_file_id: str
):
    return (
        lake.paths.studio_events_dir(GROUP)
        / "events"
        / server.chain_id
        / event_file_id
        / "events.parquet"
    )


def test_an_event_file_is_pinned_as_published(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    event_file_id = export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED, DELETED])

    result = _materialize(export_lake)

    (event_file,) = read_studio_events_manifest(
        paths=export_lake.paths, group=GROUP
    ).event_files
    assert event_file.event_file_id == event_file_id
    assert (event_file.sequence, event_file.parent_event_file_id) == (1, None)
    assert (event_file.after_log_sequence, event_file.last_log_sequence) == (0, 2)
    assert event_file.chain_id == export_server.chain_id
    assert event_file.schema_version == 1
    path = export_lake.paths.studio_events_dir(GROUP) / event_file.file.path
    assert path.read_bytes() == next(iter(export_server.files.values()))
    assert pq.read_table(path).schema == EVENT_SCHEMA_V1
    assert _read_data_version(result) == derive_events_data_version(
        StudioEventsManifest(group=GROUP, event_files=[event_file])
    )


def test_a_later_run_fetches_only_the_new_event_file(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    first = export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    _materialize(export_lake)
    first_file = _find_event_file(
        lake=export_lake, server=export_server, event_file_id=first
    )
    first_modified = first_file.stat().st_mtime_ns
    second = export_server.publish(dataset=STUDIO_DATASET, rows=[DELETED])

    result = _materialize(export_lake)

    manifest = read_studio_events_manifest(paths=export_lake.paths, group=GROUP)
    assert [event_file.event_file_id for event_file in manifest.event_files] == [
        first,
        second,
    ]
    assert manifest.event_files[1].parent_event_file_id == first
    assert first_file.stat().st_mtime_ns == first_modified
    assert _read_data_version(result) == derive_events_data_version(manifest)
    assert derive_events_data_version(manifest) != derive_events_data_version(
        StudioEventsManifest(group=GROUP, event_files=manifest.event_files[:1])
    )


def test_a_run_with_no_new_event_file_keeps_the_data_version(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    first = _read_data_version(_materialize(export_lake))

    assert _read_data_version(_materialize(export_lake)) == first


def test_a_stored_event_file_that_the_export_changed_fails_the_run(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    _materialize(export_lake)
    export_server.listings.clear()
    export_server.publish(dataset=STUDIO_DATASET, rows=[DELETED])

    assert not _materialize(lake=export_lake, raise_on_error=False).success


def test_a_stored_event_file_that_changed_on_disk_fails_the_run(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    event_file_id = export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    _materialize(export_lake)
    path = _find_event_file(
        lake=export_lake, server=export_server, event_file_id=event_file_id
    )
    path.write_bytes(b"not the pinned bytes")

    assert not _materialize(lake=export_lake, raise_on_error=False).success


def test_an_export_that_lost_its_log_fails_the_run(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    """The same database lists fewer files, and silver/curated must not lose an edit."""
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    _materialize(export_lake)
    export_server.listings.clear()

    assert not _materialize(lake=export_lake, raise_on_error=False).success
    assert (
        len(
            read_studio_events_manifest(
                paths=export_lake.paths, group=GROUP
            ).event_files
        )
        == 1
    )


def test_an_event_file_with_the_wrong_parent_fails_the_run(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    _materialize(export_lake)
    export_server.publish(dataset=STUDIO_DATASET, rows=[DELETED])
    export_server.listings[STUDIO_DATASET][1]["parent_event_file_id"] = "000001-other"

    assert not _materialize(lake=export_lake, raise_on_error=False).success


def test_an_event_file_with_a_gap_in_the_log_fails_the_run(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    _materialize(export_lake)
    export_server.publish(dataset=STUDIO_DATASET, rows=[DELETED])
    export_server.listings[STUDIO_DATASET][1]["after_log_sequence"] = 5

    assert not _materialize(lake=export_lake, raise_on_error=False).success


def test_a_new_database_starts_a_chain_and_the_asset_keeps_the_old_one(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    old = export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    old_chain = export_server.chain_id
    _materialize(export_lake)
    export_server.start_new_chain()

    assert _materialize(export_lake).success
    new = export_server.publish(dataset=STUDIO_DATASET, rows=[DELETED])
    _materialize(export_lake)

    manifest = read_studio_events_manifest(paths=export_lake.paths, group=GROUP)
    assert [
        (event_file.chain_id, event_file.event_file_id)
        for event_file in manifest.event_files
    ] == [(old_chain, old), (export_server.chain_id, new)]


def test_a_download_with_the_wrong_bytes_fails_the_run(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    (path,) = export_server.files
    export_server.files[path] = b"x" * len(export_server.files[path])

    assert not _materialize(lake=export_lake, raise_on_error=False).success
    assert (
        read_studio_events_manifest(paths=export_lake.paths, group=GROUP).event_files
        == []
    )


REVIEW = {
    "kind": "review",
    "dataset": GROUP,
    "image_key": "a" * 64,
    "box_id": "00000000-0000-0000-0000-0000000000aa",
    "is_deleted": False,
    "classes": ["face.n.01"],
    "box_ids": [],
    "drawn_box_ids": [],
}


def test_a_version_2_file_is_pinned_with_its_version(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[MOVED])
    export_server.publish(dataset=STUDIO_DATASET, rows=[REVIEW], schema_version=2)

    _materialize(export_lake)

    manifest = read_studio_events_manifest(paths=export_lake.paths, group=GROUP)
    assert [event_file.schema_version for event_file in manifest.event_files] == [1, 2]
    path = (
        export_lake.paths.studio_events_dir(GROUP) / manifest.event_files[1].file.path
    )
    assert pq.read_table(path).schema.equals(EVENT_SCHEMA_V2)


def test_a_file_of_another_version_than_listed_fails_the_run(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=STUDIO_DATASET, rows=[REVIEW], schema_version=2)
    del export_server.listings[STUDIO_DATASET][0]["schema_version"]

    assert not _materialize(lake=export_lake, raise_on_error=False).success
    assert (
        read_studio_events_manifest(paths=export_lake.paths, group=GROUP).event_files
        == []
    )


def test_every_gold_group_has_one_events_asset() -> None:
    keys = {
        key
        for assets_def in studio_events_defs.defs.assets or []
        if isinstance(assets_def, dg.AssetsDefinition)
        for key in assets_def.keys
    }
    for group in PixelGroup:
        assert build_studio_events_key(group) in keys
        assert build_studio_export_key(group) in keys
    assert dg.AssetKey(["bronze", "wider_face_corrections"]) not in keys
