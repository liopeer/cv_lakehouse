#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Pin the event files of every export dataset from a fake export. See ADR 0029."""

import dagster as dg
import httpx
import pytest

from lakehouse_cv.defs import studio_events as studio_events_defs
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.studio_events import (
    EXPORT_DATASETS_KEY,
    derive_export_events_data_version,
    locate_dataset_events_dir,
    observe_export_datasets,
    read_export_events_manifest,
    studio_export_events,
)
from lakehouse_cv.sources.studio_events import EventChainError
from tests.export_fakes import EXPORT_URL, FakeExportServer
from tests.lake_runs import run_assets

EXPORT_DATASET = "person_head_EXPORT"
EDIT = {
    "kind": "box",
    "dataset": EXPORT_DATASET,
    "image_key": "a" * 64,
    "box_id": "ls-1",
    "is_deleted": False,
    "label_name": "head",
    "class_name": "head.n.01",
    "x": 1.0,
    "y": 2.0,
    "w": 3.0,
    "h": 4.0,
    "supersedes": ["g1"],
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


def _materialize(lake: CvLakeResource) -> str | None:
    result = run_assets(assets=[studio_export_events], lake=lake)
    (materialization,) = result.get_asset_materialization_events()
    return (materialization.materialization.tags or {}).get("dagster/data_version")


def _observe(lake: CvLakeResource, instance: dg.DagsterInstance) -> str | None:
    job = dg.define_asset_job(name="observe_exports", selection=[EXPORT_DATASETS_KEY])
    result = (
        dg.Definitions(
            assets=[observe_export_datasets], jobs=[job], resources={"lake": lake}
        )
        .resolve_job_def("observe_exports")
        .execute_in_process(instance=instance)
    )
    (observation,) = result.get_asset_observation_events()
    tags = observation.asset_observation_data.asset_observation.tags or {}
    return tags.get("dagster/data_version")


def test_a_lake_with_no_export_url_fetches_nothing(lake: CvLakeResource) -> None:
    assert _materialize(lake) == "none"
    assert read_export_events_manifest(paths=lake.paths).datasets == []


def test_the_files_of_each_export_dataset_are_pinned(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    event_file_id = export_server.publish(
        dataset=EXPORT_DATASET, rows=[EDIT], schema_version=2
    )
    export_server.publish(dataset="gold.coco", rows=[EDIT], schema_version=2)

    data_version = _materialize(export_lake)

    manifest = read_export_events_manifest(paths=export_lake.paths)
    (dataset,) = manifest.datasets
    assert dataset.group == EXPORT_DATASET
    (event_file,) = dataset.event_files
    assert event_file.event_file_id == event_file_id
    assert event_file.schema_version == 2
    path = (
        locate_dataset_events_dir(paths=export_lake.paths, dataset=EXPORT_DATASET)
        / event_file.file.path
    )
    assert path.exists()
    assert path.is_relative_to(export_lake.paths.studio_dir("export_events"))
    assert data_version == derive_export_events_data_version(manifest)
    assert (
        read_export_events_manifest(paths=export_lake.paths, data_version=data_version)
        == manifest
    )


def test_each_data_version_keeps_its_own_manifest(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=EXPORT_DATASET, rows=[EDIT], schema_version=2)
    first = _materialize(export_lake)
    export_server.publish(
        dataset="other_EXPORT",
        rows=[{**EDIT, "dataset": "other_EXPORT"}],
        schema_version=2,
    )

    second = _materialize(export_lake)

    assert first != second
    assert [
        dataset.group
        for dataset in read_export_events_manifest(
            paths=export_lake.paths, data_version=first
        ).datasets
    ] == [EXPORT_DATASET]
    assert [
        dataset.group
        for dataset in read_export_events_manifest(
            paths=export_lake.paths, data_version=second
        ).datasets
    ] == ["other_EXPORT", EXPORT_DATASET]
    assert _materialize(export_lake) == second


def test_a_dataset_that_the_export_no_longer_lists_keeps_its_files(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=EXPORT_DATASET, rows=[EDIT], schema_version=2)
    first = _materialize(export_lake)
    export_server.listings.clear()

    assert _materialize(export_lake) == first


def test_a_changed_file_of_a_dataset_that_the_export_no_longer_lists_fails(
    export_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset=EXPORT_DATASET, rows=[EDIT], schema_version=2)
    _materialize(export_lake)
    (dataset,) = read_export_events_manifest(paths=export_lake.paths).datasets
    (event_file,) = dataset.event_files
    path = (
        locate_dataset_events_dir(paths=export_lake.paths, dataset=EXPORT_DATASET)
        / event_file.file.path
    )
    path.write_bytes(b"changed")
    export_server.listings.clear()

    with pytest.raises(EventChainError, match="changed after the asset pinned it"):
        _materialize(export_lake)


def test_an_export_that_lists_no_datasets_fetches_nothing(
    export_lake: CvLakeResource,
    export_server: FakeExportServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=404)

    monkeypatch.setattr(
        target=studio_events_defs,
        name="open_export_client",
        value=lambda timeout: httpx.Client(transport=httpx.MockTransport(respond)),
    )

    assert _materialize(export_lake) == "none"


def test_an_observation_digests_the_latest_file_of_each_export_dataset(
    export_lake: CvLakeResource,
    export_server: FakeExportServer,
    dagster_instance: dg.DagsterInstance,
) -> None:
    assert _observe(lake=export_lake, instance=dagster_instance) == "none"
    export_server.publish(dataset=EXPORT_DATASET, rows=[EDIT], schema_version=2)
    first = _observe(lake=export_lake, instance=dagster_instance)
    export_server.publish(dataset=EXPORT_DATASET, rows=[EDIT], schema_version=2)

    second = _observe(lake=export_lake, instance=dagster_instance)

    assert "none" != first != second
