#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Build `silver/curated` from the event files of a fake export, on the fixture lake."""

from pathlib import Path

import dagster as dg
import pyarrow.parquet as pq
import pytest

from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.box_identity import derive_curated_box_id
from lakehouse_cv.contract.manifests import (
    CURATED_MANIFEST,
    MEDIA_MANIFEST,
    CuratedManifest,
    MediaManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import image_files_file
from lakehouse_cv.contract.silver_tables import CURATED_TABLES, curated_table_file
from lakehouse_cv.defs import curated as curated_defs
from lakehouse_cv.defs import studio_events as studio_events_defs
from lakehouse_cv.defs.media import build_image_files_asset
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.studio_events import (
    EXPORT_EVENTS_KEY,
    build_studio_events_asset,
    studio_export_events,
)
from lakehouse_cv.sources.source_registry import IMAGE_SOURCES
from tests.export_fakes import EXPORT_URL, FakeExportServer
from tests.lake_runs import materialize_assets, materialize_inputs, run_assets

IMAGE_KEY = "c" * 64
EDIT = {
    "kind": "box",
    "dataset": "coco",
    "image_key": IMAGE_KEY,
    "box_id": "ls-1",
    "is_deleted": False,
    "label_name": "person.n.01",
    "class_name": "person.n.01",
    "x": 1.0,
    "y": 2.0,
    "w": 3.0,
    "h": 4.0,
    "supersedes": ["g1", "g2"],
}
REVIEW = {
    "kind": "review",
    "dataset": "coco",
    "image_key": IMAGE_KEY,
    "box_id": "ls-image-1",
    "is_deleted": False,
    "classes": ["person.n.01"],
    "box_ids": ["g3"],
    "drawn_box_ids": [],
}
V1_RELABEL = {
    "dataset": "wider_face",
    "split": "train",
    "file_name": "0--Parade/a.jpg",
    "box_id": "wider-box-1",
    "is_deleted": False,
    "label_name": "face",
    "x": 10.0,
    "y": 20.0,
    "w": 30.0,
    "h": 40.0,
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
def curated_lake(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> CvLakeResource:
    resource = CvLakeResource(
        root=lake.root,
        download_workers=lake.download_workers,
        request_timeout_seconds=lake.request_timeout_seconds,
        studio_export_url=EXPORT_URL,
    )
    materialize_inputs(lake=resource, sources=bronze_sources)
    return resource


def _build_curated(lake: CvLakeResource) -> dg.ExecuteInProcessResult:
    materialize_assets(
        lake=lake,
        assets=[
            *(build_studio_events_asset(group) for group in curated_defs.GROUPS),
            studio_export_events,
        ],
    )
    return run_assets(
        lake=lake,
        assets=[curated_defs.silver_curated, curated_defs.curated_events_are_valid],
    )


def _read_manifest(lake: CvLakeResource) -> CuratedManifest:
    return read_manifest(
        path=lake.paths.silver_dir("curated") / CURATED_MANIFEST,
        model=CuratedManifest,
    )


def _read_table(lake: CvLakeResource, name: str) -> list[dict]:
    manifest = _read_manifest(lake)
    table = pq.read_table(
        curated_table_file(
            build_dir=build_dir(
                layer_dir=lake.paths.silver_dir("curated"),
                build_id=manifest.build_id,
            ),
            name=name,
        )
    )
    (spec,) = [spec for spec in CURATED_TABLES if spec.name == name]
    assert table.schema.equals(spec.schema)
    return table.to_pylist()


def test_an_export_without_events_builds_empty_tables(
    curated_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    result = _build_curated(curated_lake)

    assert result.success
    for spec in CURATED_TABLES:
        assert _read_table(curated_lake, spec.name) == []
    manifest = _read_manifest(curated_lake)
    assert manifest.last_events == {}
    assert manifest.image_files_builds == {}
    assert set(manifest.event_builds) == {*curated_defs.GROUPS, "export_events"}
    (evaluation,) = result.get_asset_check_evaluations()
    assert evaluation.passed


def test_a_version_2_edit_and_review_land_in_the_tables(
    curated_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset="gold.coco", rows=[EDIT, REVIEW], schema_version=2)

    _build_curated(curated_lake)

    curated_id = derive_curated_box_id(
        chain_id=export_server.chain_id, studio_box_id="ls-1"
    )
    (box,) = _read_table(curated_lake, "boxes")
    assert (box["box_id"], box["dataset"], box["origin"]) == (
        curated_id,
        "curated",
        "curated",
    )
    assert box["studio_dataset"] == "coco"
    assert _read_table(curated_lake, "supersessions") == [
        {"image_key": IMAGE_KEY, "box_id": curated_id, "superseded_box_id": "g1"},
        {"image_key": IMAGE_KEY, "box_id": curated_id, "superseded_box_id": "g2"},
    ]
    assert _read_table(curated_lake, "coverage") == [
        {
            "dataset": "curated",
            "image_key": IMAGE_KEY,
            "class_name": "person.n.01",
            "status": "exhaustive",
        }
    ]
    assert _read_table(curated_lake, "confirmations") == [
        {"image_key": IMAGE_KEY, "box_id": "g3"}
    ]
    manifest = _read_manifest(curated_lake)
    assert manifest.last_events["coco"].chain_id == export_server.chain_id


def test_a_second_run_reuses_the_build(
    curated_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset="gold.coco", rows=[EDIT], schema_version=2)
    _build_curated(curated_lake)
    first = _read_manifest(curated_lake).build_id

    result = _build_curated(curated_lake)

    (materialization,) = [
        event
        for event in result.get_asset_materialization_events()
        if event.asset_key == curated_defs.CURATED_KEY
    ]
    assert materialization.materialization.metadata["is_reused"].value is True
    assert _read_manifest(curated_lake).build_id == first


def test_a_new_event_file_gives_a_new_build(
    curated_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(dataset="gold.coco", rows=[EDIT], schema_version=2)
    _build_curated(curated_lake)
    first = _read_manifest(curated_lake).build_id
    export_server.publish(dataset="gold.coco", rows=[REVIEW], schema_version=2)

    _build_curated(curated_lake)

    assert _read_manifest(curated_lake).build_id != first
    assert len(_read_table(curated_lake, "confirmations")) == 1


def test_a_version_1_file_finds_its_image_in_the_media_files(
    curated_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    materialize_assets(
        lake=curated_lake,
        assets=[build_image_files_asset(source) for source in IMAGE_SOURCES],
    )
    export_server.publish(
        dataset="gold.wider_face",
        rows=[V1_RELABEL, {**V1_RELABEL, "file_name": "gone.jpg"}],
    )

    result = _build_curated(curated_lake)

    (box,) = _read_table(curated_lake, "boxes")
    assert box["image_key"] == _find_sha256(
        lake=curated_lake, image_source="wider_face", suffix="0--Parade/a.jpg"
    )
    assert box["class_name"] == "face.n.01"
    (supersession,) = _read_table(curated_lake, "supersessions")
    assert supersession["superseded_box_id"] == "wider-box-1"
    assert set(_read_manifest(curated_lake).image_files_builds) == set(IMAGE_SOURCES)
    (evaluation,) = result.get_asset_check_evaluations()
    assert not evaluation.passed
    assert evaluation.metadata["skipped_events"].value == {"unknown_image": 1}


def _find_sha256(*, lake: CvLakeResource, image_source: str, suffix: str) -> str:
    layer_dir = lake.paths.media_dir("image_files") / image_source
    manifest = read_manifest(path=layer_dir / MEDIA_MANIFEST, model=MediaManifest)
    rows = pq.read_table(
        image_files_file(build_dir(layer_dir=layer_dir, build_id=manifest.build_id))
    ).to_pylist()
    (sha256,) = [row["sha256"] for row in rows if row["file_name"].endswith(suffix)]
    return sha256


def test_silver_curated_depends_on_every_group_and_the_classes() -> None:
    keys = curated_defs.silver_curated.dependency_keys
    for group in curated_defs.GROUPS:
        assert dg.AssetKey(["studio", f"{group}_events"]) in keys
    assert EXPORT_EVENTS_KEY in keys
    assert dg.AssetKey(["config", "classes"]) in keys


EXPORT_EDIT = {
    **EDIT,
    "dataset": "person_head_EXPORT",
    "box_id": "ls-export-1",
    "label_name": "person",
    "class_name": "person.n.01",
    "x": 50.0,
}


def test_an_edit_in_an_export_dataset_lands_in_the_tables(
    curated_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    export_server.publish(
        dataset="person_head_EXPORT", rows=[EXPORT_EDIT], schema_version=2
    )

    _build_curated(curated_lake)

    (box,) = _read_table(curated_lake, "boxes")
    assert box["box_id"] == derive_curated_box_id(
        chain_id=export_server.chain_id, studio_box_id="ls-export-1"
    )
    assert (box["studio_dataset"], box["source_class"], box["x"]) == (
        "person_head_EXPORT",
        "person",
        50.0,
    )
    manifest = _read_manifest(curated_lake)
    assert manifest.last_events["person_head_EXPORT"].chain_id == export_server.chain_id
    assert manifest.event_builds["export_events"] != "none"


def test_the_later_edit_in_the_log_wins_across_gold_and_export(
    curated_lake: CvLakeResource, export_server: FakeExportServer
) -> None:
    # Both edits supersede g1. The export edit comes first in the log, and the gold
    # edit later, although the gold group folds first by name.
    export_server.publish(
        dataset="person_head_EXPORT",
        rows=[{**EXPORT_EDIT, "log_sequence": 3}],
        schema_version=2,
    )
    export_server.publish(
        dataset="gold.coco", rows=[{**EDIT, "log_sequence": 5}], schema_version=2
    )

    _build_curated(curated_lake)

    (box,) = _read_table(curated_lake, "boxes")
    assert box["box_id"] == derive_curated_box_id(
        chain_id=export_server.chain_id, studio_box_id="ls-1"
    )
    assert {
        row["superseded_box_id"] for row in _read_table(curated_lake, "supersessions")
    } == {
        "g1",
        "g2",
    }
