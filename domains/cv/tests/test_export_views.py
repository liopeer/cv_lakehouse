#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Serve the latest export build of a studio spec over HTTP. See ADR 0029."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import write_manifest
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.contract.manifests import (
    BUILD_MANIFEST,
    EXPORT_MANIFEST,
    CuratedManifest,
    EventMarker,
    GoldGroupManifest,
    GoldInput,
    build_dir,
)
from lakehouse_cv.gold_api.app import create_app
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.export_build import (
    ExportBuild,
    build_export,
    find_held_studio_event,
    find_studio_class_problems,
)
from tests.export_fixture import build_export_tree
from tests.export_lake import SMALL_PERSON_HEAD, write_export_lake

STUDIO_PERSON_HEAD = SMALL_PERSON_HEAD.model_copy(update={"studio": True})


@pytest.fixture
def store(tmp_path: Path) -> LakeStore:
    return LakeStore(root=str(tmp_path / "lake"), storage_options={})


def _build(*, store: LakeStore, spec: ExportSpec) -> ExportBuild:
    return build_export(
        store=store,
        paths=CvLakePaths(store.root),
        spec=spec,
        inputs=write_export_lake(root=store.root, spec=spec),
        code_version="test",
        built_at=datetime(2026, 12, 19, tzinfo=UTC),
    )


def _client(*, store: LakeStore, tmp_path: Path) -> TestClient:
    return TestClient(create_app(store, silver_cache_dir=tmp_path / "cache"))


def _rows(client: TestClient, path: str, **params: object) -> list[dict]:
    response = client.get(url=path, params={"limit": 3, **params})
    assert response.status_code == 200, response.text
    rows = response.json()["rows"]
    after = response.json()["next_after"]
    while after is not None:
        response = client.get(url=path, params={"limit": 3, "after": after, **params})
        rows += response.json()["rows"]
        after = response.json()["next_after"]
    return rows


def test_meta_lists_a_studio_export_with_its_root_synsets(
    store: LakeStore, tmp_path: Path
) -> None:
    build = _build(store=store, spec=STUDIO_PERSON_HEAD)
    meta = _client(store=store, tmp_path=tmp_path).get("/v1/meta").json()
    assert meta["exports"] == [
        {
            "spec": "person_head",
            "dataset": "person_head_EXPORT",
            "build_id": build.manifest.build_id,
            "fingerprint": build.manifest.fingerprint,
            "last_event": None,
            "classes": [
                {"label": "head", "class_name": "head.n.01", "synsets": ["head.n.01"]},
                {
                    "label": "person",
                    "class_name": "person.n.01",
                    "synsets": ["person.n.01"],
                },
            ],
        }
    ]


def test_an_export_without_studio_is_not_served(
    store: LakeStore, tmp_path: Path
) -> None:
    _build(store=store, spec=SMALL_PERSON_HEAD)
    client = _client(store=store, tmp_path=tmp_path)
    assert client.get("/v1/meta").json()["exports"] == []
    assert client.get("/v1/exports/person_head/images").status_code == 404
    assert client.get("/v1/exports/person_head/classes").status_code == 404


def test_the_view_holds_every_image_and_box_of_the_build(
    store: LakeStore, tmp_path: Path
) -> None:
    build = _build(store=store, spec=STUDIO_PERSON_HEAD)
    client = _client(store=store, tmp_path=tmp_path)
    images = _rows(client, "/v1/exports/person_head/images")
    boxes = _rows(client, "/v1/exports/person_head/boxes")

    counts = build.manifest.splits
    assert len(images) == sum(split.images for split in counts.values())
    assert len(boxes) == sum(
        sum(split.boxes_by_target.values()) for split in counts.values()
    )
    roles = {image["role"] for image in images}
    assert roles == {split.value for split in counts}
    assert all(image["image_path"].startswith("bronze/") for image in images)
    assert {box["class_name"] for box in boxes} == {"head", "person"}
    image_keys = {image["image_key"] for image in images}
    assert {box["image_key"] for box in boxes} <= image_keys
    for box in boxes:
        assert box["box_id"] in {member["gold_box_id"] for member in box["members"]}
    assert client.get("/v1/exports/person_head/images/count").json() == {
        "count": len(images)
    }


def test_a_box_comes_in_the_shard_of_its_image(
    store: LakeStore, tmp_path: Path
) -> None:
    _build(store=store, spec=STUDIO_PERSON_HEAD)
    client = _client(store=store, tmp_path=tmp_path)
    total = client.get("/v1/exports/person_head/images/count").json()["count"]
    counted = 0
    for shard in range(2):
        params = {"shard": shard, "num_shards": 2}
        images = _rows(client, "/v1/exports/person_head/images", **params)
        boxes = _rows(client, "/v1/exports/person_head/boxes", **params)
        assert {box["image_key"] for box in boxes} <= {
            image["image_key"] for image in images
        }
        counted += client.get(
            "/v1/exports/person_head/images/count", params=params
        ).json()["count"]
    assert counted == total


def test_a_new_build_replaces_the_view_of_the_older_build(
    store: LakeStore, tmp_path: Path
) -> None:
    first = _build(store=store, spec=STUDIO_PERSON_HEAD)
    client = _client(store=store, tmp_path=tmp_path)
    assert client.get("/v1/exports/person_head/images/count").status_code == 200
    second = _build(store=store, spec=STUDIO_PERSON_HEAD.model_copy(update={"seed": 8}))
    assert second.manifest.build_id != first.manifest.build_id
    images = _rows(client, "/v1/exports/person_head/images")
    assert len(images) == sum(split.images for split in second.manifest.splits.values())
    assert [path.name for path in (tmp_path / "cache" / "exports").iterdir()] == [
        f"person_head-{second.manifest.build_id}"
    ]


def test_an_export_manifest_without_a_held_event_is_served(
    store: LakeStore, tmp_path: Path
) -> None:
    build = _build(store=store, spec=STUDIO_PERSON_HEAD)
    paths = CvLakePaths(store.root)
    for manifest_path in (
        paths.exports_dir("person_head") / EXPORT_MANIFEST,
        paths.export_build_dir(spec="person_head", build_id=build.manifest.build_id)
        / BUILD_MANIFEST,
    ):
        document = json.loads(manifest_path.read_text())
        del document["last_event"]
        manifest_path.write_text(json.dumps(document))
    exports = _client(store=store, tmp_path=tmp_path).get("/v1/exports").json()
    assert [(export["build_id"], export["last_event"]) for export in exports] == [
        (build.manifest.build_id, None)
    ]


def test_the_classes_map_each_label_to_its_root_synset(
    store: LakeStore, tmp_path: Path
) -> None:
    _build(store=store, spec=STUDIO_PERSON_HEAD)
    response = _client(store=store, tmp_path=tmp_path).get(
        "/v1/exports/person_head/classes"
    )
    assert response.json() == [
        {"label": "head", "class_name": "head.n.01", "synsets": ["head.n.01"]},
        {"label": "person", "class_name": "person.n.01", "synsets": ["person.n.01"]},
    ]


def test_a_studio_target_takes_only_descendants_of_its_root(store: LakeStore) -> None:
    spec = STUDIO_PERSON_HEAD.model_copy(
        update={
            "classes": {"person": ["person.n.01"], "head": ["head.n.01", "face.n.01"]}
        }
    )
    with pytest.raises(ValueError, match="face.n.01, which is no is_a descendant"):
        _build(store=store, spec=spec)


def test_a_descendant_beside_the_root_is_allowed() -> None:
    spec = STUDIO_PERSON_HEAD.model_copy(
        update={
            "classes": {
                "person": ["person.n.01", "man.n.01"],
                "head": ["head.n.01", "face.n.01"],
            }
        }
    )
    assert find_studio_class_problems(spec=spec, tree=build_export_tree()) == [
        "The target head of the studio export person_head names face.n.01, which is "
        "no is_a descendant of its first synset head.n.01."
    ]


def _gold_reading_curated(build_id: str | None) -> GoldGroupManifest:
    inputs = [
        GoldInput(
            dataset="coco",
            silver_build_id="coco1",
            silver_code_version="test",
            license="CC BY 4.0",
            commercial_use=True,
        )
    ]
    if build_id is not None:
        inputs.append(
            GoldInput(
                dataset="curated",
                silver_build_id=build_id,
                silver_code_version="test",
                license="curated",
                commercial_use=True,
            )
        )
    return GoldGroupManifest(
        build_id=f"gold-{build_id}",
        built_at=datetime(2026, 12, 1, tzinfo=UTC),
        code_version="test",
        group="coco",
        inputs=inputs,
        trust_build_id="trust1",
        classes_build_id="classes1",
        coverage_rules_build_id="rules1",
        image_files_build_ids={},
    )


def _write_curated(*, paths: CvLakePaths, build_id: str, sequence: int | None) -> None:
    write_manifest(
        path=build_dir(layer_dir=paths.silver_dir("curated"), build_id=build_id)
        / BUILD_MANIFEST,
        manifest=CuratedManifest(
            build_id=build_id,
            code_version="test",
            classes_build_id="classes1",
            event_builds={},
            last_events={}
            if sequence is None
            else {
                "person_head_EXPORT": EventMarker(
                    chain_id="chain", log_sequence=sequence
                )
            },
        ),
    )


def test_the_held_event_is_the_earliest_of_every_gold_build(store: LakeStore) -> None:
    paths = CvLakePaths(store.root)
    _write_curated(paths=paths, build_id="c1", sequence=7)
    _write_curated(paths=paths, build_id="c2", sequence=4)
    _write_curated(paths=paths, build_id="c3", sequence=None)

    def find(*build_ids: str | None) -> EventMarker | None:
        return find_held_studio_event(
            paths=paths,
            golds=[_gold_reading_curated(build_id) for build_id in build_ids],
            studio_dataset="person_head_EXPORT",
        )

    assert find("c1", "c2") == EventMarker(chain_id="chain", log_sequence=4)
    assert find("c1") == EventMarker(chain_id="chain", log_sequence=7)
    # A build that merged no event of the dataset, or no curated set, holds none.
    assert find("c1", "c3") is None
    assert find("c1", None) is None
    # A curated build that a later run removed holds none.
    assert find("c1", "gone") is None
