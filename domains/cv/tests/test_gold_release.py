#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Freeze the val and test rows of the gold groups, and read them back by the API."""

from dataclasses import replace
from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from lakehouse_core.manifest_files import write_manifest
from lakehouse_cv.contract.manifests import RELEASE_MANIFEST, ReleaseManifest
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.gold_api.app import create_app
from lakehouse_cv.transforms.gold_merge_build import read_gold_group_manifest
from lakehouse_cv.transforms.gold_release import (
    IdenticalReleaseError,
    find_changed_release_files,
    list_release_numbers,
    read_release_manifest,
    write_eval_release,
)
from tests.gold_group_lake import (
    EXTRA_IMAGES,
    GROUP_IMAGES,
    GroupImage,
    build_fixture_group,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def gold_lake(lake: CvLakeResource) -> CvLakeResource:
    build_fixture_group(store=lake.store)
    return lake


def _release(lake: CvLakeResource) -> ReleaseManifest:
    """Release the gold build that the manifest names, as Dagster would pass it."""
    gold = read_gold_group_manifest(paths=lake.paths, group="coco")
    assert gold is not None
    return write_eval_release(
        store=lake.store,
        paths=lake.paths,
        gold_build_ids={"coco": gold.build_id},
        created_at=NOW,
    )


def _move_the_val_box(lake: CvLakeResource) -> None:
    """Move the box of the val image in silver, as a correction does, and rebuild."""
    duplicate = next(image for image in EXTRA_IMAGES if image.name == "duplicate")
    val = duplicate.copies[1]
    moved = replace(val, boxes=(replace(val.boxes[0], x=99.0),))
    images = [
        image
        if image.name != "duplicate"
        else GroupImage(name=image.name, copies=(image.copies[0], moved))
        for image in GROUP_IMAGES
    ]
    build_fixture_group(store=lake.store, images=images, silver_suffix="2")


def _read_val_x(client: TestClient, release: str) -> float:
    response = client.get(
        url="/v1/boxes", params={"group": "coco", "role": "val", "release": release}
    )
    assert response.status_code == 200, response.text
    (row,) = response.json()["rows"]
    return row["x"]


def test_a_release_holds_the_val_and_test_rows_and_no_train_row(
    gold_lake: CvLakeResource,
) -> None:
    manifest = _release(gold_lake)

    assert manifest.format_version == 2
    assert [group.group for group in manifest.groups] == ["coco"]
    assert sorted(pinned.path for pinned in manifest.files) == [
        "coco/boxes.parquet",
        "coco/coverage.parquet",
        "coco/images.parquet",
    ]
    release_dir = gold_lake.paths.gold_release_dir(1)
    images = pq.read_table(str(release_dir / "coco/images.parquet")).to_pylist()
    assert {row["role"] for row in images} == {"val"}
    boxes = pq.read_table(str(release_dir / "coco/boxes.parquet")).to_pylist()
    assert [row["box_id"] for row in boxes] == ["d-b"]
    assert manifest.rows_fingerprint is not None
    assert (release_dir / RELEASE_MANIFEST).exists()


def test_a_release_with_the_rows_of_the_last_one_is_refused(
    gold_lake: CvLakeResource,
) -> None:
    _release(gold_lake)

    with pytest.raises(expected_exception=IdenticalReleaseError):
        _release(gold_lake)

    assert list_release_numbers(gold_lake.paths) == [1]


def test_a_change_to_an_eval_row_gives_the_next_release(
    gold_lake: CvLakeResource,
) -> None:
    _release(gold_lake)
    _move_the_val_box(gold_lake)

    second = _release(gold_lake)

    assert second.release == 2
    assert (
        second.rows_fingerprint
        != read_release_manifest(paths=gold_lake.paths, release=1).rows_fingerprint
    )


def test_a_staging_directory_with_a_manifest_is_no_release(
    gold_lake: CvLakeResource,
) -> None:
    staging = gold_lake.paths.gold_release_dir(1).with_name(".0001.staging")
    staging.mkdir(parents=True)
    (staging / RELEASE_MANIFEST).write_text("{}")

    assert list_release_numbers(gold_lake.paths) == []


def test_a_release_file_that_changed_is_reported(gold_lake: CvLakeResource) -> None:
    _release(gold_lake)
    path = gold_lake.paths.gold_release_dir(1) / "coco/boxes.parquet"
    path.chmod(0o644)
    path.write_bytes(b"not the pinned bytes")

    assert find_changed_release_files(gold_lake.paths) == ["0001/coco/boxes.parquet"]


def test_the_api_serves_the_frozen_rows_of_a_release(gold_lake: CvLakeResource) -> None:
    client = TestClient(create_app(gold_lake.store))
    _release(gold_lake)
    _move_the_val_box(gold_lake)

    assert _read_val_x(client=client, release="1") == 100.0
    assert _read_val_x(client=client, release="draft") == 99.0

    _release(gold_lake)
    assert _read_val_x(client=client, release="1") == 100.0
    assert _read_val_x(client=client, release="2") == 99.0
    releases = client.get("/v1/releases").json()
    assert [release["release"] for release in releases] == [1, 2]
    assert client.get("/v1/releases/7").status_code == 404


def test_a_request_for_eval_rows_must_name_a_release(gold_lake: CvLakeResource) -> None:
    client = TestClient(create_app(gold_lake.store))

    assert client.get("/v1/boxes").status_code == 400
    assert client.get(url="/v1/boxes", params={"role": "val"}).status_code == 400
    assert client.get(url="/v1/boxes", params={"release": "7"}).status_code == 404
    assert client.get(url="/v1/boxes", params={"release": "newest"}).status_code == 422
    train = client.get(url="/v1/boxes", params={"role": "train"})
    assert train.status_code == 200


def test_a_release_joins_the_train_rows_of_the_current_gold(
    gold_lake: CvLakeResource,
) -> None:
    client = TestClient(create_app(gold_lake.store))
    _release(gold_lake)

    released = client.get(url="/v1/images", params={"release": "1"}).json()["rows"]
    draft = client.get(url="/v1/images", params={"release": "draft"}).json()["rows"]

    assert released == draft
    assert {row["role"] for row in released} == {"train", "val"}


def test_a_release_holds_no_vector(gold_lake: CvLakeResource) -> None:
    client = TestClient(create_app(gold_lake.store))
    _release(gold_lake)

    assert client.get(url="/v1/embeddings", params={"release": "1"}).status_code == 400


def test_a_release_before_the_gold_groups_is_gone(gold_lake: CvLakeResource) -> None:
    release_dir = gold_lake.paths.gold_release_dir(1)
    release_dir.mkdir(parents=True)
    write_manifest(
        path=release_dir / RELEASE_MANIFEST,
        manifest=ReleaseManifest(
            release=1,
            created_at=NOW,
            files=[],
            gold_build_id="old",
            gold_code_version="old",
        ),
    )
    client = TestClient(create_app(gold_lake.store))

    assert client.get(url="/v1/boxes", params={"release": "1"}).status_code == 410
    assert client.get("/v1/releases").json()[0]["format_version"] == 1
    assert client.get("/v1/releases/1").json()["format_version"] == 1
    # A later release is never equal to a release of the format 1.
    assert _release(gold_lake).release == 2
