#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Serve one silver set for a read-only view in LightlyStudio."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.gold_api.app import create_app
from lakehouse_cv.gold_api.arrow_responses import ARROW_STREAM_MEDIA_TYPE
from lakehouse_cv.gold_api.silver_queries import (
    ServedSilverSet,
    SilverViewCache,
    find_served_silver_set,
)
from lakehouse_cv.settings import CvLakePaths
from tests.gold_group_lake import (
    GROUP_IMAGES,
    IMAGE_ROOTS,
    build_fixture_group,
    derive_fixture_key,
)


@pytest.fixture
def client(lake: CvLakeResource, tmp_path: Path) -> TestClient:
    build_fixture_group(store=lake.store)
    return TestClient(create_app(store=lake.store, silver_cache_dir=tmp_path / "views"))


def _rows(client: TestClient, path: str, **params: object) -> list[dict]:
    response = client.get(url=path, params=params)
    assert response.status_code == 200, response.text
    return response.json()["rows"]


def _copies(dataset: str) -> list:
    return [
        copy
        for image in GROUP_IMAGES
        for copy in image.copies
        if copy.dataset == dataset
    ]


def test_meta_lists_every_silver_set_with_image_files(client: TestClient) -> None:
    sets = client.get("/v1/meta").json()["silver_sets"]
    assert [(item["dataset"], item["group"]) for item in sets] == [
        ("coco", "coco"),
        ("coco_wholebody", "coco"),
        ("lvis", "coco"),
    ]
    assert client.get("/v1/silver").json() == sets


def test_a_set_without_silver_is_not_found(client: TestClient) -> None:
    assert client.get("/v1/silver/wider_face/images").status_code == 404


def test_the_images_carry_their_image_key_and_path(client: TestClient) -> None:
    rows = _rows(client, "/v1/silver/lvis/images")
    names = {
        image.name
        for image in GROUP_IMAGES
        if any(copy.dataset == "lvis" for copy in image.copies)
    }
    assert [row["image_key"] for row in rows] == sorted(
        derive_fixture_key(name) for name in names
    )
    row = rows[0]
    assert row["dataset"] == "lvis"
    assert row["role"] == "train"
    assert row["image_path"].endswith(f"{IMAGE_ROOTS['coco']}/{row['file_name']}")


def test_the_same_bytes_twice_keep_the_copy_of_the_strictest_role(
    client: TestClient,
) -> None:
    rows = _rows(client, "/v1/silver/coco/images")
    (duplicate,) = [
        row for row in rows if row["image_key"] == derive_fixture_key("duplicate")
    ]
    assert (duplicate["split"], duplicate["role"]) == ("val", "val")
    box_ids = {row["box_id"] for row in _rows(client, "/v1/silver/coco/boxes")}
    assert "d-b" in box_ids
    assert "d-a" not in box_ids


def test_the_boxes_page_by_box_id_and_merge_nothing(client: TestClient) -> None:
    expected = sorted(box.box_id for copy in _copies("lvis") for box in copy.boxes)
    first = client.get("/v1/silver/lvis/boxes", params={"limit": 2}).json()
    rest = _rows(client, "/v1/silver/lvis/boxes", after=first["next_after"])
    rows = first["rows"] + rest
    assert [row["box_id"] for row in rows] == expected
    assert all(row["members"] == [] for row in rows)
    assert all(row["origin"] == "source" for row in rows)


def test_shards_split_the_silver_images(client: TestClient) -> None:
    whole = client.get("/v1/silver/coco/images/count").json()["count"]
    parts = [
        client.get(
            "/v1/silver/coco/images/count", params={"shard": shard, "num_shards": 2}
        ).json()["count"]
        for shard in range(2)
    ]
    assert sum(parts) == whole
    shard_rows = _rows(client, "/v1/silver/coco/images", shard=0, num_shards=2)
    assert len(shard_rows) == parts[0]


def test_the_classes_are_those_of_the_set(client: TestClient) -> None:
    classes = [
        row["class_name"] for row in client.get("/v1/silver/lvis/classes").json()
    ]
    assert classes == sorted(
        {box.class_name for copy in _copies("lvis") for box in copy.boxes}
    )


def test_a_page_comes_as_an_arrow_stream_on_request(client: TestClient) -> None:
    response = client.get(
        "/v1/silver/coco/boxes", headers={"Accept": ARROW_STREAM_MEDIA_TYPE}
    )
    table = pa.ipc.open_stream(response.content).read_all()
    assert "members" in table.schema.names
    assert table.num_rows > 0


def test_a_new_view_removes_the_view_of_an_older_build(
    lake: CvLakeResource, tmp_path: Path
) -> None:
    build_fixture_group(store=lake.store)
    stale = tmp_path / "views" / "coco-0000000000000000"
    stale.mkdir(parents=True)
    client = TestClient(
        create_app(store=lake.store, silver_cache_dir=tmp_path / "views")
    )
    assert client.get("/v1/silver/coco/images/count").status_code == 200
    assert not stale.exists()
    assert [path.name.split("-")[0] for path in (tmp_path / "views").iterdir()] == [
        "coco"
    ]


def test_parallel_requests_join_a_view_once(
    lake: CvLakeResource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_fixture_group(store=lake.store)
    cache = SilverViewCache(store=lake.store, cache_dir=tmp_path / "views")
    write_view = cache._write_view
    calls = []

    def count_write_view(*, served: ServedSilverSet, target_dir: Path) -> None:
        calls.append(served)
        write_view(served=served, target_dir=target_dir)

    monkeypatch.setattr(cache, "_write_view", count_write_view)
    served = find_served_silver_set(paths=CvLakePaths(lake.store.root), name="coco")
    assert served is not None
    with ThreadPoolExecutor(max_workers=4) as executor:
        located = list(executor.map(cache.locate, [served] * 4))
    assert len(calls) == 1
    assert len(set(located)) == 1
