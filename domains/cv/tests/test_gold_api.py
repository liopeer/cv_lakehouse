#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Query the gold groups over HTTP."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from lakehouse_core.manifest_files import write_manifest
from lakehouse_cv.contract.deployment_settings import StudioClassSettings
from lakehouse_cv.contract.gold_tables import GROUP_BOX_SCHEMA, gold_group_table_file
from lakehouse_cv.contract.manifests import (
    GOLD_MANIFEST,
    MEDIA_MANIFEST,
    MediaVectorsManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import (
    MEDIA_CROP_EMBEDDING_SCHEMA,
    MEDIA_IMAGE_EMBEDDING_SCHEMA,
    vectors_file,
)
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.gold_api.app import create_app
from lakehouse_cv.gold_api.arrow_responses import (
    ARROW_STREAM_MEDIA_TYPE,
    NEXT_AFTER_HEADER,
)
from lakehouse_cv.transforms.gold_merge_build import read_gold_group_manifest
from lakehouse_cv.transforms.settings_builds import SettingsFile, pin_settings
from tests.gold_group_lake import build_fixture_group, derive_fixture_key

ARROW = {"Accept": ARROW_STREAM_MEDIA_TYPE}
NUM_BOXES = 20


@pytest.fixture
def client(lake: CvLakeResource) -> TestClient:
    build_fixture_group(store=lake.store)
    return TestClient(create_app(lake.store))


def _rows(client: TestClient, path: str, **params: object) -> list[dict]:
    """Read one page of the gold that the curators work on."""
    response = client.get(url=path, params={"release": "draft", **params})
    assert response.status_code == 200, response.text
    return response.json()["rows"]


def _write_vectors(*, lake: CvLakeResource, name: str, table: pa.Table) -> None:
    layer_dir = lake.paths.media_dir(name)
    path = vectors_file(build_dir(layer_dir=layer_dir, build_id="v1"))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path))
    write_manifest(
        path=layer_dir / MEDIA_MANIFEST,
        manifest=MediaVectorsManifest(
            build_id="v1",
            code_version="test",
            embedding_model="mobileclip_s0",
            embedding_version="1/pillow-torchvision-1",
        ),
    )


def test_the_api_answers_503_before_gold_exists(lake: CvLakeResource) -> None:
    client = TestClient(create_app(lake.store))
    assert client.get("/v1/meta").status_code == 503
    assert client.get("/v1/images", params={"release": "draft"}).status_code == 503
    assert client.get("/v1/classes").json() == []


def test_meta_names_every_gold_group(client: TestClient) -> None:
    meta = client.get("/v1/meta").json()
    assert [group["group"] for group in meta["groups"]] == ["coco"]
    assert [item["dataset"] for item in meta["groups"][0]["inputs"]] == [
        "coco",
        "coco_wholebody",
        "lvis",
        "curated",
    ]
    assert meta["groups"][0]["last_event"] == {"chain_id": "chain", "log_sequence": 7}
    assert meta["embedding_model"] is None


def test_a_parameter_of_the_past_is_rejected(client: TestClient) -> None:
    for name in ("dataset", "split"):
        response = client.get("/v1/images", params={"release": "draft", name: "coco"})
        assert response.status_code == 422


def test_classes_are_the_classes_of_the_boxes(client: TestClient) -> None:
    names = [row["class_name"] for row in client.get("/v1/classes").json()]
    assert "baby.n.01" in names
    assert names == sorted(names)
    assert client.get("/v1/classes", params={"group": "wider_face"}).json() == []


def test_the_studio_classes_come_from_config_studio(
    client: TestClient, lake: CvLakeResource
) -> None:
    # Without config/studio, the targets of the classes: the fixture has none.
    assert client.get("/v1/studio_classes").json() == []
    pin_settings(
        layer_dir=lake.paths.config_dir("studio"),
        source=SettingsFile(
            path=Path("studio.yaml"),
            size=0,
            sha256="",
            settings=StudioClassSettings(classes=["person.n.01", "head.n.01"]),
        ),
        code_version="test",
    )
    assert client.get("/v1/studio_classes").json() == [
        {"class_name": "person.n.01", "display_name": "person.n.01"},
        {"class_name": "head.n.01", "display_name": "head.n.01"},
    ]


def test_boxes_collapse_to_the_nearest_given_class(client: TestClient) -> None:
    rows = _rows(
        client=client, path="/v1/boxes", collapse_to=["person.n.01"], limit=1000
    )
    # A baby is a person. A car, a truck, a face and a head have no person above them.
    assert {row["class_name"] for row in rows} == {"person.n.01"}
    every = {row["box_id"]: row["class_name"] for row in _rows(client, "/v1/boxes")}
    assert {row["box_id"] for row in rows} == {
        box_id
        for box_id, class_name in every.items()
        if class_name in ("person.n.01", "baby.n.01")
    }


def test_boxes_filter_by_group_source_class_and_licence(client: TestClient) -> None:
    assert len(_rows(client=client, path="/v1/boxes")) == NUM_BOXES
    assert _rows(client=client, path="/v1/boxes", group="wider_face") == []
    assert len(_rows(client=client, path="/v1/boxes", group="coco")) == NUM_BOXES
    faces = _rows(client=client, path="/v1/boxes", class_name="face.n.01")
    assert {row["class_name"] for row in faces} == {"face.n.01"}
    assert _rows(client=client, path="/v1/boxes", commercial_use=True) == []
    # Only coco holds the image `single`.
    single = derive_fixture_key("single")
    only_wholebody = _rows(client=client, path="/v1/images", source="coco_wholebody")
    assert single not in {row["image_key"] for row in only_wholebody}
    assert single in {row["image_key"] for row in _rows(client, "/v1/images")}


def test_a_box_role_filter_follows_its_image(client: TestClient) -> None:
    val = _rows(client=client, path="/v1/boxes", role="val")
    assert [row["box_id"] for row in val] == ["d-b"]
    train = _rows(client=client, path="/v1/boxes", role="train")
    assert len(train) == NUM_BOXES - 1


def test_a_box_takes_the_role_of_its_image_in_its_own_group(
    client: TestClient, lake: CvLakeResource
) -> None:
    # A second group holds the same bytes, each image as train.
    manifest = read_gold_group_manifest(paths=lake.paths, group="coco")
    assert manifest is not None
    source_dir = lake.paths.gold_group_build_dir(
        group="coco", build_id=manifest.build_id
    )
    target_dir = lake.paths.gold_group_build_dir(
        group="pp4av", build_id=manifest.build_id
    )
    target_dir.mkdir(parents=True)
    images = pq.read_table(
        str(gold_group_table_file(build_dir=source_dir, table="images"))
    )
    images = images.set_column(
        images.schema.get_field_index("role"),
        "role",
        pa.array(["train"] * images.num_rows),
    )
    pq.write_table(
        images, str(gold_group_table_file(build_dir=target_dir, table="images"))
    )
    boxes = pq.read_table(
        str(gold_group_table_file(build_dir=source_dir, table="boxes"))
    )
    boxes = boxes.set_column(
        boxes.schema.get_field_index("box_id"),
        "box_id",
        pa.array([f"copy-{box_id}" for box_id in boxes["box_id"].to_pylist()]),
    )
    pq.write_table(
        boxes, str(gold_group_table_file(build_dir=target_dir, table="boxes"))
    )
    write_manifest(
        path=lake.paths.gold_group_dir("pp4av") / GOLD_MANIFEST,
        manifest=manifest.model_copy(update={"group": "pp4av"}),
    )

    val = _rows(client=client, path="/v1/boxes", role="val")
    assert [row["box_id"] for row in val] == ["d-b"]
    train = _rows(client=client, path="/v1/boxes", role="train", group="pp4av")
    assert len(train) == NUM_BOXES


def test_paging_returns_every_box_once(client: TestClient) -> None:
    seen: list[str] = []
    after: str | None = None
    while True:
        params: dict[str, object] = {"release": "draft", "limit": 5}
        if after is not None:
            params["after"] = after
        body = client.get(url="/v1/boxes", params=params).json()
        seen.extend(row["box_id"] for row in body["rows"])
        after = body["next_after"]
        if after is None:
            break
    assert len(seen) == len(set(seen)) == NUM_BOXES
    assert seen == sorted(seen)


def test_boxes_come_as_an_arrow_stream_on_request(client: TestClient) -> None:
    response = client.get(
        url="/v1/boxes", params={"release": "draft", "limit": 4}, headers=ARROW
    )
    assert response.headers["content-type"] == ARROW_STREAM_MEDIA_TYPE
    table = pa.ipc.open_stream(response.content).read_all()
    assert table.schema == GROUP_BOX_SCHEMA
    assert table.num_rows == 4
    assert response.headers[NEXT_AFTER_HEADER] == table.column("box_id")[-1].as_py()


def test_vectors_need_the_media_assets(client: TestClient) -> None:
    assert _rows(client=client, path="/v1/embeddings") == []
    assert _rows(client=client, path="/v1/crop_embeddings") == []


def test_vectors_join_the_media_vectors_by_sha256(
    client: TestClient, lake: CvLakeResource
) -> None:
    single = derive_fixture_key("single")
    _write_vectors(
        lake=lake,
        name="image_embeddings",
        table=pa.Table.from_pylist(
            mapping=[
                {
                    "sha256": single,
                    "embedding_model": "mobileclip_s0",
                    "embedding_version": "1",
                    "embedding": [0.5, 0.5],
                }
            ],
            schema=MEDIA_IMAGE_EMBEDDING_SCHEMA,
        ),
    )
    # The box s-c is 100 by 100 px at x 100, so its crop is (100, 0, 100, 100). The
    # crop of another box is one pixel off, so that box gets no vector.
    _write_vectors(
        lake=lake,
        name="crop_embeddings",
        table=pa.Table.from_pylist(
            mapping=[
                {
                    "sha256": single,
                    "crop_x": x,
                    "crop_y": 0,
                    "crop_width": 100,
                    "crop_height": 100,
                    "embedding_model": "mobileclip_s0",
                    "embedding_version": "1",
                    "embedding": [1.0, 0.0],
                }
                for x in (100, 101)
            ],
            schema=MEDIA_CROP_EMBEDDING_SCHEMA,
        ),
    )

    images = _rows(client=client, path="/v1/embeddings")
    assert images == [{"image_key": single, "embedding": [0.5, 0.5]}]
    crops = _rows(client=client, path="/v1/crop_embeddings")
    assert crops == [{"box_id": "s-c", "embedding": [1.0, 0.0]}]
    assert client.get("/v1/meta").json()["embedding_model"] == "mobileclip_s0"


def test_shards_split_the_images_by_the_image_key(client: TestClient) -> None:
    every_key = {row["image_key"] for row in _rows(client=client, path="/v1/images")}
    seen: set[str] = set()
    for shard in range(4):
        keys = {
            row["image_key"]
            for row in _rows(
                client=client, path="/v1/images", shard=shard, num_shards=4
            )
        }
        # The rule is part of the API. A change of it moves images between shards.
        assert all(int(key[:8], 16) % 4 == shard for key in keys)
        assert not keys & seen
        seen |= keys
    assert seen == every_key


def test_a_box_comes_in_the_shard_of_its_image(client: TestClient) -> None:
    box_image = {
        row["box_id"]: row["image_key"]
        for row in _rows(client=client, path="/v1/boxes")
    }
    seen: set[str] = set()
    for shard in range(3):
        keys = {
            row["image_key"]
            for row in _rows(
                client=client, path="/v1/images", shard=shard, num_shards=3
            )
        }
        box_ids = {
            row["box_id"]
            for row in _rows(client=client, path="/v1/boxes", shard=shard, num_shards=3)
        }
        assert all(box_image[box_id] in keys for box_id in box_ids)
        seen |= box_ids
    assert seen == set(box_image)


@pytest.mark.parametrize(
    argnames="params",
    argvalues=[{"shard": 0}, {"num_shards": 2}, {"shard": 4, "num_shards": 4}],
)
def test_an_incomplete_shard_is_rejected(client: TestClient, params: dict) -> None:
    for path in ("/v1/images", "/v1/images/count"):
        response = client.get(path, params={"release": "draft", **params})
        assert response.status_code == 422


@pytest.mark.parametrize(
    argnames="params",
    argvalues=[{}, {"role": "val"}, {"source": "lvis"}, {"shard": 1, "num_shards": 2}],
)
def test_the_count_equals_the_rows(client: TestClient, params: dict) -> None:
    count = client.get(
        "/v1/images/count", params={"release": "draft", **params}
    ).json()["count"]
    assert count == len(_rows(client=client, path="/v1/images", **params))


def test_a_count_of_eval_rows_names_a_release(client: TestClient) -> None:
    assert client.get("/v1/images/count").status_code == 400
    response = client.get("/v1/images/count", params={"role": "train"})
    assert response.status_code == 200


def _read_work_queue(
    *, client: TestClient, params: dict[str, object] | None = None
) -> list[dict]:
    rows: list[dict] = []
    after: str | None = None
    while True:
        page_params = {"group": "coco", **(params or {})}
        if after is not None:
            page_params["after"] = after
        response = client.get(url="/v1/work_queue", params=page_params)
        assert response.status_code == 200, response.text
        body = response.json()
        rows.extend(body["rows"])
        after = body["next_after"]
        if after is None:
            return rows


def test_paging_returns_the_work_queue_in_its_order(client: TestClient) -> None:
    whole = _read_work_queue(client=client)
    paged = _read_work_queue(client=client, params={"limit": 2})

    assert paged == whole
    assert [row["priority"] for row in whole] == list(range(1, len(whole) + 1))


def test_the_work_queue_filters_by_check(client: TestClient) -> None:
    rows = _read_work_queue(
        client=client, params={"check": ["contested", "duplicate_file"]}
    )

    keys = {row["image_key"] for row in rows}
    assert all({"contested", "duplicate_file"} & set(row["checks"]) for row in rows)
    assert derive_fixture_key("duplicate") in keys
    assert derive_fixture_key("parts") not in keys


def test_the_work_queue_needs_a_known_group(client: TestClient) -> None:
    assert client.get(url="/v1/work_queue").status_code == 422
    unknown = client.get(url="/v1/work_queue", params={"group": "nope"})
    assert unknown.status_code == 404
    bad_check = client.get(url="/v1/work_queue", params={"group": "coco", "check": "x"})
    assert bad_check.status_code == 422


def test_an_old_gold_build_has_no_work_queue(
    client: TestClient, lake: CvLakeResource
) -> None:
    manifest = read_gold_group_manifest(paths=lake.paths, group="coco")
    assert manifest is not None
    gold_group_table_file(
        build_dir=lake.paths.gold_group_build_dir(
            group="coco", build_id=manifest.build_id
        ),
        table="work_queue",
    ).unlink()

    response = client.get(url="/v1/work_queue", params={"group": "coco"})

    assert response.status_code == 409
