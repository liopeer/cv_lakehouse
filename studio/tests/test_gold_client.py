#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
import logging

import httpx
import pyarrow as pa
import pytest

from cv_lakehouse_studio.gold_client import (
    ARROW_STREAM_MEDIA_TYPE,
    NEXT_AFTER_HEADER,
    EventMarker,
    ExportSlice,
    GoldMeta,
    GoldSlice,
    HttpGoldClient,
    SilverSlice,
)


def _serialize(ids: list[str]) -> bytes:
    table = pa.table({"box_id": ids})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink=sink, schema=table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def test_iter_pages_follows_the_cursor_to_the_last_page() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "after" not in request.url.params:
            return httpx.Response(
                status_code=200,
                content=_serialize(["a", "b"]),
                headers={NEXT_AFTER_HEADER: "b"},
            )
        return httpx.Response(status_code=200, content=_serialize(["c"]))

    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(respond),
    )
    pages = list(client.iter_pages(table="boxes", view_slice=GoldSlice(group="faces")))

    assert [page.column("box_id").to_pylist() for page in pages] == [["a", "b"], ["c"]]
    assert [request.url.params.get("after") for request in requests] == [None, "b"]
    assert all(
        request.headers["Accept"] == ARROW_STREAM_MEDIA_TYPE
        and request.url.params["group"] == "faces"
        and request.url.params["release"] == "draft"
        and "collapse_to" not in request.url.params
        for request in requests
    )


def test_read_meta_and_class_names_parse_the_api_answers() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/classes":
            assert request.url.params.get_list("group") == ["coco"]
            return httpx.Response(
                status_code=200,
                json=[{"class_name": "person.n.01", "display_name": "person"}],
            )
        return httpx.Response(
            status_code=200,
            json={
                "groups": [
                    {
                        "build_id": "b1",
                        "built_at": "2026-01-01T00:00:00Z",
                        "code_version": "abc",
                        "group": "coco",
                        "inputs": [],
                        "trust_build_id": "t",
                        "classes_build_id": "c",
                        "coverage_rules_build_id": "r",
                        "image_files_build_ids": {"coco": "f"},
                    }
                ],
                "embedding_model": "mobileclip_s0",
                "embedding_version": "1",
            },
        )

    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(respond),
    )
    assert client.read_group_class_names("coco") == ["person.n.01"]
    meta = client.read_meta()
    assert [(group.group, group.build_id) for group in meta.groups] == [("coco", "b1")]
    assert meta.groups[0].last_event is None
    assert meta.embedding_model == "mobileclip_s0"


def test_a_slice_reaches_the_api_as_parameters() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/images/count":
            return httpx.Response(status_code=200, json={"count": 7})
        return httpx.Response(status_code=200, content=_serialize(["a"]))

    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(respond),
    )
    gold_slice = GoldSlice(group="faces", shard=1, num_shards=4)
    assert client.count_images(GoldSlice(group="faces")) == 7
    list(client.iter_pages(table="images", view_slice=gold_slice))

    assert dict(requests[0].url.params) == {"group": "faces", "release": "draft"}
    assert {
        key: requests[1].url.params[key] for key in ("group", "shard", "num_shards")
    } == {"group": "faces", "shard": "1", "num_shards": "4"}


def test_a_page_of_embeddings_holds_fewer_rows() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status_code=200, content=_serialize(["a"]))

    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(respond),
    )
    for table in ("boxes", "embeddings", "crop_embeddings"):
        list(client.iter_pages(table=table, view_slice=GoldSlice(group="faces")))

    assert [request.url.params["limit"] for request in requests] == ["10", "2", "2"]


def test_a_silver_slice_reaches_the_silver_endpoints_without_a_release() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/count"):
            return httpx.Response(status_code=200, json={"count": 3})
        if request.url.path.endswith("/classes"):
            return httpx.Response(
                status_code=200,
                json=[{"class_name": "face.n.01", "display_name": "face"}],
            )
        return httpx.Response(status_code=200, content=_serialize(["a"]))

    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(respond),
    )
    silver_slice = SilverSlice(dataset="lvis", shard=0, num_shards=2)
    assert client.count_images(silver_slice) == 3
    list(client.iter_pages(table="boxes", view_slice=silver_slice))
    assert client.read_silver_class_names("lvis") == ["face.n.01"]

    assert [request.url.path for request in requests] == [
        "/v1/silver/lvis/images/count",
        "/v1/silver/lvis/boxes",
        "/v1/silver/lvis/classes",
    ]
    assert dict(requests[0].url.params) == {"shard": "0", "num_shards": "2"}
    assert "release" not in requests[1].url.params


def test_an_export_slice_reaches_the_export_endpoints_without_a_release() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/count"):
            return httpx.Response(status_code=200, json={"count": 3})
        return httpx.Response(status_code=200, content=_serialize(["a"]))

    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(respond),
    )
    export_slice = ExportSlice(spec="person_head", shard=1, num_shards=2)
    assert client.count_images(export_slice) == 3
    list(client.iter_pages(table="boxes", view_slice=export_slice))

    assert [request.url.path for request in requests] == [
        "/v1/exports/person_head/images/count",
        "/v1/exports/person_head/boxes",
    ]
    assert dict(requests[0].url.params) == {"shard": "1", "num_shards": "2"}
    assert "release" not in requests[1].url.params


def test_read_work_queue_pages_one_shard_without_a_release() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "after" not in request.url.params:
            return httpx.Response(
                status_code=200,
                content=_serialize(["a", "b"]),
                headers={NEXT_AFTER_HEADER: "2"},
            )
        return httpx.Response(status_code=200, content=_serialize(["c"]))

    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(respond),
    )
    queue = client.read_work_queue(GoldSlice(group="faces", shard=1, num_shards=4))

    assert queue is not None
    assert queue.column("box_id").to_pylist() == ["a", "b", "c"]
    assert [request.url.path for request in requests] == ["/v1/work_queue"] * 2
    assert dict(requests[0].url.params) == {
        "group": "faces",
        "shard": "1",
        "num_shards": "4",
        "limit": "10",
    }
    assert requests[1].url.params["after"] == "2"


def test_a_gold_build_before_the_work_queue_gives_none() -> None:
    client = HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status_code=409, json={"detail": "old"})
        ),
    )

    assert client.read_work_queue(GoldSlice(group="faces")) is None


def _make_client_answering(status_code: int) -> HttpGoldClient:
    return HttpGoldClient(
        base_url="http://gold",
        timeout_seconds=1.0,
        rows_per_page=10,
        embedding_rows_per_page=2,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status_code=status_code, json={})
        ),
    )


@pytest.mark.parametrize("status_code", [404, 422])
def test_a_gold_api_before_the_sharded_work_queue_gives_none_with_a_warning(
    status_code: int, caplog: pytest.LogCaptureFixture
) -> None:
    client = _make_client_answering(status_code)

    with caplog.at_level(logging.WARNING):
        queue = client.read_work_queue(GoldSlice(group="faces", shard=0, num_shards=2))

    assert queue is None
    assert f"/v1/work_queue answered {status_code}" in caplog.text


def test_a_failing_work_queue_raises() -> None:
    client = _make_client_answering(500)

    with pytest.raises(httpx.HTTPStatusError):
        client.read_work_queue(GoldSlice(group="faces"))


def test_meta_parses_the_studio_exports() -> None:
    meta = GoldMeta.model_validate(
        {
            "groups": [],
            "exports": [
                {
                    "spec": "person_head",
                    "dataset": "person_head_EXPORT",
                    "build_id": "e1",
                    "fingerprint": "f",
                    "last_event": {"chain_id": "c", "log_sequence": 4},
                    "classes": [{"label": "head", "class_name": "head.n.01"}],
                }
            ],
        }
    )
    (export,) = meta.exports
    assert export.last_event == EventMarker(chain_id="c", log_sequence=4)
    assert [(item.label, item.class_name) for item in export.classes] == [
        ("head", "head.n.01")
    ]
    # A gold API before the export views lists none.
    assert GoldMeta.model_validate({"groups": []}).exports == []
