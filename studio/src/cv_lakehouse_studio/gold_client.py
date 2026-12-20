#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Read gold over the HTTP API of the lakehouse.

This package shares no code with `cv_lakehouse`. It reads what the API serves, as any
consumer does, so the two images release independently.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Protocol

import httpx
import pyarrow as pa
from pydantic import BaseModel, ConfigDict

ARROW_STREAM_MEDIA_TYPE = "application/vnd.apache.arrow.stream"
NEXT_AFTER_HEADER = "X-Next-After"
EMBEDDING_TABLES = frozenset({"embeddings", "crop_embeddings"})
# A gold API before the shards of `/v1/work_queue` rejects `shard`, or has no queue.
_STATUSES_OF_AN_OLD_WORK_QUEUE = frozenset(
    {httpx.codes.NOT_FOUND, httpx.codes.UNPROCESSABLE_ENTITY}
)

logger = logging.getLogger(__name__)


class EventMarker(BaseModel):
    """The last log entry of a LightlyStudio database that gold holds."""

    chain_id: str
    log_sequence: int


class GoldGroup(BaseModel):
    """One gold group, the merge of the sets on the same pixels."""

    group: str
    build_id: str
    # The last edit of a curator in a dataset of the group that gold holds. None until
    # gold reads the edits of the group datasets.
    last_event: EventMarker | None = None


class SilverSet(BaseModel):
    """One silver set that the API serves for a read-only view."""

    dataset: str
    build_id: str
    group: str


class ExportClass(BaseModel):
    """A target of an export, and the synset that an edit of its label takes."""

    label: str
    class_name: str
    # Every synset of the target, the root first. A gold API before ADR 0038 serves
    # none.
    synsets: list[str] = []


class ServedExport(BaseModel):
    """The latest build of one export whose spec has `studio: true`."""

    spec: str
    # The Studio dataset, `<spec>_EXPORT`.
    dataset: str
    build_id: str
    # The last edit of a curator in the dataset that the export holds.
    last_event: EventMarker | None = None
    classes: list[ExportClass]


class GoldSlice(BaseModel):
    """The rows of one gold group, or of one shard of it."""

    model_config = ConfigDict(frozen=True)

    group: str
    shard: int | None = None
    num_shards: int | None = None

    def to_params(self) -> dict[str, str | int]:
        # The curators work on the gold of now, not on a frozen release.
        return {
            **{
                key: value
                for key, value in self.model_dump().items()
                if value is not None
            },
            "release": "draft",
        }

    def locate(self, table: str) -> str:
        return f"/v1/{table}"


class SilverSlice(BaseModel):
    """The rows of one silver set, or of one shard of it, for a read-only view."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    shard: int | None = None
    num_shards: int | None = None

    def to_params(self) -> dict[str, str | int]:
        return {
            key: value
            for key, value in self.model_dump(exclude={"dataset"}).items()
            if value is not None
        }

    def locate(self, table: str) -> str:
        return f"/v1/silver/{self.dataset}/{table}"


class ExportSlice(BaseModel):
    """The rows of the latest build of one export, or of one shard of it."""

    model_config = ConfigDict(frozen=True)

    spec: str
    shard: int | None = None
    num_shards: int | None = None

    def to_params(self) -> dict[str, str | int]:
        return {
            key: value
            for key, value in self.model_dump(exclude={"spec"}).items()
            if value is not None
        }

    def locate(self, table: str) -> str:
        return f"/v1/exports/{self.spec}/{table}"


type ViewSlice = GoldSlice | SilverSlice | ExportSlice


class GoldMeta(BaseModel):
    """The part of `/v1/meta` that the sync reads."""

    groups: list[GoldGroup]
    embedding_model: str | None = None
    silver_sets: list[SilverSet] = []
    # A gold API before the export views lists none.
    exports: list[ServedExport] = []


class GoldClient(Protocol):
    """What the sync needs from gold. A test substitutes its own."""

    def read_meta(self) -> GoldMeta: ...

    def read_group_class_names(self, group: str) -> list[str]: ...

    def read_silver_class_names(self, dataset: str) -> list[str]: ...

    def count_images(self, view_slice: ViewSlice) -> int: ...

    def iter_pages(
        self, *, table: str, view_slice: ViewSlice
    ) -> Iterator[pa.Table]: ...

    def read_work_queue(self, gold_slice: GoldSlice) -> pa.Table | None: ...


class HttpGoldClient(GoldClient):
    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float,
        rows_per_page: int,
        embedding_rows_per_page: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url, timeout=timeout_seconds, transport=transport
        )
        self._rows_per_page = rows_per_page
        self._embedding_rows_per_page = embedding_rows_per_page

    def read_meta(self) -> GoldMeta:
        return GoldMeta.model_validate(self._get_json("/v1/meta"))

    def read_group_class_names(self, group: str) -> list[str]:
        """List every class of the boxes of the current gold of the group."""
        response = self._client.get(url="/v1/classes", params={"group": group})
        response.raise_for_status()
        return [entry["class_name"] for entry in response.json()]

    def read_silver_class_names(self, dataset: str) -> list[str]:
        return [
            entry["class_name"]
            for entry in self._get_json(f"/v1/silver/{dataset}/classes")
        ]

    def count_images(self, view_slice: ViewSlice) -> int:
        response = self._client.get(
            url=view_slice.locate("images/count"), params=view_slice.to_params()
        )
        response.raise_for_status()
        return response.json()["count"]

    def iter_pages(self, *, table: str, view_slice: ViewSlice) -> Iterator[pa.Table]:
        params: dict[str, str | int] = {
            **view_slice.to_params(),
            "limit": self._embedding_rows_per_page
            if table in EMBEDDING_TABLES
            else self._rows_per_page,
        }
        while True:
            response = self._client.get(
                url=view_slice.locate(table),
                params=params,
                headers={"Accept": ARROW_STREAM_MEDIA_TYPE},
            )
            response.raise_for_status()
            yield pa.ipc.open_stream(response.content).read_all()
            after = response.headers.get(NEXT_AFTER_HEADER)
            if after is None:
                return
            params["after"] = after

    def read_work_queue(self, gold_slice: GoldSlice) -> pa.Table | None:
        """Read every row of the work queue of the slice, or None for a gold build or
        a gold API before the sharded queue.
        """
        params: dict[str, str | int] = {
            **gold_slice.model_dump(exclude_none=True),
            "limit": self._rows_per_page,
        }
        pages: list[pa.Table] = []
        while True:
            response = self._client.get(
                url="/v1/work_queue",
                params=params,
                headers={"Accept": ARROW_STREAM_MEDIA_TYPE},
            )
            if response.status_code == httpx.codes.CONFLICT:
                return None
            if response.status_code in _STATUSES_OF_AN_OLD_WORK_QUEUE:
                logger.warning(
                    f"/v1/work_queue answered {response.status_code} for {gold_slice}. "
                    "The sync keeps the finding tags. Deploy the newer gold API."
                )
                return None
            response.raise_for_status()
            pages.append(pa.ipc.open_stream(response.content).read_all())
            after = response.headers.get(NEXT_AFTER_HEADER)
            if after is None:
                return pa.concat_tables(pages)
            params["after"] = after

    def _get_json(self, path: str):
        response = self._client.get(path)
        response.raise_for_status()
        return response.json()
