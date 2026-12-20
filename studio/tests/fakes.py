#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""A gold that lives in memory, so a sync test needs no lakehouse."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from hashlib import md5

import numpy as np
import pyarrow as pa

from cv_lakehouse_studio.gold_client import (
    EventMarker,
    ExportClass,
    ExportSlice,
    GoldClient,
    GoldGroup,
    GoldMeta,
    GoldSlice,
    ServedExport,
    SilverSet,
    SilverSlice,
    ViewSlice,
)
from cv_lakehouse_studio.staging import (
    derive_studio_id,
    name_export_namespace,
    name_gold_namespace,
    name_read_only_namespace,
)
from cv_lakehouse_studio.studio_datasets import name_group_dataset

GROUP = "faces"
# The Studio dataset of the group.
DATASET = name_group_dataset(GROUP)
CLASS_NAMES = ["face", "license_plate", "other"]
EMBEDDING_DIMENSION = 4


def derive_key(name: str) -> str:
    """A stand-in for the sha256 of an image, or for a silver box id."""
    return md5(name.encode("utf-8")).hexdigest()


def derive_sample_id(key: str) -> str:
    return derive_studio_id(namespace=name_gold_namespace(GROUP), key=key)


def derive_read_only_sample_id(*, dataset: str, key: str) -> str:
    return derive_studio_id(namespace=name_read_only_namespace(dataset), key=key)


def derive_export_sample_id(*, spec: str, key: str) -> str:
    return derive_studio_id(namespace=name_export_namespace(spec), key=key)


# The keys of gold, and the sample ids that LightlyStudio holds for them.
GOLD_IMAGE_A = derive_key("a.jpg")
GOLD_IMAGE_B = derive_key("b.jpg")
GOLD_BOX_1 = derive_key("a.jpg#0")
GOLD_BOX_2 = derive_key("a.jpg#1")
IMAGE_A = derive_sample_id(GOLD_IMAGE_A)
IMAGE_B = derive_sample_id(GOLD_IMAGE_B)
BOX_1 = derive_sample_id(GOLD_BOX_1)
BOX_2 = derive_sample_id(GOLD_BOX_2)


def _make_default_boxes() -> list[dict]:
    return [
        make_box(box_id=GOLD_BOX_1, class_name="face", x=10.4, y=20.5, w=30.0, h=40.0),
        make_box(
            box_id=GOLD_BOX_2, class_name="license_plate", x=1.0, y=2.0, w=3.0, h=4.0
        ),
    ]


def make_image(*, file_name: str, role: str, image_path: str) -> dict:
    return {
        "image_key": derive_key(file_name),
        "file_name": file_name,
        "width": 64,
        "height": 64,
        "image_path": image_path,
        "role": role,
    }


def make_box(
    *,
    box_id: str,
    class_name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    origin: str = "source",
    image_key: str = GOLD_IMAGE_A,
    member_ids: Sequence[str] | None = None,
) -> dict:
    """A gold box. Its members are itself, unless `member_ids` names them."""
    return {
        "box_id": box_id,
        "image_key": image_key,
        "class_name": class_name,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "origin": origin,
        "members": [
            {"dataset": "set", "box_id": member, "iou": 1.0}
            for member in (member_ids if member_ids is not None else [box_id])
        ],
    }


def make_export_box(
    *,
    box_id: str,
    target: str,
    image_key: str,
    gold_box_ids: Sequence[str],
    member_ids: Sequence[str],
    x: float = 1.0,
) -> dict:
    """An export box of the gold boxes `gold_box_ids`, which hold `member_ids`."""
    return {
        "box_id": box_id,
        "image_key": image_key,
        "class_name": target,
        "x": x,
        "y": 2.0,
        "w": 3.0,
        "h": 4.0,
        "origin": "source",
        "members": [
            {"dataset": "set", "box_id": member, "gold_box_id": gold_box_id}
            for member, gold_box_id in zip(member_ids, gold_box_ids, strict=True)
        ],
    }


@dataclass
class FakeExport:
    """The latest build of one export, as `/v1/exports/<spec>/...` serves it."""

    images: list[dict]
    boxes: list[dict]
    # Each target and its root synset.
    classes: dict[str, str] = field(
        default_factory=lambda: {"head": "head.n.01", "person": "person.n.01"}
    )
    last_event: EventMarker | None = None
    # The synsets of a target with more than its root.
    synsets: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class FakeSilverSet:
    """The rows of one silver set, as `/v1/silver/<set>/...` serves them."""

    images: list[dict]
    boxes: list[dict]


@dataclass
class FakeGoldClient(GoldClient):
    """One group of two images. `a.jpg` holds the boxes, and `b.jpg` holds none.

    A test edits `boxes`, as a gold build does. `last_event` is the last edit that gold
    holds.
    """

    boxes: list[dict] = field(default_factory=_make_default_boxes)
    embedding_model: str | None = "mobileclip_s0"
    build_id: str = "build"
    # The gold boxes without a crop vector in the lake.
    boxes_without_vectors: set[str] = field(default_factory=set)
    # The classes of the boxes of the group, as `/v1/classes` serves them.
    class_names: list[str] = field(default_factory=lambda: list(CLASS_NAMES))
    # Relative to the lake root, unless bronze links a copy outside of it.
    image_paths: tuple[str, str] = (
        "bronze/faces/train/a.jpg",
        "bronze/faces/validation/b.jpg",
    )
    image_roles: tuple[str, str] = ("train", "val")
    # Images beyond `a.jpg` and `b.jpg`, such as for a test of shards.
    more_images: list[dict] = field(default_factory=list)
    last_event: EventMarker | None = None
    silver_sets: dict[str, FakeSilverSet] = field(default_factory=dict)
    exports: dict[str, FakeExport] = field(default_factory=dict)
    # The tables of every page that a sync asked for, in order.
    requested_tables: list[str] = field(default_factory=list)
    # The slice of every page that a sync asked for, in order.
    requested_slices: list[ViewSlice] = field(default_factory=list)
    # The checks of the work queue, by image key. None for a build before the queue.
    work_queue: dict[str, list[str]] | None = field(default_factory=dict)
    # The slice of every work queue that a sync asked for, in order.
    requested_work_queues: list[GoldSlice] = field(default_factory=list)

    def read_meta(self) -> GoldMeta:
        return GoldMeta(
            groups=[
                GoldGroup(
                    group=GROUP, build_id=self.build_id, last_event=self.last_event
                )
            ],
            embedding_model=self.embedding_model,
            silver_sets=[
                SilverSet(dataset=name, build_id="silver", group=GROUP)
                for name in sorted(self.silver_sets)
            ],
            exports=[
                ServedExport(
                    spec=spec,
                    dataset=f"{spec}_EXPORT",
                    build_id="export",
                    last_event=export.last_event,
                    classes=[
                        ExportClass(
                            label=label,
                            class_name=class_name,
                            synsets=export.synsets.get(label, [class_name]),
                        )
                        for label, class_name in sorted(export.classes.items())
                    ],
                )
                for spec, export in sorted(self.exports.items())
            ],
        )

    def read_group_class_names(self, group: str) -> list[str]:
        assert group == GROUP
        return self.class_names

    def read_silver_class_names(self, dataset: str) -> list[str]:
        return sorted({box["class_name"] for box in self.silver_sets[dataset].boxes})

    def count_images(self, view_slice: ViewSlice) -> int:
        return len(self._select_images(view_slice))

    def iter_pages(self, *, table: str, view_slice: ViewSlice) -> Iterator[pa.Table]:
        self.requested_slices.append(view_slice)
        if isinstance(view_slice, ExportSlice):
            assert table in ("images", "boxes")
            self.requested_tables.append(f"exports/{view_slice.spec}/{table}")
            images = self._select_images(view_slice)
            image_keys = {image["image_key"] for image in images}
            if table == "images":
                yield pa.Table.from_pylist(images, schema=_IMAGE_SCHEMA)
            else:
                yield pa.Table.from_pylist(
                    [
                        box
                        for box in self.exports[view_slice.spec].boxes
                        if box["image_key"] in image_keys
                    ],
                    schema=_EXPORT_BOX_SCHEMA,
                )
            return
        if isinstance(view_slice, SilverSlice):
            assert table in ("images", "boxes")
            self.requested_tables.append(f"silver/{view_slice.dataset}/{table}")
            images = self._select_images(view_slice)
            image_keys = {image["image_key"] for image in images}
            rows = (
                images
                if table == "images"
                else [
                    {**box, "members": []}
                    for box in self.silver_sets[view_slice.dataset].boxes
                    if box["image_key"] in image_keys
                ]
            )
            yield pa.Table.from_pylist(
                rows, schema=_IMAGE_SCHEMA if table == "images" else _BOX_SCHEMA
            )
            return
        self.requested_tables.append(table)
        images = self._select_images(view_slice)
        image_keys = {image["image_key"] for image in images}
        boxes = [box for box in self.boxes if box["image_key"] in image_keys]
        if table == "images":
            yield pa.Table.from_pylist(images, schema=_IMAGE_SCHEMA)
        elif table == "boxes":
            yield pa.Table.from_pylist(boxes, schema=_BOX_SCHEMA)
        else:
            key = "image_key" if table == "embeddings" else "box_id"
            ids = (
                [image["image_key"] for image in images]
                if table == "embeddings"
                else [
                    box["box_id"]
                    for box in boxes
                    if box["box_id"] not in self.boxes_without_vectors
                ]
            )
            yield _make_embedding_page(key=key, ids=ids)

    def read_work_queue(self, gold_slice: GoldSlice) -> pa.Table | None:
        self.requested_work_queues.append(gold_slice)
        if self.work_queue is None:
            return None
        image_keys = {image["image_key"] for image in self._select_images(gold_slice)}
        return pa.Table.from_pylist(
            [
                {"image_key": image_key, "checks": checks}
                for image_key, checks in sorted(self.work_queue.items())
                if image_key in image_keys
            ],
            schema=_WORK_QUEUE_SCHEMA,
        )

    def _select_images(self, view_slice: ViewSlice) -> list[dict]:
        if isinstance(view_slice, GoldSlice):
            images = self._list_gold_images(view_slice)
        elif isinstance(view_slice, ExportSlice):
            images = self.exports[view_slice.spec].images
        else:
            images = self.silver_sets[view_slice.dataset].images
        return [
            image
            for image in images
            if view_slice.shard is None
            or view_slice.num_shards is None
            or select_shard(
                image_key=image["image_key"], num_shards=view_slice.num_shards
            )
            == view_slice.shard
        ]

    def _list_gold_images(self, gold_slice: GoldSlice) -> list[dict]:
        assert gold_slice.group == GROUP
        return [
            {
                "image_key": GOLD_IMAGE_A,
                "file_name": "a.jpg",
                "width": 100,
                "height": 80,
                "image_path": self.image_paths[0],
                "role": self.image_roles[0],
            },
            {
                "image_key": GOLD_IMAGE_B,
                "file_name": "b.jpg",
                "width": 64,
                "height": 64,
                "image_path": self.image_paths[1],
                "role": self.image_roles[1],
            },
            *self.more_images,
        ]


def select_shard(*, image_key: str, num_shards: int) -> int:
    """The rule of the gold API."""
    return int(image_key[:8], 16) % num_shards


_IMAGE_SCHEMA = pa.schema(
    [
        pa.field(name="image_key", type=pa.string()),
        pa.field(name="file_name", type=pa.string()),
        pa.field(name="width", type=pa.int64()),
        pa.field(name="height", type=pa.int64()),
        pa.field(name="image_path", type=pa.string()),
        pa.field(name="role", type=pa.string()),
    ]
)

_BOX_SCHEMA = pa.schema(
    [
        pa.field(name="box_id", type=pa.string()),
        pa.field(name="image_key", type=pa.string()),
        pa.field(name="class_name", type=pa.string()),
        pa.field(name="x", type=pa.float64()),
        pa.field(name="y", type=pa.float64()),
        pa.field(name="w", type=pa.float64()),
        pa.field(name="h", type=pa.float64()),
        pa.field(name="origin", type=pa.string()),
        pa.field(
            name="members",
            type=pa.list_(
                pa.struct(
                    [
                        pa.field(name="dataset", type=pa.string()),
                        pa.field(name="box_id", type=pa.string()),
                        pa.field(name="iou", type=pa.float64()),
                    ]
                )
            ),
        ),
    ]
)


# The columns of `/v1/work_queue` that the sync reads.
_WORK_QUEUE_SCHEMA = pa.schema(
    [
        pa.field(name="image_key", type=pa.string()),
        pa.field(name="checks", type=pa.list_(pa.string())),
    ]
)


_EXPORT_BOX_SCHEMA = pa.schema(
    [
        *(box_field for box_field in _BOX_SCHEMA if box_field.name != "members"),
        pa.field(
            name="members",
            type=pa.list_(
                pa.struct(
                    [
                        pa.field(name="dataset", type=pa.string()),
                        pa.field(name="box_id", type=pa.string()),
                        pa.field(name="gold_box_id", type=pa.string()),
                    ]
                )
            ),
        ),
    ]
)


def _make_embedding_page(key: str, ids: list[str]) -> pa.Table:
    vectors = np.ones(shape=(len(ids), EMBEDDING_DIMENSION), dtype=np.float32)
    return pa.table(
        {
            key: pa.array(ids, type=pa.string()),
            "embedding": pa.array(vectors.tolist(), type=pa.list_(pa.float32())),
        }
    )
