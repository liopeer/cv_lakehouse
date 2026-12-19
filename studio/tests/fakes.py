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
    GoldClient,
    GoldGroup,
    GoldMeta,
    GoldSlice,
)
from cv_lakehouse_studio.staging import derive_studio_id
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
    return derive_studio_id(group=GROUP, key=key)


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
) -> dict:
    return {
        "box_id": box_id,
        "image_key": image_key,
        "class_name": class_name,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "origin": origin,
    }


@dataclass
class FakeGoldClient(GoldClient):
    """One group of two images. `a.jpg` holds the boxes, and `b.jpg` holds none.

    A test edits `boxes`, as a gold build does. `last_event` is the last edit that gold
    holds.
    """

    boxes: list[dict] = field(default_factory=_make_default_boxes)
    embedding_model: str | None = "mobileclip_s0"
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
    # The tables of every page that a sync asked for, in order.
    requested_tables: list[str] = field(default_factory=list)
    requested_collapse_to: list[tuple[str, tuple[str, ...]]] = field(
        default_factory=list
    )

    def read_meta(self) -> GoldMeta:
        return GoldMeta(
            groups=[
                GoldGroup(group=GROUP, build_id="build", last_event=self.last_event)
            ],
            embedding_model=self.embedding_model,
        )

    def read_studio_class_names(self) -> list[str]:
        return self.class_names

    def count_images(self, gold_slice: GoldSlice) -> int:
        return len(self._select_images(gold_slice))

    def iter_pages(
        self,
        *,
        table: str,
        gold_slice: GoldSlice,
        collapse_to: Sequence[str] = (),
    ) -> Iterator[pa.Table]:
        self.requested_tables.append(table)
        self.requested_collapse_to.append((table, tuple(collapse_to)))
        images = self._select_images(gold_slice)
        image_keys = {image["image_key"] for image in images}
        boxes = [box for box in self.boxes if box["image_key"] in image_keys]
        if collapse_to:
            # Every fake class is its own nearest class.
            boxes = [box for box in boxes if box["class_name"] in collapse_to]
        if table == "images":
            yield pa.Table.from_pylist(images, schema=_IMAGE_SCHEMA)
        elif table == "boxes":
            yield pa.Table.from_pylist(boxes, schema=_BOX_SCHEMA)
        else:
            key = "image_key" if table == "embeddings" else "box_id"
            ids = (
                [image["image_key"] for image in images]
                if table == "embeddings"
                else [box["box_id"] for box in boxes]
            )
            yield _make_embedding_page(key=key, ids=ids)

    def _select_images(self, gold_slice: GoldSlice) -> list[dict]:
        assert gold_slice.group == GROUP
        images = [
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
        return [
            image
            for image in images
            if gold_slice.shard is None
            or gold_slice.num_shards is None
            or select_shard(
                image_key=image["image_key"], num_shards=gold_slice.num_shards
            )
            == gold_slice.shard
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
