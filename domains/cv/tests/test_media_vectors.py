#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The media vectors: keyed by the bytes, copied from silver, and verified."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.box_identity import derive_box_id, derive_image_id
from lakehouse_cv.contract.media_tables import (
    IMAGE_FILE_SCHEMA,
    MEDIA_CROP_EMBEDDING_SCHEMA,
    MEDIA_IMAGE_EMBEDDING_SCHEMA,
    MEDIA_IMAGE_SCHEMA,
)
from lakehouse_cv.contract.silver_tables import (
    CROP_EMBEDDING_SCHEMA,
    EMBEDDING_SCHEMA,
    SilverBox,
    SilverImage,
)
from lakehouse_cv.transforms import media_vectors
from lakehouse_cv.transforms.embedding_files import (
    CROP_VECTORS,
    IMAGE_VECTORS,
    describe_vector_format,
)
from lakehouse_cv.transforms.embeddings import EMBEDDING_DIMENSION, Crop, Embedder
from lakehouse_cv.transforms.media_vectors import (
    MEDIA_CROP_VECTORS,
    MEDIA_IMAGE_VECTORS,
    MediaVectorCount,
    MediaVectorInputs,
    MediaVectorTable,
    SplitRoot,
    list_legacy_pools,
    media_cache_dir,
    write_media_vectors,
)
from lakehouse_cv.transforms.silver_writer import write_split
from lakehouse_cv.transforms.vector_cache import open_vector_writer

X = hashlib.sha256(b"x").hexdigest()
Z = hashlib.sha256(b"z").hexdigest()
BROKEN = hashlib.sha256(b"broken").hexdigest()

# Two sources hold the bytes of x. The source a holds its images under img/.
FILES = [
    ("a", "img/x.jpg", X),
    ("a", "img/z.jpg", Z),
    ("a", "img/broken.jpg", BROKEN),
    ("b", "x.jpg", X),
]
SPLIT_ROOTS = [
    SplitRoot(dataset="d", split="train", image_source="a", prefix="img/"),
    SplitRoot(dataset="e", split="val", image_source="b", prefix=""),
]


def _vector_of(key: str) -> NDArray[np.float32]:
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    vector = np.random.default_rng(seed).standard_normal(EMBEDDING_DIMENSION)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


class ContentEmbedder(Embedder):
    """Give each file and crop its own vector, as a server gives each its own pixels.

    The file name says which bytes it holds, so two names of x get the same vector.
    """

    def __init__(self) -> None:
        self.paths: list[str] = []
        self.crops: list[Crop] = []

    def embed_images(self, paths: Sequence[str]) -> NDArray[np.float32]:
        self.paths.extend(paths)
        return np.stack([_vector_of(_bytes_of(path)) for path in paths])

    def embed_crops(self, crops: Sequence[Crop]) -> NDArray[np.float32]:
        self.crops.extend(crops)
        return np.stack(
            [
                _vector_of(f"{_bytes_of(c.path)}:{c.x},{c.y},{c.width},{c.height}")
                for c in crops
            ]
        )


def _bytes_of(path: str) -> str:
    return path.rsplit("/", maxsplit=1)[-1]


class _Lake:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.store = LakeStore(root=str(tmp_path), storage_options={})
        self.image_files = UPath(tmp_path / "image_files.parquet")
        self.images = UPath(tmp_path / "images.parquet")
        self.silver_dir = UPath(tmp_path / "silver")
        self.media_dir = UPath(tmp_path / "media")
        pq.write_table(
            pa.table(
                {
                    "image_source": [source for source, _, _ in FILES],
                    "file_name": [name for _, name, _ in FILES],
                    "size": [1] * len(FILES),
                    "sha256": [sha256 for _, _, sha256 in FILES],
                },
                schema=IMAGE_FILE_SCHEMA,
            ),
            self.image_files,
        )
        pq.write_table(
            pa.table(
                {
                    "sha256": [X, Z, BROKEN],
                    "error": [None, None, "UnidentifiedImageError"],
                },
                schema=pa.schema(
                    [
                        MEDIA_IMAGE_SCHEMA.field("sha256"),
                        MEDIA_IMAGE_SCHEMA.field("error"),
                    ]
                ),
            ),
            self.images,
        )

    def write_silver(self, *, dataset: str, split: str, names: Sequence[str]) -> list:
        images = [
            SilverImage(
                file_name=name,
                width=100,
                height=100,
                boxes=(
                    SilverBox(
                        box_id=derive_box_id(
                            dataset=dataset,
                            split=split,
                            file_name=name,
                            source_box_index=0,
                        ),
                        box_index=0,
                        class_id=0,
                        class_name="face",
                        source_class="face",
                        x=10.4,
                        y=10.6,
                        w=5.5,
                        h=4.0,
                    ),
                ),
            )
            for name in names
        ]
        build = self.silver_dir / dataset
        write_split(build_dir=build, dataset=dataset, split=split, images=images)
        return [build / "boxes" / f"{split}.parquet"]

    def write(
        self,
        *,
        embedder: Embedder,
        table: MediaVectorTable = MEDIA_IMAGE_VECTORS,
        boxes: Sequence[UPath] = (),
        legacy_pools: Sequence[UPath] = (),
        preprocessing: str = "pillow-torchvision-1",
    ) -> MediaVectorCount:
        return write_media_vectors(
            store=self.store,
            embedder=embedder,
            table=table,
            inputs=MediaVectorInputs(
                image_files=[self.image_files],
                images=self.images,
                split_roots=SPLIT_ROOTS,
                boxes=boxes,
                legacy_pools=legacy_pools,
            ),
            preprocessing=preprocessing,
            cache_dir=media_cache_dir(
                media_dir=self.media_dir / table.name, preprocessing=preprocessing
            ),
            target=self.target(table),
            locators={"a": lambda name: f"/a/{name}", "b": lambda name: f"/b/{name}"},
            hold_disk=lambda image_source: nullcontext(),
            log=lambda message: None,
        )

    def target(self, table: MediaVectorTable) -> UPath:
        return self.media_dir / table.name / "vectors.parquet"

    def write_legacy_pool(
        self,
        vectors: dict[str, NDArray[np.float32]],
        *,
        dataset: str = "d",
        split: str = "train",
    ) -> list[UPath]:
        """Write a silver image cache with a vector per file name."""
        cache_dir = UPath(self.root / "legacy" / dataset)
        part = cache_dir / "embeddings" / split / "part-0.parquet"
        with open_vector_writer(
            vector_format=describe_vector_format(IMAGE_VECTORS), path=part
        ) as writer:
            writer.write_table(
                pa.table(
                    {
                        "dataset": [dataset] * len(vectors),
                        "split": [split] * len(vectors),
                        "file_name": list(vectors),
                        "image_id": [
                            derive_image_id(dataset=dataset, split=split, file_name=n)
                            for n in vectors
                        ],
                        "embedding": [v.tolist() for v in vectors.values()],
                    },
                    schema=EMBEDDING_SCHEMA,
                )
            )
        return list_legacy_pools(
            table=MEDIA_IMAGE_VECTORS, cache_dir=cache_dir, splits=[split]
        )

    def write_legacy_crop_pool(self, vector: NDArray[np.float32]) -> list[UPath]:
        """Write a silver crop cache of dataset e, with one crop of x."""
        cache_dir = UPath(self.root / "legacy")
        part = cache_dir / "crop_embeddings" / "val" / "part-0.parquet"
        with open_vector_writer(
            vector_format=describe_vector_format(CROP_VECTORS), path=part
        ) as writer:
            writer.write_table(
                pa.table(
                    {
                        "dataset": ["e"],
                        "split": ["val"],
                        "file_name": ["x.jpg"],
                        "box_id": ["b"],
                        "box_index": [0],
                        "crop_x": [10],
                        "crop_y": [11],
                        "crop_width": [6],
                        "crop_height": [4],
                        "embedding": [vector.tolist()],
                    },
                    schema=CROP_EMBEDDING_SCHEMA,
                )
            )
        return list_legacy_pools(
            table=MEDIA_CROP_VECTORS, cache_dir=cache_dir, splits=["val"]
        )


@pytest.fixture
def lake(tmp_path: Path) -> _Lake:
    return _Lake(tmp_path)


def test_each_image_gets_one_vector_by_its_bytes(lake: _Lake) -> None:
    embedder = ContentEmbedder()

    count = lake.write(embedder=embedder)

    assert count == MediaVectorCount(written=2, seeded=0, embedded=2)
    assert sorted(embedder.paths) == ["/a/img/x.jpg", "/a/img/z.jpg"]
    table = pq.read_table(lake.target(MEDIA_IMAGE_VECTORS))
    assert table.schema.remove_metadata() == MEDIA_IMAGE_EMBEDDING_SCHEMA
    assert table.column("sha256").to_pylist() == sorted([X, Z])
    assert set(table.column("embedding_version").to_pylist()) == {
        "1/pillow-torchvision-1"
    }


def test_a_second_run_embeds_nothing(lake: _Lake) -> None:
    lake.write(embedder=ContentEmbedder())
    embedder = ContentEmbedder()

    count = lake.write(embedder=embedder)

    assert count == MediaVectorCount(written=2, seeded=0, embedded=0)
    assert embedder.paths == []


class FailingEmbedder(ContentEmbedder):
    """Fail on the second request, as a server that goes away."""

    def embed_images(self, paths: Sequence[str]) -> NDArray[np.float32]:
        if self.paths:
            raise ConnectionError("gone")
        return super().embed_images(paths)


def test_a_stopped_run_keeps_its_vectors(
    lake: _Lake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(target=media_vectors, name="ITEMS_PER_REQUEST", value=1)
    with pytest.raises(expected_exception=ConnectionError):
        lake.write(embedder=FailingEmbedder())
    embedder = ContentEmbedder()

    count = lake.write(embedder=embedder)

    assert count == MediaVectorCount(written=2, seeded=0, embedded=1)
    assert embedder.paths == ["/a/img/z.jpg"]


def test_another_preprocessing_writes_to_another_cache(lake: _Lake) -> None:
    lake.write(embedder=ContentEmbedder())

    count = lake.write(embedder=ContentEmbedder(), preprocessing="dali-1")

    assert count.embedded == 2


def test_the_same_crop_on_the_same_bytes_gets_one_vector(lake: _Lake) -> None:
    boxes = [
        *lake.write_silver(dataset="d", split="train", names=["x.jpg", "z.jpg"]),
        *lake.write_silver(dataset="e", split="val", names=["x.jpg"]),
    ]
    embedder = ContentEmbedder()

    count = lake.write(embedder=embedder, table=MEDIA_CROP_VECTORS, boxes=boxes)

    assert count.written == 2
    assert {(c.path, c.x, c.y, c.width, c.height) for c in embedder.crops} == {
        ("/a/img/x.jpg", 10, 11, 6, 4),
        ("/a/img/z.jpg", 10, 11, 6, 4),
    }
    table = pq.read_table(lake.target(MEDIA_CROP_VECTORS))
    assert table.schema.remove_metadata() == MEDIA_CROP_EMBEDDING_SCHEMA


def test_a_box_on_a_file_that_no_source_holds_fails(lake: _Lake) -> None:
    boxes = lake.write_silver(dataset="d", split="train", names=["gone.jpg"])

    with pytest.raises(expected_exception=ValueError, match="a/img/gone.jpg"):
        lake.write(embedder=ContentEmbedder(), table=MEDIA_CROP_VECTORS, boxes=boxes)


def test_the_silver_vectors_are_copied_and_verified(lake: _Lake) -> None:
    pools = lake.write_legacy_pool({"x.jpg": _vector_of("x.jpg")})
    embedder = ContentEmbedder()

    count = lake.write(embedder=embedder, legacy_pools=pools)

    assert count == MediaVectorCount(written=2, seeded=1, embedded=1)
    # The copy of x was embedded once more, to verify it.
    assert sorted(embedder.paths) == ["/a/img/x.jpg", "/a/img/z.jpg"]


def test_a_silver_vector_that_differs_from_the_server_fails(lake: _Lake) -> None:
    pools = lake.write_legacy_pool({"x.jpg": _vector_of("other pixels")})

    with pytest.raises(expected_exception=ValueError, match="differs"):
        lake.write(embedder=ContentEmbedder(), legacy_pools=pools)


def test_a_longer_silver_vector_in_another_direction_fails(lake: _Lake) -> None:
    fresh = _vector_of("x.jpg")
    other = _vector_of("other pixels")
    orthogonal = other - np.dot(other, fresh) * fresh
    orthogonal /= np.linalg.norm(orthogonal)
    # Its dot product with the fresh vector is 2, but its cosine is about 0.71.
    pools = lake.write_legacy_pool({"x.jpg": 2 * fresh + 2 * orthogonal})

    with pytest.raises(expected_exception=ValueError, match="differs"):
        lake.write(embedder=ContentEmbedder(), legacy_pools=pools)


def test_two_silver_copies_of_the_same_bytes_seed_one_vector(lake: _Lake) -> None:
    vector = _vector_of("x.jpg")
    pools = [
        *lake.write_legacy_pool({"x.jpg": vector}),
        *lake.write_legacy_pool({"x.jpg": vector}, dataset="e", split="val"),
    ]

    count = lake.write(embedder=ContentEmbedder(), legacy_pools=pools)

    assert count == MediaVectorCount(written=2, seeded=1, embedded=1)
    table = pq.read_table(lake.target(MEDIA_IMAGE_VECTORS))
    assert table.column("sha256").to_pylist() == sorted([X, Z])
    vectors = dict(
        zip(
            table.column("sha256").to_pylist(),
            table.column("embedding").to_pylist(),
            strict=True,
        )
    )
    np.testing.assert_allclose(vectors[X], vector)


def test_another_preprocessing_copies_no_silver_vector(lake: _Lake) -> None:
    pools = lake.write_legacy_pool({"x.jpg": _vector_of("other pixels")})

    count = lake.write(
        embedder=ContentEmbedder(), legacy_pools=pools, preprocessing="dali-1"
    )

    assert count == MediaVectorCount(written=2, seeded=0, embedded=2)


def test_the_silver_crop_vectors_are_copied_by_the_bytes_and_the_crop(
    lake: _Lake,
) -> None:
    boxes = [
        *lake.write_silver(dataset="d", split="train", names=["x.jpg", "z.jpg"]),
        *lake.write_silver(dataset="e", split="val", names=["x.jpg"]),
    ]
    pools = lake.write_legacy_crop_pool(_vector_of("x.jpg:10,11,6,4"))

    count = lake.write(
        embedder=ContentEmbedder(),
        table=MEDIA_CROP_VECTORS,
        boxes=boxes,
        legacy_pools=pools,
    )

    assert count == MediaVectorCount(written=2, seeded=1, embedded=1)
