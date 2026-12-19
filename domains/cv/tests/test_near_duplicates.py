#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Near duplicates: every close pair of two groups, found exactly."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.media_tables import (
    IMAGE_FILE_SCHEMA,
    MEDIA_IMAGE_EMBEDDING_SCHEMA,
    MEDIA_IMAGE_SCHEMA,
    NEAR_DUPLICATE_SCHEMA,
)
from lakehouse_cv.contract.pixel_groups import PIXEL_GROUP_BY_IMAGE_SOURCE
from lakehouse_cv.transforms.near_duplicates import (
    PHASH_CANDIDATE_DISTANCE,
    PHASH_MAX_BITS,
    PHASH_MIN_BITS,
    NearDuplicateCount,
    write_near_duplicates,
)

# A hash with 32 bits set, so it carries information.
BASE = 0x0F0F_0F0F_0F0F_0F0F


def _sha(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


class _Lake:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.files: list[tuple[str, str]] = []
        self.phashes: dict[str, int | None] = {}
        self.vectors: dict[str, list[float]] = {}

    def add(self, *, name: str, source: str, phash: int | None) -> str:
        sha256 = _sha(name)
        self.files.append((source, sha256))
        self.phashes[sha256] = phash
        return sha256

    def add_copy(self, *, sha256: str, source: str) -> None:
        self.files.append((source, sha256))

    def run(self, with_vectors: bool = False) -> tuple[NearDuplicateCount, pa.Table]:
        image_files = UPath(self.root / "image_files.parquet")
        images = UPath(self.root / "images.parquet")
        vectors = UPath(self.root / "vectors.parquet")
        target = UPath(self.root / "near_duplicates.parquet")
        pq.write_table(
            pa.table(
                {
                    "image_source": [source for source, _ in self.files],
                    "file_name": [f"{i}.jpg" for i in range(len(self.files))],
                    "size": [1] * len(self.files),
                    "sha256": [sha256 for _, sha256 in self.files],
                },
                schema=IMAGE_FILE_SCHEMA,
            ),
            image_files,
        )
        pq.write_table(
            pa.table(
                {
                    "sha256": list(self.phashes),
                    "phash": list(self.phashes.values()),
                },
                schema=pa.schema(
                    [
                        MEDIA_IMAGE_SCHEMA.field("sha256"),
                        MEDIA_IMAGE_SCHEMA.field("phash"),
                    ]
                ),
            ),
            images,
        )
        if with_vectors:
            pq.write_table(
                pa.table(
                    {
                        "sha256": list(self.vectors),
                        "embedding_model": ["m"] * len(self.vectors),
                        "embedding_version": ["v"] * len(self.vectors),
                        "embedding": list(self.vectors.values()),
                    },
                    schema=MEDIA_IMAGE_EMBEDDING_SCHEMA,
                ),
                vectors,
            )
        count = write_near_duplicates(
            store=LakeStore(root=str(self.root), storage_options={}),
            image_files=[image_files],
            images=images,
            image_vectors=vectors if with_vectors else None,
            group_by_image_source=PIXEL_GROUP_BY_IMAGE_SOURCE,
            target=target,
        )
        return count, pq.read_table(target)


@pytest.fixture
def lake(tmp_path: Path) -> _Lake:
    return _Lake(tmp_path)


def _pairs(table: pa.Table) -> set[tuple[str, str, int]]:
    return {
        (row["sha256_a"], row["sha256_b"], row["hamming"]) for row in table.to_pylist()
    }


def test_the_search_finds_what_a_brute_force_finds(lake: _Lake) -> None:
    rng = np.random.default_rng(7)
    sources = ["coco", "open_images", "textocr", "wider_face", "hiertext", "pp4av"]
    phashes = [
        int(value) for value in rng.integers(0, 2**64, size=3000, dtype=np.uint64)
    ]
    owners = [str(rng.choice(sources)) for _ in phashes]
    for index in range(300):
        flipped = phashes[index]
        for bit in rng.choice(64, size=index % 9, replace=False):
            flipped ^= 1 << int(bit)
        phashes.append(flipped)
        owners.append(str(rng.choice(sources)))
    names = [f"image {index}" for index in range(len(phashes))]
    for name, source, phash in zip(names, owners, phashes, strict=True):
        lake.add(name=name, source=source, phash=phash)

    _, table = lake.run()

    values = np.array(phashes, dtype=np.uint64)
    distances = np.bitwise_count(values[:, None] ^ values[None, :])
    bits = np.bitwise_count(values)
    informative = (bits >= PHASH_MIN_BITS) & (bits <= PHASH_MAX_BITS)
    groups = [PIXEL_GROUP_BY_IMAGE_SOURCE[source] for source in owners]
    expected = set()
    for i, j in zip(*np.nonzero(distances <= PHASH_CANDIDATE_DISTANCE), strict=True):
        if i < j and informative[i] and informative[j] and groups[i] != groups[j]:
            a, b = sorted([_sha(names[i]), _sha(names[j])])
            expected.add((a, b, int(distances[i, j])))
    assert len(expected) > 100
    assert _pairs(table) == expected


def test_a_pair_inside_one_group_is_no_finding(lake: _Lake) -> None:
    lake.add(name="coco a", source="coco", phash=BASE)
    lake.add(name="coco b", source="coco", phash=BASE ^ 1)
    lake.add(name="open images", source="open_images", phash=BASE)
    lake.add(name="textocr", source="textocr", phash=BASE ^ 3)

    _, table = lake.run()

    pairs = {
        tuple(sorted([row["groups_a"][0], row["groups_b"][0]]))
        for row in table.to_pylist()
    }
    assert pairs == {("coco", "open_images")}
    assert table.num_rows == 4


def test_the_same_bytes_in_two_groups_pair_with_themselves(lake: _Lake) -> None:
    sha256 = lake.add(name="shared", source="coco", phash=None)
    lake.add_copy(sha256=sha256, source="wider_face")

    count, table = lake.run()

    assert _pairs(table) == {(sha256, sha256, 0)}
    assert table.column("groups_a").to_pylist() == [["coco", "wider_face"]]
    assert count.num_same_bytes == 1


def test_a_hash_with_almost_no_structure_is_left_out(lake: _Lake) -> None:
    lake.add(name="blank coco", source="coco", phash=1)
    lake.add(name="blank wider", source="wider_face", phash=1)

    count, table = lake.run()

    assert table.num_rows == 0
    assert count.num_low_information_hashes == 1


def test_the_cosine_is_null_without_vectors_and_set_with_them(lake: _Lake) -> None:
    a = lake.add(name="a", source="coco", phash=BASE)
    b = lake.add(name="b", source="hiertext", phash=BASE ^ 0b11)
    lake.vectors = {a: [1.0, 0.0], b: [0.6, 0.8]}

    _, without = lake.run()
    _, with_vectors = lake.run(with_vectors=True)

    assert without.schema == NEAR_DUPLICATE_SCHEMA
    assert without.column("cosine").to_pylist() == [None]
    assert with_vectors.column("cosine").to_pylist() == [pytest.approx(0.6)]
    assert with_vectors.column("hamming").to_pylist() == [2]


def test_two_runs_write_the_same_rows(lake: _Lake) -> None:
    rng = np.random.default_rng(3)
    for index in range(200):
        phash = BASE ^ (1 << int(rng.integers(0, 64)))
        source = ["coco", "wider_face", "pp4av"][index % 3]
        lake.add(name=f"image {index}", source=source, phash=phash)

    _, first = lake.run()
    _, second = lake.run()

    assert first.num_rows > 0
    assert first.equals(second)
    keys: Sequence[tuple[str, str]] = list(
        zip(
            first.column("sha256_a").to_pylist(),
            first.column("sha256_b").to_pylist(),
            strict=True,
        )
    )
    assert keys == sorted(keys)
