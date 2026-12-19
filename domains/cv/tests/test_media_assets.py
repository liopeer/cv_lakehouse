#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The media assets on a lake of linked fixture copies."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from upath import UPath

from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.manifests import MEDIA_MANIFEST, MediaManifest, build_dir
from lakehouse_cv.contract.media_tables import (
    NEAR_DUPLICATE_SCHEMA,
    image_files_file,
    media_images_file,
    near_duplicates_file,
    vectors_file,
)
from lakehouse_cv.defs import media_embeddings, silver_embeddings
from lakehouse_cv.defs.media import build_image_files_asset, build_media_images_asset
from lakehouse_cv.defs.media_embeddings import (
    build_crop_embeddings_asset,
    build_image_embeddings_asset,
)
from lakehouse_cv.defs.near_duplicates import build_near_duplicates_asset
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.silver import build_silver_asset
from lakehouse_cv.sources.source_registry import IMAGE_SOURCES
from lakehouse_cv.transforms.embeddings import EMBEDDING_DIMENSION, Crop, Embedder
from tests.lake_runs import (
    DATASETS,
    materialize_assets,
    materialize_bronze_links,
    materialize_inputs,
)


def read_media_build_dir(lake: CvLakeResource, name: str) -> UPath:
    layer_dir = lake.paths.media_dir(name)
    manifest = read_manifest(path=layer_dir / MEDIA_MANIFEST, model=MediaManifest)
    return build_dir(layer_dir=layer_dir, build_id=manifest.build_id)


def materialize_media_images(lake: CvLakeResource) -> None:
    materialize_assets(
        lake=lake,
        assets=[
            *(build_image_files_asset(source) for source in IMAGE_SOURCES),
            build_media_images_asset(),
        ],
    )


def test_the_media_images_hold_every_file_of_every_source_once(
    lake: CvLakeResource, bronze_sources: dict[str, UPath]
) -> None:
    materialize_bronze_links(lake=lake, sources=bronze_sources)

    materialize_media_images(lake)

    wider_face = pq.read_table(
        image_files_file(read_media_build_dir(lake=lake, name="image_files/wider_face"))
    )
    assert (
        "WIDER_train/images/0--Parade/a.jpg"
        in wider_face.column("file_name").to_pylist()
    )
    sha256s = set()
    for source in IMAGE_SOURCES:
        files = pq.read_table(
            image_files_file(
                read_media_build_dir(lake=lake, name=f"image_files/{source}")
            )
        )
        sha256s |= set(files.column("sha256").to_pylist())
    images = pq.read_table(
        media_images_file(read_media_build_dir(lake=lake, name="images"))
    )
    assert set(images.column("sha256").to_pylist()) == sha256s
    assert images.num_rows == len(sha256s)


def test_a_second_run_reuses_every_build(
    lake: CvLakeResource, bronze_sources: dict[str, UPath]
) -> None:
    materialize_bronze_links(lake=lake, sources=bronze_sources)
    materialize_media_images(lake)
    before = read_media_build_dir(lake=lake, name="images")

    materialize_media_images(lake)

    assert read_media_build_dir(lake=lake, name="images") == before


class PathEmbedder(Embedder):
    """Give each path and crop its own vector. Silver and media name a file alike."""

    def __init__(self) -> None:
        self.num_items = 0

    def read_preprocessing(self) -> str:
        return "pillow-torchvision-1"

    def embed_images(self, paths: Sequence[str]) -> NDArray[np.float32]:
        self.num_items += len(paths)
        return self._vectors(list(paths))

    def embed_crops(self, crops: Sequence[Crop]) -> NDArray[np.float32]:
        self.num_items += len(crops)
        return self._vectors(
            [f"{c.path}:{c.x},{c.y},{c.width},{c.height}" for c in crops]
        )

    def _vectors(self, keys: list[str]) -> NDArray[np.float32]:
        vectors = np.zeros(shape=(len(keys), EMBEDDING_DIMENSION), dtype=np.float32)
        for row, key in enumerate(keys):
            column = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            vectors[row, column % EMBEDDING_DIMENSION] = 1.0
        return vectors


def test_the_media_vectors_cover_every_image_and_every_crop(
    tmp_path: Path, bronze_sources: dict[str, UPath], monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = PathEmbedder()
    for module in (silver_embeddings, media_embeddings):
        monkeypatch.setattr(
            target=module, name="TritonEmbedder", value=lambda url: embedder
        )
    lake = CvLakeResource(
        root=str(tmp_path / "lake"),
        download_workers=2,
        request_timeout_seconds=5.0,
        triton_url="fake:0",
    )
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(
        lake=lake,
        assets=[
            *(build_silver_asset(name) for name in DATASETS),
            silver_embeddings.build_embeddings_asset("wider_face"),
        ],
    )
    materialize_media_images(lake)
    embedder.num_items = 0

    result = materialize_assets(
        lake=lake,
        assets=[build_image_embeddings_asset(), build_crop_embeddings_asset()],
    )

    images = pq.read_table(
        media_images_file(read_media_build_dir(lake=lake, name="images"))
    )
    image_vectors = pq.read_table(
        vectors_file(read_media_build_dir(lake=lake, name="image_embeddings"))
    )
    readable = images.filter(images.column("error").is_null())
    assert image_vectors.column("sha256").to_pylist() == sorted(
        readable.column("sha256").to_pylist()
    )
    crop_vectors = pq.read_table(
        vectors_file(read_media_build_dir(lake=lake, name="crop_embeddings"))
    )
    assert crop_vectors.num_rows > 0
    seeded = {
        event.materialization.asset_key.to_user_string(): (
            int(str(event.materialization.metadata["num_seeded"].value))
        )
        for event in result.get_asset_materialization_events()
    }
    assert seeded["media/image_embeddings"] > 0
    assert seeded["media/crop_embeddings"] > 0


def test_the_near_duplicates_build_without_vectors(
    lake: CvLakeResource, bronze_sources: dict[str, UPath]
) -> None:
    materialize_bronze_links(lake=lake, sources=bronze_sources)
    materialize_media_images(lake)

    materialize_assets(lake=lake, assets=[build_near_duplicates_asset()])

    pairs = pq.read_table(
        near_duplicates_file(read_media_build_dir(lake=lake, name="near_duplicates"))
    )
    assert pairs.schema == NEAR_DUPLICATE_SCHEMA
    assert pairs.column("cosine").null_count == pairs.num_rows
