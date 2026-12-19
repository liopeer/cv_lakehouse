#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""An embeddings run embeds only what the cache of the model lacks."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray

from lakehouse_core.lake_files import remove_tree
from lakehouse_cv.contract.silver_tables import (
    CROP_EMBEDDING_SCHEMA,
    EMBEDDING_SCHEMA,
    crop_embeddings_file,
    embeddings_file,
)
from lakehouse_cv.defs import silver as silver_defs
from lakehouse_cv.defs import silver_embeddings as embeddings_defs
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.transforms.embeddings import EMBEDDING_DIMENSION, Crop, Embedder
from tests.lake_runs import (
    find_embedding_files,
    materialize_assets,
    materialize_inputs,
)

DATASET = "wider_face"


class ContentEmbedder(Embedder):
    """Give each input a vector of its own, and remember every request."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        self.crops: list[Crop] = []

    def embed_images(self, paths: Sequence[str]) -> NDArray[np.float32]:
        self.paths.extend(paths)
        return _vectors_of([hash(path) for path in paths])

    def embed_crops(self, crops: Sequence[Crop]) -> NDArray[np.float32]:
        self.crops.extend(crops)
        return _vectors_of([hash(crop) for crop in crops])

    def forget_requests(self) -> None:
        self.paths.clear()
        self.crops.clear()


def _vectors_of(seeds: list[int]) -> NDArray[np.float32]:
    vectors = np.zeros(shape=(len(seeds), EMBEDDING_DIMENSION), dtype=np.float32)
    for row, seed in enumerate(seeds):
        vectors[row, seed % EMBEDDING_DIMENSION] = 1.0
    return vectors


class _Lake:
    """A lake with linked bronze, and one embedder for every run."""

    def __init__(self, resource: CvLakeResource) -> None:
        self.resource = resource
        self.embedder = ContentEmbedder()

    def build_silver(self) -> None:
        self.embedder.forget_requests()
        materialize_assets(
            lake=self.resource,
            assets=[
                silver_defs.build_silver_asset(DATASET),
                embeddings_defs.build_embeddings_asset(DATASET),
            ],
        )

    def read_crop_vectors(self) -> dict[str, list[float]]:
        table = pq.read_table(
            crop_embeddings_file(
                build_dir=find_embedding_files(lake=self.resource, name=DATASET),
                split="train",
            )
        )
        assert table.schema == CROP_EMBEDDING_SCHEMA
        return dict(
            zip(
                table.column("box_id").to_pylist(),
                table.column("embedding").to_pylist(),
                strict=True,
            )
        )

    def read_image_vectors(self) -> pa.Table:
        table = pq.read_table(
            embeddings_file(
                build_dir=find_embedding_files(lake=self.resource, name=DATASET),
                split="train",
            )
        )
        assert table.schema == EMBEDDING_SCHEMA
        return table


@pytest.fixture
def reuse_lake(
    lake: CvLakeResource,
    bronze_sources: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> _Lake:
    resource = CvLakeResource(
        root=lake.root,
        download_workers=lake.download_workers,
        request_timeout_seconds=lake.request_timeout_seconds,
        triton_url="fake:0",
    )
    reuse_lake = _Lake(resource=resource)
    monkeypatch.setattr(
        target=embeddings_defs,
        name="TritonEmbedder",
        value=lambda url: reuse_lake.embedder,
    )
    materialize_inputs(lake=resource, sources=bronze_sources)
    reuse_lake.build_silver()
    return reuse_lake


def test_the_first_run_embeds_everything(reuse_lake: _Lake) -> None:
    # Three train images and one val image. Two train boxes and one val box.
    assert len(reuse_lake.embedder.paths) == 4
    assert len(reuse_lake.embedder.crops) == 3


def test_a_rebuild_with_no_change_embeds_nothing(reuse_lake: _Lake) -> None:
    images = reuse_lake.read_image_vectors()
    crops = reuse_lake.read_crop_vectors()

    reuse_lake.build_silver()

    assert (reuse_lake.embedder.paths, reuse_lake.embedder.crops) == ([], [])
    assert reuse_lake.read_image_vectors() == images
    assert reuse_lake.read_crop_vectors() == crops


def test_a_rebuild_on_new_code_reuses_every_vector(
    reuse_lake: _Lake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vector depends on the pixels, the crop and the model, and on no other code."""
    images = reuse_lake.read_image_vectors()
    crops = reuse_lake.read_crop_vectors()
    monkeypatch.setattr(target=silver_defs, name="SILVER_LOGIC_VERSION", value="next")

    reuse_lake.build_silver()

    assert (reuse_lake.embedder.paths, reuse_lake.embedder.crops) == ([], [])
    assert reuse_lake.read_image_vectors() == images
    assert reuse_lake.read_crop_vectors() == crops


def test_a_rebuild_leaves_no_working_file_behind(reuse_lake: _Lake) -> None:
    reuse_lake.build_silver()
    embeddings_dir = reuse_lake.resource.paths.embeddings_dir(DATASET)
    names = {
        path.relative_to(embeddings_dir).parts[0]
        for path in embeddings_dir.rglob("*")
        if path.is_file()
    }
    assert names == {"_embeddings.json", "builds", "cache"}
    cache_dir = reuse_lake.resource.paths.embeddings_dir(DATASET) / "cache"
    assert {path.suffix for path in cache_dir.rglob("*") if path.is_file()} == {
        ".parquet"
    }
    current = find_embedding_files(lake=reuse_lake.resource, name=DATASET)
    assert {path.name for path in current.rglob("*") if path.is_file()} == {
        "_build.json",
        "train.parquet",
        "val.parquet",
    }


def test_a_build_reads_the_cache_and_no_earlier_build(
    reuse_lake: _Lake, monkeypatch: pytest.MonkeyPatch
) -> None:
    crops = reuse_lake.read_crop_vectors()
    embeddings_dir = reuse_lake.resource.paths.embeddings_dir(DATASET)
    remove_tree(embeddings_dir / "builds")
    (embeddings_dir / "_embeddings.json").unlink()
    monkeypatch.setattr(target=silver_defs, name="SILVER_LOGIC_VERSION", value="next")

    reuse_lake.build_silver()

    assert (reuse_lake.embedder.paths, reuse_lake.embedder.crops) == ([], [])
    assert reuse_lake.read_crop_vectors() == crops
