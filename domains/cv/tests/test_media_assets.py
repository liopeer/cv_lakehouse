#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The media assets on a lake of linked fixture copies."""

from __future__ import annotations

import pyarrow.parquet as pq
from upath import UPath

from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.manifests import MEDIA_MANIFEST, MediaManifest, build_dir
from lakehouse_cv.contract.media_tables import image_files_file, media_images_file
from lakehouse_cv.defs.media import build_image_files_asset, build_media_images_asset
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources.source_registry import IMAGE_SOURCES
from tests.lake_runs import materialize_assets, materialize_bronze_links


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
