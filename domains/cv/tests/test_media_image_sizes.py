#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Silver takes the image sizes from media/image_files, and reads no image file."""

from pathlib import Path

import pytest
from upath import UPath

from lakehouse_core.bronze_manifest import BRONZE_MANIFEST
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.manifests import (
    MEDIA_MANIFEST,
    CvBronzeManifest,
    MediaManifest,
    build_dir,
)
from lakehouse_cv.defs import silver as silver_defs
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources import base
from lakehouse_cv.sources.base import ImageSizeSource, read_raw_images
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.layer_builds import read_silver_manifest
from lakehouse_cv.transforms.media_image_sizes import (
    MediaImageSizeReader,
    read_media_image_sizes,
)
from tests.lake_runs import (
    materialize_assets,
    materialize_bronze_links,
    materialize_config_classes,
    materialize_inputs,
    materialize_wordnet,
    run_assets,
)

SIZE_SOURCES = ("open_images", "wider_face", "pp4av")


def _read_media_build_id(*, lake: CvLakeResource, name: str) -> str:
    return read_manifest(
        path=lake.paths.media_dir("image_files") / name / MEDIA_MANIFEST,
        model=MediaManifest,
    ).build_id


def _open_media_reader(
    *, lake: CvLakeResource, name: str, copy_dir: UPath
) -> MediaImageSizeReader:
    layer_dir = lake.paths.media_dir("image_files") / name
    return MediaImageSizeReader(
        copy_dir=copy_dir,
        size_by_file_name=read_media_image_sizes(
            store=lake.store,
            build_dir=build_dir(
                layer_dir=layer_dir, build_id=_read_media_build_id(lake=lake, name=name)
            ),
        ),
    )


def test_only_the_sources_that_read_sizes_from_files_take_them_from_media() -> None:
    assert {
        name
        for name, source in SOURCE_BY_NAME.items()
        if isinstance(source, ImageSizeSource)
    } == set(SIZE_SOURCES)


@pytest.mark.parametrize("name", SIZE_SOURCES)
def test_the_media_sizes_give_the_raw_images_that_the_files_give(
    lake: CvLakeResource,
    bronze_sources: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    source = SOURCE_BY_NAME[name]
    bronze = read_manifest(
        path=lake.paths.bronze_dir(name) / BRONZE_MANIFEST, model=CvBronzeManifest
    )
    copy_dir = lake.store.resolve(bronze.path)
    from_files = {
        split: list(read_raw_images(source=source, bronze_dir=copy_dir, split=split))
        for split in bronze.splits
    }

    def _refuse_to_read(path: UPath) -> tuple[int, int]:
        raise AssertionError(f"Read the image file {path}")

    monkeypatch.setattr(target=base, name="read_image_size", value=_refuse_to_read)
    reader = _open_media_reader(lake=lake, name=name, copy_dir=copy_dir)
    from_media = {
        split: list(
            read_raw_images(
                source=source, bronze_dir=copy_dir, split=split, image_sizes=reader
            )
        )
        for split in bronze.splits
    }

    assert any(from_files.values())
    assert from_media == from_files
    assert reader.num_unreadable == 0


def test_the_media_reader_skips_a_missing_and_an_unreadable_file() -> None:
    copy_dir = UPath("memory://lake/bronze")
    reader = MediaImageSizeReader(
        copy_dir=copy_dir,
        size_by_file_name={"a.jpg": (30, 20), "broken.jpg": None},
    )

    sizes = reader.read_sizes(
        [copy_dir / "a.jpg", copy_dir / "broken.jpg", copy_dir / "gone.jpg"]
    )

    assert sizes == [(30, 20), None, None]
    assert (reader.num_missing, reader.num_unreadable) == (1, 1)


def test_the_media_reader_rejects_a_file_outside_its_copy() -> None:
    reader = MediaImageSizeReader(
        copy_dir=UPath("memory://lake/bronze"), size_by_file_name={}
    )
    with pytest.raises(ValueError, match="not under the bronze copy"):
        reader.read_sizes([UPath("memory://lake/other/a.jpg")])


def test_silver_records_the_media_build_that_gave_the_sizes(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(
        lake=lake,
        assets=[
            silver_defs.build_silver_asset(name) for name in ("wider_face", "coco")
        ],
    )

    wider_face = read_silver_manifest(paths=lake.paths, name="wider_face")
    assert wider_face.image_files_build_id == _read_media_build_id(
        lake=lake, name="wider_face"
    )
    assert (
        read_silver_manifest(paths=lake.paths, name="coco").image_files_build_id is None
    )


def test_silver_fails_without_a_media_build(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_bronze_links(lake=lake, sources=bronze_sources)
    materialize_wordnet(lake=lake, wordnet_dir=bronze_sources["wordnet"])
    materialize_config_classes(lake=lake, csv_dir=bronze_sources["class_decisions"])

    with pytest.raises(Exception, match="media/image_files/wider_face has no build"):
        run_assets(lake=lake, assets=[silver_defs.build_silver_asset("wider_face")])
