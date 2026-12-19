#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
from pathlib import Path

import pytest
from upath import UPath

from lakehouse_core.published_files import reject_incomplete_copy
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.sources.base import RawCoverage
from lakehouse_cv.sources.coco_json import read_coco_categories
from lakehouse_cv.sources.lvis import LvisSource, build_lvis_coverage
from tests.fixtures import make_lvis as _fixture


def test_the_fixture_is_a_complete_copy(tmp_path: Path) -> None:
    reject_incomplete_copy(
        bronze_dir=Path(str(_fixture(tmp_path))),
        published_files=LvisSource().published_files,
    )


def test_a_file_name_keeps_its_coco_folder(tmp_path: Path) -> None:
    """An image of the LVIS val split can be in train2017 of COCO."""
    images = list(
        LvisSource().read_raw_images(bronze_dir=_fixture(tmp_path), split="val")
    )

    assert [image.file_name for image in images] == ["train2017/000000000002.jpg"]
    assert images[0].boxes == ()


def test_reads_the_plate_and_the_person(tmp_path: Path) -> None:
    (image,) = LvisSource().read_raw_images(
        bronze_dir=_fixture(tmp_path), split="train"
    )

    plate, person = image.boxes
    assert plate.source_class == "license_plate"
    assert (plate.xmin, plate.ymin, plate.xmax, plate.ymax) == (50, 50, 70, 60)
    assert person.source_class == "person"


def test_the_images_are_in_another_bronze(tmp_path: Path) -> None:
    source = LvisSource()
    assert source.image_source_name == "coco"
    with pytest.raises(TypeError, match="bronze/coco"):
        source.image_root(bronze_dir=_fixture(tmp_path), split="train")


def test_the_categories_are_read_without_the_rest_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "lvis_v1_val.json"
    path.write_text('{"categories": [{"id": 1, "name": "person"}], "annotations": [')

    assert read_coco_categories(UPath(path)) == [{"id": 1, "name": "person"}]


def test_the_claims_of_lvis_follow_its_lists(tmp_path: Path) -> None:
    bronze = _fixture(tmp_path)
    (train,) = LvisSource().read_raw_images(bronze_dir=bronze, split="train")
    (val,) = LvisSource().read_raw_images(bronze_dir=bronze, split="val")

    assert train.coverage == (
        RawCoverage(source_class="license_plate", status=CoverageStatus.EXHAUSTIVE),
        RawCoverage(source_class="person", status=CoverageStatus.PARTIAL),
    )
    assert val.coverage == (
        RawCoverage(source_class="license_plate", status=CoverageStatus.ABSENT),
    )


def test_a_category_that_is_not_exhaustive_is_partial_even_with_a_box() -> None:
    coverage = build_lvis_coverage(
        image={"neg_category_ids": [3], "not_exhaustive_category_ids": [1, 2]},
        present_category_ids={1},
        class_name_by_id={1: "a", 2: "b", 3: "c"},
    )
    assert coverage == (
        RawCoverage(source_class="a", status=CoverageStatus.PARTIAL),
        RawCoverage(source_class="b", status=CoverageStatus.PARTIAL),
        RawCoverage(source_class="c", status=CoverageStatus.ABSENT),
    )
