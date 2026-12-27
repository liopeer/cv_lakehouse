#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
from pathlib import Path

import pytest

from lakehouse_core.published_files import reject_incomplete_copy
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.sources.base import RawCoverage, read_raw_images
from lakehouse_cv.sources.objects365 import Objects365Source
from lakehouse_cv.transforms.class_tables import CONFIG_CSV_DIR, ClassDecisions
from lakehouse_cv.transforms.normalization import RawImageNormalizer
from tests.fixtures import make_objects365 as _fixture
from tests.fixtures import read_class_by_source


def test_the_fixture_is_a_complete_copy(tmp_path: Path) -> None:
    reject_incomplete_copy(
        bronze_dir=Path(str(_fixture(tmp_path))),
        published_files=Objects365Source().published_files,
    )


@pytest.mark.parametrize(
    argnames=("split", "file_names"),
    argvalues=[
        (
            "train",
            [
                "patch0/objects365_v1_00000001.jpg",
                "patch16/objects365_v2_00900002.jpg",
            ],
        ),
        ("val", ["images/v1/patch0/objects365_v1_00000003.jpg"]),
    ],
)
def test_every_file_name_is_under_the_image_root(
    tmp_path: Path, split: str, file_names: list[str]
) -> None:
    source = Objects365Source()
    bronze_dir = _fixture(tmp_path)
    images = list(source.read_raw_images(bronze_dir=bronze_dir, split=split))

    assert [image.file_name for image in images] == file_names
    root = source.image_root(bronze_dir=bronze_dir, split=split)
    assert all((root / name).is_file() for name in file_names)


def test_each_image_gets_its_boxes_in_the_published_order(tmp_path: Path) -> None:
    first, second = Objects365Source().read_raw_images(
        bronze_dir=_fixture(tmp_path), split="train"
    )

    assert (first.width, first.height) == (90, 70)
    reflected, crowd, fake = first.boxes
    assert reflected.source_class == "Person"
    assert (reflected.xmin, reflected.ymin, reflected.xmax, reflected.ymax) == (
        10,
        20,
        40,
        60,
    )
    assert reflected.attrs == {"attr_is_group_of": False, "attr_is_depiction": False}
    assert crowd.attrs == {"attr_is_group_of": True, "attr_is_depiction": False}
    assert fake.attrs == {"attr_is_group_of": False, "attr_is_depiction": True}
    assert first.coverage == (
        RawCoverage(source_class="Person", status=CoverageStatus.PARTIAL),
    )
    (cat,) = second.boxes
    assert (cat.xmin, cat.ymin, cat.xmax, cat.ymax) == (1.5, 2, 11.5, 12)


def test_normalization_maps_each_category_to_its_synset(tmp_path: Path) -> None:
    source = Objects365Source()
    normalizer = RawImageNormalizer(
        dataset=source.spec.name,
        split="train",
        class_by_source=read_class_by_source(source.spec.name),
    )
    images = list(
        normalizer.normalize_to_silver_images(
            read_raw_images(source=source, bronze_dir=_fixture(tmp_path), split="train")
        )
    )

    assert [box.class_name for box in images[0].boxes] == [
        "person.n.01",
        "person.n.01",
        "cat.n.01",
    ]


def test_every_category_has_a_class() -> None:
    decisions = ClassDecisions.read_csv_files(CONFIG_CSV_DIR)
    categories = [
        row["source_class"]
        for row in decisions.source_class_map
        if row["dataset"] == "objects365"
    ]
    assert len(set(categories)) == 365
    # The labels publish these names with a space at the end.
    assert {"cigar/cigarette ", "formula 1 ", "table tennis "} <= set(categories)


def test_an_unknown_split_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(expected_exception=ValueError, match="Unknown Objects365 split"):
        Objects365Source().image_root(bronze_dir=_fixture(tmp_path), split="test")
