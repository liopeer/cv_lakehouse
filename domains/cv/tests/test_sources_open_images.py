#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
import io
from pathlib import Path

import pytest
from PIL import Image as PILImage
from upath import UPath

from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.sources.base import (
    RawCoverage,
    read_image_size,
    read_image_sizes,
    read_raw_images,
)
from lakehouse_cv.sources.open_images import (
    OpenImagesSource,
    build_image_file_name,
    is_instance_box,
    read_rows_by_image,
    read_verified_labels,
)
from lakehouse_cv.transforms.normalization import RawImageNormalizer
from tests.fixtures import OPEN_IMAGES_HEADER, _open_images_row, read_class_by_source
from tests.fixtures import make_open_images as _fixture


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "LabelName": "/m/0dzct",
        "IsGroupOf": "0",
        "IsDepiction": "0",
    }
    return row | overrides


def test_a_group_box_and_a_depiction_are_not_instance_boxes() -> None:
    assert is_instance_box(_row())
    assert not is_instance_box(_row(IsGroupOf="1"))
    assert not is_instance_box(_row(IsDepiction="1"))


def test_the_reader_drops_a_group_box_and_a_depiction(tmp_path: Path) -> None:
    labels = list(
        OpenImagesSource()
        .open_labelformat_reader(bronze_dir=_fixture(tmp_path), split="validation")
        .get_labels()
    )
    mids = [obj.category.name for obj in labels[0].objects]
    # The fixture holds two more face rows, one group and one depiction.
    assert mids.count("/m/0dzct") == 1


def test_scales_normalized_boxes_to_pixels(tmp_path: Path) -> None:
    labels = list(
        OpenImagesSource()
        .open_labelformat_reader(bronze_dir=_fixture(tmp_path), split="validation")
        .get_labels()
    )
    assert len(labels) == 1
    assert labels[0].image.filename == "aaa.jpg"
    face, plate, _cat = labels[0].objects
    assert (face.box.xmin, face.box.xmax) == (10.0, 20.0)
    assert (face.box.ymin, face.box.ymax) == (50.0, 100.0)
    assert (plate.box.xmax, plate.box.ymax) == (100.0, 200.0)


def test_skips_an_image_that_did_not_download(tmp_path: Path) -> None:
    reader = OpenImagesSource().open_labelformat_reader(
        bronze_dir=_fixture(tmp_path), split="validation"
    )
    assert [image.filename for image in reader.get_images()] == ["aaa.jpg"]


def test_read_rows_keeps_the_group_box_and_the_depiction(tmp_path: Path) -> None:
    source = OpenImagesSource()
    images = list(
        source.read_raw_images(bronze_dir=_fixture(tmp_path), split="validation")
    )
    assert [image.file_name for image in images] == ["aaa.jpg"]

    flags = [
        (box.attrs["attr_is_group_of"], box.attrs["attr_is_depiction"])
        for box in images[0].boxes
    ]
    assert flags == [
        (False, False),
        (False, False),
        (False, False),
        (True, False),
        (False, True),
    ]


def test_silver_maps_every_mid_to_its_synset(tmp_path: Path) -> None:
    source = OpenImagesSource()
    normalizer = RawImageNormalizer(
        dataset=source.spec.name,
        split="validation",
        class_by_source=read_class_by_source(source.spec.name),
    )
    images = list(
        normalizer.normalize_to_silver_images(
            read_raw_images(
                source=source, bronze_dir=_fixture(tmp_path), split="validation"
            )
        )
    )
    names = [box.class_name for image in images for box in image.boxes]
    # The crowd box and the depiction are faces too. Gold is where they drop out.
    assert names == [
        "face.n.01",
        "license_plate.n.01",
        "cat.n.01",
        "face.n.01",
        "face.n.01",
    ]


@pytest.mark.parametrize(
    argnames="mid",
    # Man, Woman, Boy and Girl, the children of Person in the class hierarchy.
    argvalues=["/m/04yx4", "/m/03bt1vf", "/m/01bl7v", "/m/05r655"],
)
def test_every_child_of_person_maps_below_person(mid: str) -> None:
    assert read_class_by_source("open_images")[mid] in {
        "man.n.01",
        "woman.n.01",
        "male_child.n.01",
        "female_child.n.01",
    }


def test_a_train_image_lives_in_the_shard_of_its_first_digit(tmp_path: Path) -> None:
    """The CVDF tars unpack train into train_0 to train_f."""
    images = list(
        OpenImagesSource().read_raw_images(bronze_dir=_fixture(tmp_path), split="train")
    )
    assert [image.file_name for image in images] == ["train_d/d1e.jpg"]
    assert build_image_file_name(split="validation", image_id="d1e") == "d1e.jpg"


def test_rejects_a_csv_that_is_not_grouped_by_image(tmp_path: Path) -> None:
    annotation_file = tmp_path / "boxes.csv"
    annotation_file.write_text(
        "\n".join(
            [
                OPEN_IMAGES_HEADER,
                _open_images_row(image_id="aaa", mid="/m/0dzct", box="0,1,0,1"),
                _open_images_row(image_id="bbb", mid="/m/0dzct", box="0,1,0,1"),
                _open_images_row(image_id="aaa", mid="/m/0dzct", box="0,1,0,1"),
            ]
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="aaa repeats"):
        list(read_rows_by_image(UPath(annotation_file)))


def test_the_verified_labels_claim_coverage_in_any_order(tmp_path: Path) -> None:
    images = list(
        OpenImagesSource().read_raw_images(
            bronze_dir=_fixture(tmp_path), split="validation"
        )
    )
    (image,) = images
    assert sorted(
        image.coverage, key=lambda claim: (claim.source_class, claim.status)
    ) == [
        RawCoverage(source_class="/m/01jfm_", status=CoverageStatus.EXHAUSTIVE),
        RawCoverage(source_class="/m/04yx4", status=CoverageStatus.ABSENT),
        RawCoverage(source_class="/m/0dzct", status=CoverageStatus.EXHAUSTIVE),
        RawCoverage(source_class="/m/0dzct", status=CoverageStatus.PARTIAL),
        RawCoverage(source_class="/m/0unmapped", status=CoverageStatus.EXHAUSTIVE),
    ]


def test_an_image_without_a_verified_label_claims_nothing(tmp_path: Path) -> None:
    labels = read_verified_labels(
        _fixture(tmp_path) / "test-annotations-human-imagelabels-boxable.csv"
    )
    assert labels.build_coverage("ccc") == ()


def test_image_sizes_keep_their_order_and_skip_a_missing_file(tmp_path: Path) -> None:
    sizes = [(30, 20), (10, 40), (64, 64)]
    paths = []
    for index, size in enumerate(sizes):
        path = tmp_path / f"{index}.jpg"
        PILImage.new(mode="RGB", size=size).save(path)
        paths.append(UPath(path))
    paths.insert(1, UPath(tmp_path / "missing.jpg"))

    assert read_image_sizes(paths) == [(30, 20), None, (10, 40), (64, 64)]


def test_an_image_size_reads_past_a_long_header_on_an_object_store() -> None:
    path = UPath("memory://bucket/long_header.jpg")
    buffer = io.BytesIO()
    PILImage.new(mode="RGB", size=(48, 32)).save(
        buffer, format="JPEG", icc_profile=b"\0" * 200_000
    )
    path.write_bytes(buffer.getvalue())

    assert read_image_size(path) == (48, 32)
