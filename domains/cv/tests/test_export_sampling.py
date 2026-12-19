#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The splits sample by hash rank, stay disjoint, and fail on too few images."""

import hashlib
from typing import Any

import pytest

from lakehouse_cv.contract.export_specs import CoveragePolicy, ExportSpec
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.transforms.export_coverage import ImageLabels
from lakehouse_cv.transforms.export_sampling import (
    CandidateImage,
    OverlappingSplitsError,
    SelectedImage,
    TooFewImagesError,
    assert_disjoint_splits,
    fill_splits,
    rank_image,
)
from tests.export_fixture import make_export_box


def _image_key(index: int) -> str:
    return hashlib.sha256(str(index).encode()).hexdigest()


def _candidates(
    *, group: str, count: int, role: SplitRole = SplitRole.TRAIN, start: int = 0
) -> list[CandidateImage]:
    return [
        CandidateImage(image_key=_image_key(index), group=group, role=role)
        for index in range(start, start + count)
    ]


def _labels(*, with_box: bool) -> ImageLabels:
    return ImageLabels(
        boxes=(make_export_box(),) if with_box else (),
        neg_targets=(),
        not_exhaustive_targets=(),
        unknown_targets=(),
        dropped_licence=0,
        dropped_small=0,
        dropped_contested=0,
        contested_kept=0,
    )


class FakeLabeler:
    """Label every image with a box, apart from the keys it leaves out or empties."""

    def __init__(
        self,
        *,
        left_out: frozenset[str] = frozenset(),
        empty: frozenset[str] = frozenset(),
    ) -> None:
        self.left_out = left_out
        self.empty = empty
        self.calls: list[tuple[str, CoveragePolicy]] = []

    def __call__(
        self, *, image: CandidateImage, policy: CoveragePolicy
    ) -> ImageLabels | None:
        self.calls.append((image.image_key, policy))
        if image.image_key in self.left_out:
            return None
        return _labels(with_box=image.image_key not in self.empty)


def _spec(*, seed: int = 7, splits: dict[str, Any]) -> ExportSpec:
    return ExportSpec.model_validate(
        {
            "name": "person_head",
            "seed": seed,
            "classes": {"person": ["person.n.01"]},
            "splits": splits,
        }
    )


def _train(images: int | str, *, select: str = "with_classes") -> dict[str, Any]:
    return {
        "coverage": "lenient",
        "sources": [{"group": "coco", "images": images, "select": select}],
    }


def _keys(images: list[SelectedImage]) -> list[str]:
    return [image.image.image_key for image in images]


def _fill(
    *,
    spec: ExportSpec,
    candidates: dict[str, list[CandidateImage]],
    left_out: frozenset[str] = frozenset(),
    empty: frozenset[str] = frozenset(),
) -> dict[SplitRole, list[SelectedImage]]:
    return fill_splits(
        spec=spec,
        candidates_by_group=candidates,
        label=FakeLabeler(left_out=left_out, empty=empty),
    )


def test_the_rank_is_the_sha256_of_seed_and_key() -> None:
    assert rank_image(seed=7, image_key="ab") == hashlib.sha256(b"7\0ab").hexdigest()


def test_a_smaller_count_takes_a_subset_in_rank_order() -> None:
    candidates = {"coco": _candidates(group="coco", count=10)}
    two = _keys(
        _fill(spec=_spec(splits={"train": _train(2)}), candidates=candidates)[
            SplitRole.TRAIN
        ]
    )
    four = _keys(
        _fill(spec=_spec(splits={"train": _train(4)}), candidates=candidates)[
            SplitRole.TRAIN
        ]
    )
    assert four[:2] == two
    assert four == sorted(four, key=lambda key: rank_image(seed=7, image_key=key))


def test_the_seed_decides_the_sample() -> None:
    candidates = {"coco": _candidates(group="coco", count=40)}
    first = _fill(spec=_spec(splits={"train": _train(5)}), candidates=candidates)
    again = _fill(spec=_spec(splits={"train": _train(5)}), candidates=candidates)
    other = _fill(
        spec=_spec(seed=8, splits={"train": _train(5)}), candidates=candidates
    )
    assert _keys(first[SplitRole.TRAIN]) == _keys(again[SplitRole.TRAIN])
    assert set(_keys(first[SplitRole.TRAIN])) != set(_keys(other[SplitRole.TRAIN]))


def test_the_input_order_changes_nothing() -> None:
    candidates = _candidates(group="coco", count=10)
    spec = _spec(splits={"train": _train(3)})
    forward = _fill(spec=spec, candidates={"coco": candidates})
    backward = _fill(spec=spec, candidates={"coco": candidates[::-1]})
    assert _keys(forward[SplitRole.TRAIN]) == _keys(backward[SplitRole.TRAIN])


def test_too_few_images_fail_with_the_count() -> None:
    candidates = {"coco": _candidates(group="coco", count=3)}
    with pytest.raises(
        TooFewImagesError, match="asks 5 images of the group coco, and 3"
    ):
        _fill(spec=_spec(splits={"train": _train(5)}), candidates=candidates)


def test_all_takes_every_eligible_image() -> None:
    candidates = {"coco": _candidates(group="coco", count=6)}
    left_out = frozenset({_image_key(0)})
    empty = frozenset({_image_key(1)})
    with_classes = _fill(
        spec=_spec(splits={"train": _train("all")}),
        candidates=candidates,
        left_out=left_out,
        empty=empty,
    )
    random = _fill(
        spec=_spec(splits={"train": _train("all", select="random")}),
        candidates=candidates,
        left_out=left_out,
        empty=empty,
    )
    assert len(with_classes[SplitRole.TRAIN]) == 4
    assert len(random[SplitRole.TRAIN]) == 5


def test_the_splits_fill_in_order_and_stay_disjoint() -> None:
    candidates = {
        "open_images": [
            *_candidates(group="open_images", count=4, role=SplitRole.TEST),
            *_candidates(group="open_images", count=8, start=4),
        ]
    }
    spec = _spec(
        splits={
            "train": {
                "coverage": "lenient",
                "sources": [{"group": "open_images", "images": "all"}],
            },
            "test": {
                "coverage": "strict",
                "sources": [{"group": "open_images", "images": 3, "roles": ["test"]}],
            },
        }
    )
    labeler = FakeLabeler()
    splits = fill_splits(spec=spec, candidates_by_group=candidates, label=labeler)
    test_keys = _keys(splits[SplitRole.TEST])
    train_keys = _keys(splits[SplitRole.TRAIN])
    assert all(image.image.role == SplitRole.TEST for image in splits[SplitRole.TEST])
    assert len(test_keys) == 3
    # A public test image that the test split did not take can train.
    assert len(train_keys) == 9
    assert not set(test_keys) & set(train_keys)
    # The test split labels with its own policy, and never labels a train-only image.
    assert {policy for _, policy in labeler.calls[:3]} == {CoveragePolicy.STRICT}


def test_an_image_in_two_groups_goes_to_the_first_source() -> None:
    shared = _candidates(group="coco", count=3)
    candidates = {
        "coco": shared,
        "open_images": [
            CandidateImage(
                image_key=image.image_key, group="open_images", role=image.role
            )
            for image in shared
        ],
    }
    spec = _spec(
        splits={
            "train": {
                "coverage": "lenient",
                "sources": [
                    {"group": "coco", "images": 3},
                    {"group": "open_images", "images": "all"},
                ],
            }
        }
    )
    splits = _fill(spec=spec, candidates=candidates)
    assert [image.image.group for image in splits[SplitRole.TRAIN]] == ["coco"] * 3


def test_an_overlap_fails() -> None:
    with pytest.raises(OverlappingSplitsError, match="1 images are in two splits"):
        assert_disjoint_splits({"test": ["k1", "k2"], "train": ["k3", "k2"]})
    assert_disjoint_splits({"test": ["k1"], "train": ["k2"]})
