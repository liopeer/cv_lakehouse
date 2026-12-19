#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The matcher joins boxes of different sets in IoU order, by complete linkage."""

import pytest

from lakehouse_cv.transforms.box_matching import (
    MatchBox,
    compute_iou,
    fixed_threshold,
    hierarchy_compatibility,
    match_boxes,
    same_class_compatibility,
)
from tests.gold_merge_fixture import build_class_tree


def _box(
    *, dataset: str, box_id: str, class_name: str = "person.n.01", x: float = 100.0
) -> MatchBox:
    return MatchBox(
        dataset=dataset, box_id=box_id, class_name=class_name, x=x, y=0, w=100, h=100
    )


def _cluster_ids(boxes: list[MatchBox], iou: float = 0.7) -> list[tuple[str, ...]]:
    result = match_boxes(
        boxes=boxes,
        compatibility=hierarchy_compatibility(build_class_tree()),
        threshold=fixed_threshold(iou),
    )
    return [tuple(box.box_id for box in cluster.boxes) for cluster in result.clusters]


def test_the_iou_of_shifted_boxes() -> None:
    first = _box(dataset="a", box_id="1")
    assert compute_iou(first=first, second=_box(dataset="b", box_id="2", x=125)) == (
        pytest.approx(0.6)
    )
    assert compute_iou(first=first, second=_box(dataset="b", box_id="2", x=200)) == 0


def test_boxes_of_one_set_never_join() -> None:
    assert _cluster_ids(
        [_box(dataset="a", box_id="1"), _box(dataset="a", box_id="2", x=101)]
    ) == [("1",), ("2",)]


def test_a_cluster_needs_every_pair_above_the_threshold() -> None:
    # a-b and b-c match. a-c is below the threshold, so c stays out.
    boxes = [
        _box(dataset="a", box_id="1", x=100),
        _box(dataset="b", box_id="2", x=110),
        _box(dataset="c", box_id="3", x=120),
    ]
    assert _cluster_ids(boxes, iou=0.75) == [("1", "2"), ("3",)]


def test_a_cluster_holds_one_is_a_chain() -> None:
    # A baby and a person join, and a car does not.
    boxes = [
        _box(dataset="a", box_id="1", class_name="person.n.01"),
        _box(dataset="b", box_id="2", class_name="baby.n.01", x=101),
        _box(dataset="c", box_id="3", class_name="car.n.01", x=102),
    ]
    assert _cluster_ids(boxes) == [("1", "2"), ("3",)]


def test_siblings_conflict() -> None:
    result = match_boxes(
        boxes=[
            _box(dataset="a", box_id="1", class_name="car.n.01"),
            _box(dataset="b", box_id="2", class_name="truck.n.01", x=101),
        ],
        compatibility=hierarchy_compatibility(build_class_tree()),
        threshold=fixed_threshold(0.7),
    )
    assert len(result.clusters) == 2
    assert [(pair.first.box_id, pair.second.box_id) for pair in result.conflicts] == [
        ("1", "2")
    ]


def test_same_class_compatibility_matches_one_class_only() -> None:
    result = match_boxes(
        boxes=[
            _box(dataset="a", box_id="1", class_name="person.n.01"),
            _box(dataset="b", box_id="2", class_name="baby.n.01", x=101),
            _box(dataset="c", box_id="3", class_name="person.n.01", x=102),
        ],
        compatibility=same_class_compatibility(),
        threshold=fixed_threshold(0.7),
    )
    assert [
        tuple(box.box_id for box in cluster.boxes) for cluster in result.clusters
    ] == [("1", "3"), ("2",)]
    assert not result.conflicts


def test_the_cluster_keeps_the_iou_of_each_pair() -> None:
    first = _box(dataset="a", box_id="1")
    second = _box(dataset="b", box_id="2", x=125)
    result = match_boxes(
        boxes=[second, first],
        compatibility=same_class_compatibility(),
        threshold=fixed_threshold(0.5),
    )
    (cluster,) = result.clusters
    assert cluster.iou(first=second, second=first) == pytest.approx(0.6)
    assert cluster.iou(first=first, second=first) == 1.0


def test_the_input_order_does_not_change_the_result() -> None:
    boxes = [
        _box(dataset="a", box_id="1", x=100),
        _box(dataset="b", box_id="2", x=90),
        _box(dataset="b", box_id="3", x=110),
        _box(dataset="c", box_id="4", x=100),
    ]
    assert _cluster_ids(boxes) == _cluster_ids(list(reversed(boxes)))
    assert _cluster_ids(boxes) == [("1", "2", "4"), ("3",)]
