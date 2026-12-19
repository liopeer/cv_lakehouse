#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The collapse maps gold boxes to targets, and joins the boxes of one target."""

from dataclasses import replace

from lakehouse_cv.transforms.export_collapse import (
    ExportMember,
    GoldBox,
    GoldMember,
    ImageCollapse,
    collapse_image_boxes,
)
from tests.export_fixture import (
    build_person_head_map,
    build_trust_policy,
    make_gold_box,
)


def _collapse(boxes: list[GoldBox]) -> ImageCollapse:
    return collapse_image_boxes(
        boxes=boxes, target_map=build_person_head_map(), policy=build_trust_policy()
    )


def test_a_man_and_a_woman_of_two_sets_are_one_person() -> None:
    # IoU 89 / 111 = 0.80. Gold keeps the siblings apart, the export joins them.
    collapse = _collapse(
        [
            make_gold_box(dataset="coco", box_id="b1", class_name="woman.n.01"),
            make_gold_box(dataset="lvis", box_id="b2", class_name="man.n.01", x=111.0),
        ]
    )
    [box] = collapse.boxes
    # LVIS ranks higher, so its geometry and its box id win.
    assert (box.box_id, box.dataset, box.x, box.target) == (
        "b2",
        "lvis",
        111.0,
        "person",
    )
    assert box.members == (
        ExportMember(dataset="coco", box_id="b1", gold_box_id="b1"),
        ExportMember(dataset="lvis", box_id="b2", gold_box_id="b2"),
    )
    assert collapse.joined == 1


def test_a_confirmation_keeps_the_member_of_its_set() -> None:
    confirmed = make_gold_box(dataset="coco", box_id="b1", class_name="person.n.01")
    collapse = _collapse(
        [
            replace(
                confirmed,
                members=(
                    *confirmed.members,
                    GoldMember(dataset="curated", box_id="b1", iou=1.0),
                ),
            )
        ]
    )
    [box] = collapse.boxes
    assert box.members == (
        ExportMember(dataset="coco", box_id="b1", gold_box_id="b1"),
        ExportMember(dataset="curated", box_id="b1", gold_box_id="b1"),
    )


def test_two_persons_of_one_set_stay_apart() -> None:
    collapse = _collapse(
        [
            make_gold_box(dataset="coco", box_id="b1", class_name="person.n.01"),
            make_gold_box(dataset="coco", box_id="b2", class_name="man.n.01", x=111.0),
        ]
    )
    assert [box.box_id for box in collapse.boxes] == ["b1", "b2"]
    assert collapse.joined == 0


def test_two_targets_stay_apart() -> None:
    collapse = _collapse(
        [
            make_gold_box(dataset="coco", box_id="b1", class_name="person.n.01"),
            make_gold_box(dataset="lvis", box_id="b2", class_name="head.n.01", x=105.0),
        ]
    )
    assert [box.target for box in collapse.boxes] == ["person", "head"]


def test_a_low_iou_stays_apart() -> None:
    # IoU 75 / 125 = 0.60, below the match IoU of 0.70.
    collapse = _collapse(
        [
            make_gold_box(dataset="coco", box_id="b1", class_name="person.n.01"),
            make_gold_box(dataset="lvis", box_id="b2", class_name="man.n.01", x=125.0),
        ]
    )
    assert len(collapse.boxes) == 2


def test_coarse_and_foreign_boxes_leave() -> None:
    collapse = _collapse(
        [
            make_gold_box(dataset="lvis", box_id="b1", class_name="organism.n.01"),
            make_gold_box(dataset="lvis", box_id="b2", class_name="car.n.01"),
            make_gold_box(dataset="lvis", box_id="b3", class_name="face.n.01"),
            make_gold_box(dataset="coco", box_id="b4", class_name="human_head.n.01"),
        ]
    )
    assert [(box.box_id, box.target) for box in collapse.boxes] == [("b4", "head")]
    assert (collapse.too_coarse, collapse.out_of_scope) == (1, 2)


def test_a_cluster_is_contested_only_when_every_box_is() -> None:
    one_contested = _collapse(
        [
            make_gold_box(
                dataset="coco", box_id="b1", class_name="woman.n.01", contested=True
            ),
            make_gold_box(dataset="lvis", box_id="b2", class_name="man.n.01", x=111.0),
        ]
    )
    both_contested = _collapse(
        [
            make_gold_box(
                dataset="coco", box_id="b1", class_name="woman.n.01", contested=True
            ),
            make_gold_box(
                dataset="lvis",
                box_id="b2",
                class_name="man.n.01",
                x=111.0,
                contested=True,
            ),
        ]
    )
    assert not one_contested.boxes[0].contested
    assert both_contested.boxes[0].contested


def test_the_licence_follows_the_winner() -> None:
    collapse = _collapse(
        [
            make_gold_box(
                dataset="coco",
                box_id="b1",
                class_name="woman.n.01",
                commercial_use=True,
            ),
            make_gold_box(
                dataset="lvis",
                box_id="b2",
                class_name="man.n.01",
                x=111.0,
                commercial_use=False,
            ),
        ]
    )
    assert not collapse.boxes[0].commercial_use
