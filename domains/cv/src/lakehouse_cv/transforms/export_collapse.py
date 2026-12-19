#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Collapse the gold boxes of one image to the targets of an export.

Two gold boxes stay apart in gold when their classes differ, such as a man and a woman
of two sets. Both are a person in an export, so the export reruns the matcher of gold
with the same target only. It picks a gold box, and moves no box. See ADR 0027.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lakehouse_cv.transforms.box_matching import (
    MatchBox,
    MatchCluster,
    match_boxes,
    same_class_compatibility,
)
from lakehouse_cv.transforms.export_targets import ClassScope, TargetMap
from lakehouse_cv.transforms.trust_merge import TrustPolicy


@dataclass(frozen=True)
class GoldMember:
    dataset: str
    box_id: str
    # The IoU with the winner of its gold box.
    iou: float


@dataclass(frozen=True)
class GoldBox:
    """A row of the gold table `boxes`, with the set of its winner."""

    box_id: str
    image_key: str
    # The set of the winner, so the set whose box the gold box is.
    dataset: str
    class_name: str
    x: float
    y: float
    w: float
    h: float
    members: tuple[GoldMember, ...]
    contested: bool
    commercial_use: bool

    def to_match_box(self, target: str) -> MatchBox:
        return MatchBox(
            dataset=self.dataset,
            box_id=self.box_id,
            class_name=target,
            x=self.x,
            y=self.y,
            w=self.w,
            h=self.h,
        )


@dataclass(frozen=True)
class ExportMember:
    dataset: str
    box_id: str
    # The gold box that held the member.
    gold_box_id: str


@dataclass(frozen=True)
class ExportBox:
    # The box id of the most trusted gold box of the cluster.
    box_id: str
    image_key: str
    target: str
    # The gold class and the set of that gold box.
    class_name: str
    dataset: str
    x: float
    y: float
    w: float
    h: float
    # Sorted by box id and set.
    members: tuple[ExportMember, ...]
    contested: bool
    commercial_use: bool


@dataclass(frozen=True)
class ImageCollapse:
    # Sorted by box id.
    boxes: tuple[ExportBox, ...]
    too_coarse: int
    out_of_scope: int
    # The gold boxes that joined a more trusted gold box.
    joined: int


def collapse_image_boxes(
    *, boxes: Sequence[GoldBox], target_map: TargetMap, policy: TrustPolicy
) -> ImageCollapse:
    """Collapse the gold boxes of one image.

    The IoU threshold of a pair is the one of gold for the two gold classes. The policy
    holds every set of the pixel group.
    """
    too_coarse = 0
    out_of_scope = 0
    in_scope: dict[str, tuple[GoldBox, str]] = {}
    for box in boxes:
        target = target_map.find_target(box.class_name)
        if target is not None:
            in_scope[box.box_id] = (box, target)
        elif target_map.find_scope(box.class_name) == ClassScope.TOO_COARSE:
            too_coarse += 1
        else:
            out_of_scope += 1

    def _threshold(first: MatchBox, second: MatchBox) -> float:
        return policy.match_iou(
            first=in_scope[first.box_id][0].class_name,
            second=in_scope[second.box_id][0].class_name,
        )

    result = match_boxes(
        boxes=[box.to_match_box(target) for box, target in in_scope.values()],
        compatibility=same_class_compatibility(),
        threshold=_threshold,
    )
    collapsed = [
        _collapse_cluster(cluster=cluster, in_scope=in_scope, policy=policy)
        for cluster in result.clusters
    ]
    return ImageCollapse(
        boxes=tuple(sorted(collapsed, key=lambda box: box.box_id)),
        too_coarse=too_coarse,
        out_of_scope=out_of_scope,
        joined=len(in_scope) - len(collapsed),
    )


def _collapse_cluster(
    *,
    cluster: MatchCluster,
    in_scope: Mapping[str, tuple[GoldBox, str]],
    policy: TrustPolicy,
) -> ExportBox:
    gold_boxes = [in_scope[box.box_id][0] for box in cluster.boxes]
    winner = min(
        gold_boxes,
        key=lambda box: (
            -policy.rank(dataset=box.dataset, class_name=box.class_name),
            box.dataset,
            box.box_id,
        ),
    )
    # A confirmation is a member `curated` with the box id of a member of another set.
    members = {
        (member.box_id, member.dataset): ExportMember(
            dataset=member.dataset, box_id=member.box_id, gold_box_id=box.box_id
        )
        for box in gold_boxes
        for member in box.members
    }
    return ExportBox(
        box_id=winner.box_id,
        image_key=winner.image_key,
        target=in_scope[winner.box_id][1],
        class_name=winner.class_name,
        dataset=winner.dataset,
        x=winner.x,
        y=winner.y,
        w=winner.w,
        h=winner.h,
        members=tuple(members[key] for key in sorted(members)),
        contested=all(box.contested for box in gold_boxes),
        commercial_use=winner.commercial_use,
    )
