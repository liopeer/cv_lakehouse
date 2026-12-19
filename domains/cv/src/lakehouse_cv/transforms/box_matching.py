#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Match the boxes of different annotation sets on one image.

Gold matches along the class tree. An export matches after it maps each class to its
target, with the same class only. The matcher picks clusters and moves no box.

A cluster holds at most one box per set. Two clusters join only when every pair of their
boxes is a match at or above the threshold, so the classes of a cluster lie on one is_a
chain. The pairs join in the order of their IoU, highest first. A tie takes the lower
box ids first.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations

from lakehouse_cv.contract.class_tree import ClassTree, TreeRelation


@dataclass(frozen=True)
class MatchBox:
    dataset: str
    # Unique across every set, as `derive_box_id` writes it.
    box_id: str
    class_name: str
    x: float
    y: float
    w: float
    h: float


class PairKind(StrEnum):
    MATCH = "match"
    # The two boxes cannot join, and an overlap is a finding.
    CONFLICT = "conflict"
    NONE = "none"


Compatibility = Callable[[MatchBox, MatchBox], PairKind]
MatchThreshold = Callable[[MatchBox, MatchBox], float]


@dataclass(frozen=True)
class BoxPair:
    # The box with the lower box id comes first.
    first: MatchBox
    second: MatchBox
    iou: float


@dataclass(frozen=True)
class MatchCluster:
    # Sorted by box id.
    boxes: tuple[MatchBox, ...]
    # The IoU of each pair in the cluster, keyed by the two box ids in order.
    pair_ious: Mapping[tuple[str, str], float]

    def iou(self, *, first: MatchBox, second: MatchBox) -> float:
        if first.box_id == second.box_id:
            return 1.0
        return self.pair_ious[_order_ids(first=first, second=second)]


@dataclass(frozen=True)
class MatchResult:
    # Every box is in one cluster. Sorted by the first box id.
    clusters: tuple[MatchCluster, ...]
    # The conflict pairs at or above the threshold, sorted by box ids.
    conflicts: tuple[BoxPair, ...]


def compute_iou(*, first: MatchBox, second: MatchBox) -> float:
    inter_w = min(first.x + first.w, second.x + second.w) - max(first.x, second.x)
    inter_h = min(first.y + first.h, second.y + second.h) - max(first.y, second.y)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    intersection = inter_w * inter_h
    union = first.w * first.h + second.w * second.h - intersection
    return intersection / union if union > 0 else 0.0


def hierarchy_compatibility(tree: ClassTree) -> Compatibility:
    """Match the same class or an is_a ancestor. Siblings conflict."""

    def _compare(first: MatchBox, second: MatchBox) -> PairKind:
        relation = tree.relation(first=first.class_name, second=second.class_name)
        if relation == TreeRelation.SIBLING:
            return PairKind.CONFLICT
        if relation == TreeRelation.UNRELATED:
            return PairKind.NONE
        return PairKind.MATCH

    return _compare


def same_class_compatibility() -> Compatibility:
    def _compare(first: MatchBox, second: MatchBox) -> PairKind:
        return (
            PairKind.MATCH if first.class_name == second.class_name else PairKind.NONE
        )

    return _compare


def fixed_threshold(iou: float) -> MatchThreshold:
    def _threshold(first: MatchBox, second: MatchBox) -> float:
        return iou

    return _threshold


def match_boxes(
    *,
    boxes: Sequence[MatchBox],
    compatibility: Compatibility,
    threshold: MatchThreshold,
) -> MatchResult:
    ordered = sorted(boxes, key=lambda box: box.box_id)
    matches: dict[tuple[str, str], BoxPair] = {}
    conflicts: list[BoxPair] = []
    # A sweep along x skips the pairs that cannot overlap.
    by_x = sorted(boxes, key=lambda box: (box.x, box.box_id))
    for index, left in enumerate(by_x):
        for right in by_x[index + 1 :]:
            if right.x >= left.x + left.w:
                break
            if left.dataset == right.dataset:
                continue
            first, second = (
                (left, right) if left.box_id < right.box_id else (right, left)
            )
            iou = compute_iou(first=first, second=second)
            if iou <= 0.0:
                continue
            kind = compatibility(first, second)
            if kind == PairKind.NONE or iou < threshold(first, second):
                continue
            pair = BoxPair(first=first, second=second, iou=iou)
            if kind == PairKind.MATCH:
                matches[(first.box_id, second.box_id)] = pair
            elif kind == PairKind.CONFLICT:
                conflicts.append(pair)

    cluster_of: dict[str, list[MatchBox]] = {box.box_id: [box] for box in ordered}
    for pair in sorted(
        matches.values(),
        key=lambda pair: (-pair.iou, pair.first.box_id, pair.second.box_id),
    ):
        left = cluster_of[pair.first.box_id]
        right = cluster_of[pair.second.box_id]
        if left is right or not _can_join(left=left, right=right, matches=matches):
            continue
        joined = [*left, *right]
        for box in joined:
            cluster_of[box.box_id] = joined

    clusters: dict[int, list[MatchBox]] = {
        id(cluster): cluster for cluster in cluster_of.values()
    }
    return MatchResult(
        clusters=tuple(
            sorted(
                (
                    _build_cluster(boxes=members, matches=matches)
                    for members in clusters.values()
                ),
                key=lambda cluster: cluster.boxes[0].box_id,
            )
        ),
        conflicts=tuple(
            sorted(conflicts, key=lambda pair: (pair.first.box_id, pair.second.box_id))
        ),
    )


def _can_join(
    *,
    left: Sequence[MatchBox],
    right: Sequence[MatchBox],
    matches: Mapping[tuple[str, str], BoxPair],
) -> bool:
    if {box.dataset for box in left} & {box.dataset for box in right}:
        return False
    return all(_order_ids(first=a, second=b) in matches for a in left for b in right)


def _build_cluster(
    *, boxes: Sequence[MatchBox], matches: Mapping[tuple[str, str], BoxPair]
) -> MatchCluster:
    ordered = tuple(sorted(boxes, key=lambda box: box.box_id))
    return MatchCluster(
        boxes=ordered,
        pair_ious={
            (a.box_id, b.box_id): matches[(a.box_id, b.box_id)].iou
            for a, b in combinations(ordered, 2)
        },
    )


def _order_ids(*, first: MatchBox, second: MatchBox) -> tuple[str, str]:
    return (
        (first.box_id, second.box_id)
        if first.box_id < second.box_id
        else (second.box_id, first.box_id)
    )
