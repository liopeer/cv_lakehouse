#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Merge the boxes of every annotation set on one image, by trust.

Gold picks the geometry of one member box and moves no box. The most trusted member for
its class wins, and a curated box always wins. The class is the most specific class of
the members that agree with the winner at the uplift IoU, when the crop vector agrees
too. A box is never dropped because another set lacks it. It is contested when a more
trusted set covers its class there.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, Self

from lakehouse_cv.contract.class_tree import ClassTree, TreeRelation
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.deployment_settings import CURATED_DATASET, TrustSettings
from lakehouse_cv.contract.merge_vocabulary import BoxResolution, FindingCheck
from lakehouse_cv.transforms.box_matching import (
    MatchBox,
    MatchCluster,
    MatchThreshold,
    compute_iou,
    hierarchy_compatibility,
    match_boxes,
)
from lakehouse_cv.transforms.uplift_embedding_check import (
    CropKey,
    EmbeddingIndex,
    UpliftDecision,
    UpliftOutcome,
    check_uplift,
    describe_rejection,
)


@dataclass(frozen=True)
class MergeBox:
    dataset: str
    box_id: str
    class_name: str
    x: float
    y: float
    w: float
    h: float
    # The licence of the set.
    commercial_use: bool
    # A curated box names the member boxes that it replaces. They leave the merge, and
    # their classes still refine the class of the curated box.
    supersedes: tuple[str, ...] = ()

    def to_match_box(self) -> MatchBox:
        return MatchBox(
            dataset=self.dataset,
            box_id=self.box_id,
            class_name=self.class_name,
            x=self.x,
            y=self.y,
            w=self.w,
            h=self.h,
        )


@dataclass(frozen=True)
class MergeMember:
    dataset: str
    box_id: str
    # The IoU with the winner. The winner has 1.0.
    iou: float


@dataclass(frozen=True)
class MergedBox:
    # The box id of the winner, so a merged box is a silver or a curated box.
    box_id: str
    dataset: str
    class_name: str
    x: float
    y: float
    w: float
    h: float
    resolution: BoxResolution
    # Sorted by box id and set. Holds the winner, every superseded box, and a member
    # `curated` for each member box that a curator confirmed.
    members: tuple[MergeMember, ...]
    contested: bool
    commercial_use: bool


@dataclass(frozen=True)
class MergeFinding:
    check: FindingCheck
    box_id: str | None
    detail: str


@dataclass(frozen=True)
class ImageMerge:
    image_key: str
    # Sorted by box id.
    boxes: tuple[MergedBox, ...]
    findings: tuple[MergeFinding, ...]
    # One per box whose class an uplift can refine, sorted by box id. A curated box
    # has none.
    uplift_decisions: tuple[UpliftDecision, ...] = ()


class CoverageLookup(Protocol):
    def find_status(self, *, dataset: str, class_name: str) -> CoverageStatus | None:
        """Return the claim of the set for the class on this image. None is unknown."""
        ...


@dataclass(frozen=True)
class MappedCoverage(CoverageLookup):
    statuses: Mapping[tuple[str, str], CoverageStatus]

    def find_status(self, *, dataset: str, class_name: str) -> CoverageStatus | None:
        return self.statuses.get((dataset, class_name))


@dataclass(frozen=True)
class TrustPolicy:
    tree: ClassTree
    set_names: frozenset[str]
    default_ranks: Mapping[str, int]
    # The rank of each set per root of a class subtree.
    class_ranks: Mapping[str, Mapping[str, int]]
    match_iou_default: float
    uplift_iou_default: float
    match_iou_overrides: Mapping[str, float]
    uplift_iou_overrides: Mapping[str, float]
    embedding_check: bool
    embedding_uplift_margin: float
    # The matcher asks for the same classes on every pair of boxes.
    _cache: dict[tuple[str, str, str], float] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def from_settings(
        cls, *, trust: TrustSettings, tree: ClassTree, set_names: Collection[str]
    ) -> Self:
        """Check the settings against the sets of a group and the classes.

        Every set but curated needs a default rank. A rank of a set outside the group
        is left out.
        """
        names = frozenset(set_names)
        problems: list[str] = []
        default_ranks: dict[str, int] = {}
        class_ranks: dict[str, dict[str, int]] = {}
        for rank in trust.ranks:
            if rank.class_name is not None and rank.class_name not in tree.names:
                problems.append(f"The rank of {rank.dataset} names {rank.class_name}.")
            if rank.dataset not in names:
                continue
            if rank.class_name is None:
                default_ranks[rank.dataset] = rank.rank
            else:
                class_ranks.setdefault(rank.dataset, {})[rank.class_name] = rank.rank
        problems += [
            f"The set {name} has no default rank."
            for name in sorted(names - default_ranks.keys() - {CURATED_DATASET})
        ]
        problems += [
            f"A class override names {override.class_name}."
            for override in trust.class_overrides
            if override.class_name not in tree.names
        ]
        if problems:
            raise ValueError(" ".join(problems))
        return cls(
            tree=tree,
            set_names=names,
            default_ranks=default_ranks,
            class_ranks=class_ranks,
            match_iou_default=trust.match_iou,
            uplift_iou_default=trust.uplift_iou,
            match_iou_overrides={
                override.class_name: override.match_iou
                for override in trust.class_overrides
                if override.match_iou is not None
            },
            uplift_iou_overrides={
                override.class_name: override.uplift_iou
                for override in trust.class_overrides
                if override.uplift_iou is not None
            },
            embedding_check=trust.embedding_check,
            embedding_uplift_margin=trust.embedding_uplift_margin,
        )

    def rank(self, *, dataset: str, class_name: str) -> float:
        if dataset == CURATED_DATASET:
            return math.inf
        key = ("rank", dataset, class_name)
        if key not in self._cache:
            ranks = self.class_ranks.get(dataset, {})
            root = self.tree.nearest_ancestor_or_self(name=class_name, candidates=ranks)
            self._cache[key] = (
                ranks[root] if root is not None else self.default_ranks[dataset]
            )
        return self._cache[key]

    def match_iou(self, *, first: str, second: str) -> float:
        """Take the override of the more specific class. Siblings take the higher."""
        relation = self.tree.relation(first=first, second=second)
        if relation == TreeRelation.ANCESTOR:
            return self._find_match_iou(second)
        if relation in (TreeRelation.SAME, TreeRelation.DESCENDANT):
            return self._find_match_iou(first)
        return max(self._find_match_iou(first), self._find_match_iou(second))

    def uplift_iou(self, class_name: str) -> float:
        key = ("uplift_iou", "", class_name)
        if key not in self._cache:
            root = self.tree.nearest_ancestor_or_self(
                name=class_name, candidates=self.uplift_iou_overrides
            )
            self._cache[key] = (
                self.uplift_iou_default
                if root is None
                else self.uplift_iou_overrides[root]
            )
        return self._cache[key]

    def match_threshold(self) -> MatchThreshold:
        def _threshold(first: MatchBox, second: MatchBox) -> float:
            return self.match_iou(first=first.class_name, second=second.class_name)

        return _threshold

    def _find_match_iou(self, class_name: str) -> float:
        key = ("match_iou", "", class_name)
        if key not in self._cache:
            root = self.tree.nearest_ancestor_or_self(
                name=class_name, candidates=self.match_iou_overrides
            )
            self._cache[key] = (
                self.match_iou_default
                if root is None
                else self.match_iou_overrides[root]
            )
        return self._cache[key]


def merge_image(
    *,
    image_key: str,
    boxes: Sequence[MergeBox],
    coverage: CoverageLookup,
    policy: TrustPolicy,
    image_commercial_use: bool,
    embeddings: EmbeddingIndex | None = None,
    deleted_box_ids: Collection[str] = frozenset(),
    confirmed_box_ids: Collection[str] = frozenset(),
) -> ImageMerge:
    """Merge the boxes of one image.

    Without `embeddings`, or with the check off in the policy, every uplift happens
    unchecked. A curator deleted each box of `deleted_box_ids`, so it leaves with no
    vote. A review confirmed each box of `confirmed_box_ids`.
    """
    deleted = frozenset(deleted_box_ids)
    confirmed = frozenset(confirmed_box_ids)
    by_id = {box.box_id: box for box in boxes if box.box_id not in deleted}
    superseded_by: dict[str, list[MergeBox]] = {}
    for box in by_id.values():
        if box.dataset == CURATED_DATASET:
            superseded_by[box.box_id] = [
                by_id[box_id] for box_id in sorted(box.supersedes) if box_id in by_id
            ]
    superseded_ids = {
        box.box_id for replaced in superseded_by.values() for box in replaced
    }
    kept = [box for box in by_id.values() if box.box_id not in superseded_ids]
    result = match_boxes(
        boxes=[box.to_match_box() for box in kept],
        compatibility=hierarchy_compatibility(policy.tree),
        threshold=policy.match_threshold(),
    )
    merged: list[MergedBox] = []
    findings: list[MergeFinding] = []
    decisions: list[tuple[str, UpliftDecision]] = []
    for cluster in result.clusters:
        outcome = _merge_cluster(
            cluster=cluster,
            image_key=image_key,
            by_id=by_id,
            superseded=superseded_by,
            confirmed=confirmed,
            coverage=coverage,
            policy=policy,
            image_commercial_use=image_commercial_use,
            embeddings=embeddings if policy.embedding_check else None,
        )
        merged.append(outcome.box)
        findings += outcome.findings
        if outcome.decision is not None:
            decisions.append((outcome.box.box_id, outcome.decision))
    findings += [
        MergeFinding(
            check=FindingCheck.CLASS_CONFLICT,
            box_id=pair.first.box_id,
            detail=(
                f"{pair.first.dataset} box {pair.first.box_id} is "
                f"{pair.first.class_name}, {pair.second.dataset} box "
                f"{pair.second.box_id} is {pair.second.class_name}, IoU {pair.iou:.3f}"
            ),
        )
        for pair in result.conflicts
    ]
    held_ids = {member.box_id for box in merged for member in box.members}
    findings += [
        MergeFinding(
            check=FindingCheck.REVIEW_BOX_MISSING,
            box_id=box_id,
            detail=f"a curator confirmed box {box_id}, and gold holds no such box here",
        )
        for box_id in sorted(confirmed - held_ids - deleted)
    ]
    return ImageMerge(
        image_key=image_key,
        boxes=tuple(sorted(merged, key=lambda box: box.box_id)),
        findings=tuple(
            sorted(findings, key=lambda finding: (finding.check, finding.box_id or ""))
        ),
        uplift_decisions=tuple(
            decision for _, decision in sorted(decisions, key=lambda item: item[0])
        ),
    )


@dataclass(frozen=True)
class _ClusterMerge:
    box: MergedBox
    findings: tuple[MergeFinding, ...]
    decision: UpliftDecision | None


def _merge_cluster(
    *,
    cluster: MatchCluster,
    image_key: str,
    by_id: Mapping[str, MergeBox],
    superseded: Mapping[str, Sequence[MergeBox]],
    confirmed: frozenset[str],
    coverage: CoverageLookup,
    policy: TrustPolicy,
    image_commercial_use: bool,
    embeddings: EmbeddingIndex | None,
) -> _ClusterMerge:
    members = [by_id[box.box_id] for box in cluster.boxes]
    ranked = sorted(
        members,
        key=lambda box: (
            -policy.rank(dataset=box.dataset, class_name=box.class_name),
            box.dataset,
            box.box_id,
        ),
    )
    winner = ranked[0]
    winner_match = winner.to_match_box()
    ious = {
        box.box_id: cluster.iou(first=winner_match, second=box.to_match_box())
        for box in members
    }
    replaced = superseded.get(winner.box_id, ())
    for box in replaced:
        ious[box.box_id] = compute_iou(first=winner_match, second=box.to_match_box())
    voters = [
        box
        for box in ranked
        if box is winner or ious[box.box_id] >= policy.uplift_iou(box.class_name)
    ] + [
        box
        for box in replaced
        if policy.tree.relation(first=box.class_name, second=winner.class_name)
        in (TreeRelation.SAME, TreeRelation.DESCENDANT)
    ]
    donor = _find_most_specific(voters=voters, tree=policy.tree) or winner
    is_curated = winner.dataset == CURATED_DATASET
    decision = None
    findings: list[MergeFinding] = []
    # A curator saw the box, so the class of a curated box needs no vector.
    if donor.class_name != winner.class_name and not is_curated:
        decision = _decide_uplift(
            image_key=image_key,
            winner=winner,
            voters=voters,
            tree=policy.tree,
            embeddings=embeddings,
            margin=policy.embedding_uplift_margin,
        )
        donor = next(box for box in voters if box.class_name == decision.class_name)
        findings += [
            MergeFinding(
                check=FindingCheck.UPLIFT_REJECTED_BY_EMBEDDING,
                box_id=winner.box_id,
                detail=describe_rejection(
                    coarse=winner.class_name,
                    score=score,
                    margin=policy.embedding_uplift_margin,
                ),
            )
            for score in decision.rejected
        ]
    if is_curated:
        resolution = BoxResolution.CURATED
    elif donor.class_name != winner.class_name:
        resolution = BoxResolution.UPLIFTED
    elif len(members) > 1:
        resolution = BoxResolution.MATCHED
    else:
        resolution = BoxResolution.SINGLE
    # A confirmed curated box is a member of `curated` already.
    confirmations = [
        MergeMember(dataset=CURATED_DATASET, box_id=box.box_id, iou=ious[box.box_id])
        for box in members
        if box.box_id in confirmed and box.dataset != CURATED_DATASET
    ]
    contesting = (
        _find_contesting_set(box=winner, coverage=coverage, policy=policy)
        if len(members) == 1 and not is_curated and winner.box_id not in confirmed
        else None
    )
    merged = MergedBox(
        box_id=winner.box_id,
        dataset=winner.dataset,
        class_name=donor.class_name,
        x=winner.x,
        y=winner.y,
        w=winner.w,
        h=winner.h,
        resolution=resolution,
        members=tuple(
            sorted(
                [
                    *(
                        MergeMember(
                            dataset=box.dataset, box_id=box.box_id, iou=ious[box.box_id]
                        )
                        for box in [*members, *replaced]
                    ),
                    *confirmations,
                ],
                key=lambda member: (member.box_id, member.dataset),
            )
        ),
        contested=contesting is not None,
        commercial_use=(
            winner.commercial_use and donor.commercial_use and image_commercial_use
        ),
    )
    if contesting is not None:
        findings.append(
            MergeFinding(
                check=FindingCheck.CONTESTED,
                box_id=winner.box_id,
                detail=(
                    f"{contesting} covers {winner.class_name} and has no box that "
                    f"matches this {winner.dataset} box"
                ),
            )
        )
    return _ClusterMerge(box=merged, findings=tuple(findings), decision=decision)


def _decide_uplift(
    *,
    image_key: str,
    winner: MergeBox,
    voters: Sequence[MergeBox],
    tree: ClassTree,
    embeddings: EmbeddingIndex | None,
    margin: float,
) -> UpliftDecision:
    """Check the finer classes of the voters, most specific first.

    The voters lie on one is_a chain, so a finer class has more ancestors.
    """
    candidates = sorted(
        {
            box.class_name
            for box in voters
            if tree.relation(first=box.class_name, second=winner.class_name)
            == TreeRelation.DESCENDANT
        },
        key=lambda name: (-len(tree.is_a_ancestors(name)), name),
    )
    if embeddings is None:
        return UpliftDecision(class_name=candidates[0], outcome=UpliftOutcome.UNCHECKED)
    return check_uplift(
        crop_vector=embeddings.find_crop_vector(
            CropKey.rounded_from_box(
                sha256=image_key, x=winner.x, y=winner.y, w=winner.w, h=winner.h
            )
        ),
        coarse=winner.class_name,
        fine_candidates=candidates,
        class_vectors=embeddings.class_vectors,
        margin=margin,
    )


def _find_most_specific(
    *, voters: Sequence[MergeBox], tree: ClassTree
) -> MergeBox | None:
    """Return the first voter whose class is a descendant or the same as every other.

    None when the classes do not lie on one is_a chain.
    """
    for voter in voters:
        if all(
            tree.relation(first=voter.class_name, second=other.class_name)
            in (TreeRelation.SAME, TreeRelation.DESCENDANT)
            for other in voters
        ):
            return voter
    return None


def _find_contesting_set(
    *, box: MergeBox, coverage: CoverageLookup, policy: TrustPolicy
) -> str | None:
    """Return the most trusted set that covers the class of the box exhaustively.

    A claim on a class holds for its is_a descendants, unless they have their own.
    """
    own_rank = policy.rank(dataset=box.dataset, class_name=box.class_name)
    chain = _list_is_a_chain(tree=policy.tree, name=box.class_name)
    contesting = []
    for dataset in sorted(policy.set_names - {box.dataset}):
        rank = policy.rank(dataset=dataset, class_name=box.class_name)
        if rank <= own_rank:
            continue
        status = next(
            (
                found
                for name in chain
                if (found := coverage.find_status(dataset=dataset, class_name=name))
                is not None
            ),
            None,
        )
        if status == CoverageStatus.EXHAUSTIVE:
            contesting.append((-rank, dataset))
    return min(contesting)[1] if contesting else None


def _list_is_a_chain(*, tree: ClassTree, name: str) -> list[str]:
    """List the class and its is_a ancestors by the steps up, then by name."""
    chain: list[str] = []
    level = {name}
    seen: set[str] = set()
    while level:
        chain += sorted(level)
        seen |= level
        level = {
            parent for child in level for parent in tree.is_a_parents.get(child, ())
        } - seen
    return chain
