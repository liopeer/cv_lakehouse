#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Map the classes of gold to the targets of an export, with their coverage.

A class takes the target of its nearest selected synset. A class above a selected synset
is too coarse, and every other class is out of scope. See ADR 0027.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.coverage_rules import CoverageStatus


class ClassScope(StrEnum):
    TARGET = "target"
    # A strict is_a ancestor of a selected synset: organism.n.01 for person.n.01.
    TOO_COARSE = "too_coarse"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True)
class TargetMap:
    # Sorted, so the category id of a target is its position from 1.
    targets: tuple[str, ...]
    # The selected synsets of each target.
    synsets: Mapping[str, tuple[str, ...]]
    target_by_class: Mapping[str, str]
    too_coarse: frozenset[str]

    @classmethod
    def from_spec_classes(
        cls, *, spec_classes: Mapping[str, Sequence[str]], tree: ClassTree
    ) -> Self:
        target_by_synset = {
            synset: target
            for target, synsets in spec_classes.items()
            for synset in synsets
        }
        unknown = sorted(set(target_by_synset) - tree.names)
        if unknown:
            raise ValueError(f"The export names classes that config has not: {unknown}")
        known = tree.names | set(tree.ancestors)
        target_by_class: dict[str, str] = {}
        for name in sorted(known):
            synset = tree.nearest_ancestor_or_self(
                name=name, candidates=target_by_synset
            )
            if synset is not None:
                target_by_class[name] = target_by_synset[synset]
        too_coarse = frozenset(
            ancestor
            for synset in target_by_synset
            for ancestor in tree.is_a_ancestors(synset)
            if ancestor not in target_by_class
        )
        return cls(
            targets=tuple(sorted(spec_classes)),
            synsets={
                target: tuple(sorted(synsets))
                for target, synsets in sorted(spec_classes.items())
            },
            target_by_class=target_by_class,
            too_coarse=too_coarse,
        )

    def find_target(self, class_name: str) -> str | None:
        return self.target_by_class.get(class_name)

    def find_scope(self, class_name: str) -> ClassScope:
        if class_name in self.target_by_class:
            return ClassScope.TARGET
        if class_name in self.too_coarse:
            return ClassScope.TOO_COARSE
        return ClassScope.OUT_OF_SCOPE

    def category_id(self, target: str) -> int:
        return self.targets.index(target) + 1

    def select_relevant_classes(self) -> frozenset[str]:
        """Return the classes whose boxes or claims an export reads."""
        return frozenset(self.target_by_class) | self.too_coarse


@dataclass(frozen=True)
class TargetCoverage:
    # A target without a claim is unknown, and has no entry.
    statuses: Mapping[str, CoverageStatus]
    # The targets whose status comes from claims on classes below their synsets.
    lifted: frozenset[str]


def resolve_target_coverage(
    *,
    claims: Mapping[str, CoverageStatus],
    target_map: TargetMap,
    tree: ClassTree,
) -> TargetCoverage:
    """Resolve the gold claims of one image to a status per target.

    A claim on a selected synset gives its status. Else an absent claim on an ancestor
    makes it absent, and another ancestor claim makes it partial. Else the claims on
    descendants inside the target lift to it.
    """
    statuses: dict[str, CoverageStatus] = {}
    lifted: set[str] = set()
    for target in target_map.targets:
        synset_statuses: list[CoverageStatus | None] = []
        for synset in target_map.synsets[target]:
            status, is_lifted = _resolve_synset(
                synset=synset,
                target=target,
                claims=claims,
                target_map=target_map,
                tree=tree,
            )
            synset_statuses.append(status)
            if is_lifted:
                lifted.add(target)
        combined = _combine_statuses(synset_statuses)
        if combined is not None:
            statuses[target] = combined
    return TargetCoverage(statuses=statuses, lifted=frozenset(lifted & set(statuses)))


def _resolve_synset(
    *,
    synset: str,
    target: str,
    claims: Mapping[str, CoverageStatus],
    target_map: TargetMap,
    tree: ClassTree,
) -> tuple[CoverageStatus | None, bool]:
    if synset in claims:
        return claims[synset], False
    nearest = tree.nearest_ancestor_or_self(name=synset, candidates=claims)
    if nearest is not None:
        status = claims[nearest]
        return (
            CoverageStatus.ABSENT
            if status == CoverageStatus.ABSENT
            else CoverageStatus.PARTIAL
        ), False
    below = [
        status
        for class_name, status in claims.items()
        if tree.is_ancestor(ancestor=synset, name=class_name)
        and target_map.find_target(class_name) == target
    ]
    if not below:
        return None, False
    return _combine_statuses(below), True


def _combine_statuses(
    statuses: Collection[CoverageStatus | None],
) -> CoverageStatus | None:
    """Combine the statuses of the parts of one class. The weakest part wins."""
    if all(status is None for status in statuses):
        return None
    if all(status == CoverageStatus.ABSENT for status in statuses):
        return CoverageStatus.ABSENT
    if all(
        status in (CoverageStatus.EXHAUSTIVE, CoverageStatus.ABSENT)
        for status in statuses
    ):
        return CoverageStatus.EXHAUSTIVE
    return CoverageStatus.PARTIAL
