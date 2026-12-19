#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The is_a tree of the classes, read from the tables of `config/classes`."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Self

import pyarrow as pa

from lakehouse_cv.contract.config_tables import ClassRelation


class TreeRelation(StrEnum):
    """How the first class of a pair relates to the second along is_a."""

    SAME = "same"
    ANCESTOR = "ancestor"
    DESCENDANT = "descendant"
    # Not related, and with a direct is_a parent in common, such as car and truck.
    SIBLING = "sibling"
    UNRELATED = "unrelated"


@dataclass(frozen=True)
class ClassTree:
    names: frozenset[str]
    targets: frozenset[str]
    is_a_parents: Mapping[str, frozenset[str]]
    # Every is_a ancestor of each class, without the class itself.
    ancestors: Mapping[str, frozenset[str]]
    # The wholes of each part: a face is a part of a head.
    part_of_wholes: Mapping[str, frozenset[str]] = field(default_factory=dict)

    @classmethod
    def from_tables(cls, *, classes: pa.Table, class_edges: pa.Table) -> Self:
        rows = classes.select(["class_name", "is_target"]).to_pylist()
        parents: dict[str, set[str]] = {}
        wholes: dict[str, set[str]] = {}
        for edge in class_edges.to_pylist():
            if edge["relation"] == ClassRelation.IS_A.value:
                parents.setdefault(edge["child"], set()).add(edge["parent"])
            elif edge["relation"] == ClassRelation.PART_OF.value:
                wholes.setdefault(edge["child"], set()).add(edge["parent"])
        is_a_parents = {child: frozenset(ups) for child, ups in sorted(parents.items())}
        names = frozenset(row["class_name"] for row in rows)
        ancestors: dict[str, frozenset[str]] = {}
        for name in sorted(names | is_a_parents.keys()):
            found: set[str] = set()
            pending = list(is_a_parents.get(name, frozenset()))
            while pending:
                parent = pending.pop()
                if parent not in found:
                    found.add(parent)
                    pending.extend(is_a_parents.get(parent, frozenset()))
            ancestors[name] = frozenset(found - {name})
        return cls(
            names=names,
            targets=frozenset(row["class_name"] for row in rows if row["is_target"]),
            is_a_parents=is_a_parents,
            ancestors=ancestors,
            part_of_wholes={
                part: frozenset(ups) for part, ups in sorted(wholes.items())
            },
        )

    def is_a_ancestors(self, name: str) -> frozenset[str]:
        return self.ancestors.get(name, frozenset())

    def is_ancestor(self, *, ancestor: str, name: str) -> bool:
        return ancestor in self.is_a_ancestors(name)

    def relation(self, first: str, second: str) -> TreeRelation:
        if first == second:
            return TreeRelation.SAME
        if self.is_ancestor(ancestor=first, name=second):
            return TreeRelation.ANCESTOR
        if self.is_ancestor(ancestor=second, name=first):
            return TreeRelation.DESCENDANT
        if self.is_a_parents.get(first, frozenset()) & self.is_a_parents.get(
            second, frozenset()
        ):
            return TreeRelation.SIBLING
        return TreeRelation.UNRELATED

    def nearest_ancestor_or_self(
        self, *, name: str, candidates: Collection[str]
    ) -> str | None:
        """Return the candidate the fewest is_a steps up from the class, or None.

        The class itself is zero steps up. A tie takes the lowest name.
        """
        level = {name}
        seen: set[str] = set()
        while level:
            found = sorted(level.intersection(candidates))
            if found:
                return found[0]
            seen |= level
            level = {
                parent
                for child in level
                for parent in self.is_a_parents.get(child, frozenset())
            } - seen
        return None

    def part_of_parents(self, name: str) -> frozenset[str]:
        return self.part_of_wholes.get(name, frozenset())

    def map_to_targets(self) -> dict[str, str]:
        """Map each class to its nearest target, itself included.

        The nearest target is the fewest is_a steps up. A tie takes the lowest name. A
        class with no target above it has no entry.
        """
        targets: dict[str, str] = {}
        for name in sorted(self.names):
            target = self.nearest_ancestor_or_self(name=name, candidates=self.targets)
            if target is not None:
                targets[name] = target
        return targets
