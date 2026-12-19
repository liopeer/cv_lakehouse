#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The is_a tree of the classes, read from the tables of `config/classes`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import pyarrow as pa

from lakehouse_cv.contract.config_tables import ClassRelation


@dataclass(frozen=True)
class ClassTree:
    names: frozenset[str]
    targets: frozenset[str]
    is_a_parents: Mapping[str, frozenset[str]]
    # Every is_a ancestor of each class, without the class itself.
    ancestors: Mapping[str, frozenset[str]]

    @classmethod
    def from_tables(cls, *, classes: pa.Table, class_edges: pa.Table) -> Self:
        rows = classes.select(["class_name", "is_target"]).to_pylist()
        parents: dict[str, set[str]] = {}
        for edge in class_edges.to_pylist():
            if edge["relation"] == ClassRelation.IS_A.value:
                parents.setdefault(edge["child"], set()).add(edge["parent"])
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
        )

    def is_a_ancestors(self, name: str) -> frozenset[str]:
        return self.ancestors.get(name, frozenset())

    def is_ancestor(self, *, ancestor: str, name: str) -> bool:
        return ancestor in self.is_a_ancestors(name)

    def map_to_targets(self) -> dict[str, str]:
        """Map each class to its nearest target, itself included.

        The nearest target is the fewest is_a steps up. A tie takes the lowest name. A
        class with no target above it has no entry.
        """
        targets: dict[str, str] = {}
        for name in sorted(self.names):
            level = {name}
            seen: set[str] = set()
            while level:
                found = sorted(level & self.targets)
                if found:
                    targets[name] = found[0]
                    break
                seen |= level
                level = {
                    parent
                    for child in level
                    for parent in self.is_a_parents.get(child, frozenset())
                } - seen
        return targets
