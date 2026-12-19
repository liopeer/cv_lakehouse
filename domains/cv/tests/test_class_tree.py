#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
import pyarrow as pa

from lakehouse_cv.contract.class_tree import ClassTree, TreeRelation
from lakehouse_cv.contract.config_tables import CLASS_EDGE_SCHEMA, CLASS_SCHEMA

TARGETS = {"person.n.01", "head.n.01", "a_target.n.01", "b_target.n.01"}

IS_A_EDGES = [
    ("person.n.01", "organism.n.01"),
    ("organism.n.01", "entity.n.01"),
    ("man.n.01", "adult.n.01"),
    ("adult.n.01", "person.n.01"),
    ("head.n.01", "body_part.n.01"),
    ("human_head.n.01", "head.n.01"),
    ("body_part.n.01", "entity.n.01"),
    ("both.n.01", "b_target.n.01"),
    ("both.n.01", "a_target.n.01"),
    ("a_target.n.01", "entity.n.01"),
    ("b_target.n.01", "entity.n.01"),
]


def _tree() -> ClassTree:
    names = sorted({name for edge in IS_A_EDGES for name in edge} | {"face.n.01"})
    classes = pa.Table.from_pylist(
        mapping=[
            {
                "class_name": name,
                "display_name": name,
                "description": name,
                "origin": "wordnet",
                "is_target": name in TARGETS,
            }
            for name in names
        ],
        schema=CLASS_SCHEMA,
    )
    edges = pa.Table.from_pylist(
        mapping=[
            *(
                {"child": child, "parent": parent, "relation": "is_a"}
                for child, parent in IS_A_EDGES
            ),
            {"child": "face.n.01", "parent": "head.n.01", "relation": "part_of"},
        ],
        schema=CLASS_EDGE_SCHEMA,
    )
    return ClassTree.from_tables(classes=classes, class_edges=edges)


def test_the_ancestors_follow_is_a_only() -> None:
    tree = _tree()
    assert tree.is_a_ancestors("man.n.01") == {
        "adult.n.01",
        "person.n.01",
        "organism.n.01",
        "entity.n.01",
    }
    assert tree.is_a_ancestors("face.n.01") == frozenset()
    assert tree.is_a_ancestors("unknown.n.01") == frozenset()


def test_a_class_is_no_ancestor_of_itself() -> None:
    tree = _tree()
    assert tree.is_ancestor(ancestor="person.n.01", name="man.n.01")
    assert not tree.is_ancestor(ancestor="man.n.01", name="person.n.01")
    assert not tree.is_ancestor(ancestor="person.n.01", name="person.n.01")


def test_each_class_maps_to_its_nearest_target() -> None:
    targets = _tree().map_to_targets()
    assert targets["man.n.01"] == "person.n.01"
    assert targets["person.n.01"] == "person.n.01"
    assert targets["human_head.n.01"] == "head.n.01"
    # part_of is no is_a, so a face is no head.
    assert "face.n.01" not in targets
    assert "entity.n.01" not in targets


def test_a_tie_takes_the_lowest_name() -> None:
    assert _tree().map_to_targets()["both.n.01"] == "a_target.n.01"


def test_the_relation_of_two_classes() -> None:
    tree = _tree()
    assert tree.relation(first="man.n.01", second="man.n.01") == TreeRelation.SAME
    assert tree.relation(first="person.n.01", second="man.n.01") == (
        TreeRelation.ANCESTOR
    )
    assert tree.relation(first="man.n.01", second="person.n.01") == (
        TreeRelation.DESCENDANT
    )
    assert tree.relation(first="a_target.n.01", second="b_target.n.01") == (
        TreeRelation.SIBLING
    )
    assert tree.relation(first="man.n.01", second="head.n.01") == (
        TreeRelation.UNRELATED
    )


def test_the_nearest_ancestor_or_self() -> None:
    tree = _tree()
    assert (
        tree.nearest_ancestor_or_self(
            name="man.n.01", candidates={"person.n.01", "entity.n.01"}
        )
        == "person.n.01"
    )
    assert (
        tree.nearest_ancestor_or_self(name="man.n.01", candidates={"man.n.01"})
        == "man.n.01"
    )
    assert (
        tree.nearest_ancestor_or_self(
            name="both.n.01", candidates={"b_target.n.01", "a_target.n.01"}
        )
        == "a_target.n.01"
    )
    assert tree.nearest_ancestor_or_self(name="man.n.01", candidates={"x"}) is None


def test_the_part_of_parents_follow_part_of_only() -> None:
    tree = _tree()
    assert tree.part_of_parents("face.n.01") == {"head.n.01"}
    assert tree.part_of_parents("man.n.01") == frozenset()


def test_an_is_a_cycle_ends() -> None:
    classes = pa.Table.from_pylist(
        mapping=[
            {
                "class_name": name,
                "display_name": name,
                "description": name,
                "origin": "custom",
                "is_target": name == "b.n.01",
            }
            for name in ("a.n.01", "b.n.01")
        ],
        schema=CLASS_SCHEMA,
    )
    edges = pa.Table.from_pylist(
        mapping=[
            {"child": "a.n.01", "parent": "b.n.01", "relation": "is_a"},
            {"child": "b.n.01", "parent": "a.n.01", "relation": "is_a"},
        ],
        schema=CLASS_EDGE_SCHEMA,
    )
    tree = ClassTree.from_tables(classes=classes, class_edges=edges)
    assert tree.is_a_ancestors("a.n.01") == {"b.n.01"}
    assert tree.map_to_targets() == {"a.n.01": "b.n.01", "b.n.01": "b.n.01"}
