#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Each class maps to its nearest target, and the claims resolve per target."""

import pytest

from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.transforms.export_targets import (
    ClassScope,
    TargetMap,
    resolve_target_coverage,
)
from tests.export_fixture import build_export_tree, build_person_head_map

EXHAUSTIVE = CoverageStatus.EXHAUSTIVE
ABSENT = CoverageStatus.ABSENT
PARTIAL = CoverageStatus.PARTIAL


@pytest.mark.parametrize(
    ("class_name", "target", "scope"),
    [
        ("person.n.01", "person", ClassScope.TARGET),
        ("man.n.01", "person", ClassScope.TARGET),
        ("head.n.01", "head", ClassScope.TARGET),
        ("human_head.n.01", "head", ClassScope.TARGET),
        ("organism.n.01", None, ClassScope.TOO_COARSE),
        ("entity.n.01", None, ClassScope.TOO_COARSE),
        ("body_part.n.01", None, ClassScope.TOO_COARSE),
        # A face is a part of a head, and part_of maps nothing.
        ("face.n.01", None, ClassScope.OUT_OF_SCOPE),
        ("car.n.01", None, ClassScope.OUT_OF_SCOPE),
        ("unicorn.n.01", None, ClassScope.OUT_OF_SCOPE),
    ],
)
def test_a_class_maps_to_its_nearest_target(
    class_name: str, target: str | None, scope: ClassScope
) -> None:
    target_map = build_person_head_map()
    assert target_map.find_target(class_name) == target
    assert target_map.find_scope(class_name) == scope


def test_the_targets_take_ids_by_name() -> None:
    target_map = build_person_head_map()
    assert target_map.targets == ("head", "person")
    assert target_map.category_id("head") == 1
    assert target_map.category_id("person") == 2


def test_a_nested_target_takes_its_own_subtree() -> None:
    target_map = TargetMap.from_spec_classes(
        spec_classes={"person": ["person.n.01"], "man": ["man.n.01"]},
        tree=build_export_tree(),
    )
    assert target_map.find_target("man.n.01") == "man"
    assert target_map.find_target("woman.n.01") == "person"
    assert target_map.find_scope("person.n.01") == ClassScope.TARGET


def test_a_target_above_another_makes_it_too_coarse() -> None:
    target_map = TargetMap.from_spec_classes(
        spec_classes={"man": ["man.n.01"]}, tree=build_export_tree()
    )
    assert target_map.find_scope("person.n.01") == ClassScope.TOO_COARSE
    assert target_map.find_scope("woman.n.01") == ClassScope.OUT_OF_SCOPE


def test_an_unknown_synset_fails() -> None:
    with pytest.raises(ValueError, match=r"unicorn\.n\.01"):
        TargetMap.from_spec_classes(
            spec_classes={"unicorn": ["unicorn.n.01"]}, tree=build_export_tree()
        )


@pytest.mark.parametrize(
    ("claims", "statuses", "lifted"),
    [
        ({}, {}, set()),
        ({"person.n.01": EXHAUSTIVE}, {"person": EXHAUSTIVE}, set()),
        # Open Images verifies human heads, and the target head lifts the claim.
        ({"human_head.n.01": EXHAUSTIVE}, {"head": EXHAUSTIVE}, {"head"}),
        ({"human_head.n.01": ABSENT}, {"head": ABSENT}, {"head"}),
        (
            {"man.n.01": EXHAUSTIVE, "woman.n.01": ABSENT},
            {"person": EXHAUSTIVE},
            {"person"},
        ),
        (
            {"man.n.01": EXHAUSTIVE, "woman.n.01": PARTIAL},
            {"person": PARTIAL},
            {"person"},
        ),
        ({"man.n.01": ABSENT, "woman.n.01": ABSENT}, {"person": ABSENT}, {"person"}),
        # A claim on the synset wins over the claims below it.
        (
            {"person.n.01": PARTIAL, "man.n.01": EXHAUSTIVE},
            {"person": PARTIAL},
            set(),
        ),
        # Absence goes down is_a. A coarse exhaustive claim leaves coarse boxes.
        ({"organism.n.01": ABSENT}, {"person": ABSENT}, set()),
        ({"organism.n.01": EXHAUSTIVE}, {"person": PARTIAL}, set()),
        ({"entity.n.01": ABSENT}, {"person": ABSENT, "head": ABSENT}, set()),
        # Any absent ancestor wins over a nearer exhaustive one.
        (
            {"organism.n.01": EXHAUSTIVE, "entity.n.01": ABSENT},
            {"person": ABSENT, "head": ABSENT},
            set(),
        ),
        # part_of lifts nothing.
        ({"face.n.01": EXHAUSTIVE}, {}, set()),
    ],
)
def test_the_claims_resolve_per_target(
    claims: dict[str, CoverageStatus],
    statuses: dict[str, CoverageStatus],
    lifted: set[str],
) -> None:
    coverage = resolve_target_coverage(
        claims=claims, target_map=build_person_head_map(), tree=build_export_tree()
    )
    assert coverage.statuses == statuses
    assert coverage.lifted == lifted


def test_a_nested_target_lifts_nothing_to_its_parent() -> None:
    tree = build_export_tree()
    target_map = TargetMap.from_spec_classes(
        spec_classes={"person": ["person.n.01"], "man": ["man.n.01"]}, tree=tree
    )
    coverage = resolve_target_coverage(
        claims={"man.n.01": EXHAUSTIVE}, target_map=target_map, tree=tree
    )
    assert coverage.statuses == {"man": EXHAUSTIVE}


@pytest.mark.parametrize(
    ("claims", "status"),
    [
        ({"man.n.01": ABSENT, "woman.n.01": ABSENT}, ABSENT),
        ({"man.n.01": EXHAUSTIVE, "woman.n.01": ABSENT}, EXHAUSTIVE),
        ({"man.n.01": EXHAUSTIVE}, PARTIAL),
        ({}, None),
    ],
)
def test_a_target_of_two_synsets_takes_the_weakest(
    claims: dict[str, CoverageStatus], status: CoverageStatus | None
) -> None:
    tree = build_export_tree()
    target_map = TargetMap.from_spec_classes(
        spec_classes={"adult": ["man.n.01", "woman.n.01"]}, tree=tree
    )
    coverage = resolve_target_coverage(claims=claims, target_map=target_map, tree=tree)
    assert coverage.statuses.get("adult") == status
