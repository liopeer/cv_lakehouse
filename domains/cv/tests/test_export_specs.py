#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The export spec model accepts the spec of the deployment, and rejects a mistake."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from lakehouse_cv.contract.deployment_settings import hash_canonical_content
from lakehouse_cv.contract.export_specs import (
    CoveragePolicy,
    ExportSpec,
    SourceSelection,
)
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.transforms.settings_builds import read_settings_file

DEV_SPEC = Path(__file__).parents[3] / "dev" / "settings" / "export_specs"


def _spec_data() -> dict[str, Any]:
    return {
        "name": "person_head",
        "seed": 7,
        "classes": {"person": ["person.n.01"], "head": ["head.n.01"]},
        "splits": {
            "test": {
                "coverage": "strict",
                "sources": [{"group": "open_images", "images": 10, "roles": ["test"]}],
            },
            "train": {
                "coverage": "lenient",
                "sources": [{"group": "coco", "images": "all", "select": "random"}],
            },
        },
    }


def test_the_dev_spec_is_valid() -> None:
    spec = read_settings_file(
        path=DEV_SPEC / "person_head.yaml", model=ExportSpec
    ).settings
    assert spec.name == "person_head"
    assert spec.seed == 7
    assert spec.target_names == ["head", "person"]
    assert spec.category_id("person") == 2
    assert spec.filters.min_box_side_px == 4
    assert not spec.filters.commercial_use
    assert not spec.studio
    fill_order = spec.splits.in_fill_order()
    assert [role for role, _ in fill_order] == [
        SplitRole.TEST,
        SplitRole.VAL,
        SplitRole.TRAIN,
    ]
    test_split = fill_order[0][1]
    assert test_split.coverage == CoveragePolicy.STRICT
    assert test_split.sources[0].group == PixelGroup.OPEN_IMAGES
    assert test_split.sources[0].roles == [SplitRole.TEST]
    train_split = fill_order[2][1]
    assert [source.images for source in train_split.sources] == [40000, 20000]
    assert train_split.sources[1].select == SourceSelection.WITH_CLASSES
    assert train_split.sources[1].roles is None


def test_the_splits_fill_in_a_fixed_order() -> None:
    data = _spec_data()
    data["splits"] = {"train": data["splits"]["train"], "test": data["splits"]["test"]}
    spec = ExportSpec.model_validate(data)
    assert [role for role, _ in spec.splits.in_fill_order()] == [
        SplitRole.TEST,
        SplitRole.TRAIN,
    ]


def _with(path: tuple[str | int, ...], value: object) -> dict[str, Any]:
    data = _spec_data()
    node: Any = data
    for step in path[:-1]:
        node = node[step]
    node[path[-1]] = value
    return data


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_with(("colour",), "red"), "colour"),
        (_with(("filters",), {"min_box_size": 4}), "min_box_size"),
        (_with(("classes",), {"person": ["Person"]}), "names 'Person'"),
        (_with(("classes",), {"Person": ["person.n.01"]}), "is not"),
        (_with(("classes",), {"person": []}), "names no synset"),
        (_with(("classes",), {}), "at least 1"),
        (
            _with(("classes",), {"a": ["person.n.01"], "b": ["person.n.01"]}),
            "is in a and in b",
        ),
        (_with(("splits", "test", "sources", 0, "images"), 0), "greater than 0"),
        (_with(("splits", "test", "sources", 0, "images"), "many"), "all"),
        (_with(("splits", "test", "sources", 0, "images"), True), "integer"),
        (_with(("splits", "test", "sources", 0, "group"), "imagenet"), "imagenet"),
        (_with(("splits", "test", "sources", 0, "roles"), ["holdout"]), "holdout"),
        (_with(("splits", "test", "sources", 0, "roles"), []), "at least 1"),
        (_with(("splits", "test", "sources"), []), "at least 1"),
        (_with(("splits", "test", "coverage"), "loose"), "loose"),
        (_with(("splits",), {}), "at least one split"),
        (_with(("name",), "Person-Head"), "pattern"),
    ],
)
def test_a_bad_spec_fails(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExportSpec.model_validate(data)


def test_the_canonical_content_ignores_comments_and_key_order(tmp_path: Path) -> None:
    original = DEV_SPEC / "person_head.yaml"
    reordered = tmp_path / "person_head.yaml"
    lines = original.read_text().splitlines()
    seed = next(line for line in lines if line.startswith("seed:"))
    reordered.write_text(
        "\n".join(["# Moved the seed down.", *[li for li in lines if li != seed], seed])
    )
    first = read_settings_file(path=original, model=ExportSpec)
    second = read_settings_file(path=reordered, model=ExportSpec)
    assert first.sha256 != second.sha256
    assert first.canonical_sha256 == second.canonical_sha256


def test_the_canonical_content_holds_the_defaults() -> None:
    data = _spec_data()
    explicit = _with(("studio",), False)
    explicit["filters"] = {"commercial_use": False, "min_box_side_px": 0}
    assert hash_canonical_content(
        ExportSpec.model_validate(data)
    ) == hash_canonical_content(ExportSpec.model_validate(explicit))
    assert hash_canonical_content(
        ExportSpec.model_validate(data)
    ) != hash_canonical_content(ExportSpec.model_validate(_with(("seed",), 8)))
