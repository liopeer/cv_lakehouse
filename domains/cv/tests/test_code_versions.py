#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""A map change marks the assets that read it stale, and no others."""

import dataclasses

import pyarrow as pa
import pytest

from lakehouse_cv.contract.config_tables import (
    CLASS_EDGE_SCHEMA,
    CLASS_SCHEMA,
    SOURCE_CLASS_MAP_SCHEMA,
)
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.defs import gold, silver, silver_embeddings
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.class_tables import derive_class_slice_fingerprint


def _silver_versions() -> dict[str, str | None]:
    return {
        name: silver.build_silver_asset(name).get_asset_spec().code_version
        for name in SOURCE_BY_NAME
    }


def test_every_asset_declares_a_code_version() -> None:
    assert all(version for version in _silver_versions().values())


def _class_tables(
    *,
    wider_face_class: str = "face.n.01",
    targets: frozenset[str] = frozenset({"face.n.01"}),
) -> dict[str, pa.Table]:
    names = ["entity.n.01", "face.n.01", "head.n.01", "license_plate.n.01"]
    return {
        "classes": pa.Table.from_pylist(
            mapping=[
                {
                    "class_name": name,
                    "display_name": name,
                    "description": name,
                    "origin": "wordnet",
                    "is_target": name in targets,
                }
                for name in names
            ],
            schema=CLASS_SCHEMA,
        ),
        "class_edges": pa.Table.from_pylist(
            mapping=[
                {"child": name, "parent": "entity.n.01", "relation": "is_a"}
                for name in names[1:]
            ],
            schema=CLASS_EDGE_SCHEMA,
        ),
        "source_class_map": pa.Table.from_pylist(
            mapping=[
                {
                    "dataset": "wider_face",
                    "source_class": "face",
                    "class_name": wider_face_class,
                    "mapped_by": "manual",
                },
                {
                    "dataset": "pp4av",
                    "source_class": "license_plate",
                    "class_name": "license_plate.n.01",
                    "mapped_by": "manual",
                },
            ],
            schema=SOURCE_CLASS_MAP_SCHEMA,
        ),
    }


def _derive_slices(tables: dict[str, pa.Table]) -> dict[str, str]:
    return {
        name: derive_class_slice_fingerprint(dataset=name, tables=tables)
        for name in ("wider_face", "pp4av")
    }


def test_a_map_change_moves_the_build_of_one_silver_asset() -> None:
    before = _derive_slices(_class_tables())
    after = _derive_slices(_class_tables(wider_face_class="head.n.01"))
    assert after["wider_face"] != before["wider_face"]
    assert after["pp4av"] == before["pp4av"]


def test_a_new_target_moves_no_silver_build() -> None:
    before = _derive_slices(_class_tables())
    after = _derive_slices(_class_tables(targets=frozenset({"head.n.01"})))
    assert after == before


@pytest.mark.parametrize(
    argnames=("name", "value"),
    argvalues=[("EMBEDDING_MODEL", "mobileclip_s2"), ("EMBEDDING_VERSION", "next")],
)
def test_a_new_embedding_model_marks_the_embeddings_stale_and_no_silver_asset(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    silver_before = _silver_versions()
    before = _embeddings_versions()

    monkeypatch.setattr(target=silver_embeddings, name=name, value=value)

    after = _embeddings_versions()
    assert all(after[name] != before[name] for name in before)
    assert _silver_versions() == silver_before


def _embeddings_versions() -> dict[str, str | None]:
    return {
        name: silver_embeddings.build_embeddings_asset(name)
        .get_asset_spec()
        .code_version
        for name in SOURCE_BY_NAME
    }


def test_a_split_role_change_marks_gold_stale_and_no_silver_asset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    silver_before = _silver_versions()
    gold_before = (
        gold.build_gold_group_asset(PixelGroup.WIDER_FACE).get_asset_spec().code_version
    )
    source = SOURCE_BY_NAME["wider_face"]
    changed = dataclasses.replace(
        source.spec, split_roles={"train": SplitRole.TRAIN, "val": SplitRole.TEST}
    )
    monkeypatch.setattr(target=source, name="spec", value=changed)

    assert (
        gold.build_gold_group_asset(PixelGroup.WIDER_FACE).get_asset_spec().code_version
        != gold_before
    )
    assert _silver_versions() == silver_before


def test_a_spec_rejects_a_split_with_no_role() -> None:
    spec = SOURCE_BY_NAME["wider_face"].spec
    with pytest.raises(expected_exception=ValueError, match="one role"):
        dataclasses.replace(spec, split_roles={"train": SplitRole.TRAIN})
