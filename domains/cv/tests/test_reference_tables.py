#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The reference CSV files hold the classes of today, and the asset writes them."""

import shutil
from pathlib import Path

import pyarrow as pa
import pytest

from lakehouse_core.parquet_files import read_parquet_table
from lakehouse_cv.contract.class_registry import CanonicalClass
from lakehouse_cv.contract.manifests import ReferenceManifest, build_dir
from lakehouse_cv.contract.reference_tables import reference_table_file
from lakehouse_cv.defs import reference
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.class_tables import (
    REFERENCE_CSV_DIR,
    find_class_cycle,
    find_reference_problems,
    read_reference_tables,
)
from lakehouse_cv.transforms.layer_builds import read_build_manifest
from tests.lake_runs import run_assets


def test_the_csv_files_hold_no_problem() -> None:
    assert find_reference_problems(read_reference_tables(REFERENCE_CSV_DIR)) == []


def test_the_classes_are_those_of_the_registry() -> None:
    rows = read_reference_tables(REFERENCE_CSV_DIR)["classes"].to_pylist()
    assert {row["class_name"]: row["class_id"] for row in rows} == {
        member.class_name: member.value for member in CanonicalClass
    }


def test_the_source_map_is_the_category_map_of_each_source() -> None:
    rows = read_reference_tables(REFERENCE_CSV_DIR)["source_class_map"].to_pylist()
    assert {
        (row["dataset"], row["source_class"], row["class_name"]) for row in rows
    } == {
        (name, source_class.lower(), class_name)
        for name, source in SOURCE_BY_NAME.items()
        for source_class, class_name in source.spec.category_map.items()
    }


def _tables_with(**rows: list[dict]) -> dict[str, pa.Table]:
    tables = read_reference_tables(REFERENCE_CSV_DIR)
    return {
        name: (
            pa.Table.from_pylist(table.to_pylist() + rows[name], schema=table.schema)
            if name in rows
            else table
        )
        for name, table in tables.items()
    }


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        (
            {
                "source_class_map": [
                    {
                        "dataset": "coco",
                        "source_class": "person",
                        "class_name": "person",
                    }
                ]
            },
            "source_class_map: the key ('coco', 'person') repeats",
        ),
        (
            {
                "source_class_map": [
                    {"dataset": "coco", "source_class": "car", "class_name": "vehicle"}
                ]
            },
            "source_class_map: coco/car maps to the unknown class vehicle",
        ),
        (
            {
                "source_class_map": [
                    {"dataset": "coco", "source_class": "Car", "class_name": "other"}
                ]
            },
            "source_class_map: coco/Car is not lower case",
        ),
        (
            {"class_edges": [{"child": "man", "parent": "person", "relation": "is_a"}]},
            "class_edges: unknown class man",
        ),
        (
            {"class_edges": [{"child": "face", "parent": "head", "relation": "near"}]},
            "class_edges: unknown relation near",
        ),
        (
            {
                "class_edges": [
                    {"child": "person", "parent": "face", "relation": "part_of"}
                ]
            },
            "class_edges: the part_of cycle",
        ),
    ],
)
def test_a_bad_row_is_a_problem(rows: dict[str, list[dict]], problem: str) -> None:
    problems = find_reference_problems(_tables_with(**rows))
    assert any(found.startswith(problem) for found in problems), problems


def test_a_cycle_needs_one_relation() -> None:
    tables = _tables_with(
        class_edges=[{"child": "person", "parent": "face", "relation": "is_a"}]
    )
    assert find_reference_problems(tables) == []


def test_no_edges_hold_no_cycle() -> None:
    assert find_class_cycle([]) is None


def test_a_chain_holds_no_cycle() -> None:
    assert find_class_cycle([("face", "head"), ("head", "person")]) is None


def test_two_children_of_one_parent_hold_no_cycle() -> None:
    assert find_class_cycle([("man", "person"), ("woman", "person")]) is None


def test_a_self_edge_is_a_cycle() -> None:
    assert find_class_cycle([("face", "face")]) == ["face", "face"]


def test_a_loop_is_a_cycle() -> None:
    cycle = find_class_cycle([("a", "b"), ("b", "c"), ("c", "a")])
    assert cycle is not None
    assert cycle[0] == cycle[-1]
    assert sorted(cycle[:-1]) == ["a", "b", "c"]


def test_the_asset_writes_each_table_and_then_reuses_the_build(
    lake: CvLakeResource,
) -> None:
    first = run_assets(lake=lake, assets=[reference.reference_classes])
    second = run_assets(lake=lake, assets=[reference.reference_classes])
    [first_event] = first.get_asset_materialization_events()
    [second_event] = second.get_asset_materialization_events()
    assert first_event.materialization.metadata["is_reused"].value is False
    assert second_event.materialization.metadata["is_reused"].value is True
    manifest = read_build_manifest(
        path=lake.paths.reference_dir("classes") / "_reference.json",
        model=ReferenceManifest,
    )
    assert manifest is not None
    written = build_dir(
        layer_dir=lake.paths.reference_dir("classes"), build_id=manifest.build_id
    )
    expected = read_reference_tables(REFERENCE_CSV_DIR)
    for name, table in expected.items():
        assert read_parquet_table(
            reference_table_file(build_dir=written, table=name)
        ).equals(table)


def test_a_csv_change_changes_the_code_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = reference.derive_reference_code_version()
    csv_dir = tmp_path / "reference"
    shutil.copytree(src=REFERENCE_CSV_DIR, dst=csv_dir)
    with (csv_dir / "class_edges.csv").open("a") as file:
        file.write("text,other,is_a\n")
    monkeypatch.setattr(target=reference, name="REFERENCE_CSV_DIR", value=csv_dir)
    assert reference.derive_reference_code_version() != before
