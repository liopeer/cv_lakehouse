#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The coverage rules expand `*`, check every row, and the asset writes them."""

from pathlib import Path

import pyarrow as pa
import pytest
from upath import UPath

from lakehouse_core.parquet_files import read_parquet_table
from lakehouse_cv.contract.config_tables import SOURCE_CLASS_MAP_SCHEMA
from lakehouse_cv.contract.coverage_rules import coverage_rules_file
from lakehouse_cv.contract.manifests import CoverageRulesManifest, build_dir
from lakehouse_cv.defs import config
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.class_tables import CONFIG_CSV_DIR, ClassDecisions
from lakehouse_cv.transforms.coverage_rules import (
    COVERAGE_RULES_CSV,
    expand_coverage_rules,
    find_coverage_rule_problems,
    read_coverage_rule_rows,
)
from lakehouse_cv.transforms.layer_builds import read_build_manifest
from tests.fixtures import make_wordnet, write_class_decisions
from tests.lake_runs import materialize_bronze_links, materialize_wordnet, run_assets

SOURCE_CLASS_MAP = pa.Table.from_pylist(
    mapping=[
        {
            "dataset": "coco",
            "source_class": source_class,
            "class_name": class_name,
            "mapped_by": "manual",
        }
        for source_class, class_name in (
            ("person", "person.n.01"),
            ("cat", "cat.n.01"),
            ("kitten", "cat.n.01"),
        )
    ],
    schema=SOURCE_CLASS_MAP_SCHEMA,
)


def _rule(
    *, dataset: str = "coco", class_name: str, status: str, reason: str = "a reason"
) -> dict[str, str]:
    return {
        "dataset": dataset,
        "class_name": class_name,
        "status": status,
        "reason": reason,
    }


def test_a_star_expands_to_each_mapped_class_once() -> None:
    rules = expand_coverage_rules(
        rows=[_rule(class_name="*", status="exhaustive")],
        source_class_map=SOURCE_CLASS_MAP,
    )
    assert rules.select(["class_name", "status"]).to_pylist() == [
        {"class_name": "cat.n.01", "status": "exhaustive"},
        {"class_name": "person.n.01", "status": "exhaustive"},
    ]


def test_a_named_class_wins_over_the_star() -> None:
    rules = expand_coverage_rules(
        rows=[
            _rule(class_name="*", status="exhaustive"),
            _rule(class_name="cat.n.01", status="partial", reason="cats hide"),
            _rule(class_name="animal.n.01", status="partial"),
        ],
        source_class_map=SOURCE_CLASS_MAP,
    )
    assert {row["class_name"]: row["status"] for row in rules.to_pylist()} == {
        "animal.n.01": "partial",
        "cat.n.01": "partial",
        "person.n.01": "exhaustive",
    }


def test_a_star_of_a_set_without_a_map_expands_to_nothing() -> None:
    rules = expand_coverage_rules(
        rows=[_rule(dataset="pp4av", class_name="*", status="exhaustive")],
        source_class_map=SOURCE_CLASS_MAP,
    )
    assert rules.num_rows == 0


def _find_problems(rows: list[dict[str, str]]) -> list[str]:
    return find_coverage_rule_problems(
        rules=expand_coverage_rules(rows=rows, source_class_map=SOURCE_CLASS_MAP),
        rows=rows,
        class_names={"person.n.01", "cat.n.01"},
        dataset_names={"coco"},
    )


def test_good_rules_hold_no_problem() -> None:
    assert _find_problems([_rule(class_name="*", status="exhaustive")]) == []


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        (
            [_rule(class_name="*", status="complete")],
            "coverage_rules: coco/* has the unknown status complete",
        ),
        (
            [
                _rule(class_name="*", status="exhaustive"),
                _rule(class_name="dog.n.01", status="partial"),
            ],
            "coverage_rules: coco/dog.n.01 names an unknown class",
        ),
        (
            [
                _rule(class_name="*", status="exhaustive"),
                _rule(dataset="kitti", class_name="*", status="exhaustive"),
            ],
            "coverage_rules: kitti/* names an unknown set",
        ),
        (
            [
                _rule(class_name="*", status="exhaustive"),
                _rule(class_name="*", status="partial"),
            ],
            "coverage_rules: the key ('coco', '*') repeats",
        ),
        (
            [_rule(class_name="*", status="exhaustive", reason=" ")],
            "coverage_rules: coco/* gives no reason",
        ),
        (
            [_rule(dataset="kitti", class_name="*", status="exhaustive")],
            "coverage_rules: the set coco has no rule",
        ),
    ],
)
def test_a_bad_rule_is_a_problem(rows: list[dict[str, str]], problem: str) -> None:
    assert problem in _find_problems(rows)


def test_every_set_has_a_rule_and_names_a_class_that_it_maps() -> None:
    decisions = ClassDecisions.read_csv_files(CONFIG_CSV_DIR)
    rows = read_coverage_rule_rows(COVERAGE_RULES_CSV)
    assert {row["dataset"] for row in rows} == set(SOURCE_BY_NAME)
    mapped = {(row["dataset"], row["class_name"]) for row in decisions.source_class_map}
    named = [row for row in rows if row["class_name"] != "*"]
    assert [
        row for row in named if (row["dataset"], row["class_name"]) not in mapped
    ] == []


def test_the_asset_writes_the_rules_and_then_reuses_the_build(
    lake: CvLakeResource,
    bronze_sources: dict[str, UPath],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        target=config,
        name="CONFIG_CSV_DIR",
        value=write_class_decisions(tmp_path / "decisions"),
    )
    rules_csv = tmp_path / "coverage_rules.csv"
    rules_csv.write_text(
        "dataset,class_name,status,reason\n"
        + "".join(
            f"{name},*,partial,a reason\n"
            if name in ("open_images", "lvis")
            else f"{name},face.n.01,exhaustive,a reason\n"
            for name in SOURCE_BY_NAME
        )
    )
    monkeypatch.setattr(target=config, name="COVERAGE_RULES_CSV", value=rules_csv)
    materialize_bronze_links(lake=lake, sources=bronze_sources)
    materialize_wordnet(lake=lake, wordnet_dir=make_wordnet(tmp_path / "wordnet"))
    assert run_assets(lake=lake, assets=[config.config_classes]).success

    first = run_assets(lake=lake, assets=[config.config_coverage_rules])
    second = run_assets(lake=lake, assets=[config.config_coverage_rules])

    [first_event] = first.get_asset_materialization_events()
    [second_event] = second.get_asset_materialization_events()
    assert first_event.materialization.metadata["is_reused"].value is False
    assert second_event.materialization.metadata["is_reused"].value is True
    layer_dir = lake.paths.config_dir("coverage_rules")
    manifest = read_build_manifest(
        path=layer_dir / "_coverage_rules.json", model=CoverageRulesManifest
    )
    assert manifest is not None
    rules = read_parquet_table(
        coverage_rules_file(build_dir(layer_dir=layer_dir, build_id=manifest.build_id))
    ).to_pylist()
    assert {
        "dataset": "lvis",
        "class_name": "license_plate.n.01",
        "status": "partial",
        "reason": "a reason",
    } in rules
    assert {
        "dataset": "open_images",
        "class_name": "face.n.01",
        "status": "partial",
        "reason": "a reason",
    } in rules


def test_a_rule_change_leaves_the_code_version_of_the_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_before = config.derive_classes_code_version()
    rules_before = config.derive_coverage_rules_code_version()
    rules_csv = tmp_path / "coverage_rules.csv"
    rules_csv.write_text(COVERAGE_RULES_CSV.read_text() + "coco,cat.n.01,partial,r\n")
    monkeypatch.setattr(target=config, name="COVERAGE_RULES_CSV", value=rules_csv)
    assert config.derive_coverage_rules_code_version() != rules_before
    assert config.derive_classes_code_version() == classes_before
