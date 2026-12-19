#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The class tables come from WordNet, bronze and the decisions, and the assets write
them."""

import re
import tarfile
from pathlib import Path

import pytest
from upath import UPath

from lakehouse_core.parquet_files import read_parquet_table
from lakehouse_core.published_files import unpack_archive_beside
from lakehouse_cv.contract.config_tables import class_table_file
from lakehouse_cv.contract.manifests import ClassesManifest, build_dir
from lakehouse_cv.defs import config
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources.lvis import read_lvis_synsets
from lakehouse_cv.sources.open_images import read_open_images_groups
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.sources.wordnet import (
    NounSynset,
    read_noun_synsets,
    wordnet_dict_dir,
)
from lakehouse_cv.transforms.class_tables import (
    CONFIG_CSV_DIR,
    ClassDecisions,
    SourceCategories,
    build_class_tables,
    find_class_cycle,
    find_class_cycle_problems,
    find_class_problems,
)
from lakehouse_cv.transforms.layer_builds import read_build_manifest
from tests.fixtures import (
    make_lvis,
    make_open_images,
    make_wordnet,
    write_class_decisions,
)
from tests.lake_runs import materialize_bronze_links, materialize_wordnet, run_assets

SYNSET_NAME = re.compile(r"^[a-z0-9_.'-]+\.n\.\d{2}$")


def _synset(name: str, hypernyms: tuple[str, ...] = ()) -> NounSynset:
    return NounSynset(
        name=name, lemmas=(name.split(".")[0],), gloss=f"a {name}", hypernyms=hypernyms
    )


WORDNET = {
    synset.name: synset
    for synset in (
        _synset("entity.n.01"),
        _synset(name="person.n.01", hypernyms=("entity.n.01",)),
        _synset(name="man.n.01", hypernyms=("person.n.01",)),
        _synset(name="face.n.01", hypernyms=("entity.n.01",)),
        _synset(name="head.n.01", hypernyms=("entity.n.01",)),
        _synset(name="knife.n.01", hypernyms=("entity.n.01",)),
        _synset(name="weapon.n.01", hypernyms=("entity.n.01",)),
    )
}


def _decisions(**rows: list[dict[str, str]]) -> ClassDecisions:
    defaults: dict[str, list[dict[str, str]]] = {
        "source_class_map": [
            {
                "dataset": "open_images",
                "source_class": "/m/man",
                "class_name": "man.n.01",
                "mapped_by": "manual",
            },
            {
                "dataset": "open_images",
                "source_class": "/m/knife",
                "class_name": "knife.n.01",
                "mapped_by": "wordnet_name",
            },
            {
                "dataset": "open_images",
                "source_class": "/m/weapon",
                "class_name": "weapon.n.01",
                "mapped_by": "wordnet_name",
            },
        ],
        "custom_classes": [
            {
                "class_name": "other.n.01",
                "display_name": "other",
                "description": "no class",
                "parent": "entity.n.01",
            }
        ],
        "part_of_edges": [{"child": "face.n.01", "parent": "head.n.01"}],
        "target_classes": [{"class_name": "face.n.01"}],
    }
    for name, extra in rows.items():
        defaults[name] = defaults[name] + extra
    return ClassDecisions(**defaults)


CATEGORIES = SourceCategories(
    lvis_synsets={"person": "person.n.01"},
    open_images_groups=[("/m/knife", "/m/weapon"), ("/m/man", "/m/root")],
)


def _build(decisions: ClassDecisions) -> dict:
    return build_class_tables(
        wordnet=WORDNET, decisions=decisions, categories=CATEGORIES
    )


def test_a_class_brings_its_wordnet_ancestors() -> None:
    names = _build(_decisions())["classes"].column("class_name").to_pylist()
    assert {"man.n.01", "person.n.01", "entity.n.01"} <= set(names)


def test_the_edges_hold_each_relation() -> None:
    edges = {
        (row["child"], row["parent"], row["relation"])
        for row in _build(_decisions())["class_edges"].to_pylist()
    }
    assert ("man.n.01", "person.n.01", "is_a") in edges
    assert ("other.n.01", "entity.n.01", "is_a") in edges
    assert ("face.n.01", "head.n.01", "part_of") in edges
    assert ("knife.n.01", "weapon.n.01", "grouped_in") in edges
    # The Open Images root names no class, so its edge is not kept.
    assert not any(
        child == "man.n.01" for child, _, relation in edges if relation == "grouped_in"
    )


def test_lvis_names_its_own_synsets() -> None:
    rows = _build(_decisions())["source_class_map"].to_pylist()
    assert {
        "dataset": "lvis",
        "source_class": "person",
        "class_name": "person.n.01",
        "mapped_by": "source",
    } in rows


def test_a_custom_class_and_a_target_carry_their_flags() -> None:
    rows = {
        row["class_name"]: row for row in _build(_decisions())["classes"].to_pylist()
    }
    assert rows["other.n.01"]["origin"] == "custom"
    assert rows["man.n.01"]["origin"] == "wordnet"
    assert rows["face.n.01"]["is_target"] is True
    assert rows["man.n.01"]["is_target"] is False


def test_good_decisions_hold_no_problem() -> None:
    decisions = _decisions()
    assert (
        find_class_problems(
            tables=_build(decisions), decisions=decisions, wordnet=WORDNET
        )
        == []
    )


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        (
            {
                "source_class_map": [
                    {
                        "dataset": "coco",
                        "source_class": "car",
                        "class_name": "car.n.01",
                        "mapped_by": "manual",
                    }
                ]
            },
            "source_class_map: coco/car maps to the unknown class car.n.01",
        ),
        (
            {
                "source_class_map": [
                    {
                        "dataset": "coco",
                        "source_class": "Man",
                        "class_name": "man.n.01",
                        "mapped_by": "manual",
                    }
                ]
            },
            "source_class_map: coco/Man is not lower case",
        ),
        (
            {
                "source_class_map": [
                    {
                        "dataset": "coco",
                        "source_class": "man",
                        "class_name": "man.n.01",
                        "mapped_by": "guess",
                    }
                ]
            },
            "source_class_map: coco/man has the unknown mapped_by guess",
        ),
        (
            {
                "source_class_map": [
                    {
                        "dataset": "open_images",
                        "source_class": "/m/man",
                        "class_name": "man.n.01",
                        "mapped_by": "manual",
                    }
                ]
            },
            "source_class_map: the key ('open_images', '/m/man') repeats",
        ),
        (
            {
                "custom_classes": [
                    {
                        "class_name": "person.n.01",
                        "display_name": "p",
                        "description": "p",
                        "parent": "entity.n.01",
                    }
                ]
            },
            "custom_classes: person.n.01 is a WordNet synset",
        ),
        (
            {"part_of_edges": [{"child": "head.n.01", "parent": "face.n.01"}]},
            "class_edges: the part_of cycle",
        ),
        (
            {
                "custom_classes": [
                    {
                        "class_name": "thing_a.n.01",
                        "display_name": "a",
                        "description": "a",
                        "parent": "thing_b.n.01",
                    },
                    {
                        "class_name": "thing_b.n.01",
                        "display_name": "b",
                        "description": "b",
                        "parent": "thing_a.n.01",
                    },
                ]
            },
            "class_edges: the is_a cycle",
        ),
        (
            {"part_of_edges": [{"child": "wheel.n.01", "parent": "person.n.01"}]},
            "part_of_edges: wheel.n.01 > person.n.01 names wheel.n.01, "
            "which is not a class",
        ),
        (
            {"part_of_edges": [{"child": "face.n.01", "parent": "car.n.01"}]},
            "part_of_edges: face.n.01 > car.n.01 names car.n.01, which is not a class",
        ),
        (
            {"target_classes": [{"class_name": "car.n.01"}]},
            "target_classes: unknown class car.n.01",
        ),
        (
            {
                "target_classes": [
                    {"class_name": "person.n.01"},
                    {"class_name": "man.n.01"},
                ]
            },
            "target_classes: person.n.01 is an is_a ancestor of the target man.n.01",
        ),
    ],
)
def test_a_bad_decision_is_a_problem(
    rows: dict[str, list[dict[str, str]]], problem: str
) -> None:
    decisions = _decisions(**rows)
    problems = find_class_problems(
        tables=_build(decisions), decisions=decisions, wordnet=WORDNET
    )
    assert any(found.startswith(problem) for found in problems), problems


def test_a_cycle_over_is_a_and_part_of_is_a_problem() -> None:
    decisions = _decisions(
        part_of_edges=[{"child": "person.n.01", "parent": "man.n.01"}]
    )
    problems = find_class_problems(
        tables=_build(decisions), decisions=decisions, wordnet=WORDNET
    )
    assert problems == [
        "class_edges: the is_a and part_of cycle man.n.01 -> person.n.01 -> man.n.01"
    ]


def test_a_grouped_in_edge_closes_no_cycle() -> None:
    decisions = _decisions(
        part_of_edges=[{"child": "weapon.n.01", "parent": "knife.n.01"}]
    )
    problems = find_class_problems(
        tables=_build(decisions), decisions=decisions, wordnet=WORDNET
    )
    assert problems == []


def test_a_grouped_in_cycle_hides_no_cycle_over_is_a_and_part_of() -> None:
    edges = [
        {"child": "knife.n.01", "parent": "weapon.n.01", "relation": "grouped_in"},
        {"child": "weapon.n.01", "parent": "knife.n.01", "relation": "grouped_in"},
        {"child": "man.n.01", "parent": "person.n.01", "relation": "is_a"},
        {"child": "person.n.01", "parent": "man.n.01", "relation": "part_of"},
    ]
    assert find_class_cycle_problems(edges) == [
        "class_edges: the grouped_in cycle knife.n.01 -> weapon.n.01 -> knife.n.01",
        "class_edges: the is_a and part_of cycle man.n.01 -> person.n.01 -> man.n.01",
    ]


def test_the_decisions_map_the_categories_of_known_sources() -> None:
    decisions = ClassDecisions.read_csv_files(CONFIG_CSV_DIR)
    datasets = {row["dataset"] for row in decisions.source_class_map}
    # LVIS names its synsets in bronze, so no decision maps it.
    assert datasets == set(SOURCE_BY_NAME) - {"lvis"}


def test_every_decided_class_is_named_like_a_synset() -> None:
    decisions = ClassDecisions.read_csv_files(CONFIG_CSV_DIR)
    names = [
        *(row["class_name"] for row in decisions.source_class_map),
        *(
            row[column]
            for row in decisions.custom_classes
            for column in ("class_name", "parent")
        ),
        *(row[end] for row in decisions.part_of_edges for end in ("child", "parent")),
        *(row["class_name"] for row in decisions.target_classes),
    ]
    assert [name for name in names if not SYNSET_NAME.match(name)] == []


def test_the_wordnet_reader_names_synsets_as_nltk(tmp_path: Path) -> None:
    synsets = read_noun_synsets(wordnet_dict_dir(make_wordnet(tmp_path / "wordnet")))
    assert synsets["person.n.01"].hypernyms == ("entity.n.01",)
    assert synsets["license_plate.n.01"].display_name == "license plate"
    assert synsets["entity.n.01"].gloss == "that which exists"


def test_the_source_readers_list_synsets_and_groups(tmp_path: Path) -> None:
    assert read_lvis_synsets(make_lvis(tmp_path / "lvis")) == {
        "license_plate": "license_plate.n.01",
        "person": "person.n.01",
    }
    assert read_open_images_groups(make_open_images(tmp_path / "open_images")) == [
        ("/m/01g317", "/m/0bl9f"),
        ("/m/01jfm_", "/m/0bl9f"),
        ("/m/0dzct", "/m/01g317"),
    ]


@pytest.mark.parametrize(
    ("edges", "cycle"),
    [
        ([], None),
        ([("face", "head"), ("head", "person")], None),
        ([("man", "person"), ("woman", "person")], None),
        ([("face", "face")], ["face", "face"]),
        ([("a", "b"), ("b", "c"), ("c", "a")], ["a", "b", "c", "a"]),
    ],
)
def test_a_cycle_is_found(
    edges: list[tuple[str, str]], cycle: list[str] | None
) -> None:
    assert find_class_cycle(edges) == cycle


def test_the_assets_write_each_table_and_then_reuse_the_build(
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
    materialize_bronze_links(lake=lake, sources=bronze_sources)
    materialize_wordnet(lake=lake, wordnet_dir=make_wordnet(tmp_path / "wordnet"))

    first = run_assets(lake=lake, assets=[config.config_classes])
    second = run_assets(lake=lake, assets=[config.config_classes])

    [first_event] = first.get_asset_materialization_events()
    [second_event] = second.get_asset_materialization_events()
    assert first_event.materialization.metadata["is_reused"].value is False
    assert second_event.materialization.metadata["is_reused"].value is True
    manifest = read_build_manifest(
        path=lake.paths.config_dir("classes") / "_classes.json",
        model=ClassesManifest,
    )
    assert manifest is not None
    written = build_dir(
        layer_dir=lake.paths.config_dir("classes"), build_id=manifest.build_id
    )
    edges = read_parquet_table(
        class_table_file(build_dir=written, table="class_edges")
    ).to_pylist()
    assert {
        "child": "face.n.01",
        "parent": "person.n.01",
        "relation": "grouped_in",
    } in edges


def test_a_csv_change_changes_the_code_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = config.derive_classes_code_version()
    csv_dir = tmp_path / "decisions"
    csv_dir.mkdir()
    for path in CONFIG_CSV_DIR.glob("*.csv"):
        (csv_dir / path.name).write_text(path.read_text())
    with (csv_dir / "part_of_edges.csv").open("a") as file:
        file.write("left.n.03,person.n.01\n")
    monkeypatch.setattr(target=config, name="CONFIG_CSV_DIR", value=csv_dir)
    assert config.derive_classes_code_version() != before


def test_the_dict_dir_is_where_the_archive_unpacks(tmp_path: Path) -> None:
    dict_dir = tmp_path / "src" / "WordNet-3.0" / "dict"
    dict_dir.mkdir(parents=True)
    (dict_dir / "data.noun").write_text("  1 licence\n")
    archive = tmp_path / "wordnet" / "WordNet-3.0.tar.gz"
    archive.parent.mkdir()
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "src" / "WordNet-3.0", arcname="WordNet-3.0")

    unpack_archive_beside(archive)

    assert (wordnet_dict_dir(UPath(archive.parent)) / "data.noun").is_file()
