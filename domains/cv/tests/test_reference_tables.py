#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The class tables come from WordNet, bronze and the decisions, and the assets write
them."""

import re
from pathlib import Path

import dagster as dg
import pytest
from upath import UPath

from lakehouse_core.parquet_files import read_parquet_table
from lakehouse_cv.contract.manifests import ReferenceManifest, build_dir
from lakehouse_cv.contract.reference_tables import reference_table_file
from lakehouse_cv.defs import reference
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
    REFERENCE_CSV_DIR,
    ClassDecisions,
    SourceCategories,
    build_reference_tables,
    find_class_cycle,
    find_reference_problems,
)
from lakehouse_cv.transforms.layer_builds import read_build_manifest
from tests.fixtures import make_lvis, make_open_images, make_wordnet
from tests.lake_runs import materialize_bronze_links, run_assets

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
    return build_reference_tables(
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
        find_reference_problems(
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
            {"target_classes": [{"class_name": "car.n.01"}]},
            "target_classes: unknown class car.n.01",
        ),
    ],
)
def test_a_bad_decision_is_a_problem(
    rows: dict[str, list[dict[str, str]]], problem: str
) -> None:
    decisions = _decisions(**rows)
    problems = find_reference_problems(
        tables=_build(decisions), decisions=decisions, wordnet=WORDNET
    )
    assert any(found.startswith(problem) for found in problems), problems


def test_a_cycle_needs_one_relation() -> None:
    decisions = _decisions(
        part_of_edges=[{"child": "person.n.01", "parent": "man.n.01"}]
    )
    problems = find_reference_problems(
        tables=_build(decisions), decisions=decisions, wordnet=WORDNET
    )
    assert not any("cycle" in problem for problem in problems), problems


def test_the_decisions_map_every_category_of_each_source() -> None:
    decisions = ClassDecisions.read_csv_files(REFERENCE_CSV_DIR)
    mapped = {
        (row["dataset"], row["source_class"]) for row in decisions.source_class_map
    }
    for name, source in SOURCE_BY_NAME.items():
        if name == "lvis":
            continue
        for source_class in source.spec.category_map:
            assert (name, source_class.lower()) in mapped


def test_every_decided_class_is_named_like_a_synset() -> None:
    decisions = ClassDecisions.read_csv_files(REFERENCE_CSV_DIR)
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
    csv_dir = tmp_path / "decisions"
    csv_dir.mkdir()
    (csv_dir / "source_class_map.csv").write_text(
        "dataset,source_class,class_name,mapped_by\n"
        "open_images,/m/01g317,person.n.01,lvis_name\n"
        "open_images,/m/01jfm_,license_plate.n.01,manual\n"
        "open_images,/m/0dzct,face.n.01,lvis_name\n"
    )
    (csv_dir / "custom_classes.csv").write_text(
        "class_name,display_name,description,parent\n"
        "other.n.01,other,A source category that no class names,entity.n.01\n"
    )
    (csv_dir / "part_of_edges.csv").write_text("child,parent\nface.n.01,head.n.01\n")
    (csv_dir / "target_classes.csv").write_text("class_name\nface.n.01\n")
    monkeypatch.setattr(target=reference, name="REFERENCE_CSV_DIR", value=csv_dir)
    materialize_bronze_links(lake=lake, sources=bronze_sources)
    wordnet_dir = make_wordnet(tmp_path / "wordnet")
    wordnet = run_assets(
        lake=lake,
        assets=[reference.reference_wordnet],
        run_config=dg.RunConfig(
            ops={
                reference.reference_wordnet.op.name: {
                    "config": {"source_dir": str(wordnet_dir)}
                }
            }
        ),
    )
    assert wordnet.success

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
    edges = read_parquet_table(
        reference_table_file(build_dir=written, table="class_edges")
    ).to_pylist()
    assert {
        "child": "face.n.01",
        "parent": "person.n.01",
        "relation": "grouped_in",
    } in edges


def test_a_csv_change_changes_the_code_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = reference.derive_reference_code_version()
    csv_dir = tmp_path / "decisions"
    csv_dir.mkdir()
    for path in REFERENCE_CSV_DIR.glob("*.csv"):
        (csv_dir / path.name).write_text(path.read_text())
    with (csv_dir / "part_of_edges.csv").open("a") as file:
        file.write("left.n.03,person.n.01\n")
    monkeypatch.setattr(target=reference, name="REFERENCE_CSV_DIR", value=csv_dir)
    assert reference.derive_reference_code_version() != before
