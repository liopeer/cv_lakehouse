#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Build the class tables from WordNet, the source categories and the decisions.

The decisions are CSV files in `lakehouse_cv/config/`. They map each category of a
source that names no synset, add the classes that WordNet lacks, and name the part_of
edges and the target classes. Everything else comes from WordNet and from bronze.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import pyarrow as pa
from upath import UPath

from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.parquet_files import read_parquet_table
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.config_tables import (
    CLASS_EDGE_SCHEMA,
    CLASS_SCHEMA,
    CLASS_TABLES,
    FALLBACK_CLASS_NAME,
    SOURCE_CLASS_MAP_SCHEMA,
    ClassOrigin,
    ClassRelation,
    MappedBy,
    class_table_file,
)
from lakehouse_cv.contract.manifests import build_dir
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.sources.wordnet import NounSynset
from lakehouse_cv.transforms.layer_builds import read_classes_build

CONFIG_CSV_DIR = Path(__file__).resolve().parent.parent / "config"

DECISION_COLUMNS: dict[str, tuple[str, ...]] = {
    "source_class_map": ("dataset", "source_class", "class_name", "mapped_by"),
    "custom_classes": ("class_name", "display_name", "description", "parent"),
    "part_of_edges": ("child", "parent"),
    "target_classes": ("class_name",),
}

type CsvRow = dict[str, str]


@dataclass(frozen=True)
class ClassDecisions:
    source_class_map: list[CsvRow]
    custom_classes: list[CsvRow]
    part_of_edges: list[CsvRow]
    target_classes: list[CsvRow]

    @classmethod
    def read_csv_files(cls, csv_dir: Path) -> Self:
        return cls(
            **{
                name: read_csv_rows(path=csv_dir / f"{name}.csv", columns=columns)
                for name, columns in DECISION_COLUMNS.items()
            }
        )


@dataclass(frozen=True)
class SourceCategories:
    # The synset of each LVIS category, by its lower case name.
    lvis_synsets: Mapping[str, str]
    # The (child, parent) pairs of the Open Images box hierarchy, as lower case MIDs.
    open_images_groups: Sequence[tuple[str, str]]


def read_class_tables(build_dir: UPath) -> dict[str, pa.Table]:
    return {
        table.name: read_parquet_table(
            class_table_file(build_dir=build_dir, table=table.name)
        )
        for table in CLASS_TABLES
    }


def read_built_class_tables(
    *, paths: CvLakePaths, build_id: str
) -> dict[str, pa.Table]:
    """Read the tables of a whole build of `config/classes`."""
    read_classes_build(paths=paths, build_id=build_id)
    return read_class_tables(
        build_dir(layer_dir=paths.config_dir("classes"), build_id=build_id)
    )


def select_class_by_source(
    *, dataset: str, source_class_map: pa.Table
) -> dict[str, str]:
    return {
        row["source_class"]: row["class_name"]
        for row in source_class_map.to_pylist()
        if row["dataset"] == dataset
    }


def derive_class_slice_fingerprint(
    *, dataset: str, tables: Mapping[str, pa.Table]
) -> str:
    """Digest the part of the classes that the silver of one dataset reads.

    That is its rows of `source_class_map`, every class name and every is_a edge. The
    target flags are not a part, so a new target rebuilds no silver.
    """
    class_by_source = select_class_by_source(
        dataset=dataset, source_class_map=tables["source_class_map"]
    )
    return sha256_fingerprint(
        [
            *(f"map {key}={value}" for key, value in sorted(class_by_source.items())),
            *(
                f"class {name}"
                for name in sorted(tables["classes"].column("class_name").to_pylist())
            ),
            *sorted(
                f"is_a {edge['child']}>{edge['parent']}"
                for edge in tables["class_edges"].to_pylist()
                if edge["relation"] == ClassRelation.IS_A.value
            ),
        ]
    )


def read_decision_csv_texts(csv_dir: Path) -> list[str]:
    return [(csv_dir / f"{name}.csv").read_text() for name in DECISION_COLUMNS]


def read_csv_rows(*, path: Path, columns: tuple[str, ...]) -> list[CsvRow]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(
                f"{path.name} has the columns {reader.fieldnames}, not {list(columns)}"
            )
        return list(reader)


def build_class_tables(
    *,
    wordnet: Mapping[str, NounSynset],
    decisions: ClassDecisions,
    categories: SourceCategories,
) -> dict[str, pa.Table]:
    """Build every table. A name that is no class gets no row, and is a problem."""
    source_rows = [
        *decisions.source_class_map,
        *(
            {
                "dataset": "lvis",
                "source_class": source_class,
                "class_name": class_name,
                "mapped_by": MappedBy.SOURCE.value,
            }
            for source_class, class_name in sorted(categories.lvis_synsets.items())
        ),
    ]
    custom = {row["class_name"]: row for row in decisions.custom_classes}
    targets = {row["class_name"] for row in decisions.target_classes}
    parents = _collect_is_a_parents(
        names=[
            *(row["class_name"] for row in source_rows),
            *custom,
            *(
                row[end]
                for row in decisions.part_of_edges
                for end in ("child", "parent")
            ),
            *targets,
        ],
        wordnet=wordnet,
        custom=custom,
    )
    class_rows = [
        _build_class_row(name=name, wordnet=wordnet, custom=custom, targets=targets)
        for name in sorted(parents)
    ]
    open_images_classes = {
        row["source_class"]: row["class_name"]
        for row in source_rows
        if row["dataset"] == "open_images"
    }
    edges = [
        *(
            (child, parent, ClassRelation.IS_A)
            for child, ups in parents.items()
            for parent in ups
        ),
        *(
            (row["child"], row["parent"], ClassRelation.PART_OF)
            for row in decisions.part_of_edges
        ),
        *_map_groups(
            groups=categories.open_images_groups, class_by_source=open_images_classes
        ),
    ]
    return {
        "classes": pa.Table.from_pylist(mapping=class_rows, schema=CLASS_SCHEMA),
        "class_edges": pa.Table.from_pylist(
            mapping=[
                {"child": child, "parent": parent, "relation": relation.value}
                for child, parent, relation in sorted(set(edges))
            ],
            schema=CLASS_EDGE_SCHEMA,
        ),
        "source_class_map": pa.Table.from_pylist(
            mapping=sorted(
                source_rows, key=lambda row: (row["dataset"], row["source_class"])
            ),
            schema=SOURCE_CLASS_MAP_SCHEMA,
        ),
    }


def _collect_is_a_parents(
    *,
    names: Iterable[str],
    wordnet: Mapping[str, NounSynset],
    custom: Mapping[str, CsvRow],
) -> dict[str, tuple[str, ...]]:
    """Return the is_a parents of every known name and of each of its ancestors."""
    parents: dict[str, tuple[str, ...]] = {}
    pending = list(names)
    while pending:
        name = pending.pop()
        if name in parents:
            continue
        if name in custom:
            parents[name] = (custom[name]["parent"],)
        elif name in wordnet:
            parents[name] = wordnet[name].hypernyms
        else:
            continue
        pending.extend(parents[name])
    return parents


def _build_class_row(
    *,
    name: str,
    wordnet: Mapping[str, NounSynset],
    custom: Mapping[str, CsvRow],
    targets: set[str],
) -> dict[str, str | bool]:
    if name in custom:
        row = custom[name]
        return {
            "class_name": name,
            "display_name": row["display_name"],
            "description": row["description"],
            "origin": ClassOrigin.CUSTOM.value,
            "is_target": name in targets,
        }
    synset = wordnet[name]
    return {
        "class_name": name,
        "display_name": synset.display_name,
        "description": synset.gloss,
        "origin": ClassOrigin.WORDNET.value,
        "is_target": name in targets,
    }


def _map_groups(
    *, groups: Iterable[tuple[str, str]], class_by_source: Mapping[str, str]
) -> list[tuple[str, str, ClassRelation]]:
    return [
        (class_by_source[child], class_by_source[parent], ClassRelation.GROUPED_IN)
        for child, parent in groups
        if child in class_by_source
        and parent in class_by_source
        and class_by_source[child] != class_by_source[parent]
    ]


def find_class_problems(
    *,
    tables: Mapping[str, pa.Table],
    decisions: ClassDecisions,
    wordnet: Mapping[str, NounSynset],
) -> list[str]:
    classes = tables["classes"].to_pylist()
    edges = tables["class_edges"].to_pylist()
    source_map = tables["source_class_map"].to_pylist()
    class_names = {row["class_name"] for row in classes}
    problems: list[str] = []
    for table in CLASS_TABLES:
        keys = Counter(
            tuple(row[column] for column in table.key)
            for row in tables[table.name].to_pylist()
        )
        problems.extend(
            f"{table.name}: the key {key} repeats"
            for key, count in sorted(keys.items())
            if count > 1
        )
    if FALLBACK_CLASS_NAME not in class_names:
        problems.append(f"classes: no class {FALLBACK_CLASS_NAME}")
    problems.extend(
        f"custom_classes: {row['class_name']} is a WordNet synset"
        for row in decisions.custom_classes
        if row["class_name"] in wordnet
    )
    problems.extend(
        f"target_classes: unknown class {row['class_name']}"
        for row in decisions.target_classes
        if row["class_name"] not in class_names
    )
    problems.extend(
        f"part_of_edges: {row['child']} > {row['parent']} names {row[end]}, "
        "which is not a class"
        for row in decisions.part_of_edges
        for end in ("child", "parent")
        if row[end] not in class_names
    )
    for edge in edges:
        problems.extend(
            f"class_edges: unknown class {edge[end]}"
            for end in ("child", "parent")
            if edge[end] not in class_names
        )
    problems.extend(find_class_cycle_problems(edges))
    tree = ClassTree.from_tables(
        classes=tables["classes"], class_edges=tables["class_edges"]
    )
    problems.extend(
        f"target_classes: {target} is an is_a ancestor of the target {name}"
        for name in sorted(tree.targets)
        for target in sorted(tree.is_a_ancestors(name) & tree.targets)
    )
    mapped_by = {member.value for member in MappedBy}
    for row in source_map:
        where = f"source_class_map: {row['dataset']}/{row['source_class']}"
        if row["class_name"] not in class_names:
            problems.append(f"{where} maps to the unknown class {row['class_name']}")
        if row["source_class"] != row["source_class"].lower():
            problems.append(f"{where} is not lower case")
        if row["mapped_by"] not in mapped_by:
            problems.append(f"{where} has the unknown mapped_by {row['mapped_by']}")
    return problems


def find_class_cycle_problems(edges: Sequence[Mapping[str, str]]) -> list[str]:
    cycles = {
        relation: find_class_cycle(
            [
                (edge["child"], edge["parent"])
                for edge in edges
                if edge["relation"] == relation.value
            ]
        )
        for relation in ClassRelation
    }
    problems = [
        f"class_edges: the {relation} cycle {' -> '.join(cycle)}"
        for relation, cycle in cycles.items()
        if cycle is not None
    ]
    spatial = (ClassRelation.IS_A, ClassRelation.PART_OF)
    if any(cycles[relation] is not None for relation in spatial):
        return problems
    mixed_cycle = find_class_cycle(
        [
            (edge["child"], edge["parent"])
            for edge in edges
            if edge["relation"] in {relation.value for relation in spatial}
        ]
    )
    if mixed_cycle is not None:
        problems.append(
            f"class_edges: the is_a and part_of cycle {' -> '.join(mixed_cycle)}"
        )
    return problems


def find_class_cycle(edges: Sequence[tuple[str, str]]) -> list[str] | None:
    """Return one cycle of the (child, parent) edges, such as [a, b, a], or None."""
    parents: dict[str, list[str]] = {}
    for child, parent in sorted(edges):
        parents.setdefault(child, []).append(parent)
    done: set[str] = set()
    path: list[str] = []

    def _visit(node: str) -> list[str] | None:
        if node in path:
            return [*path[path.index(node) :], node]
        if node in done:
            return None
        path.append(node)
        for parent in parents.get(node, []):
            cycle = _visit(parent)
            if cycle is not None:
                return cycle
        path.pop()
        done.add(node)
        return None

    for node in sorted(parents):
        cycle = _visit(node)
        if cycle is not None:
            return cycle
    return None
