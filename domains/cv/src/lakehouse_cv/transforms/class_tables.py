#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Read the CSV files of the reference tables, and find what is wrong in them."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa

from lakehouse_core.table_spec import TableSpec
from lakehouse_cv.contract.reference_tables import (
    FALLBACK_CLASS_NAME,
    REFERENCE_TABLES,
    ClassRelation,
)

REFERENCE_CSV_DIR = Path(__file__).resolve().parent.parent / "reference"


def read_reference_csv_texts(csv_dir: Path) -> list[str]:
    return [
        reference_csv_file(csv_dir=csv_dir, table=table).read_text()
        for table in REFERENCE_TABLES
    ]


def reference_csv_file(*, csv_dir: Path, table: TableSpec) -> Path:
    return csv_dir / f"{table.name}.csv"


def read_reference_tables(csv_dir: Path) -> dict[str, pa.Table]:
    return {
        table.name: _read_csv_table(
            path=reference_csv_file(csv_dir=csv_dir, table=table), table=table
        )
        for table in REFERENCE_TABLES
    }


def _read_csv_table(*, path: Path, table: TableSpec) -> pa.Table:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != table.schema.names:
            raise ValueError(
                f"{path.name} has the columns {reader.fieldnames}, "
                f"not {table.schema.names}"
            )
        rows = list(reader)
    return pa.Table.from_pydict(
        {
            field.name: [
                _parse_cell(text=row[field.name], field_type=field.type) for row in rows
            ]
            for field in table.schema
        },
        schema=table.schema,
    )


def _parse_cell(*, text: str, field_type: pa.DataType) -> str | int | bool:
    if pa.types.is_boolean(field_type):
        if text not in ("true", "false"):
            raise ValueError(f"{text!r} is not true or false")
        return text == "true"
    if pa.types.is_integer(field_type):
        return int(text)
    return text


def find_reference_problems(tables: Mapping[str, pa.Table]) -> list[str]:
    classes = tables["classes"].to_pylist()
    edges = tables["class_edges"].to_pylist()
    source_map = tables["source_class_map"].to_pylist()
    class_names = {row["class_name"] for row in classes}
    relations = {relation.value for relation in ClassRelation}
    problems: list[str] = []
    for table in REFERENCE_TABLES:
        keys = Counter(
            tuple(row[column] for column in table.key)
            for row in tables[table.name].to_pylist()
        )
        problems.extend(
            f"{table.name}: the key {key} repeats"
            for key, count in sorted(keys.items())
            if count > 1
        )
    ids = Counter(row["class_id"] for row in classes)
    problems.extend(
        f"classes: the id {class_id} repeats"
        for class_id, count in sorted(ids.items())
        if count > 1
    )
    if FALLBACK_CLASS_NAME not in class_names:
        problems.append(f"classes: no class {FALLBACK_CLASS_NAME}")
    for edge in edges:
        if edge["relation"] not in relations:
            problems.append(f"class_edges: unknown relation {edge['relation']}")
        problems.extend(
            f"class_edges: unknown class {edge[end]}"
            for end in ("child", "parent")
            if edge[end] not in class_names
        )
    for relation in ClassRelation:
        cycle = find_class_cycle(
            [
                (edge["child"], edge["parent"])
                for edge in edges
                if edge["relation"] == relation.value
            ]
        )
        if cycle is not None:
            problems.append(f"class_edges: the {relation} cycle {' -> '.join(cycle)}")
    for row in source_map:
        if row["class_name"] not in class_names:
            problems.append(
                f"source_class_map: {row['dataset']}/{row['source_class']} maps to "
                f"the unknown class {row['class_name']}"
            )
        if row["source_class"] != row["source_class"].lower():
            problems.append(
                f"source_class_map: {row['dataset']}/{row['source_class']} is not "
                "lower case"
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
