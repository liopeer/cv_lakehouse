#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Expand and check the coverage rules in `lakehouse_cv/config/coverage_rules.csv`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence, Set
from pathlib import Path

import pyarrow as pa

from lakehouse_cv.contract.coverage_rules import (
    COVERAGE_RULE_SCHEMA,
    EVERY_MAPPED_CLASS,
    CoverageStatus,
)
from lakehouse_cv.transforms.class_tables import (
    CONFIG_CSV_DIR,
    CsvRow,
    read_csv_rows,
)

COVERAGE_RULES_CSV = CONFIG_CSV_DIR / "coverage_rules.csv"
COVERAGE_RULE_COLUMNS = ("dataset", "class_name", "status", "reason")


def read_coverage_rule_rows(path: Path) -> list[CsvRow]:
    return read_csv_rows(path=path, columns=COVERAGE_RULE_COLUMNS)


def expand_coverage_rules(
    *, rows: Sequence[CsvRow], source_class_map: pa.Table
) -> pa.Table:
    """Replace each `*` row by one row per class that the set maps to.

    A row that names the class wins over the `*` row of its set.
    """
    mapped: dict[str, set[str]] = {}
    for row in source_class_map.select(["dataset", "class_name"]).to_pylist():
        mapped.setdefault(row["dataset"], set()).add(row["class_name"])
    rules = {
        (row["dataset"], row["class_name"]): row
        for row in rows
        if row["class_name"] != EVERY_MAPPED_CLASS
    }
    for row in rows:
        if row["class_name"] != EVERY_MAPPED_CLASS:
            continue
        for class_name in mapped.get(row["dataset"], set()):
            rules.setdefault(
                (row["dataset"], class_name), {**row, "class_name": class_name}
            )
    return pa.Table.from_pylist(
        mapping=[rules[key] for key in sorted(rules)], schema=COVERAGE_RULE_SCHEMA
    )


def find_coverage_rule_problems(
    *,
    rules: pa.Table,
    rows: Sequence[CsvRow],
    class_names: Set[str],
    dataset_names: Set[str],
) -> list[str]:
    statuses = {status.value for status in CoverageStatus}
    problems: list[str] = []
    keys = Counter((row["dataset"], row["class_name"]) for row in rows)
    problems.extend(
        f"coverage_rules: the key {key} repeats"
        for key, count in sorted(keys.items())
        if count > 1
    )
    for row in rows:
        where = f"coverage_rules: {row['dataset']}/{row['class_name']}"
        if row["dataset"] not in dataset_names:
            problems.append(f"{where} names an unknown set")
        if (
            row["class_name"] != EVERY_MAPPED_CLASS
            and row["class_name"] not in class_names
        ):
            problems.append(f"{where} names an unknown class")
        if row["status"] not in statuses:
            problems.append(f"{where} has the unknown status {row['status']}")
        if not row["reason"].strip():
            problems.append(f"{where} gives no reason")
    covered = set(rules.column("dataset").to_pylist())
    problems.extend(
        f"coverage_rules: the set {name} has no rule"
        for name in sorted(dataset_names - covered)
    )
    return problems
