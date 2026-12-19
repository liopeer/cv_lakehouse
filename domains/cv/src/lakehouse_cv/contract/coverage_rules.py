#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The coverage rules: per set and class, what a missing box means. See ADR 0023 and
ADR 0031."""

from __future__ import annotations

from enum import StrEnum

import pyarrow as pa
from upath import UPath

from lakehouse_core.table_spec import Layer, TableSpec


class CoverageStatus(StrEnum):
    # The set boxes every instance of the class on the image.
    EXHAUSTIVE = "exhaustive"
    # The class is not on the image.
    ABSENT = "absent"
    # The set boxes some instances of the class, not all.
    PARTIAL = "partial"


# The class of a rule row that stands for every class that the set maps a category to.
EVERY_MAPPED_CLASS = "*"

COVERAGE_RULE_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="class_name", type=pa.string(), nullable=False),
        pa.field(name="status", type=pa.string(), nullable=False),
        pa.field(name="reason", type=pa.string(), nullable=False),
    ]
)

COVERAGE_RULES_TABLE = TableSpec(
    name="coverage_rules",
    layer=Layer.CONFIG,
    schema=COVERAGE_RULE_SCHEMA,
    key=("dataset", "class_name"),
    description="The coverage of each set and class, with `*` expanded.",
)


def coverage_rules_file(build_dir: UPath) -> UPath:
    return build_dir / f"{COVERAGE_RULES_TABLE.name}.parquet"
