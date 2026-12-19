#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The text vectors of the classes: one per class and prompt template."""

from __future__ import annotations

import pyarrow as pa
from upath import UPath

from lakehouse_core.table_spec import Layer, TableSpec
from lakehouse_cv.contract.silver_tables import EMBEDDING_COLUMN

CLASS_EMBEDDING_SCHEMA = pa.schema(
    [
        pa.field(name="class_name", type=pa.string(), nullable=False),
        # The name of the template that wrote the prompt, such as `gloss`.
        pa.field(name="template", type=pa.string(), nullable=False),
        pa.field(name="prompt", type=pa.string(), nullable=False),
        pa.field(name="embedding_model", type=pa.string(), nullable=False),
        pa.field(name="embedding_version", type=pa.string(), nullable=False),
        # L2-normalised by the server.
        pa.field(name=EMBEDDING_COLUMN, type=pa.list_(pa.float32()), nullable=False),
    ]
)

CLASS_EMBEDDINGS_TABLE = TableSpec(
    name="class_embeddings",
    layer=Layer.CONFIG,
    schema=CLASS_EMBEDDING_SCHEMA,
    key=("class_name", "template"),
    description="One text vector per class and prompt template.",
)


def class_embeddings_file(build_dir: UPath) -> UPath:
    return build_dir / f"{CLASS_EMBEDDINGS_TABLE.name}.parquet"
