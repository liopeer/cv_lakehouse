#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The vector cache: one vector for each match, when a key has many matches."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from upath import UPath

from lakehouse_cv.contract.silver_tables import EMBEDDING_COLUMN
from lakehouse_cv.transforms.vector_cache import (
    PartWriter,
    VectorFormat,
    build_vector_batch,
    list_vector_files,
    write_sorted_vectors,
)

VECTOR_FORMAT = VectorFormat(
    schema=pa.schema(
        [
            pa.field(name="sha256", type=pa.string(), nullable=False),
            pa.field(name="crop_x", type=pa.int32(), nullable=False),
            pa.field(
                name=EMBEDDING_COLUMN, type=pa.list_(pa.float32()), nullable=False
            ),
        ]
    ),
    key="sha256",
    match_columns=("sha256", "crop_x"),
    footer={b"embedding_model": b"test", b"embedding_version": b"1"},
)


def _write_part(*, cache_dir: Path, keys: list[tuple[str, int]]) -> None:
    rows = pa.record_batch(
        {
            "sha256": [sha256 for sha256, _ in keys],
            "crop_x": pa.array([crop_x for _, crop_x in keys], type=pa.int32()),
        }
    )
    vectors = np.array([[float(crop_x), 1.0] for _, crop_x in keys], dtype=np.float32)
    writer = PartWriter(schema=VECTOR_FORMAT.stored_schema, cache_dir=UPath(cache_dir))
    writer.add(
        build_vector_batch(vector_format=VECTOR_FORMAT, rows=rows, vectors=vectors)
    )
    writer.close()


def test_a_key_with_many_crops_and_a_copied_vector_keeps_one_row_per_crop(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_part(cache_dir=cache_dir, keys=[("aa", 0), ("aa", 1), ("bb", 0)])
    _write_part(cache_dir=cache_dir, keys=[("aa", 0)])
    target = UPath(tmp_path / "target.parquet")

    with duckdb.connect() as connection:
        connection.execute(
            "create temp table wanted as "
            "select * from (values ('bb', 0), ('aa', 1), ('aa', 0)) t(sha256, crop_x)"
        )
        written = write_sorted_vectors(
            connection=connection,
            vector_format=VECTOR_FORMAT,
            pool=list_vector_files(
                vector_format=VECTOR_FORMAT, cache_dir=UPath(cache_dir)
            ),
            target=target,
            progress_label="vectors",
            log=lambda _: None,
        )

    rows = pq.read_table(str(target)).to_pylist()
    assert written == 3
    assert [(row["sha256"], row["crop_x"]) for row in rows] == [
        ("aa", 0),
        ("aa", 1),
        ("bb", 0),
    ]
    assert [row[EMBEDDING_COLUMN][0] for row in rows] == [0.0, 1.0, 0.0]
