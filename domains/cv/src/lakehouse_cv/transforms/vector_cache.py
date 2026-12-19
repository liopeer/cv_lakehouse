#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""A cache of vectors in closed parts, and the sorted files that a build reads from it.

A cache holds the vectors of one model and one version. A run adds parts, one closed
file at a time, so a run that stops keeps every closed part. The footer of a part names
the model and the version. A target file is written one range of keys at a time, so a
file of any size fits in memory. The cache never shrinks.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from upath import UPath

from lakehouse_core.lake_files import replace_file
from lakehouse_core.parquet_files import open_parquet_writer, read_parquet_schema
from lakehouse_cv.contract.silver_tables import (
    EMBEDDING_COLUMN,
    EMBEDDING_ROWS_PER_ROW_GROUP,
)
from lakehouse_cv.transforms.progress_log import ProgressLog

# A closed part holds at most this many new vectors, which is 128 MB.
ROWS_PER_PART = 65_536
# The target is written in ranges of keys of about this many rows, which is 128 MB.
ROWS_PER_RANGE = 65_536

PART_SUFFIX = ".parquet"
_NEXT_SUFFIX = ".next"


@dataclass(frozen=True)
class VectorFormat:
    """The columns of a vector file, its key, and the model of its vectors."""

    schema: pa.Schema
    # The column of hex digits that sorts a file and splits it into ranges.
    key: str
    # A vector serves a row when these columns are equal.
    match_columns: tuple[str, ...]
    # The Parquet footer that names the model and the version of every vector.
    footer: Mapping[bytes, bytes]

    @property
    def row_columns(self) -> list[str]:
        return [name for name in self.schema.names if name != EMBEDDING_COLUMN]


def holds_vectors_of_format(*, vector_format: VectorFormat, path: UPath) -> bool:
    """Tell a vector file whose schema and footer are those of the format."""
    try:
        schema = read_parquet_schema(path)
    except (OSError, pa.ArrowInvalid):
        return False
    metadata = schema.metadata or {}
    footer = {key: metadata.get(key) for key in vector_format.footer}
    return footer == dict(vector_format.footer) and schema.remove_metadata().equals(
        vector_format.schema
    )


def open_vector_writer(*, vector_format: VectorFormat, path: UPath) -> pq.ParquetWriter:
    return open_parquet_writer(
        path=path, schema=vector_format.schema.with_metadata(vector_format.footer)
    )


def list_vector_files(*, vector_format: VectorFormat, cache_dir: UPath) -> list[UPath]:
    """Return the parts of the cache that hold vectors of the format."""
    if not cache_dir.exists():
        return []
    return [
        path
        for path in sorted(cache_dir.glob(f"*{PART_SUFFIX}"))
        if holds_vectors_of_format(vector_format=vector_format, path=path)
    ]


def remove_unusable_parts(*, vector_format: VectorFormat, cache_dir: UPath) -> None:
    """Remove a part that a stopped run left open, or that holds another format."""
    if not cache_dir.exists():
        return
    for path in cache_dir.iterdir():
        if not path.name.endswith(PART_SUFFIX) or not holds_vectors_of_format(
            vector_format=vector_format, path=path
        ):
            path.unlink()


def write_sorted_vectors(
    *,
    connection: duckdb.DuckDBPyConnection,
    vector_format: VectorFormat,
    pool: Sequence[UPath],
    target: UPath,
    progress_label: str,
    log: Callable[[str], None],
) -> int:
    """Write a vector for every row of the table `wanted` to the target, by the key.

    Every file of the pool is sorted by the key, or holds one range of the keys, so a
    range reads only a few row groups. Return the row count.
    """
    total = count_rows(connection=connection, table_name="wanted")
    progress = ProgressLog(log=log, label=progress_label, total=total)
    following = target.with_name(target.name + _NEXT_SUFFIX)
    written = 0
    with open_vector_writer(vector_format=vector_format, path=following) as writer:
        for lower, upper in split_key_ranges(total) if pool and total else ():
            rows = _read_vector_range(
                connection=connection,
                vector_format=vector_format,
                pool=pool,
                lower=lower,
                upper=upper,
            )
            writer.write_table(rows, row_group_size=EMBEDDING_ROWS_PER_ROW_GROUP)
            written += rows.num_rows
            progress.advance(rows.num_rows)
    if written != total:
        following.unlink()
        raise ValueError(
            f"{target}: {total - written} of {total} rows have no vector to write."
        )
    replace_file(source=following, target=target)
    progress.finish()
    return written


def _read_vector_range(
    *,
    connection: duckdb.DuckDBPyConnection,
    vector_format: VectorFormat,
    pool: Sequence[UPath],
    lower: str | None,
    upper: str | None,
) -> pa.Table:
    key = vector_format.key
    parameters: dict[str, object] = {"pool": [str(path) for path in pool]}
    conditions: list[str] = []
    for alias in ("w", "v"):
        if lower is not None:
            conditions.append(f"{alias}.{key} >= $lower")
        if upper is not None:
            conditions.append(f"{alias}.{key} < $upper")
    if lower is not None:
        parameters["lower"] = lower
    if upper is not None:
        parameters["upper"] = upper
    where = f"where {' and '.join(conditions)}" if conditions else ""
    columns = ", ".join(f"w.{name}" for name in vector_format.row_columns)
    match = ", ".join(vector_format.match_columns)
    ordered = ", ".join(f"w.{name}" for name in vector_format.match_columns)
    # Two runs that embed at the same time can both cache a vector. Both copies are
    # equal, so either one serves.
    query = f"""
    select {columns}, v.{EMBEDDING_COLUMN}
    from wanted w
    join read_parquet($pool) v using ({match})
    {where}
    qualify row_number() over (partition by {ordered}) = 1
    order by {ordered}
    """
    return (
        connection.execute(query=query, parameters=parameters)
        .to_arrow_table()
        .cast(vector_format.schema)
    )


def split_key_ranges(row_count: int) -> list[tuple[str | None, str | None]]:
    """Split the keys into ranges of about `ROWS_PER_RANGE` rows, by the leading digits.

    A key is a digest written in hex, so its digits spread evenly. The first and the
    last range are open, so every string is in exactly one range.
    """
    digits = 1
    while 16**digits * ROWS_PER_RANGE < row_count:
        digits += 1
    bounds: list[str | None] = [f"{i:0{digits}x}" for i in range(1, 16**digits)]
    return list(zip([None, *bounds], [*bounds, None], strict=True))


def build_vector_batch(
    *,
    vector_format: VectorFormat,
    rows: pa.RecordBatch,
    vectors: NDArray[np.float32],
) -> pa.RecordBatch:
    columns = [
        rows.column(field.name).cast(field.type)
        for field in vector_format.schema
        if field.name != EMBEDDING_COLUMN
    ]
    return pa.RecordBatch.from_arrays(
        arrays=[*columns, _wrap_vectors_as_list_array(vectors)],
        schema=vector_format.schema,
    )


def _wrap_vectors_as_list_array(vectors: NDArray[np.float32]) -> pa.ListArray:
    """Wrap an (N, 512) array as a list column, with no Python round trip."""
    count, dimension = vectors.shape
    offsets = pa.array(np.arange(count + 1, dtype=np.int32) * dimension)
    return pa.ListArray.from_arrays(
        offsets=offsets, values=pa.array(vectors.reshape(-1))
    )


def count_rows(*, connection: duckdb.DuckDBPyConnection, table_name: str) -> int:
    row = connection.execute(f"select count(*) from {table_name}").fetchone()
    return 0 if row is None else int(row[0])


class PartWriter:
    """Write vectors into parts of at most `ROWS_PER_PART` rows.

    A part is written under a temporary name, and gets its own name once it is closed,
    so every file that ends in `.parquet` is whole.
    """

    def __init__(self, *, vector_format: VectorFormat, cache_dir: UPath) -> None:
        self._vector_format = vector_format
        self._cache_dir = cache_dir
        self._writer: pq.ParquetWriter | None = None
        self._writing: UPath | None = None
        self._rows = 0

    def add(self, batch: pa.RecordBatch) -> None:
        if batch.num_rows == 0:
            return
        if self._writer is None:
            self._writing = self._cache_dir / f"part-{uuid.uuid4().hex}.writing"
            self._writer = open_vector_writer(
                vector_format=self._vector_format, path=self._writing
            )
        self._writer.write_batch(batch, row_group_size=EMBEDDING_ROWS_PER_ROW_GROUP)
        self._rows += batch.num_rows
        if self._rows >= ROWS_PER_PART:
            self.close()

    def close(self) -> None:
        if self._writer is None or self._writing is None:
            return
        self._writer.close()
        replace_file(
            source=self._writing,
            target=self._writing.with_name(self._writing.stem + PART_SUFFIX),
        )
        self._writer, self._writing, self._rows = None, None, 0
