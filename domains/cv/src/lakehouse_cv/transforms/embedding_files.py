#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Write the embedding files of one split from a cache of vectors.

A vector depends on the pixels, the crop and the model, and on nothing else. Bronze
pins the pixels, and a crop embedding row holds its crop. So the cache of one model
holds a vector for each key, and a build of any silver reads it.

A run embeds each row that the cache lacks into parts of the cache, and then writes
the target from the cache. `vector_cache` holds both steps.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import duckdb
import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.box_identity import IMAGE_ID_SQL
from lakehouse_cv.contract.silver_tables import (
    CROP_EMBEDDING_SCHEMA,
    EMBEDDING_COLUMN,
    EMBEDDING_MODEL_METADATA_KEY,
    EMBEDDING_SCHEMA,
    EMBEDDING_VERSION_METADATA_KEY,
    boxes_file,
    crop_embeddings_file,
    embeddings_file,
    images_file,
)
from lakehouse_cv.transforms.embeddings import (
    EMBEDDING_MODEL,
    ITEMS_PER_REQUEST,
    Crop,
    Embedder,
)
from lakehouse_cv.transforms.progress_log import ProgressLog
from lakehouse_cv.transforms.vector_cache import (
    PartWriter,
    VectorFormat,
    build_vector_batch,
    count_rows,
    list_vector_files,
    remove_unusable_parts,
    write_sorted_vectors,
)

# Bump this when a vector changes under the same model name, such as with new weights
# or a new crop. Every vector is then embedded again.
EMBEDDING_VERSION = "1"


@dataclass(frozen=True)
class VectorTable:
    """One embedding file: the rows that need a vector, and the way to embed them."""

    label: str
    schema: pa.Schema
    # The id that sorts the file.
    key: str
    # A vector serves a row when these columns are equal.
    match_columns: tuple[str, ...]
    rows_file: Callable[..., UPath]
    target_file: Callable[..., UPath]
    # Select the rows of the silver file `$rows`, in the columns of the schema less the
    # vector.
    rows_query: str
    embed: Callable[
        [Embedder, pa.RecordBatch, Callable[[str], str]], NDArray[np.float32]
    ]

    @property
    def row_columns(self) -> list[str]:
        return [name for name in self.schema.names if name != EMBEDDING_COLUMN]


def _embed_images(
    embedder: Embedder,
    rows: pa.RecordBatch,
    locate_image: Callable[[str], str],
) -> NDArray[np.float32]:
    names: list[str] = rows.column("file_name").to_pylist()
    return embedder.embed_images([locate_image(name) for name in names])


def _embed_crops(
    embedder: Embedder,
    rows: pa.RecordBatch,
    locate_image: Callable[[str], str],
) -> NDArray[np.float32]:
    columns = rows.to_pydict()
    return embedder.embed_crops(
        [
            Crop(path=locate_image(name), x=x, y=y, width=width, height=height)
            for name, x, y, width, height in zip(
                columns["file_name"],
                columns["crop_x"],
                columns["crop_y"],
                columns["crop_width"],
                columns["crop_height"],
                strict=True,
            )
        ]
    )


IMAGE_VECTORS = VectorTable(
    label="image embeddings",
    schema=EMBEDDING_SCHEMA,
    key="image_id",
    match_columns=("image_id",),
    rows_file=images_file,
    target_file=embeddings_file,
    rows_query=f"""
    select dataset, split, file_name, {IMAGE_ID_SQL} as image_id
    from read_parquet($rows)
    """,
    embed=_embed_images,
)

# The box on the pixel grid, from a silver or a gold box row. `round_even` rounds half
# to even, as Python's `round` does. A box under half a pixel still names one pixel, so
# the crop on the server has an area. A crop starts no later than the last pixel of its
# box. Rounding otherwise moves a sliver at the image border off the image, and the
# server then crops nothing.
CROP_SQL = """
least(round_even(x, 0), ceil(x + w) - 1)::integer as crop_x,
least(round_even(y, 0), ceil(y + h) - 1)::integer as crop_y,
greatest(1, round_even(w, 0))::integer as crop_width,
greatest(1, round_even(h, 0))::integer as crop_height
"""

CROP_VECTORS = VectorTable(
    label="crop embeddings",
    schema=CROP_EMBEDDING_SCHEMA,
    key="box_id",
    match_columns=("box_id", "crop_x", "crop_y", "crop_width", "crop_height"),
    rows_file=boxes_file,
    target_file=crop_embeddings_file,
    rows_query=f"""
    select dataset, split, file_name, box_id, box_index, {CROP_SQL}
    from read_parquet($rows)
    """,
    embed=_embed_crops,
)

VECTOR_TABLES = (IMAGE_VECTORS, CROP_VECTORS)


@dataclass(frozen=True)
class SplitVectorFiles:
    """The files that one run reads and writes for one split and one table."""

    # The silver file whose rows need a vector.
    rows: UPath
    target: UPath
    # The parts of the cache, for one model, one table and one split.
    cache_dir: UPath


@dataclass(frozen=True)
class VectorCount:
    written: int
    embedded: int

    @property
    def reused(self) -> int:
        return self.written - self.embedded


def write_vectors(
    *,
    store: LakeStore,
    embedder: Embedder,
    table: VectorTable,
    files: SplitVectorFiles,
    locate_image: Callable[[str], str],
    log: Callable[[str], None],
) -> VectorCount:
    """Write the embedding file of one split, and embed only a row with no vector."""
    vector_format = describe_vector_format(table)
    remove_unusable_parts(vector_format=vector_format, cache_dir=files.cache_dir)
    label = f"{files.target.stem} {table.label}"
    with store.duckdb() as connection:
        select_wanted_rows(connection=connection, table=table, rows=files.rows)
        embedded = _embed_missing_rows(
            connection=connection,
            embedder=embedder,
            table=table,
            vector_format=vector_format,
            cache_dir=files.cache_dir,
            locate_image=locate_image,
            progress_label=f"{label} to embed",
            log=log,
        )
        written = write_sorted_vectors(
            connection=connection,
            vector_format=vector_format,
            pool=list_vector_files(
                vector_format=vector_format, cache_dir=files.cache_dir
            ),
            target=files.target,
            progress_label=f"{label} to write",
            log=log,
        )
    return VectorCount(written=written, embedded=embedded)


def describe_vector_format(table: VectorTable) -> VectorFormat:
    return VectorFormat(
        schema=table.schema,
        key=table.key,
        match_columns=table.match_columns,
        footer={
            EMBEDDING_MODEL_METADATA_KEY: EMBEDDING_MODEL.encode(),
            EMBEDDING_VERSION_METADATA_KEY: EMBEDDING_VERSION.encode(),
        },
    )


def select_wanted_rows(
    *, connection: duckdb.DuckDBPyConnection, table: VectorTable, rows: UPath
) -> None:
    """Fill the temporary table `wanted` with the rows of a silver file, by the id."""
    # Every range of the target reads the cache again. The footers stay in memory.
    connection.execute("set parquet_metadata_cache = true")
    connection.execute(
        query=f"create temp table wanted as {table.rows_query} order by {table.key}",
        parameters={"rows": str(rows)},
    )


def _embed_missing_rows(
    *,
    connection: duckdb.DuckDBPyConnection,
    embedder: Embedder,
    table: VectorTable,
    vector_format: VectorFormat,
    cache_dir: UPath,
    locate_image: Callable[[str], str],
    progress_label: str,
    log: Callable[[str], None],
) -> int:
    pool = list_vector_files(vector_format=vector_format, cache_dir=cache_dir)
    match = ", ".join(table.match_columns)
    if pool:
        connection.execute(
            query=f"""
            create temp table missing as
            select w.* from wanted w
            anti join (select {match} from read_parquet($pool)) p using ({match})
            """,
            parameters={"pool": [str(path) for path in pool]},
        )
    else:
        connection.execute("create temp view missing as select * from wanted")
    total = count_rows(connection=connection, table_name="missing")
    progress = ProgressLog(log=log, label=progress_label, total=total)
    writer = PartWriter(vector_format=vector_format, cache_dir=cache_dir)
    try:
        # In the order of the id, so that every part covers one narrow range of ids.
        for rows in connection.execute(
            f"select * from missing order by {table.key}"
        ).to_arrow_reader(ITEMS_PER_REQUEST):
            writer.add(
                build_vector_batch(
                    vector_format=vector_format,
                    rows=rows,
                    vectors=table.embed(embedder, rows, locate_image),
                )
            )
            progress.advance(rows.num_rows)
    finally:
        # A part closes on an error too, so every vector already paid for stays.
        writer.close()
    progress.finish()
    return total
