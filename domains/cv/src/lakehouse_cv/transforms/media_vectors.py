#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Write the media vectors: one per image, or one per crop of a silver box, by sha256.

A vector is keyed by the sha256, the crop, the model and the version. The version holds
the preprocessing that the server reports, so a server with another resize writes to
another cache. See ADR 0024.

The silver caches hold vectors of the same model, keyed by the silver ids. When the
server reports the preprocessing that made them, a run copies them, keyed again by the
sha256, instead of embedding again. It first embeds a sample of the copies again, and
fails when a vector differs. The copy is a memo: it changes no vector.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass

import duckdb
import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from upath import UPath

from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.media_tables import (
    CROP_SQL,
    MEDIA_CROP_EMBEDDING_SCHEMA,
    MEDIA_IMAGE_EMBEDDING_SCHEMA,
)
from lakehouse_cv.contract.silver_tables import (
    EMBEDDING_COLUMN,
    EMBEDDING_MODEL_METADATA_KEY,
    EMBEDDING_VERSION_METADATA_KEY,
)
from lakehouse_cv.transforms.embedding_files import (
    CROP_VECTORS,
    EMBEDDING_VERSION,
    IMAGE_VECTORS,
    VectorTable,
    describe_vector_format,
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

# The preprocessing of the ROCm server, which made every vector of the silver caches.
LEGACY_SILVER_PREPROCESSING = "pillow-torchvision-1"
# The copied vectors that a run embeds again, the ones with the lowest keys.
VERIFY_SAMPLE_SIZE = 256
VERIFY_MIN_COSINE = 0.999

CROP_COLUMNS = ("crop_x", "crop_y", "crop_width", "crop_height")

type Locate = Callable[[str], str]


@dataclass(frozen=True)
class MediaVectorTable:
    """One media vector table: its key, and the silver vectors that seed it."""

    name: str
    schema: pa.Schema
    match_columns: tuple[str, ...]
    legacy: VectorTable

    @property
    def is_crop(self) -> bool:
        return len(self.match_columns) > 1

    @property
    def row_columns(self) -> list[str]:
        return [name for name in self.schema.names if name != EMBEDDING_COLUMN]


MEDIA_IMAGE_VECTORS = MediaVectorTable(
    name="image_embeddings",
    schema=MEDIA_IMAGE_EMBEDDING_SCHEMA,
    match_columns=("sha256",),
    legacy=IMAGE_VECTORS,
)

MEDIA_CROP_VECTORS = MediaVectorTable(
    name="crop_embeddings",
    schema=MEDIA_CROP_EMBEDDING_SCHEMA,
    match_columns=("sha256", *CROP_COLUMNS),
    legacy=CROP_VECTORS,
)


@dataclass(frozen=True)
class SplitRoot:
    """The image source of one silver split, and the path of its root under bronze."""

    dataset: str
    split: str
    image_source: str
    prefix: str


@dataclass(frozen=True)
class MediaVectorInputs:
    """The files that decide which keys need a vector."""

    # The `image_files.parquet` of every image source.
    image_files: Sequence[UPath]
    # The `images.parquet` of `media/images`. An image with an error gets no vector.
    images: UPath
    split_roots: Sequence[SplitRoot]
    # The silver boxes files whose crops need a vector. Empty for the image vectors.
    boxes: Sequence[UPath] = ()
    # The parts of the silver caches, in the format of `legacy`.
    legacy_pools: Sequence[UPath] = ()


@dataclass(frozen=True)
class MediaVectorCount:
    written: int
    seeded: int
    embedded: int


def describe_media_version(preprocessing: str) -> str:
    return f"{EMBEDDING_VERSION}/{preprocessing}"


def describe_media_format(
    *, table: MediaVectorTable, preprocessing: str
) -> VectorFormat:
    return VectorFormat(
        schema=table.schema,
        key="sha256",
        match_columns=table.match_columns,
        footer={
            EMBEDDING_MODEL_METADATA_KEY: EMBEDDING_MODEL.encode(),
            EMBEDDING_VERSION_METADATA_KEY: describe_media_version(
                preprocessing
            ).encode(),
        },
    )


def media_cache_dir(*, media_dir: UPath, preprocessing: str) -> UPath:
    version = sha256_fingerprint(
        [EMBEDDING_MODEL, describe_media_version(preprocessing)]
    )
    return media_dir / "cache" / version


def list_legacy_pools(
    *, table: MediaVectorTable, cache_dir: UPath, splits: Sequence[str]
) -> list[UPath]:
    """List the parts of one silver cache that hold vectors of the silver format."""
    vector_format = describe_vector_format(table.legacy)
    table_dir = table.legacy.target_file(build_dir=cache_dir, split="any").parent.name
    return [
        part
        for split in splits
        for part in list_vector_files(
            vector_format=vector_format, cache_dir=cache_dir / table_dir / split
        )
    ]


def write_media_vectors(
    *,
    store: LakeStore,
    embedder: Embedder,
    table: MediaVectorTable,
    inputs: MediaVectorInputs,
    preprocessing: str,
    cache_dir: UPath,
    target: UPath,
    locators: Mapping[str, Locate],
    hold_disk: Callable[[str], AbstractContextManager[None]],
    log: Callable[[str], None],
) -> MediaVectorCount:
    """Write a vector for every wanted key, sorted by the key.

    `locators` maps an image source to the function that names a file for the server.
    `hold_disk` holds the disk of an image source while its files are embedded.
    """
    vector_format = describe_media_format(table=table, preprocessing=preprocessing)
    remove_unusable_parts(vector_format=vector_format, cache_dir=cache_dir)
    with store.duckdb() as connection:
        # Every range of the target reads the cache again. The footers stay in memory.
        connection.execute("set parquet_metadata_cache = true")
        _load_inputs(connection=connection, inputs=inputs)
        _select_wanted_keys(
            connection=connection,
            table=table,
            inputs=inputs,
            version=describe_media_version(preprocessing),
        )
        _select_missing_keys(
            connection=connection,
            table=table,
            pool=list_vector_files(vector_format=vector_format, cache_dir=cache_dir),
        )
        seeded = 0
        if inputs.legacy_pools and preprocessing == LEGACY_SILVER_PREPROCESSING:
            seeded = _seed_from_legacy_pools(
                connection=connection,
                embedder=embedder,
                table=table,
                vector_format=vector_format,
                legacy_pools=inputs.legacy_pools,
                cache_dir=cache_dir,
                locators=locators,
                log=log,
            )
            _select_missing_keys(
                connection=connection,
                table=table,
                pool=list_vector_files(
                    vector_format=vector_format, cache_dir=cache_dir
                ),
            )
        embedded = _embed_missing_keys(
            connection=connection,
            embedder=embedder,
            table=table,
            vector_format=vector_format,
            cache_dir=cache_dir,
            locators=locators,
            hold_disk=hold_disk,
            log=log,
        )
        written = write_sorted_vectors(
            connection=connection,
            vector_format=vector_format,
            pool=list_vector_files(vector_format=vector_format, cache_dir=cache_dir),
            target=target,
            progress_label=f"{table.name} to write",
            log=log,
        )
    return MediaVectorCount(written=written, seeded=seeded, embedded=embedded)


def _load_inputs(
    *, connection: duckdb.DuckDBPyConnection, inputs: MediaVectorInputs
) -> None:
    connection.execute(
        query="""
        create temp table locations as
        select image_source, file_name, sha256 from read_parquet($files)
        """,
        parameters={"files": [str(path) for path in inputs.image_files]},
    )
    connection.execute(
        query="""
        create temp table usable as
        select sha256 from read_parquet($images) where error is null
        """,
        parameters={"images": str(inputs.images)},
    )
    roots = pa.table(
        {
            "dataset": [root.dataset for root in inputs.split_roots],
            "split": [root.split for root in inputs.split_roots],
            "image_source": [root.image_source for root in inputs.split_roots],
            "prefix": [root.prefix for root in inputs.split_roots],
        },
        schema=pa.schema(
            [
                ("dataset", pa.string()),
                ("split", pa.string()),
                ("image_source", pa.string()),
                ("prefix", pa.string()),
            ]
        ),
    )
    connection.register("split_roots_arrow", roots)
    connection.execute(
        "create temp table split_roots as select * from split_roots_arrow"
    )


def _select_wanted_keys(
    *,
    connection: duckdb.DuckDBPyConnection,
    table: MediaVectorTable,
    inputs: MediaVectorInputs,
    version: str,
) -> None:
    """Fill `wanted`: each key once, with the first file that holds its bytes."""
    keys = ", ".join(f"k.{column}" for column in table.match_columns)
    if table.is_crop:
        _select_silver_crops(connection=connection, boxes=inputs.boxes)
        source = """
        select l.sha256, c.crop_x, c.crop_y, c.crop_width, c.crop_height,
            c.image_source, c.file_name
        from silver_crops c join locations l using (image_source, file_name)
        """
    else:
        source = "select sha256, image_source, file_name from locations"
    connection.execute(
        query=f"""
        create temp table wanted as
        select {keys}, k.image_source, k.file_name,
            $model as embedding_model, $version as embedding_version
        from ({source}) k semi join usable u using (sha256)
        qualify row_number() over (
            partition by {keys} order by k.image_source, k.file_name
        ) = 1
        order by {keys}
        """,
        parameters={"model": EMBEDDING_MODEL, "version": version},
    )


def _select_silver_crops(
    *, connection: duckdb.DuckDBPyConnection, boxes: Sequence[UPath]
) -> None:
    """Fill `silver_crops` with the crop of every silver box, by its bronze file.

    A box whose file is not in the image files fails, as its vector would attach to no
    image or to the wrong one.
    """
    if boxes:
        connection.execute(
            query=f"""
            create temp table silver_crops as
            select r.image_source, r.prefix || b.file_name as file_name, {CROP_SQL}
            from read_parquet($boxes) b join split_roots r using (dataset, split)
            """,
            parameters={"boxes": [str(path) for path in boxes]},
        )
    else:
        connection.execute(
            """
            create temp table silver_crops (
                image_source varchar, file_name varchar, crop_x integer,
                crop_y integer, crop_width integer, crop_height integer
            )
            """
        )
    lost = connection.execute(
        """
        select distinct image_source, file_name from silver_crops
        anti join locations using (image_source, file_name)
        order by all limit 5
        """
    ).fetchall()
    if lost:
        examples = ", ".join(f"{source}/{name}" for source, name in lost)
        raise ValueError(
            f"Silver boxes name files that no image source holds: {examples}"
        )


def _select_missing_keys(
    *,
    connection: duckdb.DuckDBPyConnection,
    table: MediaVectorTable,
    pool: Sequence[UPath],
) -> None:
    match = ", ".join(table.match_columns)
    connection.execute("drop table if exists missing")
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
        connection.execute("create temp table missing as select * from wanted")


def _seed_from_legacy_pools(
    *,
    connection: duckdb.DuckDBPyConnection,
    embedder: Embedder,
    table: MediaVectorTable,
    vector_format: VectorFormat,
    legacy_pools: Sequence[UPath],
    cache_dir: UPath,
    locators: Mapping[str, Locate],
    log: Callable[[str], None],
) -> int:
    """Copy the silver vectors of the missing keys into the cache. Return the count."""
    match = ", ".join(table.match_columns)
    crop = "".join(f", v.{column}" for column in CROP_COLUMNS) if table.is_crop else ""
    connection.execute(
        query=f"""
        create temp table seed as
        select m.*, s.{EMBEDDING_COLUMN}
        from missing m
        join (
            select l.sha256{crop}, v.{EMBEDDING_COLUMN},
                v.dataset, v.split, v.file_name as silver_file_name
            from read_parquet($pools) v
            join split_roots r using (dataset, split)
            join locations l
                on l.image_source = r.image_source
                and l.file_name = r.prefix || v.file_name
        ) s using ({match})
        qualify row_number() over (
            partition by {", ".join(f"m.{c}" for c in table.match_columns)}
            order by s.dataset, s.split, s.silver_file_name
        ) = 1
        """,
        parameters={"pools": [str(path) for path in legacy_pools]},
    )
    total = count_rows(connection=connection, table_name="seed")
    if not total:
        return 0
    _verify_seed(
        connection=connection,
        embedder=embedder,
        table=table,
        locators=locators,
    )
    progress = ProgressLog(log=log, label=f"{table.name} to copy", total=total)
    writer = PartWriter(schema=vector_format.stored_schema, cache_dir=cache_dir)
    columns = ", ".join(table.schema.names)
    try:
        for rows in connection.execute(
            f"select {columns} from seed order by {match}"
        ).to_arrow_reader(ITEMS_PER_REQUEST):
            writer.add(rows.cast(vector_format.stored_schema))
            progress.advance(rows.num_rows)
    finally:
        writer.close()
    progress.finish()
    return total


def _verify_seed(
    *,
    connection: duckdb.DuckDBPyConnection,
    embedder: Embedder,
    table: MediaVectorTable,
    locators: Mapping[str, Locate],
) -> None:
    """Embed the copies with the lowest keys again, and fail when one differs."""
    order = ", ".join(table.match_columns)
    sample = connection.execute(
        query=f"select * from seed order by {order} limit $limit",
        parameters={"limit": VERIFY_SAMPLE_SIZE},
    ).to_arrow_table()
    copied = np.asarray(sample.column(EMBEDDING_COLUMN).to_pylist(), dtype=np.float32)
    fresh = _embed_rows(embedder=embedder, table=table, rows=sample, locators=locators)
    # Normalised here, so a vector of another length cannot pass as a match.
    cosines = np.sum(copied * fresh, axis=1) / (
        np.linalg.norm(copied, axis=1) * np.linalg.norm(fresh, axis=1)
    )
    worst = int(np.argmin(cosines))
    if cosines[worst] < VERIFY_MIN_COSINE:
        raise ValueError(
            f"A copied silver vector differs from the server: {table.name} "
            f"{sample.column('sha256')[worst].as_py()} has a cosine of "
            f"{cosines[worst]:.4f}. The server is not the one that made the silver "
            "vectors."
        )


def _embed_missing_keys(
    *,
    connection: duckdb.DuckDBPyConnection,
    embedder: Embedder,
    table: MediaVectorTable,
    vector_format: VectorFormat,
    cache_dir: UPath,
    locators: Mapping[str, Locate],
    hold_disk: Callable[[str], AbstractContextManager[None]],
    log: Callable[[str], None],
) -> int:
    total = count_rows(connection=connection, table_name="missing")
    progress = ProgressLog(log=log, label=f"{table.name} to embed", total=total)
    order = ", ".join(table.match_columns)
    sources = [
        row[0]
        for row in connection.execute(
            "select distinct image_source from missing order by 1"
        ).fetchall()
    ]
    writer = PartWriter(schema=vector_format.stored_schema, cache_dir=cache_dir)
    try:
        for image_source in sources:
            with hold_disk(image_source):
                # In the order of the key, so that every part covers a narrow range.
                for rows in connection.execute(
                    query=f"""
                    select * from missing where image_source = $source
                    order by {order}
                    """,
                    parameters={"source": image_source},
                ).to_arrow_reader(ITEMS_PER_REQUEST):
                    writer.add(
                        build_vector_batch(
                            vector_format=vector_format,
                            rows=rows,
                            vectors=_embed_rows(
                                embedder=embedder,
                                table=table,
                                rows=pa.Table.from_batches([rows]),
                                locators=locators,
                            ),
                        )
                    )
                    progress.advance(rows.num_rows)
    finally:
        # A part closes on an error too, so every vector already paid for stays.
        writer.close()
    progress.finish()
    return total


def _embed_rows(
    *,
    embedder: Embedder,
    table: MediaVectorTable,
    rows: pa.Table,
    locators: Mapping[str, Locate],
) -> NDArray[np.float32]:
    columns = rows.to_pydict()
    paths = [
        locators[source](name)
        for source, name in zip(
            columns["image_source"], columns["file_name"], strict=True
        )
    ]
    if not table.is_crop:
        return embedder.embed_images(paths)
    return embedder.embed_crops(
        [
            Crop(path=path, x=x, y=y, width=width, height=height)
            for path, x, y, width, height in zip(
                paths,
                columns["crop_x"],
                columns["crop_y"],
                columns["crop_width"],
                columns["crop_height"],
                strict=True,
            )
        ]
    )
