#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Hash every image file of a bronze source, with a memo per pinned bronze file.

A pinned file, such as an archive, never changes (ADR 0022). So the memo of the image
files that it holds stays valid while its pin is the same. A run reads only a file that
the memo lacks, in closed parts, so a run that stops keeps its work. A memo that a run
completed holds every file of its pinned file, and a listing that disagrees with it
fails the run.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, cast

import duckdb
import pyarrow as pa
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.parquet_files import (
    open_parquet_writer,
    read_parquet_schema,
    read_parquet_table,
)
from lakehouse_core.published_files import PublishedFile, reject_incomplete_copy
from lakehouse_cv.contract.media_tables import (
    IMAGE_FILE_SCHEMA,
    MEDIA_IMAGE_SCHEMA,
    image_files_file,
    media_images_file,
)
from lakehouse_cv.contract.silver_tables import ROWS_PER_ROW_GROUP
from lakehouse_cv.sources.base import IMAGE_SUFFIXES
from lakehouse_cv.transforms.image_bytes import (
    MEDIA_BYTES_VERSION,
    ImageFacts,
    read_image_facts,
)
from lakehouse_cv.transforms.progress_log import ProgressLog
from lakehouse_cv.transforms.vector_cache import PART_SUFFIX, PartWriter

MEMO_SCHEMA = pa.schema(
    [
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="size", type=pa.int64(), nullable=False),
        *MEDIA_IMAGE_SCHEMA,
    ]
)
# The files that one batch reads, at most `workers` at a time.
FILES_PER_BATCH = 4096
COMPLETE_MARKER = "_complete.json"


@dataclass(frozen=True)
class ListedFile:
    """One image file of a bronze copy, as the listing found it."""

    file_name: str
    size: int


@dataclass(frozen=True)
class PinnedImages:
    """The image files that one pinned bronze file holds."""

    owner: PublishedFile
    files: tuple[ListedFile, ...]


def select_image_archives(
    *, published_files: Sequence[PublishedFile], image_archives: Sequence[str]
) -> list[PublishedFile]:
    """Pick the pinned files that hold the images. A path without a pin fails."""
    pinned_by_path = {
        published_file.path: published_file for published_file in published_files
    }
    unpinned = [path for path in image_archives if path not in pinned_by_path]
    if unpinned:
        raise ValueError(f"The bronze manifest pins no {', '.join(unpinned)}.")
    return [pinned_by_path[path] for path in image_archives]


def list_bronze_images(
    *, copy_dir: UPath, published_files: Sequence[PublishedFile]
) -> list[PinnedImages]:
    """List every image file of a bronze copy, by the pinned file that holds it.

    An unpacked archive holds the files under its directory, and is listed with no
    image too. A plain image file holds itself. A deeper directory owns a file under it.
    """
    reject_incomplete_copy(bronze_dir=copy_dir, published_files=published_files)
    owners: dict[str, PublishedFile] = {}
    sizes: dict[str, int] = {}
    for published_file in sorted(published_files, key=lambda f: len(_required_path(f))):
        for file_name, size in _list_files(
            copy_dir=copy_dir, published_file=published_file
        ):
            if file_name.lower().endswith(IMAGE_SUFFIXES):
                owners[file_name] = published_file
                sizes[file_name] = size
    files_by_owner: dict[str, list[ListedFile]] = {}
    for name in sorted(owners):
        files_by_owner.setdefault(owners[name].path, []).append(
            ListedFile(file_name=name, size=sizes[name])
        )
    return [
        PinnedImages(owner=owner, files=tuple(files_by_owner.get(owner.path, [])))
        for owner in published_files
        if owner.unpacked_path is not None or owner.path in files_by_owner
    ]


def _required_path(published_file: PublishedFile) -> str:
    return published_file.unpacked_path or published_file.path


def _list_files(
    *, copy_dir: UPath, published_file: PublishedFile
) -> list[tuple[str, int]]:
    path = copy_dir / _required_path(published_file)
    base = copy_dir.path.rstrip("/") + "/"
    if published_file.unpacked_path is None:
        return [(_required_path(published_file), int(path.fs.size(path.path)))]
    # fsspec returns a dict of the file infos by name when `detail` is set.
    found = cast("dict[str, dict[str, Any]]", path.fs.find(path.path, detail=True))
    return [
        (name.removeprefix(base), int(info["size"]))
        for name, info in found.items()
        if info["type"] == "file"
    ]


def memo_dir(*, media_dir: UPath, owner: PublishedFile) -> UPath:
    """The memo of one pinned file, under the version of the facts and its pin."""
    pin = f"{owner.checksum.kind}:{owner.checksum.value}:{owner.size}"
    digest = hashlib.sha256(pin.encode("utf-8")).hexdigest()[:16]
    return media_dir / "cache" / MEDIA_BYTES_VERSION / f"{owner.path}-{digest}"


def hash_pinned_images(
    *,
    copy_dir: UPath,
    pinned: PinnedImages,
    memo: UPath,
    workers: int,
    log: Callable[[str], None],
) -> int:
    """Read every file that the memo lacks, and complete the memo. Return the count.

    A file whose size differs from the memo fails, and so does a file of the memo that
    is gone. Once the memo is complete, a new file fails too.
    """
    _remove_unusable_parts(memo)
    known = _read_memo_sizes(memo)
    listed = {file.file_name: file.size for file in pinned.files}
    _reject_disagreement(
        known=known,
        listed=listed,
        is_complete=(memo / COMPLETE_MARKER).exists(),
        label=pinned.owner.path,
    )
    missing = [file for file in pinned.files if file.file_name not in known]
    progress = ProgressLog(
        log=log, label=f"{pinned.owner.path} files to read", total=len(missing)
    )
    writer = PartWriter(schema=MEMO_SCHEMA, cache_dir=memo)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(missing), FILES_PER_BATCH):
                batch = missing[start : start + FILES_PER_BATCH]
                facts = list(
                    pool.map(
                        lambda file: _read_file(copy_dir=copy_dir, file=file), batch
                    )
                )
                writer.add(_build_memo_batch(files=batch, facts=facts))
                progress.advance(len(batch))
    finally:
        # A part closes on an error too, so every file already read stays.
        writer.close()
    progress.finish()
    memo.mkdir(parents=True, exist_ok=True)
    (memo / COMPLETE_MARKER).write_text(json.dumps({"num_files": len(listed)}))
    return len(missing)


def _read_file(*, copy_dir: UPath, file: ListedFile) -> ImageFacts:
    # One GET on S3. `read_bytes` asks for the size first, a second request per file.
    data = cast("bytes", copy_dir.fs.cat_file((copy_dir / file.file_name).path))
    if len(data) != file.size:
        raise ValueError(
            f"{file.file_name} has {len(data)} bytes, and the listing said {file.size}."
        )
    return read_image_facts(data)


def _build_memo_batch(
    *, files: Sequence[ListedFile], facts: Sequence[ImageFacts]
) -> pa.RecordBatch:
    columns: dict[str, list[object]] = {
        "file_name": [file.file_name for file in files],
        "size": [fact.size for fact in facts],
    }
    for name in MEDIA_IMAGE_SCHEMA.names:
        columns[name] = [getattr(fact, name) for fact in facts]
    return pa.RecordBatch.from_pydict(columns, schema=MEMO_SCHEMA)


def _reject_disagreement(
    *, known: dict[str, int], listed: dict[str, int], is_complete: bool, label: str
) -> None:
    gone = sorted(set(known) - set(listed))
    resized = sorted(
        name for name in set(known) & set(listed) if known[name] != listed[name]
    )
    added = sorted(set(listed) - set(known)) if is_complete else []
    problems = [
        *(f"{name} is gone" for name in gone[:5]),
        *(f"{name} changed its size" for name in resized[:5]),
        *(f"{name} is new" for name in added[:5]),
    ]
    if problems:
        raise ValueError(
            f"The files of {label} disagree with its pin: {len(gone)} gone, "
            f"{len(resized)} resized, {len(added)} new. "
            f"Examples: {'; '.join(problems)}"
        )


def _read_memo_sizes(memo: UPath) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for part in _list_parts(memo):
        table = read_parquet_table(part, columns=["file_name", "size"])
        sizes.update(
            zip(
                table.column("file_name").to_pylist(),
                table.column("size").to_pylist(),
                strict=True,
            )
        )
    return sizes


def _list_parts(memo: UPath) -> list[UPath]:
    if not memo.exists():
        return []
    return sorted(memo.glob(f"*{PART_SUFFIX}"))


def _remove_unusable_parts(memo: UPath) -> None:
    """Remove a part that a stopped run left open, or that holds other columns."""
    if not memo.exists():
        return
    for path in memo.iterdir():
        if path.name == COMPLETE_MARKER:
            continue
        if not path.name.endswith(PART_SUFFIX) or not _holds_memo_rows(path):
            path.unlink()


def _holds_memo_rows(path: UPath) -> bool:
    try:
        return read_parquet_schema(path).remove_metadata().equals(MEMO_SCHEMA)
    except (OSError, pa.ArrowInvalid):
        return False


@dataclass(frozen=True)
class ImageFileCount:
    num_files: int
    num_images: int
    num_errors: int


def write_image_files_build(
    *,
    store: LakeStore,
    image_source: str,
    memos: Sequence[UPath],
    build_dir: UPath,
) -> ImageFileCount:
    """Write the files of a source by name, and the facts of its images by sha256."""
    parts = [str(part) for memo in memos for part in _list_parts(memo)]
    with store.duckdb() as connection:
        _load_rows(
            connection=connection, name="memo_parts", files=parts, schema=MEMO_SCHEMA
        )
        connection.execute(
            """
            create temp table memo as select * from memo_parts
            qualify row_number() over (partition by file_name order by sha256) = 1
            """
        )
        num_files = write_query_rows(
            connection=connection,
            query="""
            select $source as image_source, file_name, size, sha256
            from memo order by file_name
            """,
            parameters={"source": image_source},
            schema=IMAGE_FILE_SCHEMA,
            path=image_files_file(build_dir),
        )
        num_images = write_query_rows(
            connection=connection,
            query="""
            select * exclude (file_name, size) from memo
            qualify row_number() over (partition by sha256 order by file_name) = 1
            order by sha256
            """,
            parameters={},
            schema=MEDIA_IMAGE_SCHEMA,
            path=media_images_file(build_dir),
        )
        num_errors = _count(
            connection=connection,
            query="select count(distinct sha256) from memo where error is not null",
        )
    return ImageFileCount(
        num_files=num_files, num_images=num_images, num_errors=num_errors
    )


def merge_media_images(
    *, store: LakeStore, image_files_builds: Sequence[UPath], target: UPath
) -> int:
    """Write the images of every source once, by sha256. Return the image count.

    The facts of a sha256 come from its bytes, so two sources agree on them. A
    disagreement fails.
    """
    files = [str(media_images_file(build)) for build in image_files_builds]
    with store.duckdb() as connection:
        _load_rows(
            connection=connection, name="images", files=files, schema=MEDIA_IMAGE_SCHEMA
        )
        conflicts = connection.execute(
            """
            select sha256 from images group by sha256
            having count(
                distinct (width, height, format, exif_orientation, phash, error)
            ) > 1
            limit 5
            """
        ).fetchall()
        if conflicts:
            raise ValueError(
                "Two sources give other facts for the same bytes: "
                f"{', '.join(row[0] for row in conflicts)}"
            )
        return write_query_rows(
            connection=connection,
            query="""
            select * from images
            qualify row_number() over (partition by sha256) = 1
            order by sha256
            """,
            parameters={},
            schema=MEDIA_IMAGE_SCHEMA,
            path=target,
        )


def _load_rows(
    *,
    connection: duckdb.DuckDBPyConnection,
    name: str,
    files: Sequence[str],
    schema: pa.Schema,
) -> None:
    """Load Parquet files into a temporary table. No file gives an empty table."""
    if files:
        connection.execute(
            query=f"create temp table {name} as select * from read_parquet($files)",
            parameters={"files": list(files)},
        )
    else:
        connection.register(f"{name}_empty", schema.empty_table())
        connection.execute(f"create temp table {name} as select * from {name}_empty")


def write_query_rows(
    *,
    connection: duckdb.DuckDBPyConnection,
    query: str,
    parameters: dict[str, object],
    schema: pa.Schema,
    path: UPath,
) -> int:
    """Write the rows of a query, in the columns and the types of the schema."""
    selected = ", ".join(schema.names)
    reader = connection.execute(
        query=f"select {selected} from ({query})", parameters=parameters
    ).to_arrow_reader(ROWS_PER_ROW_GROUP)
    count = 0
    with open_parquet_writer(path=path, schema=schema) as writer:
        for batch in reader:
            writer.write_batch(batch.cast(schema))
            count += batch.num_rows
    return count


def _count(*, connection: duckdb.DuckDBPyConnection, query: str) -> int:
    row = connection.execute(query).fetchone()
    return 0 if row is None else int(row[0])
