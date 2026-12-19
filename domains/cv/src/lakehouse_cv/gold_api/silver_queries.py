#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Read the current build of one silver set for a read-only view in LightlyStudio.

LightlyStudio shows each silver set beside gold (ADR 0028 rule 32). A view keys an
image by its image key, the sha256 of its file in `media/image_files`, as gold does.
The join of a silver build with the image files runs once per pair of builds. The API
keeps the result in a local directory, sorted by the key of each table, so a page reads
one sorted file.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
from pydantic import BaseModel

from lakehouse_core.bronze_manifest import BRONZE_MANIFEST
from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.gold_tables import GROUP_MEMBER_TYPE
from lakehouse_cv.contract.manifests import (
    MEDIA_MANIFEST,
    SILVER_MANIFEST,
    CvBronzeManifest,
    MediaManifest,
    SilverManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import derive_bronze_prefix, image_files_file
from lakehouse_cv.contract.silver_tables import boxes_file, images_file
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.sources.source_registry import (
    IMAGE_SOURCE_BY_DATASET,
    PIXEL_GROUP_BY_DATASET,
    SOURCE_BY_NAME,
    SPEC_BY_NAME,
)
from lakehouse_cv.transforms.layer_builds import silver_build_dir

SILVER_VIEW_IMAGE_SCHEMA = pa.schema(
    [
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        # The name in silver, relative to the image root of the split.
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="role", type=pa.string(), nullable=False),
        pa.field(name="width", type=pa.int32(), nullable=False),
        pa.field(name="height", type=pa.int32(), nullable=False),
        # Relative to the lake root, as in gold.
        pa.field(name="image_path", type=pa.string(), nullable=False),
    ]
)

SILVER_VIEW_BOX_SCHEMA = pa.schema(
    [
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="class_name", type=pa.string(), nullable=False),
        pa.field(name="source_class", type=pa.string()),
        pa.field(name="x", type=pa.float64(), nullable=False),
        pa.field(name="y", type=pa.float64(), nullable=False),
        pa.field(name="w", type=pa.float64(), nullable=False),
        pa.field(name="h", type=pa.float64(), nullable=False),
        pa.field(name="origin", type=pa.string(), nullable=False),
        # Always empty: a silver box merges nothing. The column matches gold.
        pa.field(name="members", type=pa.list_(GROUP_MEMBER_TYPE), nullable=False),
    ]
)

_ROLE_RANK = {"train": 0, "val": 1, "test": 2}


class ServedSilverSet(BaseModel):
    """One silver set that the API serves for a read-only view."""

    dataset: str
    build_id: str
    group: str
    image_source: str
    image_files_build_id: str


class SilverBuildChangedError(RuntimeError):
    pass


@dataclass(frozen=True)
class SilverViewFiles:
    images: str
    boxes: str


@dataclass(frozen=True)
class SilverPage:
    rows: pa.Table
    next_after: str | None


def find_served_silver_set(*, paths: CvLakePaths, name: str) -> ServedSilverSet | None:
    """Find a set with a silver build and a build of its image files."""
    if name not in SOURCE_BY_NAME:
        return None
    manifest_path = paths.silver_dir(name) / SILVER_MANIFEST
    image_source = IMAGE_SOURCE_BY_DATASET[name]
    media_path = paths.media_dir("image_files") / image_source / MEDIA_MANIFEST
    if not (manifest_path.exists() and media_path.exists()):
        return None
    return ServedSilverSet(
        dataset=name,
        build_id=read_manifest(path=manifest_path, model=SilverManifest).build_id,
        group=PIXEL_GROUP_BY_DATASET[name].value,
        image_source=image_source,
        image_files_build_id=read_manifest(
            path=media_path, model=MediaManifest
        ).build_id,
    )


def list_served_silver_sets(paths: CvLakePaths) -> list[ServedSilverSet]:
    return [
        served
        for name in sorted(SOURCE_BY_NAME)
        if (served := find_served_silver_set(paths=paths, name=name)) is not None
    ]


class SilverViewCache:
    """Join each served silver build with its image files once, in a local directory."""

    def __init__(self, *, store: LakeStore, cache_dir: Path) -> None:
        self._store = store
        self._paths = CvLakePaths(store.root)
        self._cache_dir = cache_dir
        self._locks_lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def locate(self, served: ServedSilverSet) -> SilverViewFiles:
        digest = hashlib.sha256(served.model_dump_json().encode("utf-8")).hexdigest()[
            :16
        ]
        target = self._cache_dir / f"{served.dataset}-{digest}"
        files = SilverViewFiles(
            images=str(target / "images.parquet"), boxes=str(target / "boxes.parquet")
        )
        if target.exists():
            return files
        # One lock per view: a long join of one set blocks no other set.
        with self._locks_lock:
            lock = self._locks.setdefault(target.name, threading.Lock())
        with lock:
            if not target.exists():
                partial = self._cache_dir / f".{target.name}.partial"
                shutil.rmtree(partial, ignore_errors=True)
                partial.mkdir(parents=True)
                self._write_view(served=served, target_dir=partial)
                partial.rename(target)
                self._remove_stale_views(served=served, kept=target)
        return files

    def _remove_stale_views(self, *, served: ServedSilverSet, kept: Path) -> None:
        # A request that still reads an old file keeps it open, so this is safe.
        for stale in self._cache_dir.glob(f"{served.dataset}-*"):
            if stale != kept:
                shutil.rmtree(stale, ignore_errors=True)

    def _write_view(self, *, served: ServedSilverSet, target_dir: Path) -> None:
        paths = self._paths
        silver = read_manifest(
            path=paths.silver_dir(served.dataset) / SILVER_MANIFEST,
            model=SilverManifest,
        )
        if silver.build_id != served.build_id:
            raise SilverBuildChangedError(
                f"Silver {served.dataset} changed to build {silver.build_id} "
                f"during the request for build {served.build_id}."
            )
        bronze = read_manifest(
            path=paths.bronze_dir(served.image_source) / BRONZE_MANIFEST,
            model=CvBronzeManifest,
        )
        spec = SPEC_BY_NAME[served.dataset]
        silver_dir = silver_build_dir(paths=paths, manifest=silver)
        split_roots = pa.Table.from_pylist(
            [
                {
                    "split": split,
                    "role": spec.split_roles[split].value,
                    "role_rank": _ROLE_RANK[spec.split_roles[split].value],
                    "prefix": derive_bronze_prefix(
                        image_root=silver.image_roots[split],
                        bronze_path=bronze.path,
                    ),
                }
                for split in silver.splits
            ]
        )
        location = self._store.location(self._store.resolve(bronze.path)).rstrip("/")
        image_files = image_files_file(
            build_dir(
                layer_dir=paths.media_dir("image_files") / served.image_source,
                build_id=served.image_files_build_id,
            )
        )
        with self._store.duckdb() as connection:
            # The default spill directory is under the working directory, which the
            # image does not let the API write. Open Images spills.
            connection.execute(query=f"set temp_directory = '{target_dir / 'spill'}'")
            connection.register("split_roots", split_roots)
            # One set can hold the same bytes twice. The view keeps the copy with the
            # strictest role, as gold does. A silver image without a file is left out.
            connection.execute(
                query="""
                create temp table kept as
                select
                    f.sha256 as image_key, i.dataset, i.split, i.file_name, r.role,
                    i.width, i.height,
                    cast($location as varchar) || '/' || r.prefix || i.file_name
                        as image_path
                from read_parquet($images) i
                join split_roots r using (split)
                join read_parquet($image_files) f
                    on f.file_name = r.prefix || i.file_name
                qualify row_number() over (
                    partition by f.sha256
                    order by r.role_rank desc, i.split, i.file_name
                ) = 1
                """,
                parameters={
                    "images": [
                        str(images_file(build_dir=silver_dir, split=split))
                        for split in silver.splits
                    ],
                    "image_files": str(image_files),
                    "location": location,
                },
            )
            connection.execute(
                query="copy (select * from kept order by image_key) to $path",
                parameters={"path": str(target_dir / "images.parquet")},
            )
            connection.execute(
                query="""
                copy (
                    select
                        b.box_id, k.image_key, b.dataset, b.class_name, b.source_class,
                        b.x, b.y, b.w, b.h, b.origin
                    from read_parquet($boxes) b
                    join kept k using (split, file_name)
                    order by b.box_id
                ) to $path
                """,
                parameters={
                    "boxes": [
                        str(boxes_file(build_dir=silver_dir, split=split))
                        for split in silver.splits
                    ],
                    "path": str(target_dir / "boxes.parquet"),
                },
            )


def _build_shard_condition(
    *, shard: int | None, num_shards: int | None, parameters: dict[str, object]
) -> str:
    if shard is None or num_shards is None:
        return ""
    parameters["shard"] = shard
    parameters["num_shards"] = num_shards
    return "and ('0x' || left(image_key, 8))::ubigint % $num_shards = $shard"


def read_silver_page(
    *,
    store: LakeStore,
    files: SilverViewFiles,
    table: str,
    limit: int,
    after: str | None,
    shard: int | None,
    num_shards: int | None,
) -> SilverPage:
    """Read one page of images by image key, or of boxes by box id."""
    key, path, schema = (
        ("image_key", files.images, SILVER_VIEW_IMAGE_SCHEMA)
        if table == "images"
        else ("box_id", files.boxes, SILVER_VIEW_BOX_SCHEMA)
    )
    parameters: dict[str, object] = {"path": path, "limit": limit}
    shard_sql = _build_shard_condition(
        shard=shard, num_shards=num_shards, parameters=parameters
    )
    after_sql = ""
    if after is not None:
        after_sql = f"and {key} > cast($after as varchar)"
        parameters["after"] = after
    members = ", []::struct(dataset varchar, box_id varchar, iou double)[] as members"
    query = f"""
    select *{members if table == "boxes" else ""}
    from read_parquet($path)
    where true {after_sql} {shard_sql}
    order by {key} limit $limit
    """
    with store.duckdb() as connection:
        rows = connection.execute(query=query, parameters=parameters).to_arrow_table()
    next_after = rows.column(key)[-1].as_py() if rows.num_rows == limit else None
    return SilverPage(
        rows=rows.select(schema.names).cast(schema), next_after=next_after
    )


def count_silver_images(
    *,
    store: LakeStore,
    files: SilverViewFiles,
    shard: int | None,
    num_shards: int | None,
) -> int:
    parameters: dict[str, object] = {"path": files.images}
    shard_sql = _build_shard_condition(
        shard=shard, num_shards=num_shards, parameters=parameters
    )
    with store.duckdb() as connection:
        row = connection.execute(
            query=f"select count(*) from read_parquet($path) where true {shard_sql}",
            parameters=parameters,
        ).fetchone()
    return 0 if row is None else row[0]


def list_silver_classes(*, store: LakeStore, files: SilverViewFiles) -> list[str]:
    with store.duckdb() as connection:
        return [
            row[0]
            for row in connection.execute(
                query="select distinct class_name from read_parquet($path) order by 1",
                parameters={"path": files.boxes},
            ).fetchall()
        ]
