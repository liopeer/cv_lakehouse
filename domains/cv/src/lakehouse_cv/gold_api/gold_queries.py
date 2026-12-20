#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Read one page of the gold groups with DuckDB.

Each gold group names its current build in `gold/<group>/_gold.json`. A filter on the
group selects files and never opens the others. Every value that a caller sends is a
bound parameter.

A page of vectors selects its keys from gold first, and then reads their vectors from
the media assets, by the sha256 of the image and the crop of the box. Without a media
build, the vector endpoints serve no rows. A box that moved after its crop was embedded
gets no vector.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import pyarrow as pa
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.gold_tables import (
    GOLD_CROP_EMBEDDING_SCHEMA,
    GOLD_EMBEDDING_SCHEMA,
    GOLD_WORK_QUEUE_SCHEMA,
    GROUP_BOX_SCHEMA,
    GROUP_IMAGE_SCHEMA,
    gold_group_table_file,
)
from lakehouse_cv.contract.manifests import (
    MEDIA_MANIFEST,
    GoldGroupManifest,
    MediaVectorsManifest,
    ReleaseManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import CROP_SQL, vectors_file
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.gold_api.row_filters import (
    BoxFilter,
    ImageFilter,
    ImageSelection,
    WorkQueueFilter,
)
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.gold_merge_build import read_gold_group_manifest
from lakehouse_cv.transforms.gold_release import release_group_dir

IMAGE_VECTORS_NAME = "image_embeddings"
CROP_VECTORS_NAME = "crop_embeddings"


class GoldTable(StrEnum):
    IMAGES = "images"
    BOXES = "boxes"
    EMBEDDINGS = "embeddings"
    CROP_EMBEDDINGS = "crop_embeddings"


@dataclass(frozen=True)
class GoldPage:
    rows: pa.Table
    # The `after` of the next page, or None on the last page.
    next_after: str | None


@dataclass(frozen=True)
class MediaVectors:
    manifest: MediaVectorsManifest
    path: UPath


def read_gold_catalog(paths: CvLakePaths) -> dict[str, GoldGroupManifest]:
    """Return the current build of every gold group that the lake holds."""
    catalog = {}
    for group in PixelGroup:
        manifest = read_gold_group_manifest(paths=paths, group=group.value)
        if manifest is not None:
            catalog[group.value] = manifest
    return catalog


def find_media_vectors(*, paths: CvLakePaths, name: str) -> MediaVectors | None:
    layer_dir = paths.media_dir(name)
    path = layer_dir / MEDIA_MANIFEST
    if not path.exists():
        return None
    manifest = read_manifest(path=path, model=MediaVectorsManifest)
    return MediaVectors(
        manifest=manifest,
        path=vectors_file(build_dir(layer_dir=layer_dir, build_id=manifest.build_id)),
    )


@dataclass(frozen=True)
class _GroupFiles:
    group: str
    images: str
    boxes: str
    # Only the train rows of a current build, as a release holds the val and test rows.
    train_only: bool


def _select_group_files(
    *,
    paths: CvLakePaths,
    catalog: Mapping[str, GoldGroupManifest],
    release: ReleaseManifest | None,
    groups: Sequence[str],
) -> list[_GroupFiles]:
    files = []
    for group, manifest in sorted(catalog.items()):
        if groups and group not in groups:
            continue
        current = paths.gold_group_build_dir(group=group, build_id=manifest.build_id)
        files.append(
            _GroupFiles(
                group=group,
                images=str(gold_group_table_file(build_dir=current, table="images")),
                boxes=str(gold_group_table_file(build_dir=current, table="boxes")),
                train_only=release is not None,
            )
        )
    if release is not None:
        release_dir = paths.gold_release_dir(release.release)
        for released in release.groups:
            if groups and released.group not in groups:
                continue
            directory = release_group_dir(release_dir=release_dir, group=released.group)
            files.append(
                _GroupFiles(
                    group=released.group,
                    images=str(
                        gold_group_table_file(build_dir=directory, table="images")
                    ),
                    boxes=str(
                        gold_group_table_file(build_dir=directory, table="boxes")
                    ),
                    train_only=False,
                )
            )
    return files


def _build_sources(
    *, files: Sequence[_GroupFiles], parameters: dict[str, object]
) -> tuple[str, str]:
    """Return the union of the image rows and of the box rows, each with its group."""
    images: list[str] = []
    boxes: list[str] = []
    parameters["train"] = SplitRole.TRAIN.value
    for index, group_files in enumerate(files):
        parameters[f"group_{index}"] = group_files.group
        parameters[f"images_{index}"] = group_files.images
        parameters[f"boxes_{index}"] = group_files.boxes
        train = "where role = $train" if group_files.train_only else ""
        images.append(
            f"select *, cast($group_{index} as varchar) as gold_group "
            f"from read_parquet($images_{index}) {train}"
        )
        boxes.append(
            f"select *, cast($group_{index} as varchar) as gold_group "
            f"from read_parquet($boxes_{index})"
            + (
                " where image_key in (select image_key from "
                f"read_parquet($images_{index}) {train})"
                if group_files.train_only
                else ""
            )
        )
    return " union all ".join(images), " union all ".join(boxes)


def _build_image_conditions(
    *, selection: ImageSelection, parameters: dict[str, object], with_licence: bool
) -> list[str]:
    conditions: list[str] = []
    if selection.role:
        conditions.append("list_contains($roles, i.role)")
        parameters["roles"] = [role.value for role in selection.role]
    if selection.source:
        conditions.append(
            "list_has_any("
            "list_transform(i.source_roles, lambda s: s.dataset), $sources)"
        )
        parameters["sources"] = list(selection.source)
    if with_licence and selection.commercial_use is not None:
        conditions.append("i.commercial_use = cast($commercial_use as boolean)")
        parameters["commercial_use"] = selection.commercial_use
    if selection.shard is not None and selection.num_shards is not None:
        # The image key is a sha256, so its first 32 bits spread evenly. A box follows
        # its image. DuckDB's hash() is not stable across versions, so it is not used.
        conditions.append(
            "('0x' || left(i.image_key, 8))::ubigint % $num_shards = $shard"
        )
        parameters["num_shards"] = selection.num_shards
        parameters["shard"] = selection.shard
    return conditions


def _bind(*, query: str, parameters: Mapping[str, object]) -> dict[str, object]:
    """Keep the parameters that the query names. DuckDB rejects any other."""
    return {
        name: value
        for name, value in parameters.items()
        if re.search(rf"\${name}\b", query)
    }


def _join_conditions(conditions: Sequence[str]) -> str:
    return f"where {' and '.join(conditions)}" if conditions else ""


def read_gold_page(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    catalog: Mapping[str, GoldGroupManifest],
    release: ReleaseManifest | None,
    table: GoldTable,
    row_filter: ImageFilter,
    class_maps: Mapping[str, Mapping[str, str]] | None = None,
) -> GoldPage:
    """Read at most `row_filter.limit` rows, in the order of the key of the table.

    With a release, the val and test rows are the frozen ones. Without one, they are
    those of the current gold. The train rows are always those of the current gold.
    `class_maps` maps the classes of the boxes of each group, for `collapse_to`.
    """
    schema = {
        GoldTable.IMAGES: GROUP_IMAGE_SCHEMA,
        GoldTable.BOXES: GROUP_BOX_SCHEMA,
        GoldTable.EMBEDDINGS: GOLD_EMBEDDING_SCHEMA,
        GoldTable.CROP_EMBEDDINGS: GOLD_CROP_EMBEDDING_SCHEMA,
    }[table]
    vectors = None
    if table in (GoldTable.EMBEDDINGS, GoldTable.CROP_EMBEDDINGS):
        vectors = find_media_vectors(
            paths=paths,
            name=IMAGE_VECTORS_NAME
            if table == GoldTable.EMBEDDINGS
            else CROP_VECTORS_NAME,
        )
        if vectors is None:
            return GoldPage(rows=schema.empty_table(), next_after=None)
    files = _select_group_files(
        paths=paths, catalog=catalog, release=release, groups=row_filter.group
    )
    if not files:
        return GoldPage(rows=schema.empty_table(), next_after=None)
    parameters: dict[str, object] = {"limit": row_filter.limit}
    images_sql, boxes_sql = _build_sources(files=files, parameters=parameters)
    reads_boxes = table in (GoldTable.BOXES, GoldTable.CROP_EMBEDDINGS)
    key = "box_id" if reads_boxes else "image_key"
    image_conditions = _build_image_conditions(
        selection=row_filter, parameters=parameters, with_licence=not reads_boxes
    )
    with store.duckdb() as connection:
        if reads_boxes:
            box_filter = row_filter if isinstance(row_filter, BoxFilter) else None
            # Two groups can hold the same bytes as two images, so the group joins too.
            conditions = [
                "(g.gold_group, g.image_key) in (select i.gold_group, i.image_key "
                f"from ({images_sql}) i {_join_conditions(image_conditions)})"
            ]
            class_sql = "g.class_name"
            joins = ""
            if box_filter is not None and box_filter.collapse_to:
                connection.register(
                    view_name="class_map",
                    python_object=_render_class_maps(class_maps or {}),
                )
                joins = (
                    "join class_map m on m.gold_group = g.gold_group "
                    "and m.class_name = g.class_name"
                )
                class_sql = "m.target"
            if row_filter.commercial_use is not None:
                conditions.append("g.commercial_use = cast($commercial_use as boolean)")
                parameters["commercial_use"] = row_filter.commercial_use
            if box_filter is not None and box_filter.class_name:
                conditions.append(f"list_contains($class_names, {class_sql})")
                parameters["class_names"] = box_filter.class_name
            if row_filter.after is not None:
                conditions.append("g.box_id > cast($after as varchar)")
                parameters["after"] = row_filter.after
            columns = (
                ", ".join(
                    f"{class_sql} as class_name"
                    if name == "class_name"
                    else f"g.{name}"
                    for name in GROUP_BOX_SCHEMA.names
                )
                if table == GoldTable.BOXES
                # The class map has no geometry, so the crop reads the box.
                else f"g.box_id, g.image_key, {CROP_SQL}"
            )
            query = f"""
            select {columns} from ({boxes_sql}) g {joins}
            {_join_conditions(conditions)}
            order by g.box_id limit $limit
            """
        else:
            conditions = list(image_conditions)
            if row_filter.after is not None:
                conditions.append("i.image_key > cast($after as varchar)")
                parameters["after"] = row_filter.after
            columns = (
                ", ".join(f"i.{name}" for name in GROUP_IMAGE_SCHEMA.names)
                if table == GoldTable.IMAGES
                else "i.image_key"
            )
            query = f"""
            select {columns} from ({images_sql}) i
            {_join_conditions(conditions)}
            order by i.image_key limit $limit
            """
        rows = connection.execute(
            query=query, parameters=_bind(query=query, parameters=parameters)
        ).to_arrow_table()
        # A full page can have a successor. A short page is the last one. The page of
        # keys decides, because a key can lack a vector.
        next_after = (
            rows.column(key)[-1].as_py() if rows.num_rows == row_filter.limit else None
        )
        if vectors is not None:
            connection.register(view_name="page", python_object=rows)
            match = (
                "on e.sha256 = page.image_key"
                if table == GoldTable.EMBEDDINGS
                else "on e.sha256 = page.image_key and e.crop_x = page.crop_x "
                "and e.crop_y = page.crop_y and e.crop_width = page.crop_width "
                "and e.crop_height = page.crop_height"
            )
            rows = connection.execute(
                query=f"""
                select page.{key}, e.embedding
                from page join read_parquet($vectors) e {match}
                order by page.{key}
                """,
                parameters={"vectors": str(vectors.path)},
            ).to_arrow_table()
    return GoldPage(rows=rows.select(schema.names).cast(schema), next_after=next_after)


def _render_class_maps(class_maps: Mapping[str, Mapping[str, str]]) -> pa.Table:
    rows = [
        {"gold_group": group, "class_name": class_name, "target": target}
        for group, mapping in class_maps.items()
        for class_name, target in mapping.items()
    ]
    return pa.Table.from_pylist(
        mapping=rows,
        schema=pa.schema(
            [
                ("gold_group", pa.string()),
                ("class_name", pa.string()),
                ("target", pa.string()),
            ]
        ),
    )


def map_classes_to_nearest(
    *, tree: ClassTree, targets: Sequence[str]
) -> dict[str, str]:
    """Map each class to the nearest of `targets` up its is_a chain, itself included."""
    mapping = {}
    for name in sorted(tree.names):
        target = tree.nearest_ancestor_or_self(name=name, candidates=targets)
        if target is not None:
            mapping[name] = target
    return mapping


def count_gold_images(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    catalog: Mapping[str, GoldGroupManifest],
    release: ReleaseManifest | None,
    selection: ImageSelection,
) -> int:
    files = _select_group_files(
        paths=paths, catalog=catalog, release=release, groups=selection.group
    )
    if not files:
        return 0
    parameters: dict[str, object] = {}
    images_sql, _ = _build_sources(files=files, parameters=parameters)
    conditions = _build_image_conditions(
        selection=selection, parameters=parameters, with_licence=True
    )
    query = f"select count(*) from ({images_sql}) i {_join_conditions(conditions)}"
    with store.duckdb() as connection:
        row = connection.execute(
            query=query, parameters=_bind(query=query, parameters=parameters)
        ).fetchone()
    return 0 if row is None else row[0]


def list_box_classes(
    *, store: LakeStore, paths: CvLakePaths, catalog: Mapping[str, GoldGroupManifest]
) -> list[str]:
    """List the distinct classes of the boxes of the current gold groups."""
    files = [
        str(
            gold_group_table_file(
                build_dir=paths.gold_group_build_dir(
                    group=group, build_id=manifest.build_id
                ),
                table="boxes",
            )
        )
        for group, manifest in sorted(catalog.items())
    ]
    if not files:
        return []
    with store.duckdb() as connection:
        return [
            row[0]
            for row in connection.execute(
                query="select distinct class_name from read_parquet($files) order by 1",
                parameters={"files": files},
            ).fetchall()
        ]


def read_work_queue_page(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    manifest: GoldGroupManifest,
    row_filter: WorkQueueFilter,
) -> GoldPage | None:
    """Read at most `row_filter.limit` rows of the work queue, by priority.

    Return None for a build that has no work queue, as it is older than the queue.
    """
    path = gold_group_table_file(
        build_dir=paths.gold_group_build_dir(
            group=manifest.group, build_id=manifest.build_id
        ),
        table="work_queue",
    )
    if not path.exists():
        return None
    conditions = []
    parameters: dict[str, object] = {"path": str(path), "limit": row_filter.limit}
    if row_filter.check:
        conditions.append("list_has_any(checks, $checks)")
        parameters["checks"] = [check.value for check in row_filter.check]
    if row_filter.shard is not None and row_filter.num_shards is not None:
        conditions.append(
            "('0x' || left(image_key, 8))::ubigint % $num_shards = $shard"
        )
        parameters["num_shards"] = row_filter.num_shards
        parameters["shard"] = row_filter.shard
    if row_filter.after is not None:
        conditions.append("priority > $after")
        parameters["after"] = row_filter.after
    columns = ", ".join(GOLD_WORK_QUEUE_SCHEMA.names)
    query = f"""
    select {columns} from read_parquet($path) {_join_conditions(conditions)}
    order by priority limit $limit
    """
    with store.duckdb() as connection:
        rows = connection.execute(query=query, parameters=parameters).to_arrow_table()
    next_after = (
        str(rows.column("priority")[-1].as_py())
        if rows.num_rows == row_filter.limit
        else None
    )
    return GoldPage(rows=rows.cast(GOLD_WORK_QUEUE_SCHEMA), next_after=next_after)
