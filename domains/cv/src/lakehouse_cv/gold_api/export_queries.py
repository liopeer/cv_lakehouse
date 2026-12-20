#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Read the latest build of one export for its editable dataset in LightlyStudio.

A spec with `studio: true` is shown as the dataset `<spec>_EXPORT` (ADR 0029). The API
turns the COCO JSON files of the latest build into one sorted table of images and one
of boxes, once per build, in a local directory. A page reads one sorted file.
"""

from __future__ import annotations

import json
import logging
import posixpath
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.table_spec import Layer
from lakehouse_cv.contract.export_files import export_split_file
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.contract.manifests import EXPORT_MANIFEST, EventMarker
from lakehouse_cv.gold_api.silver_queries import build_shard_condition
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.export_build import (
    read_export_build,
    read_export_manifest,
)
from lakehouse_cv.transforms.settings_builds import read_settings_build

logger = logging.getLogger(__name__)

EXPORT_MEMBER_TYPE = pa.struct(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
        # The gold box that held the member.
        pa.field(name="gold_box_id", type=pa.string(), nullable=False),
    ]
)

EXPORT_VIEW_IMAGE_SCHEMA = pa.schema(
    [
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="group", type=pa.string(), nullable=False),
        # The split of the export, which LightlyStudio shows as the role.
        pa.field(name="role", type=pa.string(), nullable=False),
        # The merged role of the image in gold.
        pa.field(name="gold_role", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="width", type=pa.int32(), nullable=False),
        pa.field(name="height", type=pa.int32(), nullable=False),
        # Relative to the lake root, as in gold.
        pa.field(name="image_path", type=pa.string(), nullable=False),
    ]
)

EXPORT_VIEW_BOX_SCHEMA = pa.schema(
    [
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="image_key", type=pa.string(), nullable=False),
        # The target of the box, which LightlyStudio shows as the label.
        pa.field(name="class_name", type=pa.string(), nullable=False),
        # The gold class and the set of the most trusted gold box of the cluster.
        pa.field(name="gold_class_name", type=pa.string(), nullable=False),
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="x", type=pa.float64(), nullable=False),
        pa.field(name="y", type=pa.float64(), nullable=False),
        pa.field(name="w", type=pa.float64(), nullable=False),
        pa.field(name="h", type=pa.float64(), nullable=False),
        pa.field(name="origin", type=pa.string(), nullable=False),
        pa.field(name="contested", type=pa.bool_(), nullable=False),
        pa.field(name="members", type=pa.list_(EXPORT_MEMBER_TYPE), nullable=False),
    ]
)


class ExportClass(BaseModel):
    """A target of an export, and the synset that an edit of its label takes."""

    label: str
    class_name: str
    # Every synset of the target, the root first. A review in LightlyStudio states
    # them all.
    synsets: list[str]


class ServedExport(BaseModel):
    """The latest build of one export that LightlyStudio shows."""

    spec: str
    # The LightlyStudio dataset, `<spec>_EXPORT`.
    dataset: str
    build_id: str
    fingerprint: str
    # The last event of the dataset that the build holds. See ADR 0029.
    last_event: EventMarker | None
    classes: list[ExportClass]


@dataclass(frozen=True)
class ExportViewFiles:
    images: str
    boxes: str


@dataclass(frozen=True)
class ExportPage:
    rows: pa.Table
    next_after: str | None


def find_served_export(*, paths: CvLakePaths, name: str) -> ServedExport | None:
    """Find an export whose latest build comes from a spec with `studio: true`."""
    if not (paths.exports_dir(name) / EXPORT_MANIFEST).exists():
        return None
    manifest = read_export_manifest(paths=paths, spec_name=name)
    try:
        spec = read_settings_build(
            layer_dir=paths.export_spec_dir(name),
            build_id=manifest.spec_build_id,
            model=ExportSpec,
        )
    except FileNotFoundError:
        logger.warning(
            f"The export {name} has no spec build {manifest.spec_build_id}, so the "
            "API does not serve it."
        )
        return None
    if not spec.studio:
        return None
    return ServedExport(
        spec=name,
        dataset=spec.studio_dataset,
        build_id=manifest.build_id,
        fingerprint=manifest.fingerprint,
        last_event=manifest.last_event,
        classes=[
            ExportClass(
                label=target,
                class_name=spec.root_synset(target),
                synsets=list(spec.classes[target]),
            )
            for target in spec.target_names
        ],
    )


def list_served_exports(paths: CvLakePaths) -> list[ServedExport]:
    exports_root = paths.root / Layer.EXPORTS.value
    if not exports_root.exists():
        return []
    return [
        served
        for name in sorted(path.name for path in exports_root.iterdir())
        if (served := find_served_export(paths=paths, name=name)) is not None
    ]


class ExportViewCache:
    """Turn the COCO JSON files of each served build into tables once."""

    def __init__(self, *, store: LakeStore, cache_dir: Path) -> None:
        self._paths = CvLakePaths(store.root)
        self._cache_dir = cache_dir
        self._locks_lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def locate(self, served: ServedExport) -> ExportViewFiles:
        target = self._cache_dir / f"{served.spec}-{served.build_id}"
        files = ExportViewFiles(
            images=str(target / "images.parquet"), boxes=str(target / "boxes.parquet")
        )
        if target.exists():
            return files
        with self._locks_lock:
            lock = self._locks.setdefault(target.name, threading.Lock())
        with lock:
            if not target.exists():
                partial = self._cache_dir / f".{target.name}.partial"
                shutil.rmtree(partial, ignore_errors=True)
                partial.mkdir(parents=True)
                self._write_view(served=served, target_dir=partial)
                partial.rename(target)
                for stale in self._cache_dir.glob(f"{served.spec}-*"):
                    if stale != target:
                        shutil.rmtree(stale, ignore_errors=True)
        return files

    def _write_view(self, *, served: ServedExport, target_dir: Path) -> None:
        export_dir = self._paths.export_build_dir(
            spec=served.spec, build_id=served.build_id
        )
        manifest = read_export_build(
            paths=self._paths, spec_name=served.spec, build_id=served.build_id
        )
        images: list[dict] = []
        boxes: list[dict] = []
        for split in manifest.splits:
            document = json.loads(
                export_split_file(export_dir=export_dir, split=split).read_bytes()
            )
            targets = {
                category["id"]: category["name"] for category in document["categories"]
            }
            image_keys = {}
            for image in document["images"]:
                image_keys[image["id"]] = image["image_key"]
                images.append(
                    {
                        "image_key": image["image_key"],
                        "group": image["group"],
                        "role": split.value,
                        "gold_role": image["role"],
                        "file_name": posixpath.basename(image["file_name"]),
                        "width": image["width"],
                        "height": image["height"],
                        "image_path": image["file_name"],
                    }
                )
            for annotation in document["annotations"]:
                x, y, w, h = annotation["bbox"]
                boxes.append(
                    {
                        "box_id": annotation["box_id"],
                        "image_key": image_keys[annotation["image_id"]],
                        "class_name": targets[annotation["category_id"]],
                        "gold_class_name": annotation["class_name"],
                        "dataset": annotation["dataset"],
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "origin": "curated"
                        if annotation["dataset"] == "curated"
                        else "source",
                        "contested": annotation["contested"],
                        "members": annotation["members"],
                    }
                )
        for name, rows, schema, key in (
            ("images", images, EXPORT_VIEW_IMAGE_SCHEMA, "image_key"),
            ("boxes", boxes, EXPORT_VIEW_BOX_SCHEMA, "box_id"),
        ):
            table = pa.Table.from_pylist(mapping=rows, schema=schema)
            pq.write_table(
                table=table.sort_by(key), where=str(target_dir / f"{name}.parquet")
            )


def read_export_page(
    *,
    store: LakeStore,
    files: ExportViewFiles,
    table: str,
    limit: int,
    after: str | None,
    shard: int | None,
    num_shards: int | None,
) -> ExportPage:
    """Read one page of images by image key, or of boxes by box id.

    A box follows the shard of its image.
    """
    key, schema = (
        ("image_key", EXPORT_VIEW_IMAGE_SCHEMA)
        if table == "images"
        else ("box_id", EXPORT_VIEW_BOX_SCHEMA)
    )
    parameters: dict[str, object] = {
        "path": files.images if table == "images" else files.boxes,
        "limit": limit,
    }
    shard_sql = build_shard_condition(
        shard=shard, num_shards=num_shards, parameters=parameters
    )
    after_sql = ""
    if after is not None:
        after_sql = f"and {key} > cast($after as varchar)"
        parameters["after"] = after
    query = f"""
    select * from read_parquet($path)
    where true {after_sql} {shard_sql}
    order by {key} limit $limit
    """
    with store.duckdb() as connection:
        rows = connection.execute(query=query, parameters=parameters).to_arrow_table()
    next_after = rows.column(key)[-1].as_py() if rows.num_rows == limit else None
    return ExportPage(
        rows=rows.select(schema.names).cast(schema), next_after=next_after
    )


def count_export_images(
    *,
    store: LakeStore,
    files: ExportViewFiles,
    shard: int | None,
    num_shards: int | None,
) -> int:
    parameters: dict[str, object] = {"path": files.images}
    shard_sql = build_shard_condition(
        shard=shard, num_shards=num_shards, parameters=parameters
    )
    with store.duckdb() as connection:
        row = connection.execute(
            query=f"select count(*) from read_parquet($path) where true {shard_sql}",
            parameters=parameters,
        ).fetchone()
    return 0 if row is None else row[0]
