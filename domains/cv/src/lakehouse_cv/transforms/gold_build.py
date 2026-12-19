#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Build gold from the current silver build of each dataset.

Gold is the union of the silver datasets, with the role columns, and without the
flagged boxes. It holds the boxes whose synset has a target class above it by is_a, with
that target as their class, and the images that hold one. Nothing else: a build reads no
earlier gold, so a rebuild from the same silver and classes gives the same rows.

A build never touches the build a reader has open. It writes a new directory, then
replaces the manifest that points at it, then removes the builds nothing points at. The
id of a build digests the code version, the classes and the silver builds, so a run on
the same inputs writes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import duckdb
import pyarrow as pa
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import read_manifest
from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_cv.contract.box_identity import IMAGE_ID_SQL
from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.gold_tables import (
    FLAG_COLUMNS,
    GOLD_BOX_SCHEMA,
    GOLD_IMAGE_SCHEMA,
    gold_boxes_file,
    gold_images_file,
)
from lakehouse_cv.contract.manifests import (
    GOLD_MANIFEST,
    GoldClass,
    GoldDataset,
    GoldManifest,
    GoldSplit,
)
from lakehouse_cv.contract.silver_tables import (
    ROWS_PER_ROW_GROUP,
    boxes_file,
    images_file,
)
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_silver_build,
    reuse_whole_build,
    silver_build_dir,
)

# The table of each silver synset and its target, which a build registers.
CLASS_TARGETS_VIEW = "class_targets"

_FLAGGED = " or ".join(f"coalesce(b.{name}, false)" for name in FLAG_COLUMNS)

_BOX_ROWS = f"""
select
    {IMAGE_ID_SQL} as image_id,
    cast($role as varchar) as role,
    cast($commercial_use as boolean) as commercial_use,
    b.* exclude (class_name),
    t.target as class_name
from read_parquet($silver_boxes) b
join {CLASS_TARGETS_VIEW} t on t.class_name = b.class_name
where not ({_FLAGGED})
"""

_BOX_COUNTS = f"""
select t.target, b.class_name, count(*)
from read_parquet($silver_boxes) b
join {CLASS_TARGETS_VIEW} t on t.class_name = b.class_name
where not ({_FLAGGED})
group by all
"""

_IMAGE_ROWS = f"""
select
    {IMAGE_ID_SQL} as image_id,
    $image_root || '/' || file_name as image_path,
    cast($role as varchar) as role,
    cast($license as varchar) as license,
    cast($commercial_use as boolean) as commercial_use,
    *
from read_parquet($silver_images)
where file_name in (select file_name from ({_BOX_ROWS}))
"""


@dataclass(frozen=True)
class GoldBuild:
    manifest: GoldManifest
    # None for a build that an earlier run wrote.
    num_images: int | None
    num_boxes: int | None
    # The boxes of each target, by their silver synset. Empty for an earlier build.
    box_counts: Mapping[str, Mapping[str, int]]


def read_gold_manifest(paths: CvLakePaths) -> GoldManifest | None:
    path = paths.gold_dir() / GOLD_MANIFEST
    if not path.exists():
        return None
    return read_manifest(path=path, model=GoldManifest)


def build_gold(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    specs: Sequence[DatasetSpec],
    silver_build_ids: Mapping[str, str],
    class_targets: Mapping[str, str],
    classes_build_id: str,
    target_classes: Sequence[GoldClass],
    code_version: str,
    built_at: datetime,
) -> GoldBuild:
    """Join the given silver build of every dataset in `specs`.

    `class_targets` maps a silver synset onto its target. A box of a synset that it
    omits is not in gold. A dataset with no silver build fails the build. Gold holds its
    declared inputs, not what happens to be on disk.
    """
    if not specs:
        raise ValueError("Gold needs at least one dataset.")
    missing = [spec.name for spec in specs if spec.name not in silver_build_ids]
    if missing:
        raise ValueError(f"No silver build is given for {missing}.")
    build_id = derive_build_id(
        [
            code_version,
            f"classes/{classes_build_id}",
            *(f"{spec.name}/{silver_build_ids[spec.name]}" for spec in specs),
        ]
    )
    manifest_path = paths.gold_dir() / GOLD_MANIFEST
    whole = reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=GoldManifest
    )
    if whole is not None:
        return GoldBuild(manifest=whole, num_images=None, num_boxes=None, box_counts={})
    gold_dir = paths.gold_build_dir(build_id)

    datasets: list[GoldDataset] = []
    num_images = num_boxes = 0
    box_counts: dict[str, dict[str, int]] = {}
    with store.duckdb() as connection:
        connection.register(
            view_name=CLASS_TARGETS_VIEW,
            python_object=pa.table(
                {
                    "class_name": pa.array(list(class_targets), type=pa.string()),
                    "target": pa.array(list(class_targets.values()), type=pa.string()),
                }
            ),
        )
        for spec in specs:
            silver = read_silver_build(
                paths=paths, name=spec.name, build_id=silver_build_ids[spec.name]
            )
            silver_dir = silver_build_dir(paths=paths, manifest=silver)
            splits: list[GoldSplit] = []
            for split in silver.splits:
                gold_split = GoldSplit(
                    split=split,
                    role=spec.split_roles[split],
                    image_root=store.location(store.resolve(silver.image_roots[split])),
                )
                splits.append(gold_split)
                constants: dict[str, object] = {
                    "role": gold_split.role.value,
                    "commercial_use": silver.commercial_use,
                    "silver_boxes": str(boxes_file(build_dir=silver_dir, split=split)),
                }
                num_images += _write_rows(
                    connection=connection,
                    rows=_IMAGE_ROWS,
                    parameters={
                        **constants,
                        "silver_images": str(
                            images_file(build_dir=silver_dir, split=split)
                        ),
                        "image_root": gold_split.image_root,
                        "license": silver.license,
                    },
                    schema=GOLD_IMAGE_SCHEMA,
                    path=gold_images_file(
                        build_dir=gold_dir, dataset=spec.name, split=split
                    ),
                )
                num_boxes += _write_rows(
                    connection=connection,
                    rows=_BOX_ROWS,
                    parameters=constants,
                    schema=GOLD_BOX_SCHEMA,
                    path=gold_boxes_file(
                        build_dir=gold_dir, dataset=spec.name, split=split
                    ),
                )
                for target, class_name, count in connection.execute(
                    query=_BOX_COUNTS,
                    parameters={"silver_boxes": constants["silver_boxes"]},
                ).fetchall():
                    counts = box_counts.setdefault(target, {})
                    counts[class_name] = counts.get(class_name, 0) + count
            datasets.append(
                GoldDataset(
                    dataset=spec.name,
                    license=silver.license,
                    commercial_use=silver.commercial_use,
                    silver_code_version=silver.code_version,
                    silver_build_id=silver.build_id,
                    last_event=silver.last_event,
                    splits=splits,
                )
            )

    manifest = GoldManifest(
        build_id=build_id,
        built_at=built_at,
        code_version=code_version,
        datasets=datasets,
        classes_build_id=classes_build_id,
        target_classes=list(target_classes),
    )
    publish_build(manifest_path=manifest_path, manifest=manifest)
    return GoldBuild(
        manifest=manifest,
        num_images=num_images,
        num_boxes=num_boxes,
        box_counts=box_counts,
    )


def _write_rows(
    *,
    connection: duckdb.DuckDBPyConnection,
    rows: str,
    parameters: dict[str, object],
    schema: pa.Schema,
    path: UPath,
) -> int:
    """Write the rows of one split, in the columns and the types of the schema."""
    selected = ", ".join(schema.names)
    reader = connection.execute(
        query=f"select {selected} from ({rows})", parameters=parameters
    ).to_arrow_reader(ROWS_PER_ROW_GROUP)
    count = 0
    with open_parquet_writer(path=path, schema=schema) as writer:
        for batch in reader:
            # The cast is the write time validation: it rejects a null in a column
            # that the schema declares not null.
            writer.write_batch(batch.cast(schema))
            count += batch.num_rows
    return count
