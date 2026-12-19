#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Merge every annotation set of one pixel group into gold. See ADR 0026.

The key of an image is the sha256 of its bytes, from media/image_files. An image that
one set holds passes through in SQL: no box of another set can match or contest its
boxes. An image that two or more sets hold goes through `merge_image`, in batches of
images. So does an image that `silver/curated` names, as an edit or a review changes
the merge there (ADR 0028). The coverage, the part_of findings and the other findings
are SQL.

The uplift check of ADR 0030 needs the crop vector of a winner box. The query of the
shared images loads a vector only for a box with a finer class of another set on its
image, so a batch holds few vectors.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from upath import UPath

from lakehouse_core.bronze_manifest import BRONZE_MANIFEST
from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import read_manifest
from lakehouse_core.parquet_files import open_parquet_writer, read_parquet_table
from lakehouse_cv.contract.class_embeddings import class_embeddings_file
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.coverage_rules import CoverageStatus, coverage_rules_file
from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.deployment_settings import TrustSettings
from lakehouse_cv.contract.gold_tables import (
    FLAG_COLUMNS,
    GOLD_WORK_QUEUE_SCHEMA,
    GROUP_BOX_SCHEMA,
    GROUP_COVERAGE_SCHEMA,
    GROUP_FINDING_SCHEMA,
    GROUP_IMAGE_SCHEMA,
    GROUP_MEMBER_TYPE,
    gold_group_table_file,
)
from lakehouse_cv.contract.manifests import (
    GOLD_MANIFEST,
    ClassEmbeddingsManifest,
    CoverageRulesManifest,
    CuratedManifest,
    CvBronzeManifest,
    GoldGroupManifest,
    GoldInput,
    MediaManifest,
    MediaVectorsManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import (
    CROP_SQL,
    derive_bronze_prefix,
    image_files_file,
    media_images_file,
    vectors_file,
)
from lakehouse_cv.contract.merge_vocabulary import BoxResolution, FindingCheck
from lakehouse_cv.contract.silver_tables import (
    ATTRIBUTE_COLUMNS,
    CURATED_DATASET,
    EMBEDDING_COLUMN,
    ROWS_PER_ROW_GROUP,
    boxes_file,
    coverage_file,
    curated_table_file,
    images_file,
)
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.sources.source_registry import IMAGE_SOURCE_BY_DATASET
from lakehouse_cv.transforms.class_tables import read_built_class_tables
from lakehouse_cv.transforms.curated_set import CuratedSet, write_curated_set
from lakehouse_cv.transforms.gold_work_queue import build_work_queue
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_media_build,
    read_silver_build,
    reuse_whole_build,
    silver_build_dir,
)
from lakehouse_cv.transforms.settings_builds import read_settings_build
from lakehouse_cv.transforms.trust_merge import (
    CoverageLookup,
    ImageMerge,
    MergeBox,
    TrustPolicy,
    merge_image,
)
from lakehouse_cv.transforms.uplift_embedding_check import (
    CropKey,
    EmbeddingIndex,
    UpliftCheckTally,
)

# The images that one batch of the Python merge holds.
MERGE_BATCH_IMAGES = 2048
# A part lies inside a whole when this share of its area does.
PART_INSIDE_SHARE = 0.8
# The curators draw for the lake, so their boxes carry no licence of a publisher.
CURATED_LICENSE = "curated"

_ROLE_RANK = {SplitRole.TRAIN: 0, SplitRole.VAL: 1, SplitRole.TEST: 2}

_FLAGGED = " or ".join(f"coalesce(b.{name}, false)" for name in FLAG_COLUMNS)
_KEPT_ATTRIBUTES = ", ".join(
    f"b.{field.name}" for field in ATTRIBUTE_COLUMNS if field.name not in FLAG_COLUMNS
)

_MERGED_SCHEMA = pa.schema(
    [
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="class_name", type=pa.string(), nullable=False),
        pa.field(name="resolution", type=pa.string(), nullable=False),
        pa.field(name="members", type=pa.list_(GROUP_MEMBER_TYPE), nullable=False),
        pa.field(name="contested", type=pa.bool_(), nullable=False),
        pa.field(name="commercial_use", type=pa.bool_(), nullable=False),
    ]
)


@dataclass(frozen=True)
class GoldGroupInputs:
    """The build of every input of a gold group, as Dagster recorded it."""

    silver_build_ids: Mapping[str, str]
    trust_build_id: str
    classes_build_id: str
    coverage_rules_build_id: str
    image_files_build_ids: Mapping[str, str]
    # None when the asset has no build. The uplift check then skips.
    class_embeddings_build_id: str | None = None
    crop_embeddings_build_id: str | None = None
    # None when the asset has no build. Gold then merges no curated row.
    curated_build_id: str | None = None


@dataclass(frozen=True)
class GoldGroupCounts:
    num_images: int
    num_merged_images: int
    num_boxes: int
    num_coverage: int
    num_queued_images: int
    resolutions: Mapping[str, int]
    findings: Mapping[str, int]
    # The state of the uplift check, the count of each outcome and the quantiles of
    # cos_fine - cos_coarse.
    embedding_check: Mapping[str, Any]


class EmbeddingCheckState(StrEnum):
    ON = "on"
    # The trust settings turn the check off.
    OFF = "off"
    # `config/class_embeddings` has no build.
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class CropVectorSource:
    """The crop vectors of `media/crop_embeddings` that match the class vectors."""

    path: str
    embedding_model: str


@dataclass(frozen=True)
class GoldGroupBuild:
    manifest: GoldGroupManifest
    # None for a build that an earlier run wrote.
    counts: GoldGroupCounts | None


@dataclass(frozen=True)
class ImageCoverage(CoverageLookup):
    """The claims of the sets that hold one image: the claim of the image, then the
    rule of the set."""

    held_sets: frozenset[str]
    claims: Mapping[tuple[str, str], CoverageStatus]
    rules: Mapping[tuple[str, str], CoverageStatus]

    def find_status(self, *, dataset: str, class_name: str) -> CoverageStatus | None:
        if dataset not in self.held_sets:
            return None
        key = (dataset, class_name)
        return self.claims.get(key, self.rules.get(key))


def read_gold_group_manifest(
    *, paths: CvLakePaths, group: str
) -> GoldGroupManifest | None:
    path = paths.gold_group_dir(group) / GOLD_MANIFEST
    return read_manifest(path=path, model=GoldGroupManifest) if path.exists() else None


def derive_gold_group_build_id(*, code_version: str, inputs: GoldGroupInputs) -> str:
    return derive_build_id(
        [
            code_version,
            f"trust/{inputs.trust_build_id}",
            f"classes/{inputs.classes_build_id}",
            f"coverage_rules/{inputs.coverage_rules_build_id}",
            *(
                f"image_files/{source}/{build_id}"
                for source, build_id in sorted(inputs.image_files_build_ids.items())
            ),
            *(
                f"silver/{name}/{build_id}"
                for name, build_id in sorted(inputs.silver_build_ids.items())
            ),
            f"silver/{CURATED_DATASET}/{inputs.curated_build_id or 'none'}",
            f"class_embeddings/{inputs.class_embeddings_build_id or 'none'}",
            f"crop_embeddings/{inputs.crop_embeddings_build_id or 'none'}",
        ]
    )


def build_gold_group(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    group: str,
    specs: Sequence[DatasetSpec],
    inputs: GoldGroupInputs,
    code_version: str,
    built_at: datetime,
) -> GoldGroupBuild:
    """Merge the given silver build of every set in `specs` into gold/<group>."""
    if not specs:
        raise ValueError(f"Gold {group} needs at least one set.")
    names = [spec.name for spec in specs]
    missing = sorted(set(names) - inputs.silver_build_ids.keys())
    if missing:
        raise ValueError(f"No silver build is given for {missing}.")
    image_sources = sorted({IMAGE_SOURCE_BY_DATASET[name] for name in names})
    # The licence of an image is the licence of the silver of its image source.
    unmerged_sources = sorted(set(image_sources) - set(names))
    if unmerged_sources:
        raise ValueError(
            f"Gold {group} takes the licence of an image from its image source, so it "
            f"needs the silver of {unmerged_sources}."
        )
    missing_sources = sorted(set(image_sources) - inputs.image_files_build_ids.keys())
    if missing_sources:
        raise ValueError(f"No media/image_files build is given for {missing_sources}.")
    build_id = derive_gold_group_build_id(code_version=code_version, inputs=inputs)
    manifest_path = paths.gold_group_dir(group) / GOLD_MANIFEST
    whole = reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=GoldGroupManifest
    )
    if whole is not None:
        return GoldGroupBuild(manifest=whole, counts=None)

    silvers = {
        name: read_silver_build(
            paths=paths, name=name, build_id=inputs.silver_build_ids[name]
        )
        for name in names
    }
    trust = read_settings_build(
        layer_dir=paths.config_dir("trust"),
        build_id=inputs.trust_build_id,
        model=TrustSettings,
    )
    class_tables = read_built_class_tables(
        paths=paths, build_id=inputs.classes_build_id
    )
    tree = ClassTree.from_tables(
        classes=class_tables["classes"], class_edges=class_tables["class_edges"]
    )
    policy = TrustPolicy.from_settings(
        trust=trust, tree=tree, set_names=[*names, CURATED_DATASET]
    )
    curated_dir = paths.silver_dir(CURATED_DATASET)
    curated = (
        None
        if inputs.curated_build_id is None
        else read_media_build(
            layer_dir=curated_dir,
            build_id=inputs.curated_build_id,
            model=CuratedManifest,
        )
    )
    rules_dir = paths.config_dir("coverage_rules")
    read_media_build(
        layer_dir=rules_dir,
        build_id=inputs.coverage_rules_build_id,
        model=CoverageRulesManifest,
    )
    rules = read_parquet_table(
        coverage_rules_file(
            build_dir(layer_dir=rules_dir, build_id=inputs.coverage_rules_build_id)
        )
    ).filter(pc.field("dataset").isin(names))
    bronzes = {
        source: read_manifest(
            path=paths.bronze_dir(source) / BRONZE_MANIFEST, model=CvBronzeManifest
        )
        for source in image_sources
    }
    media_dirs = {}
    for source in image_sources:
        layer_dir = paths.media_dir("image_files") / source
        source_build_id = inputs.image_files_build_ids[source]
        read_media_build(
            layer_dir=layer_dir, build_id=source_build_id, model=MediaManifest
        )
        media_dirs[source] = build_dir(layer_dir=layer_dir, build_id=source_build_id)
    check_state, embeddings, crop_source = _read_embeddings(
        paths=paths, trust=trust, inputs=inputs
    )

    split_roots = pa.Table.from_pylist(
        [
            {
                "dataset": name,
                "split": split,
                "role": spec.split_roles[split].value,
                "role_rank": _ROLE_RANK[spec.split_roles[split]],
                "image_source": IMAGE_SOURCE_BY_DATASET[name],
                "prefix": derive_bronze_prefix(
                    image_root=silvers[name].image_roots[split],
                    bronze_path=bronzes[IMAGE_SOURCE_BY_DATASET[name]].path,
                ),
            }
            for name, spec in zip(names, specs, strict=True)
            for split in silvers[name].splits
        ]
    )
    set_licences = pa.Table.from_pylist(
        [
            {
                "dataset": name,
                "license": silver.license,
                "commercial_use": silver.commercial_use,
            }
            for name, silver in silvers.items()
        ]
    )
    # An image source is itself a set of the group, so its licence is a silver licence.
    source_licences = pa.Table.from_pylist(
        [
            {
                "image_source": source,
                "license": silvers[source].license,
                "commercial_use": silvers[source].commercial_use,
                "location": store.location(store.resolve(bronzes[source].path)),
            }
            for source in image_sources
        ]
    )
    silver_files = {
        kind: [
            str(
                locate(
                    build_dir=silver_build_dir(paths=paths, manifest=silver),
                    split=split,
                )
            )
            for silver in silvers.values()
            for split in silver.splits
        ]
        for kind, locate in (
            ("images", images_file),
            ("boxes", boxes_file),
            ("coverage", coverage_file),
        )
    }
    target_dir = paths.gold_group_build_dir(group=group, build_id=build_id)
    with store.duckdb() as connection, tempfile.TemporaryDirectory() as scratch:
        connection.register("split_roots", split_roots)
        connection.register("set_licences", set_licences)
        connection.register("source_licences", source_licences)
        connection.register("rules", rules)
        _load_images(
            connection=connection,
            group=group,
            silver_images=silver_files["images"],
            image_files=[str(image_files_file(media_dirs[s])) for s in image_sources],
        )
        _load_boxes(
            connection=connection,
            silver_boxes=silver_files["boxes"],
            silver_coverage=silver_files["coverage"],
        )
        if curated is None:
            curated_build_dir = UPath(scratch) / "curated"
            write_curated_set(curated=CuratedSet(), curated_build_dir=curated_build_dir)
        else:
            curated_build_dir = build_dir(
                layer_dir=curated_dir, build_id=curated.build_id
            )
        _load_curated(connection=connection, curated_build_dir=curated_build_dir)
        merged_path = Path(scratch) / "merged.parquet"
        findings_path = Path(scratch) / "findings.parquet"
        tally = UpliftCheckTally()
        if crop_source is not None:
            _register_uplift_pairs(connection=connection, tree=tree)
        num_merged_images = _merge_shared_images(
            connection=connection,
            policy=policy,
            embeddings=embeddings,
            crop_source=crop_source,
            tally=tally,
            set_commercial_use={
                CURATED_DATASET: True,
                **{name: silver.commercial_use for name, silver in silvers.items()},
            },
            rules={
                (row["dataset"], row["class_name"]): CoverageStatus(row["status"])
                for row in rules.to_pylist()
            },
            merged_path=merged_path,
            findings_path=findings_path,
        )
        connection.execute(
            query=_GOLD_BOXES,
            parameters={"merged": str(merged_path)},
        )
        _register_class_pairs(connection=connection, tree=tree)
        connection.execute(_GOLD_COVERAGE)
        connection.execute(
            query=_GOLD_FINDINGS,
            parameters={
                "merge_findings": str(findings_path),
                "media_images": [
                    str(media_images_file(media_dirs[s])) for s in image_sources
                ],
                "inside_share": PART_INSIDE_SHARE,
            },
        )
        build_work_queue(
            connection=connection, images="gold_images", findings="gold_findings"
        ).create_view("gold_work_queue")
        counts = _write_tables(connection=connection, target_dir=target_dir)
    manifest = GoldGroupManifest(
        build_id=build_id,
        built_at=built_at,
        code_version=code_version,
        group=group,
        inputs=[
            *(
                GoldInput(
                    dataset=name,
                    silver_build_id=silver.build_id,
                    silver_code_version=silver.code_version,
                    license=silver.license,
                    commercial_use=silver.commercial_use,
                )
                for name, silver in silvers.items()
            ),
            *(
                ()
                if curated is None
                else (
                    GoldInput(
                        dataset=CURATED_DATASET,
                        silver_build_id=curated.build_id,
                        silver_code_version=curated.code_version,
                        license=CURATED_LICENSE,
                        commercial_use=True,
                        last_event=curated.last_events.get(group),
                    ),
                )
            ),
        ],
        trust_build_id=inputs.trust_build_id,
        classes_build_id=inputs.classes_build_id,
        coverage_rules_build_id=inputs.coverage_rules_build_id,
        image_files_build_ids=dict(sorted(inputs.image_files_build_ids.items())),
        last_event=None if curated is None else curated.last_events.get(group),
        class_embeddings_build_id=inputs.class_embeddings_build_id,
        crop_embeddings_build_id=inputs.crop_embeddings_build_id,
    )
    publish_build(manifest_path=manifest_path, manifest=manifest)
    return GoldGroupBuild(
        manifest=manifest,
        counts=GoldGroupCounts(
            num_merged_images=num_merged_images,
            embedding_check={"state": check_state.value, **tally.summarize()},
            **counts,
        ),
    )


def _read_embeddings(
    *,
    paths: CvLakePaths,
    trust: TrustSettings,
    inputs: GoldGroupInputs,
) -> tuple[EmbeddingCheckState, EmbeddingIndex | None, CropVectorSource | None]:
    """Read the class vectors, and locate the crop vectors of the same model.

    Without crop vectors, every checked uplift counts as one without a crop vector.
    """
    if not trust.embedding_check:
        return EmbeddingCheckState.OFF, None, None
    if inputs.class_embeddings_build_id is None:
        return EmbeddingCheckState.UNAVAILABLE, None, None
    class_dir = paths.config_dir("class_embeddings")
    class_manifest = read_media_build(
        layer_dir=class_dir,
        build_id=inputs.class_embeddings_build_id,
        model=ClassEmbeddingsManifest,
    )
    index = EmbeddingIndex.from_class_embeddings(
        read_parquet_table(
            class_embeddings_file(
                build_dir(layer_dir=class_dir, build_id=class_manifest.build_id)
            )
        )
    )
    if inputs.crop_embeddings_build_id is None:
        return EmbeddingCheckState.ON, index, None
    crop_dir = paths.media_dir("crop_embeddings")
    read_media_build(
        layer_dir=crop_dir,
        build_id=inputs.crop_embeddings_build_id,
        model=MediaVectorsManifest,
    )
    path = vectors_file(
        build_dir(layer_dir=crop_dir, build_id=inputs.crop_embeddings_build_id)
    )
    return (
        EmbeddingCheckState.ON,
        index,
        CropVectorSource(
            path=str(path),
            embedding_model=class_manifest.embedding_model,
        ),
    )


def _load_images(
    *,
    connection: duckdb.DuckDBPyConnection,
    group: str,
    silver_images: Sequence[str],
    image_files: Sequence[str],
) -> None:
    connection.execute(
        query="""
        create temp table copies as
        select
            i.dataset, i.split, i.file_name, i.width, i.height,
            r.role, r.role_rank, r.image_source,
            r.prefix || i.file_name as bronze_file_name,
            f.sha256 as image_key
        from read_parquet($silver_images) i
        join split_roots r using (dataset, split)
        left join read_parquet($image_files) f
            on f.image_source = r.image_source
            and f.file_name = r.prefix || i.file_name
        """,
        parameters={
            "silver_images": list(silver_images),
            "image_files": list(image_files),
        },
    )
    unknown = connection.execute(
        """
        select count(*), list(dataset || '/' || split || '/' || file_name)[1:5]
        from copies where image_key is null
        """
    ).fetchone()
    if unknown is not None and unknown[0]:
        raise ValueError(
            f"{unknown[0]} silver images have no file in media/image_files, such as "
            f"{unknown[1]}. Materialize media/image_files again."
        )
    # One set can hold the same bytes twice. Gold takes the strictest role.
    connection.execute(
        """
        create temp table kept as select * from copies
        qualify row_number() over (
            partition by image_key, dataset
            order by role_rank desc, split, file_name
        ) = 1
        """
    )
    connection.execute(
        query="""
        create temp table gold_images as
        select
            k.image_key,
            cast($group as varchar) as "group",
            r.role,
            r.source_roles,
            k.image_source,
            k.bronze_file_name as file_name,
            rtrim(l.location, '/') || '/' || k.bronze_file_name as image_path,
            k.width,
            k.height,
            l.license,
            l.commercial_use,
            n.num_sets
        from (
            select * from kept
            qualify row_number() over (
                partition by image_key order by (dataset <> $group), dataset
            ) = 1
        ) k
        join (
            select
                image_key,
                arg_max(role, role_rank) as role,
                list(
                    struct_pack(dataset, split, file_name, role)
                    order by dataset, split, file_name
                ) as source_roles
            from copies group by image_key
        ) r using (image_key)
        join (
            select image_key, count(*) as num_sets from kept group by image_key
        ) n using (image_key)
        join source_licences l using (image_source)
        """,
        parameters={"group": group},
    )


def _load_boxes(
    *,
    connection: duckdb.DuckDBPyConnection,
    silver_boxes: Sequence[str],
    silver_coverage: Sequence[str],
) -> None:
    connection.execute(
        query=f"""
        create temp table boxes as
        select k.image_key, b.*
        from read_parquet($silver_boxes) b
        join kept k using (dataset, split, file_name)
        where not ({_FLAGGED})
        """,
        parameters={"silver_boxes": list(silver_boxes)},
    )
    connection.execute(
        query="""
        create temp table claims as
        select k.image_key, c.dataset, c.class_name, c.status
        from read_parquet($silver_coverage) c
        join kept k using (dataset, split, file_name)
        """,
        parameters={"silver_coverage": list(silver_coverage)},
    )


def _load_curated(
    *, connection: duckdb.DuckDBPyConnection, curated_build_dir: UPath
) -> None:
    """Add the rows of `silver/curated` on the images of the group.

    A curated box joins the boxes, and a curated claim joins the claims. An image with
    any curated row goes through the merge.
    """
    files = {
        name: str(curated_table_file(build_dir=curated_build_dir, name=name))
        for name in ("boxes", "supersessions", "coverage", "confirmations")
    }
    in_group = "where image_key in (select image_key from gold_images)"
    connection.execute(
        query=f"""
        insert into boxes by name
        select image_key, dataset, box_id, class_name, source_class, x, y, w, h, origin
        from read_parquet($boxes) {in_group}
        """,
        parameters={"boxes": files["boxes"]},
    )
    connection.execute(
        query=f"""
        insert into claims
        select image_key, dataset, class_name, status
        from read_parquet($coverage) {in_group}
        """,
        parameters={"coverage": files["coverage"]},
    )
    for name in ("supersessions", "confirmations"):
        connection.execute(
            query=f"""
            create temp table {name} as
            select * from read_parquet($path) {in_group}
            """,
            parameters={"path": files[name]},
        )
    connection.execute(
        f"""
        create temp table curated_images as
        select image_key from boxes where dataset = '{CURATED_DATASET}'
        union
        select image_key from claims where dataset = '{CURATED_DATASET}'
        union
        select image_key from supersessions
        union
        select image_key from confirmations
        """
    )


def _select_shared_images(*, with_crop_vectors: bool) -> str:
    """Select every image of two or more sets or of a curated row, with its rows.

    A box with a finer class of another set on its image gets its crop vector, when
    `with_crop_vectors` is set. Every other box gets a null vector.
    """
    crop_vectors = (
        f"""
wanted_crops as (
    select b.box_id, b.image_key as sha256, {CROP_SQL}
    from boxes b
    where b.image_key in (select image_key from shared)
    and exists (
        select 1 from boxes o
        join uplift_pairs p on p.fine = o.class_name
        where o.image_key = b.image_key
        and o.dataset <> b.dataset
        and p.coarse = b.class_name
    )
),
crop_vectors as (
    select w.box_id, v.{EMBEDDING_COLUMN}
    from wanted_crops w
    join read_parquet($crop_vectors) v
        using (sha256, crop_x, crop_y, crop_width, crop_height)
    where v.embedding_model = $embedding_model
),"""
        if with_crop_vectors
        else f"""
crop_vectors as (
    select null::varchar as box_id, null::float[] as {EMBEDDING_COLUMN} where false
),"""
    )
    return f"""
with shared as (
    select image_key, commercial_use from gold_images
    where num_sets > 1 or image_key in (select image_key from curated_images)
),
held as (
    select image_key, list(dataset order by dataset) as held_sets
    from (
        select image_key, dataset from kept
        union all
        select image_key, '{CURATED_DATASET}' from curated_images
    )
    where image_key in (select image_key from shared)
    group by image_key
),{crop_vectors}
replaced as (
    select box_id, list(superseded_box_id order by superseded_box_id) as supersedes
    from supersessions where box_id is not null
    group by box_id
),
grouped_boxes as (
    select
        b.image_key,
        list(
            struct_pack(
                dataset := b.dataset,
                box_id := b.box_id,
                class_name := b.class_name,
                x := b.x,
                y := b.y,
                w := b.w,
                h := b.h,
                supersedes := coalesce(r.supersedes, []),
                {EMBEDDING_COLUMN} := c.{EMBEDDING_COLUMN}
            )
            order by b.box_id
        ) as boxes
    from boxes b
    left join replaced r using (box_id)
    left join crop_vectors c using (box_id)
    where b.image_key in (select image_key from shared)
    group by b.image_key
),
grouped_claims as (
    select image_key, list(struct_pack(dataset, class_name, status)) as claims
    from claims where image_key in (select image_key from shared)
    group by image_key
),
deletions as (
    select image_key, list(superseded_box_id) as deleted_box_ids
    from supersessions where box_id is null
    group by image_key
),
grouped_confirmations as (
    select image_key, list(box_id) as confirmed_box_ids
    from confirmations
    group by image_key
)
select
    s.image_key, s.commercial_use, h.held_sets, b.boxes, c.claims,
    d.deleted_box_ids, f.confirmed_box_ids
from shared s
join held h using (image_key)
left join grouped_boxes b using (image_key)
left join grouped_claims c using (image_key)
left join deletions d using (image_key)
left join grouped_confirmations f using (image_key)
order by s.image_key
"""


def _register_uplift_pairs(
    *, connection: duckdb.DuckDBPyConnection, tree: ClassTree
) -> None:
    """Register each pair of box classes where the fine class is an is_a descendant."""
    classes = {
        row[0]
        for row in connection.execute(
            "select distinct class_name from boxes"
        ).fetchall()
    }
    connection.register(
        "uplift_pairs",
        pa.Table.from_pylist(
            mapping=[
                {"coarse": coarse, "fine": fine}
                for fine in sorted(classes)
                for coarse in sorted(tree.is_a_ancestors(fine) & classes)
            ],
            schema=pa.schema([("coarse", pa.string()), ("fine", pa.string())]),
        ),
    )


def _merge_shared_images(
    *,
    connection: duckdb.DuckDBPyConnection,
    policy: TrustPolicy,
    embeddings: EmbeddingIndex | None,
    crop_source: CropVectorSource | None,
    tally: UpliftCheckTally,
    set_commercial_use: Mapping[str, bool],
    rules: Mapping[tuple[str, str], CoverageStatus],
    merged_path: Path,
    findings_path: Path,
) -> int:
    """Merge every image that two or more sets hold. Return the number of images."""
    query = _select_shared_images(with_crop_vectors=crop_source is not None)
    parameters = (
        {}
        if crop_source is None
        else {
            "crop_vectors": crop_source.path,
            "embedding_model": crop_source.embedding_model,
        }
    )
    reader = connection.sql(query=query, params=parameters).to_arrow_reader(
        batch_size=MERGE_BATCH_IMAGES
    )
    num_images = 0
    with (
        pq.ParquetWriter(where=str(merged_path), schema=_MERGED_SCHEMA) as merged,
        pq.ParquetWriter(
            where=str(findings_path), schema=GROUP_FINDING_SCHEMA
        ) as found,
    ):
        # An empty file still has the schema, so the SQL that reads it runs.
        merged.write_table(_MERGED_SCHEMA.empty_table())
        found.write_table(GROUP_FINDING_SCHEMA.empty_table())
        for batch in reader:
            merges = [
                _merge_row(
                    row=row,
                    policy=policy,
                    embeddings=embeddings,
                    set_commercial_use=set_commercial_use,
                    rules=rules,
                )
                for row in batch.to_pylist()
            ]
            num_images += len(merges)
            for merge in merges:
                tally.record(merge.uplift_decisions)
            merged.write_table(_render_merged_boxes(merges))
            found.write_table(_render_merge_findings(merges))
    return num_images


def _merge_row(
    *,
    row: Mapping[str, Any],
    policy: TrustPolicy,
    embeddings: EmbeddingIndex | None,
    set_commercial_use: Mapping[str, bool],
    rules: Mapping[tuple[str, str], CoverageStatus],
) -> ImageMerge:
    image_key = row["image_key"]
    return merge_image(
        image_key=image_key,
        boxes=[
            MergeBox(
                dataset=box["dataset"],
                box_id=box["box_id"],
                class_name=box["class_name"],
                x=box["x"],
                y=box["y"],
                w=box["w"],
                h=box["h"],
                commercial_use=set_commercial_use[box["dataset"]],
                supersedes=tuple(box["supersedes"]),
            )
            for box in row["boxes"] or ()
        ],
        coverage=ImageCoverage(
            held_sets=frozenset(row["held_sets"]),
            claims={
                (claim["dataset"], claim["class_name"]): CoverageStatus(claim["status"])
                for claim in row["claims"] or ()
            },
            rules=rules,
        ),
        policy=policy,
        image_commercial_use=row["commercial_use"],
        deleted_box_ids=frozenset(row["deleted_box_ids"] or ()),
        confirmed_box_ids=frozenset(row["confirmed_box_ids"] or ()),
        embeddings=(
            None
            if embeddings is None
            else embeddings.with_crop_vectors(
                {
                    CropKey.rounded_from_box(
                        sha256=image_key, x=box["x"], y=box["y"], w=box["w"], h=box["h"]
                    ): np.asarray(box[EMBEDDING_COLUMN], dtype=np.float32)
                    for box in row["boxes"] or ()
                    if box[EMBEDDING_COLUMN] is not None
                }
            )
        ),
    )


def _render_merged_boxes(merges: Sequence[ImageMerge]) -> pa.Table:
    return pa.Table.from_pylist(
        mapping=[
            {
                "box_id": box.box_id,
                "class_name": box.class_name,
                "resolution": box.resolution.value,
                "members": [
                    {"dataset": m.dataset, "box_id": m.box_id, "iou": m.iou}
                    for m in box.members
                ],
                "contested": box.contested,
                "commercial_use": box.commercial_use,
            }
            for merge in merges
            for box in merge.boxes
        ],
        schema=_MERGED_SCHEMA,
    )


def _render_merge_findings(merges: Sequence[ImageMerge]) -> pa.Table:
    return pa.Table.from_pylist(
        mapping=[
            {
                "check": finding.check.value,
                "image_key": merge.image_key,
                "box_id": finding.box_id,
                "detail": finding.detail,
            }
            for merge in merges
            for finding in merge.findings
        ],
        schema=GROUP_FINDING_SCHEMA,
    )


_GOLD_BOXES = f"""
create temp table gold_boxes as
select
    b.box_id, b.image_key, b.dataset, b.class_name, b.source_class,
    b.x, b.y, b.w, b.h,
    '{BoxResolution.SINGLE.value}' as resolution,
    [struct_pack(dataset := b.dataset, box_id := b.box_id, iou := 1.0::double)]
        as members,
    false as contested,
    {_KEPT_ATTRIBUTES},
    b.origin,
    s.commercial_use and i.commercial_use as commercial_use
from boxes b
join gold_images i using (image_key)
join set_licences s using (dataset)
where i.num_sets = 1
and b.image_key not in (select image_key from curated_images)
union all
select
    b.box_id, b.image_key, b.dataset, m.class_name, b.source_class,
    b.x, b.y, b.w, b.h,
    m.resolution, m.members, m.contested,
    {_KEPT_ATTRIBUTES},
    b.origin,
    m.commercial_use
from read_parquet($merged) m
join boxes b using (box_id)
"""

_GOLD_COVERAGE = f"""
create temp table set_claims as
select image_key, dataset, class_name, status from claims
union all
select k.image_key, r.dataset, r.class_name, r.status
from kept k
join rules r using (dataset)
where r.status <> '{CoverageStatus.PARTIAL.value}'
and not exists (
    select 1 from claims c
    where c.image_key = k.image_key
    and c.dataset = r.dataset
    and c.class_name = r.class_name
);

-- A box of the class, or of an is_a descendant, on an image that a set claims absent.
create temp table absent_boxes as
select
    c.image_key, c.dataset as claimant, c.class_name as claimed_class,
    b.box_id, b.dataset, b.class_name
from set_claims c
join class_ancestors a on a.ancestor = c.class_name
join gold_boxes b on b.image_key = c.image_key and b.class_name = a.class_name
where c.status = '{CoverageStatus.ABSENT.value}';

-- A box disproves a claim of absence, so the claim counts as partial.
create temp table gold_coverage as
select
    image_key,
    class_name,
    case
        when bool_or(status = '{CoverageStatus.EXHAUSTIVE.value}')
            then '{CoverageStatus.EXHAUSTIVE.value}'
        when bool_or(status = '{CoverageStatus.PARTIAL.value}')
            then '{CoverageStatus.PARTIAL.value}'
        else '{CoverageStatus.ABSENT.value}'
    end as status
from (
    select
        c.image_key,
        c.class_name,
        case
            when exists (
                select 1 from absent_boxes x
                where x.image_key = c.image_key
                and x.claimant = c.dataset
                and x.claimed_class = c.class_name
            ) then '{CoverageStatus.PARTIAL.value}'
            else c.status
        end as status
    from set_claims c
)
group by image_key, class_name;
"""

_INSIDE_SHARE_SQL = """
greatest(0, least(part.x + part.w, whole.x + whole.w) - greatest(part.x, whole.x))
* greatest(0, least(part.y + part.h, whole.y + whole.h) - greatest(part.y, whole.y))
/ nullif(part.w * part.h, 0)
"""

# `wanted_classes` feeds the work queue. The findings table does not keep it.
_GOLD_FINDINGS = f"""
create temp table gold_findings as
select
    f.*,
    case
        when f."check" = '{FindingCheck.CONTESTED.value}' then [b.class_name]
        -- The missing box has no class in gold, so the curator checks the classes
        -- of the review again.
        when f."check" = '{FindingCheck.REVIEW_BOX_MISSING.value}' then r.classes
    end as wanted_classes
from read_parquet($merge_findings) f
left join gold_boxes b using (image_key, box_id)
left join (
    select image_key, list(distinct class_name order by class_name) as classes
    from claims
    where dataset = '{CURATED_DATASET}' and status = '{CoverageStatus.EXHAUSTIVE.value}'
    group by image_key
) r using (image_key)
union all
select
    '{FindingCheck.ABSENT_WITH_BOX.value}', image_key, box_id,
    format(
        '{{}} claims {{}} absent, and {{}} box {{}} is {{}}', claimant, claimed_class,
        dataset, box_id, class_name
    ),
    null
from absent_boxes
union all
select
    '{FindingCheck.PART_OUTSIDE_PARENT.value}', part.image_key, part.box_id,
    format(
        'the {{}} box {{}} lies outside every box of {{}}: at most {{}} is inside',
        any_value(part.class_name),
        part.box_id,
        string_agg(distinct whole.class_name, ', ' order by whole.class_name),
        round(max(coalesce({_INSIDE_SHARE_SQL}, 0)), 3)
    ),
    list(distinct whole.class_name order by whole.class_name)
from gold_boxes part
join part_pairs pp on pp.part_class = part.class_name
join gold_boxes whole
    on whole.image_key = part.image_key and whole.class_name = pp.whole_class
group by part.image_key, part.box_id
having max(coalesce({_INSIDE_SHARE_SQL}, 0)) < $inside_share
union all
select
    '{FindingCheck.PARENT_WITHOUT_PART.value}', whole.image_key, whole.box_id,
    format(
        'the {{}} box {{}} holds no {{}} box, and gold covers {{}} here',
        whole.class_name, whole.box_id, e.edge_part, e.edge_part
    ),
    [e.edge_part]
from gold_boxes whole
join part_edges e on e.whole_class = whole.class_name
join gold_coverage c
    on c.image_key = whole.image_key
    and c.class_name = e.edge_part
    and c.status = '{CoverageStatus.EXHAUSTIVE.value}'
where not exists (
    select 1
    from gold_boxes part
    join part_pairs pp on pp.part_class = part.class_name
    where part.image_key = whole.image_key
    and pp.whole_class = whole.class_name
    and pp.edge_part = e.edge_part
    and coalesce({_INSIDE_SHARE_SQL}, 0) >= $inside_share
)
union all
select
    '{FindingCheck.SIZE_MISMATCH.value}', k.image_key, null,
    format(
        '{{}}/{{}}/{{}} is {{}}x{{}} in silver, and the file is {{}}x{{}}',
        k.dataset, k.split, k.file_name, k.width, k.height, m.width, m.height
    ),
    null
from kept k
join (
    select distinct sha256, width, height, exif_orientation
    from read_parquet($media_images) where error is null
) m on m.sha256 = k.image_key
where (k.width <> m.width or k.height <> m.height)
-- An EXIF orientation of 5 to 8 turns the image, so silver can swap the sides.
and not (
    coalesce(m.exif_orientation, 1) between 5 and 8
    and k.width = m.height and k.height = m.width
)
union all
select
    '{FindingCheck.DUPLICATE_FILE.value}', c.image_key, null,
    format(
        '{{}} holds these bytes as {{}}/{{}} and as {{}}/{{}}. Gold takes the second.',
        c.dataset, c.split, c.file_name, k.split, k.file_name
    ),
    null
from copies c
join kept k using (image_key, dataset)
where (c.split, c.file_name) <> (k.split, k.file_name)
"""


def _register_class_pairs(
    *, connection: duckdb.DuckDBPyConnection, tree: ClassTree
) -> None:
    """Register the is_a ancestors and the part_of pairs of the classes of the boxes.

    A part_of edge holds for the is_a descendants of its part and of its whole.
    """
    classes = sorted(
        row[0]
        for row in connection.execute(
            "select distinct class_name from gold_boxes"
        ).fetchall()
    )
    lineage = {name: {name} | tree.is_a_ancestors(name) for name in classes}
    connection.register(
        "class_ancestors",
        pa.Table.from_pylist(
            mapping=[
                {"class_name": name, "ancestor": ancestor}
                for name in classes
                for ancestor in sorted(lineage[name])
            ],
            schema=pa.schema([("class_name", pa.string()), ("ancestor", pa.string())]),
        ),
    )
    # A class below two wholes of one part names the edge once.
    edges: set[tuple[str, str]] = set()
    pairs: set[tuple[str, str, str]] = set()
    for part, wholes in tree.part_of_wholes.items():
        parts = [name for name in classes if part in lineage[name]]
        for whole in wholes:
            for whole_class in (name for name in classes if whole in lineage[name]):
                edges.add((part, whole_class))
                pairs |= {(part_class, whole_class, part) for part_class in parts}
    connection.register(
        "part_edges",
        pa.Table.from_pylist(
            mapping=[
                {"edge_part": part, "whole_class": whole_class}
                for part, whole_class in sorted(edges)
            ],
            schema=pa.schema(
                [("edge_part", pa.string()), ("whole_class", pa.string())]
            ),
        ),
    )
    connection.register(
        "part_pairs",
        pa.Table.from_pylist(
            mapping=[
                {
                    "part_class": part_class,
                    "whole_class": whole_class,
                    "edge_part": part,
                }
                for part_class, whole_class, part in sorted(pairs)
            ],
            schema=pa.schema(
                [
                    ("part_class", pa.string()),
                    ("whole_class", pa.string()),
                    ("edge_part", pa.string()),
                ]
            ),
        ),
    )


def _write_tables(
    *, connection: duckdb.DuckDBPyConnection, target_dir: UPath
) -> dict[str, Any]:
    tables = (
        ("images", GROUP_IMAGE_SCHEMA, "select * from gold_images order by image_key"),
        (
            "boxes",
            GROUP_BOX_SCHEMA,
            "select * from gold_boxes order by image_key, box_id",
        ),
        (
            "coverage",
            GROUP_COVERAGE_SCHEMA,
            "select * from gold_coverage order by image_key, class_name",
        ),
        (
            "findings",
            GROUP_FINDING_SCHEMA,
            "select * from gold_findings order by all",
        ),
        (
            "work_queue",
            GOLD_WORK_QUEUE_SCHEMA,
            "select * from gold_work_queue order by priority",
        ),
    )
    counts = {
        name: _write_rows(
            connection=connection,
            query=query,
            schema=schema,
            path=gold_group_table_file(build_dir=target_dir, table=name),
        )
        for name, schema, query in tables
    }
    return {
        "num_images": counts["images"],
        "num_boxes": counts["boxes"],
        "num_coverage": counts["coverage"],
        "num_queued_images": counts["work_queue"],
        "resolutions": _count_by(connection=connection, query=_RESOLUTION_COUNTS),
        "findings": _count_by(connection=connection, query=_FINDING_COUNTS),
    }


def _write_rows(
    *,
    connection: duckdb.DuckDBPyConnection,
    query: str,
    schema: pa.Schema,
    path: UPath,
) -> int:
    """Write the rows of a query, in the columns and the types of the schema."""
    selected = ", ".join(f'"{name}"' for name in schema.names)
    reader = connection.sql(f"select {selected} from ({query})").to_arrow_reader(
        ROWS_PER_ROW_GROUP
    )
    count = 0
    with open_parquet_writer(path=path, schema=schema) as writer:
        for batch in reader:
            writer.write_batch(batch.cast(schema))
            count += batch.num_rows
    return count


_RESOLUTION_COUNTS = "select resolution, count(*) from gold_boxes group by all"
_FINDING_COUNTS = 'select "check", count(*) from gold_findings group by all'


def _count_by(*, connection: duckdb.DuckDBPyConnection, query: str) -> dict[str, int]:
    return dict(sorted(connection.execute(query).fetchall()))
