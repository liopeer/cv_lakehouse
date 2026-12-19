#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The gold assets.

`gold/current` is every silver dataset in one table set, on the target classes. It goes
once the readers take the gold groups. `gold/<group>` merges the sets of one pixel group
by trust. See ADR 0026.
"""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

from datetime import UTC, datetime

import dagster as dg

from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.gold_tables import (
    GOLD_GROUP_TABLES,
    STORED_GOLD_TABLES,
    gold_group_table_file,
)
from lakehouse_cv.contract.manifests import GoldClass, GoldGroupManifest
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.silver_tables import boxes_file
from lakehouse_cv.defs.class_embeddings import CONFIG_CLASS_EMBEDDINGS_KEY
from lakehouse_cv.defs.config import CONFIG_CLASSES_KEY, CONFIG_COVERAGE_RULES_KEY
from lakehouse_cv.defs.config_settings import TRUST_KEY
from lakehouse_cv.defs.gold_keys import GOLD_GROUP_KEYS
from lakehouse_cv.defs.media import build_image_files_key
from lakehouse_cv.defs.media_embeddings import CROP_EMBEDDINGS_KEY
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import (
    read_optional_upstream_build_id,
    read_upstream_build_id,
)
from lakehouse_cv.sources.source_registry import (
    IMAGE_SOURCE_BY_DATASET,
    PIXEL_GROUP_BY_DATASET,
    SOURCE_BY_NAME,
)
from lakehouse_cv.transforms.class_tables import read_built_class_tables
from lakehouse_cv.transforms.gold_build import build_gold, read_gold_manifest
from lakehouse_cv.transforms.gold_merge_build import (
    GoldGroupInputs,
    build_gold_group,
    read_gold_group_manifest,
)
from lakehouse_cv.transforms.layer_builds import read_silver_build, silver_build_dir

GOLD_KEY = dg.AssetKey(["gold", "current"])

# Bump this when the gold rules change, such as which boxes drop out.
GOLD_LOGIC_VERSION = "5"


class GoldConfig(dg.Config):
    # The datasets that gold joins. None joins every registered dataset. A lake that
    # holds only some datasets names them here, as gold does not guess from the disk.
    datasets: list[str] | None = None


def build_gold_asset() -> dg.AssetsDefinition:
    specs = [source.spec for source in SOURCE_BY_NAME.values()]
    code_version = sha256_fingerprint(
        [GOLD_LOGIC_VERSION, *(spec.split_roles_sha256_fingerprint for spec in specs)]
    )

    @dg.asset(
        key=GOLD_KEY,
        deps=[
            *(dg.AssetKey(["silver", spec.name]) for spec in specs),
            CONFIG_CLASSES_KEY,
        ],
        group_name="gold",
        kinds={"gold", "parquet"},
        code_version=code_version,
        description=(
            "Deprecated: the gold groups replace it. Every silver dataset as one "
            "images and one boxes Parquet per dataset and split, on the target classes."
        ),
        metadata=build_table_schema_metadata(STORED_GOLD_TABLES),
    )
    def _gold(
        context: dg.AssetExecutionContext, config: GoldConfig, lake: CvLakeResource
    ) -> dg.MaterializeResult:
        unknown = set(config.datasets or []) - set(SOURCE_BY_NAME)
        if unknown:
            raise dg.Failure(description=f"No such dataset: {sorted(unknown)}")
        selected = [
            spec
            for spec in specs
            if config.datasets is None or spec.name in config.datasets
        ]
        classes_build_id = read_upstream_build_id(
            context=context, key=CONFIG_CLASSES_KEY
        )
        class_tables = read_built_class_tables(
            paths=lake.paths, build_id=classes_build_id
        )
        classes = ClassTree.from_tables(
            classes=class_tables["classes"], class_edges=class_tables["class_edges"]
        )
        build = build_gold(
            store=lake.store,
            paths=lake.paths,
            specs=selected,
            silver_build_ids={
                spec.name: read_upstream_build_id(
                    context=context, key=dg.AssetKey(["silver", spec.name])
                )
                for spec in selected
            },
            class_targets=classes.map_to_targets(),
            classes_build_id=classes_build_id,
            target_classes=[
                GoldClass(
                    class_name=row["class_name"], display_name=row["display_name"]
                )
                for row in class_tables["classes"].to_pylist()
                if row["is_target"]
            ],
            code_version=code_version,
            built_at=datetime.now(tz=UTC),
        )
        counts = (
            {}
            if build.num_images is None
            else {
                "dagster/row_count": build.num_images,
                "num_boxes": build.num_boxes,
                "num_boxes_by_class": dg.MetadataValue.json(
                    {
                        target: dict(sorted(counts.items()))
                        for target, counts in sorted(build.box_counts.items())
                    }
                ),
            }
        )
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build.manifest.build_id),
            metadata={
                "build_id": build.manifest.build_id,
                "is_reused": build.num_images is None,
                "datasets": [dataset.dataset for dataset in build.manifest.datasets],
                **counts,
            },
        )

    return _gold


def build_gold_checks() -> list[dg.AssetChecksDefinition]:
    @dg.asset_check(
        asset=GOLD_KEY,
        name="keys_are_unique",
        description="Every image and every box has one row, and every box an image.",
        blocking=True,
    )
    def _keys_are_unique(lake: CvLakeResource) -> dg.AssetCheckResult:
        manifest = read_gold_manifest(lake.paths)
        if manifest is None:
            return dg.AssetCheckResult(passed=False, metadata={"problem": "no gold"})
        gold_dir = lake.paths.gold_build_dir(manifest.build_id)
        with lake.store.duckdb() as connection:
            problems = connection.execute(
                query=_KEY_PROBLEM_QUERY,
                parameters={
                    "images": str(gold_dir / "images" / "*" / "*.parquet"),
                    "boxes": str(gold_dir / "boxes" / "*" / "*.parquet"),
                },
            ).fetchall()
        return dg.AssetCheckResult(
            passed=not problems,
            metadata={
                "num_problems": len(problems),
                "examples": [f"{key}: {problem}" for key, problem in problems[:10]],
            },
        )

    return [_keys_are_unique]


_KEY_PROBLEM_QUERY = """
select image_id, 'repeated image id' from read_parquet($images)
group by image_id having count(*) > 1
union all
select box_id, 'repeated box id' from read_parquet($boxes)
group by box_id having count(*) > 1
union all
select box_id, 'no image row' from read_parquet($boxes)
where image_id not in (select image_id from read_parquet($images))
"""


# Bump this when the rules of the merge change.
GOLD_GROUP_LOGIC_VERSION = "2"


class GoldGroupConfig(dg.Config):
    # The sets of the group that gold merges. None merges every set of the group. A
    # lake that holds only some sets names them here.
    datasets: list[str] | None = None


def list_group_specs(group: PixelGroup) -> list[DatasetSpec]:
    return [
        source.spec
        for name, source in sorted(SOURCE_BY_NAME.items())
        if PIXEL_GROUP_BY_DATASET[name] == group
    ]


def build_gold_group_asset(group: PixelGroup) -> dg.AssetsDefinition:
    specs = list_group_specs(group)
    image_sources = sorted({IMAGE_SOURCE_BY_DATASET[spec.name] for spec in specs})
    code_version = sha256_fingerprint(
        [
            "gold_group",
            GOLD_GROUP_LOGIC_VERSION,
            *(spec.split_roles_sha256_fingerprint for spec in specs),
        ]
    )

    @dg.asset(
        key=GOLD_GROUP_KEYS[group],
        deps=[
            *(dg.AssetKey(["silver", spec.name]) for spec in specs),
            TRUST_KEY,
            CONFIG_CLASSES_KEY,
            CONFIG_COVERAGE_RULES_KEY,
            *(build_image_files_key(source) for source in image_sources),
            # The uplift check reads them when they have a build. See ADR 0030.
            CONFIG_CLASS_EMBEDDINGS_KEY,
            CROP_EMBEDDINGS_KEY,
        ],
        group_name="gold",
        kinds={"gold", "parquet"},
        code_version=code_version,
        description=(
            f"The merge of the sets {', '.join(spec.name for spec in specs)} on the "
            "images of the group, keyed by the sha256 of each image. See ADR 0026."
        ),
        metadata=build_table_schema_metadata(GOLD_GROUP_TABLES),
    )
    def _gold_group(
        context: dg.AssetExecutionContext,
        config: GoldGroupConfig,
        lake: CvLakeResource,
    ) -> dg.MaterializeResult:
        unknown = set(config.datasets or []) - {spec.name for spec in specs}
        if unknown:
            raise dg.Failure(
                description=f"The group {group} holds no set {sorted(unknown)}."
            )
        selected = [
            spec
            for spec in specs
            if config.datasets is None or spec.name in config.datasets
        ]
        sources = sorted({IMAGE_SOURCE_BY_DATASET[spec.name] for spec in selected})
        inputs = GoldGroupInputs(
            silver_build_ids={
                spec.name: read_upstream_build_id(
                    context=context, key=dg.AssetKey(["silver", spec.name])
                )
                for spec in selected
            },
            trust_build_id=read_upstream_build_id(context=context, key=TRUST_KEY),
            classes_build_id=read_upstream_build_id(
                context=context, key=CONFIG_CLASSES_KEY
            ),
            coverage_rules_build_id=read_upstream_build_id(
                context=context, key=CONFIG_COVERAGE_RULES_KEY
            ),
            image_files_build_ids={
                source: read_upstream_build_id(
                    context=context, key=build_image_files_key(source)
                )
                for source in sources
            },
            class_embeddings_build_id=read_optional_upstream_build_id(
                context=context, key=CONFIG_CLASS_EMBEDDINGS_KEY
            ),
            crop_embeddings_build_id=read_optional_upstream_build_id(
                context=context, key=CROP_EMBEDDINGS_KEY
            ),
        )
        try:
            build = build_gold_group(
                store=lake.store,
                paths=lake.paths,
                group=group.value,
                specs=selected,
                inputs=inputs,
                code_version=code_version,
                built_at=datetime.now(tz=UTC),
            )
        except ValueError as error:
            raise dg.Failure(description=str(error)) from error
        counts = (
            {}
            if build.counts is None
            else {
                "dagster/row_count": build.counts.num_images,
                "num_merged_images": build.counts.num_merged_images,
                "num_boxes": build.counts.num_boxes,
                "num_coverage": build.counts.num_coverage,
                "num_boxes_by_resolution": dg.MetadataValue.json(
                    dict(build.counts.resolutions)
                ),
                "num_findings_by_check": dg.MetadataValue.json(
                    dict(build.counts.findings)
                ),
                "embedding_check": dg.MetadataValue.json(
                    dict(build.counts.embedding_check)
                ),
            }
        )
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build.manifest.build_id),
            metadata={
                "build_id": build.manifest.build_id,
                "is_reused": build.counts is None,
                "datasets": [item.dataset for item in build.manifest.inputs],
                **counts,
            },
        )

    return _gold_group


def build_gold_group_checks(group: PixelGroup) -> list[dg.AssetChecksDefinition]:
    key = GOLD_GROUP_KEYS[group]

    @dg.asset_check(
        asset=key,
        name="keys_are_unique",
        description=(
            "Every image, box and claim has one row, and every box and claim an image."
        ),
        blocking=True,
    )
    def _keys_are_unique(lake: CvLakeResource) -> dg.AssetCheckResult:
        manifest = read_gold_group_manifest(paths=lake.paths, group=group.value)
        if manifest is None:
            return dg.AssetCheckResult(passed=False, metadata={"problem": "no gold"})
        problems = _query_group(
            lake=lake, manifest=manifest, query=_GROUP_KEY_PROBLEMS, parameters={}
        )
        return _report(problems)

    @dg.asset_check(
        asset=key,
        name="members_are_silver_boxes",
        description=(
            "Every member is a box of its silver build, and every box has the "
            "geometry of its winner in silver."
        ),
        blocking=True,
    )
    def _members_are_silver_boxes(lake: CvLakeResource) -> dg.AssetCheckResult:
        manifest = read_gold_group_manifest(paths=lake.paths, group=group.value)
        if manifest is None:
            return dg.AssetCheckResult(passed=False, metadata={"problem": "no gold"})
        silver_boxes = []
        for item in manifest.inputs:
            silver = read_silver_build(
                paths=lake.paths, name=item.dataset, build_id=item.silver_build_id
            )
            silver_dir = silver_build_dir(paths=lake.paths, manifest=silver)
            silver_boxes += [
                str(boxes_file(build_dir=silver_dir, split=split))
                for split in silver.splits
            ]
        problems = _query_group(
            lake=lake,
            manifest=manifest,
            query=_MEMBER_PROBLEMS,
            parameters={"silver_boxes": silver_boxes},
        )
        return _report(problems)

    return [_keys_are_unique, _members_are_silver_boxes]


def _query_group(
    *,
    lake: CvLakeResource,
    manifest: GoldGroupManifest,
    query: str,
    parameters: dict[str, object],
) -> list[tuple[str, str]]:
    build_dir = lake.paths.gold_group_build_dir(
        group=manifest.group, build_id=manifest.build_id
    )
    with lake.store.duckdb() as connection:
        return connection.execute(
            query=query,
            parameters={
                **parameters,
                **{
                    table.name: str(
                        gold_group_table_file(build_dir=build_dir, table=table.name)
                    )
                    for table in GOLD_GROUP_TABLES
                    if f"${table.name}" in query
                },
            },
        ).fetchall()


def _report(problems: list[tuple[str, str]]) -> dg.AssetCheckResult:
    return dg.AssetCheckResult(
        passed=not problems,
        metadata={
            "num_problems": len(problems),
            "examples": [f"{key}: {problem}" for key, problem in problems[:10]],
        },
    )


_GROUP_KEY_PROBLEMS = """
select image_key, 'repeated image key' from read_parquet($images)
group by image_key having count(*) > 1
union all
select box_id, 'repeated box id' from read_parquet($boxes)
group by box_id having count(*) > 1
union all
select image_key || ' ' || class_name, 'repeated claim' from read_parquet($coverage)
group by image_key, class_name having count(*) > 1
union all
select box_id, 'no image row' from read_parquet($boxes)
where image_key not in (select image_key from read_parquet($images))
union all
select image_key, 'a claim without an image row' from read_parquet($coverage)
where image_key not in (select image_key from read_parquet($images))
"""

_MEMBER_PROBLEMS = """
with members as (
    select g.box_id as merged_id, unnest(g.members, recursive := true)
    from read_parquet($boxes) g
),
silver as (select dataset, box_id, x, y, w, h from read_parquet($silver_boxes))
select m.merged_id, 'member ' || m.dataset || '/' || m.box_id || ' is no silver box'
from members m
left join silver s on s.dataset = m.dataset and s.box_id = m.box_id
where s.box_id is null
union all
select g.box_id, 'the geometry differs from the silver winner'
from read_parquet($boxes) g
left join silver s on s.dataset = g.dataset and s.box_id = g.box_id
where s.box_id is null or (g.x, g.y, g.w, g.h) <> (s.x, s.y, s.w, s.h)
"""


defs = dg.Definitions(
    assets=[
        build_gold_asset(),
        *(build_gold_group_asset(group) for group in PixelGroup),
    ],
    asset_checks=[
        *build_gold_checks(),
        *(check for group in PixelGroup for check in build_gold_group_checks(group)),
    ],
)
