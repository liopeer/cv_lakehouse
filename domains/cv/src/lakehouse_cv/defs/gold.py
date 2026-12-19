#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The gold asset: every silver dataset in one table set, with no flagged box, on the
target classes."""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

from datetime import UTC, datetime

import dagster as dg

from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.gold_tables import STORED_GOLD_TABLES
from lakehouse_cv.contract.manifests import GoldClass
from lakehouse_cv.defs.config import CONFIG_CLASSES_KEY
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import read_upstream_build_id
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.class_tables import read_built_class_tables
from lakehouse_cv.transforms.gold_build import build_gold, read_gold_manifest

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
            "Every silver dataset as one images and one boxes Parquet per dataset and "
            "split. A box carries the target above its synset, and its role, and no "
            "box is flagged. A dataset with no silver fails the run."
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


defs = dg.Definitions(assets=[build_gold_asset()], asset_checks=build_gold_checks())
