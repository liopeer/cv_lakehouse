#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Materialize assets on a fixture lake. Nothing downloads."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import dagster as dg
import pytest
from upath import UPath

from lakehouse_core.bronze_asset import build_bronze_asset
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.dataset_spec import DatasetSpec
from lakehouse_cv.contract.manifests import (
    CLASSES_MANIFEST,
    ClassesManifest,
    GoldClass,
    build_dir,
)
from lakehouse_cv.defs import config
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.class_tables import read_class_tables
from lakehouse_cv.transforms.gold_build import GoldBuild, build_gold
from lakehouse_cv.transforms.layer_builds import (
    embeddings_build_dir,
    read_build_manifest,
    read_embeddings_manifest,
    read_silver_manifest,
    silver_build_dir,
)

DATASETS = (
    "open_images",
    "wider_face",
    "pp4av",
    "coco",
    "lvis",
    "coco_wholebody",
    "textocr",
    "hiertext",
)

# One instance per test, so a run sees what an earlier run of the test materialized.
# The fixture `dagster_instance` sets it.
_instance: dg.DagsterInstance | None = None


def use_instance(instance: dg.DagsterInstance | None) -> None:
    global _instance
    _instance = instance


def run_assets(
    *,
    lake: CvLakeResource,
    assets: Sequence[dg.AssetsDefinition | dg.AssetChecksDefinition],
    run_config: dg.RunConfig | None = None,
    raise_on_error: bool = True,
) -> dg.ExecuteInProcessResult:
    return dg.materialize(
        assets=assets,
        resources={"lake": lake},
        run_config=run_config,
        raise_on_error=raise_on_error,
        instance=_instance,
    )


def materialize_inputs(
    lake: CvLakeResource, sources: Mapping[str, Path | UPath]
) -> None:
    """Link every bronze and WordNet, and build the classes, as silver reads both."""
    materialize_bronze_links(lake=lake, sources=sources)
    materialize_wordnet(lake=lake, wordnet_dir=sources["wordnet"])
    materialize_config_classes(lake=lake, csv_dir=sources["class_decisions"])


def materialize_config_classes(*, lake: CvLakeResource, csv_dir: Path | UPath) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(target=config, name="CONFIG_CSV_DIR", value=Path(str(csv_dir)))
        result = run_assets(lake=lake, assets=[config.config_classes])
    assert result.success


def materialize_bronze_links(
    lake: CvLakeResource, sources: Mapping[str, Path | UPath]
) -> None:
    for name in DATASETS:
        asset = build_bronze_asset(SOURCE_BY_NAME[name])
        result = run_assets(
            lake=lake,
            assets=[asset],
            run_config=dg.RunConfig(
                ops={asset.op.name: {"config": {"source_dir": str(sources[name])}}}
            ),
        )
        assert result.success


def materialize_wordnet(*, lake: CvLakeResource, wordnet_dir: Path | UPath) -> None:
    result = run_assets(
        lake=lake,
        assets=[config.config_wordnet],
        run_config=dg.RunConfig(
            ops={
                config.config_wordnet.op.name: {
                    "config": {"source_dir": str(wordnet_dir)}
                }
            }
        ),
    )
    assert result.success


def materialize_assets(
    lake: CvLakeResource,
    assets: Sequence[dg.AssetsDefinition | dg.AssetChecksDefinition],
) -> dg.ExecuteInProcessResult:
    result = run_assets(lake=lake, assets=assets)
    assert result.success
    return result


def find_silver_files(lake: CvLakeResource, name: str) -> UPath:
    """Return the directory of the silver build that the manifest names."""
    return silver_build_dir(
        paths=lake.paths, manifest=read_silver_manifest(paths=lake.paths, name=name)
    )


def find_embedding_files(lake: CvLakeResource, name: str) -> UPath:
    manifest = read_embeddings_manifest(paths=lake.paths, name=name)
    assert manifest is not None
    return embeddings_build_dir(paths=lake.paths, manifest=manifest)


def read_silver_build_ids(lake: CvLakeResource, names: Sequence[str]) -> dict[str, str]:
    """Return the build that each silver manifest names, as Dagster would pass it."""
    return {
        name: read_silver_manifest(paths=lake.paths, name=name).build_id
        for name in names
    }


def build_fixture_gold(
    *,
    lake: CvLakeResource,
    specs: Sequence[DatasetSpec],
    code_version: str,
    built_at: datetime,
    class_targets: Mapping[str, str] | None = None,
) -> GoldBuild:
    """Build gold on the classes that the lake holds, as the gold asset does.

    `class_targets` replaces the targets of the classes. Give it a code version of its
    own, as the build id does not digest it.
    """
    layer_dir = lake.paths.config_dir("classes")
    manifest = read_build_manifest(
        path=layer_dir / CLASSES_MANIFEST, model=ClassesManifest
    )
    assert manifest is not None
    tables = read_class_tables(
        build_dir(layer_dir=layer_dir, build_id=manifest.build_id)
    )
    classes = ClassTree.from_tables(
        classes=tables["classes"], class_edges=tables["class_edges"]
    )
    return build_gold(
        store=lake.store,
        paths=lake.paths,
        specs=specs,
        silver_build_ids=read_silver_build_ids(
            lake=lake, names=[spec.name for spec in specs]
        ),
        class_targets=(
            classes.map_to_targets() if class_targets is None else class_targets
        ),
        classes_build_id=manifest.build_id,
        target_classes=[
            GoldClass(class_name=row["class_name"], display_name=row["display_name"])
            for row in tables["classes"].to_pylist()
            if row["is_target"]
        ],
        code_version=code_version,
        built_at=built_at,
    )
