#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Materialize assets on a fixture lake. Nothing downloads."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import dagster as dg
import pytest
from upath import UPath

from lakehouse_core.bronze_asset import build_bronze_asset
from lakehouse_cv.defs import config, config_settings
from lakehouse_cv.defs import curated as curated_defs
from lakehouse_cv.defs import silver as silver_defs
from lakehouse_cv.defs.media import build_image_files_asset
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.studio_events import build_studio_events_asset
from lakehouse_cv.sources.source_registry import IMAGE_SOURCES, SOURCE_BY_NAME
from lakehouse_cv.transforms.layer_builds import (
    embeddings_build_dir,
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
    "objects365",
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
    """Link every bronze and WordNet, build the classes and hash the image files.

    Silver reads all three.
    """
    materialize_bronze_links(lake=lake, sources=sources)
    materialize_image_files(lake)
    materialize_wordnet(lake=lake, wordnet_dir=sources["wordnet"])
    materialize_config_classes(lake=lake, csv_dir=sources["class_decisions"])


def materialize_image_files(lake: CvLakeResource) -> None:
    materialize_assets(
        lake=lake,
        assets=[build_image_files_asset(source) for source in IMAGE_SOURCES],
    )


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


# The sets that claim their classes per image.
FEDERATED_SETS = ("lvis", "open_images")


def materialize_gold_inputs(*, lake: CvLakeResource, scratch_dir: Path) -> None:
    """Build every input of the gold groups but bronze, WordNet and the classes.

    The lake needs a settings directory for config/trust.
    """
    rules_csv = scratch_dir / "coverage_rules.csv"
    rules_csv.parent.mkdir(parents=True, exist_ok=True)
    rules_csv.write_text(
        "dataset,class_name,status,reason\n"
        + "".join(
            f"{name},*,{'partial' if name in FEDERATED_SETS else 'exhaustive'},reason\n"
            for name in SOURCE_BY_NAME
        )
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(target=config, name="COVERAGE_RULES_CSV", value=rules_csv)
        materialize_assets(
            lake=lake,
            assets=[
                *(silver_defs.build_silver_asset(name) for name in DATASETS),
                *(
                    check
                    for name in DATASETS
                    for check in silver_defs.build_silver_checks(name)
                ),
                *(build_image_files_asset(source) for source in IMAGE_SOURCES),
                config.config_coverage_rules,
                config_settings.config_trust,
                *(build_studio_events_asset(group) for group in curated_defs.GROUPS),
                curated_defs.silver_curated,
            ],
        )
