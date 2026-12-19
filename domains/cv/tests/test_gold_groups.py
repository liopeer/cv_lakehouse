#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The gold group assets on the fixture lake."""

from pathlib import Path

import dagster as dg
import pyarrow.parquet as pq
import pytest
from upath import UPath

from lakehouse_cv.contract.gold_tables import gold_group_table_file
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.defs import config, config_settings
from lakehouse_cv.defs import gold as gold_defs
from lakehouse_cv.defs import silver as silver_defs
from lakehouse_cv.defs.class_embeddings import CONFIG_CLASS_EMBEDDINGS_KEY
from lakehouse_cv.defs.media import build_image_files_asset
from lakehouse_cv.defs.media_embeddings import CROP_EMBEDDINGS_KEY
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources.source_registry import IMAGE_SOURCES, SOURCE_BY_NAME
from lakehouse_cv.transforms.gold_merge_build import read_gold_group_manifest
from tests.lake_runs import (
    DATASETS,
    materialize_assets,
    materialize_inputs,
    run_assets,
)

# The sets that claim their classes per image.
FEDERATED = ("lvis", "open_images")
DEV_SETTINGS = Path(__file__).parents[3] / "dev" / "settings"


@pytest.fixture
def group_lake(
    tmp_path: Path, bronze_sources: dict[str, UPath], monkeypatch: pytest.MonkeyPatch
) -> CvLakeResource:
    lake = CvLakeResource(
        root=str(tmp_path / "lake"),
        download_workers=2,
        request_timeout_seconds=5.0,
        settings_dir=str(DEV_SETTINGS),
    )
    rules_csv = tmp_path / "coverage_rules.csv"
    rules_csv.write_text(
        "dataset,class_name,status,reason\n"
        + "".join(
            f"{name},*,{'partial' if name in FEDERATED else 'exhaustive'},a reason\n"
            for name in SOURCE_BY_NAME
        )
    )
    monkeypatch.setattr(target=config, name="COVERAGE_RULES_CSV", value=rules_csv)
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(
        lake=lake,
        assets=[
            *(silver_defs.build_silver_asset(name) for name in DATASETS),
            *(build_image_files_asset(source) for source in IMAGE_SOURCES),
            config.config_coverage_rules,
            config_settings.config_trust,
        ],
    )
    return lake


def _read_rows(lake: CvLakeResource, group: PixelGroup, table: str) -> list[dict]:
    manifest = read_gold_group_manifest(paths=lake.paths, group=group.value)
    assert manifest is not None
    path = gold_group_table_file(
        build_dir=lake.paths.gold_group_build_dir(
            group=group.value, build_id=manifest.build_id
        ),
        table=table,
    )
    return pq.read_table(str(path)).to_pylist()


def test_every_gold_group_builds_and_passes_its_checks(
    group_lake: CvLakeResource,
) -> None:
    result = materialize_assets(
        lake=group_lake,
        assets=[
            *(gold_defs.build_gold_group_asset(group) for group in PixelGroup),
            *(
                check
                for group in PixelGroup
                for check in gold_defs.build_gold_group_checks(group)
            ),
        ],
    )

    evaluations = result.get_asset_check_evaluations()
    assert len(evaluations) == 2 * len(PixelGroup)
    assert all(evaluation.passed for evaluation in evaluations)
    coco = _read_rows(lake=group_lake, group=PixelGroup.COCO, table="images")
    # Three COCO images, which LVIS and COCO-WholeBody share.
    assert len(coco) == 3
    by_file = {row["file_name"]: row for row in coco}
    # LVIS takes a train2017 image into its val split, so the image is val.
    assert by_file["train2017/000000000002.jpg"]["role"] == "val"
    open_images = _read_rows(
        lake=group_lake, group=PixelGroup.OPEN_IMAGES, table="images"
    )
    assert {row["image_source"] for row in open_images} == {"open_images", "textocr"}


def test_a_second_run_reuses_the_gold_group(group_lake: CvLakeResource) -> None:
    asset = gold_defs.build_gold_group_asset(PixelGroup.WIDER_FACE)
    materialize_assets(lake=group_lake, assets=[asset])
    first = read_gold_group_manifest(paths=group_lake.paths, group="wider_face")

    result = materialize_assets(lake=group_lake, assets=[asset])

    materialization = result.asset_materializations_for_node(asset.op.name)[0]
    assert materialization.metadata["is_reused"].value is True
    assert read_gold_group_manifest(paths=group_lake.paths, group="wider_face") == first


def test_a_gold_group_merges_the_sets_of_its_config(
    group_lake: CvLakeResource,
) -> None:
    asset = gold_defs.build_gold_group_asset(PixelGroup.COCO)

    result = run_assets(
        assets=[asset],
        lake=group_lake,
        run_config=dg.RunConfig(
            ops={asset.op.name: gold_defs.GoldGroupConfig(datasets=["coco"])}
        ),
    )

    assert result.success
    manifest = read_gold_group_manifest(paths=group_lake.paths, group="coco")
    assert manifest is not None
    assert [item.dataset for item in manifest.inputs] == ["coco"]


def test_a_gold_group_rejects_a_set_of_another_group(
    group_lake: CvLakeResource,
) -> None:
    asset = gold_defs.build_gold_group_asset(PixelGroup.COCO)

    result = run_assets(
        assets=[asset],
        lake=group_lake,
        run_config=dg.RunConfig(
            ops={asset.op.name: gold_defs.GoldGroupConfig(datasets=["wider_face"])}
        ),
        raise_on_error=False,
    )

    assert not result.success


def test_a_gold_group_builds_when_no_embedding_asset_has_a_build(
    group_lake: CvLakeResource,
) -> None:
    asset = gold_defs.build_gold_group_asset(PixelGroup.COCO)
    assert {CONFIG_CLASS_EMBEDDINGS_KEY, CROP_EMBEDDINGS_KEY} <= set(
        asset.dependency_keys
    )

    result = materialize_assets(lake=group_lake, assets=[asset])

    materialization = result.asset_materializations_for_node(asset.op.name)[0]
    embedding_check = materialization.metadata["embedding_check"]
    assert isinstance(embedding_check, dg.JsonMetadataValue)
    summary = embedding_check.data
    assert isinstance(summary, dict)
    assert (summary["state"], summary["checked"]) == ("unavailable", 0)
    manifest = read_gold_group_manifest(paths=group_lake.paths, group="coco")
    assert manifest is not None
    assert manifest.class_embeddings_build_id is None
    assert manifest.crop_embeddings_build_id is None
