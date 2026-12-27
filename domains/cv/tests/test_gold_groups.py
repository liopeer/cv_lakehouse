#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The gold group assets on the fixture lake."""

from pathlib import Path

import dagster as dg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from upath import UPath

from lakehouse_cv.contract.gold_tables import gold_group_table_file
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.silver_tables import boxes_file
from lakehouse_cv.defs import gold as gold_defs
from lakehouse_cv.defs.class_embeddings import CONFIG_CLASS_EMBEDDINGS_KEY
from lakehouse_cv.defs.media_embeddings import CROP_EMBEDDINGS_KEY
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.transforms.gold_merge_build import read_gold_group_manifest
from tests.lake_runs import (
    find_silver_files,
    materialize_assets,
    materialize_gold_inputs,
    materialize_inputs,
    run_assets,
)

DEV_SETTINGS = Path(__file__).parents[3] / "dev" / "settings"


@pytest.fixture
def group_lake(tmp_path: Path, bronze_sources: dict[str, UPath]) -> CvLakeResource:
    lake = CvLakeResource(
        root=str(tmp_path / "lake"),
        download_workers=2,
        request_timeout_seconds=5.0,
        settings_dir=str(DEV_SETTINGS),
    )
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_gold_inputs(lake=lake, scratch_dir=tmp_path / "rules")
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
    assert [item.dataset for item in manifest.inputs] == ["coco", "curated"]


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


def test_gold_holds_no_flagged_box(group_lake: CvLakeResource) -> None:
    materialize_assets(
        lake=group_lake,
        assets=[gold_defs.build_gold_group_asset(PixelGroup.OPEN_IMAGES)],
    )
    silver_dir = find_silver_files(lake=group_lake, name="open_images")
    silver = pq.read_table(
        str(boxes_file(build_dir=silver_dir, split="validation"))
    ).to_pylist()
    flagged = {
        row["box_id"]
        for row in silver
        if row["attr_is_group_of"] or row["attr_is_depiction"]
    }
    gold = _read_rows(lake=group_lake, group=PixelGroup.OPEN_IMAGES, table="boxes")
    assert flagged
    assert not flagged & {row["box_id"] for row in gold}


def test_the_member_check_reports_every_changed_box_once(
    group_lake: CvLakeResource,
) -> None:
    group = PixelGroup.WIDER_FACE
    asset = gold_defs.build_gold_group_asset(group)
    materialize_assets(lake=group_lake, assets=[asset])
    manifest = read_gold_group_manifest(paths=group_lake.paths, group=group.value)
    assert manifest is not None
    path = gold_group_table_file(
        build_dir=group_lake.paths.gold_group_build_dir(
            group=group.value, build_id=manifest.build_id
        ),
        table="boxes",
    )
    boxes = pq.read_table(str(path))
    moved = [{**row, "x": row["x"] + 1.0} for row in boxes.to_pylist()]
    unknown = [
        {
            **row,
            "members": [
                {**member, "box_id": f"unknown-{member['box_id']}"}
                for member in row["members"]
            ],
        }
        for row in moved
    ]
    pq.write_table(
        table=pa.Table.from_pylist(mapping=unknown, schema=boxes.schema),
        where=str(path),
    )

    # The second run reuses the changed build, so only the check reads it.
    result = run_assets(
        lake=group_lake,
        assets=[asset, *gold_defs.build_gold_group_checks(group)],
        raise_on_error=False,
    )

    (evaluation,) = (
        item
        for item in result.get_asset_check_evaluations()
        if item.check_name == "members_are_silver_boxes"
    )
    assert not evaluation.passed
    num_members = sum(len(row["members"]) for row in unknown)
    # One problem per member and one per geometry.
    assert evaluation.metadata["num_problems"].value == num_members + len(moved)
    assert len(moved) > 1
