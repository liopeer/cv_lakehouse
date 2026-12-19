#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Run bronze and silver end to end on the fixtures. Nothing downloads."""

import shutil
from collections import Counter
from pathlib import Path

import dagster as dg
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from upath import UPath

from lakehouse_core.bronze_asset import build_bronze_asset
from lakehouse_core.bronze_manifest import BRONZE_MANIFEST
from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.manifests import (
    SILVER_MANIFEST,
    CvBronzeManifest,
    SilverManifest,
)
from lakehouse_cv.contract.silver_tables import (
    BOX_SCHEMA,
    COVERAGE_SCHEMA,
    CROP_EMBEDDING_SCHEMA,
    EMBEDDING_SCHEMA,
    IMAGE_SCHEMA,
    SilverImage,
    boxes_file,
    coverage_file,
    crop_embeddings_file,
    embeddings_file,
    images_file,
)
from lakehouse_cv.defs import silver as silver_defs
from lakehouse_cv.defs import silver_embeddings as embeddings_defs
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.sources.base import detect_materialized_splits
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.layer_builds import read_silver_manifest
from lakehouse_cv.transforms.silver_writer import write_split
from tests.fixtures import make_wider_face
from tests.lake_runs import (
    DATASETS,
    find_embedding_files,
    find_silver_files,
    materialize_assets,
    materialize_inputs,
    run_assets,
)


def test_bronze_links_instead_of_downloading(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    for name in DATASETS:
        bronze_dir = lake.paths.bronze_dir(name)
        manifest = read_manifest(
            path=bronze_dir / BRONZE_MANIFEST, model=CvBronzeManifest
        )
        assert manifest.path == str(bronze_sources[name])
        assert [path.name for path in bronze_dir.iterdir()] == [BRONZE_MANIFEST]


def test_bronze_reports_only_the_splits_on_disk(tmp_path: Path) -> None:
    bronze = make_wider_face(tmp_path)
    shutil.rmtree(str(bronze / "WIDER_val"))
    splits = detect_materialized_splits(
        source=SOURCE_BY_NAME["wider_face"], bronze_dir=bronze
    )
    assert splits == ("train",)


def test_bronze_rejects_a_link_to_an_incomplete_copy(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    """WIDER_test holds no label, and bronze needs it all the same."""
    shutil.rmtree(bronze_sources["wider_face"] / "WIDER_test")
    asset = build_bronze_asset(SOURCE_BY_NAME["wider_face"])
    result = run_assets(
        assets=[asset],
        lake=lake,
        run_config=dg.RunConfig(
            ops={
                asset.op.name: {
                    "config": {"source_dir": str(bronze_sources["wider_face"])}
                }
            }
        ),
        raise_on_error=False,
    )
    assert not result.success
    assert not (lake.paths.bronze_dir("wider_face") / "_bronze.json").exists()


def test_the_bronze_manifest_lists_every_published_file(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    manifest = read_manifest(
        path=lake.paths.bronze_dir("pp4av") / BRONZE_MANIFEST, model=CvBronzeManifest
    )
    assert manifest.published_files == list(SOURCE_BY_NAME["pp4av"].published_files)


def test_silver_normalizes_every_dataset(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(
        lake=lake, assets=[silver_defs.build_silver_asset(name) for name in DATASETS]
    )

    manifest = read_manifest(
        path=lake.paths.silver_dir("pp4av") / SILVER_MANIFEST, model=SilverManifest
    )
    pp4av = find_silver_files(lake=lake, name="pp4av")
    assert set(manifest.splits) == {"test", "fisheye"}
    assert classes_of(build_dir=pp4av, split="test") == {
        "face.n.01": 1,
        "license_plate.n.01": 1,
    }

    wider = find_silver_files(lake=lake, name="wider_face")
    assert num_rows(images_file(build_dir=wider, split="train")) == 3
    # Both boxes of a.jpg, one of them the region the annotators rejected. Only the all
    # zero line of c.jpg drops, which `test_sources_wider_face` asserts on the
    # normalizer, the only place that can still see a dropped row.
    assert num_rows(boxes_file(build_dir=wider, split="train")) == 2
    assert not read_manifest(
        path=lake.paths.silver_dir("wider_face") / SILVER_MANIFEST, model=SilverManifest
    ).commercial_use
    assert "attr_invalid" in attrs_of(build_dir=wider, split="train")
    assert "attr_is_group_of" not in attrs_of(build_dir=wider, split="train")

    # Bronze holds a cat. Silver keeps its box under its synset.
    open_images = find_silver_files(lake=lake, name="open_images")
    # Three faces: one real, plus the crowd box and the depiction, both flagged.
    assert classes_of(build_dir=open_images, split="validation") == {
        "face.n.01": 3,
        "license_plate.n.01": 1,
        "cat.n.01": 1,
    }
    assert attrs_of(build_dir=open_images, split="validation") == {
        "attr_is_group_of",
        "attr_is_depiction",
    }


def test_silver_writes_no_embedding(
    embedding_lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    """Silver means the same, whatever the environment."""
    materialize_inputs(lake=embedding_lake, sources=bronze_sources)
    materialize_assets(
        lake=embedding_lake, assets=[silver_defs.build_silver_asset("wider_face")]
    )

    names = {
        path.name
        for path in find_silver_files(lake=embedding_lake, name="wider_face").iterdir()
    }
    assert names == {"_build.json", "images", "boxes", "coverage"}


def test_the_embeddings_fail_without_a_server(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(lake=lake, assets=[silver_defs.build_silver_asset("wider_face")])

    result = run_assets(
        assets=[embeddings_defs.build_embeddings_asset("wider_face")],
        lake=lake,
        raise_on_error=False,
    )

    assert not result.success
    assert not lake.paths.embeddings_dir("wider_face").exists()


def test_the_embeddings_cover_every_image_and_every_box(
    embedding_lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=embedding_lake, sources=bronze_sources)
    materialize_assets(
        lake=embedding_lake,
        assets=[
            silver_defs.build_silver_asset("wider_face"),
            embeddings_defs.build_embeddings_asset("wider_face"),
        ],
    )

    silver = find_silver_files(lake=embedding_lake, name="wider_face")
    vectors = find_embedding_files(lake=embedding_lake, name="wider_face")
    images = pq.read_table(embeddings_file(build_dir=vectors, split="train"))
    crops = pq.read_table(crop_embeddings_file(build_dir=vectors, split="train"))
    assert images.schema == EMBEDDING_SCHEMA
    assert crops.schema == CROP_EMBEDDING_SCHEMA
    # One vector per image row and one per box row, which is the join these files are
    # for. Nothing else records that the embedding pass covered the whole split.
    assert images.num_rows == num_rows(images_file(build_dir=silver, split="train"))
    assert crops.num_rows == num_rows(boxes_file(build_dir=silver, split="train"))
    # The keys of the boxes file, so a join needs nothing else, in the order of the id.
    boxes = pq.read_table(boxes_file(build_dir=silver, split="train"))
    pairs = zip(
        boxes.column("box_id").to_pylist(),
        boxes.column("file_name").to_pylist(),
        strict=True,
    )
    assert crops.select(["box_id", "file_name"]).to_pylist() == [
        {"box_id": box_id, "file_name": file_name}
        for box_id, file_name in sorted(pairs)
    ]


def classes_of(build_dir: UPath, split: str) -> dict[str, int]:
    """Count one split's boxes per class. The manifest no longer carries the tally."""
    names = (
        pq.read_table(boxes_file(build_dir=build_dir, split=split))
        .column("class_name")
        .to_pylist()
    )
    return dict(Counter(names))


def num_rows(path: UPath) -> int:
    return pq.read_metadata(path).num_rows


def attrs_of(build_dir: UPath, split: str) -> set[str]:
    """The `attr_*` columns this split fills. The manifest no longer names them."""
    table = pq.read_table(boxes_file(build_dir=build_dir, split=split))
    return {
        name
        for name in table.column_names
        if name.startswith("attr_") and table.column(name).null_count < table.num_rows
    }


def test_a_silver_run_with_an_invalid_box_keeps_the_last_build(
    lake: CvLakeResource,
    bronze_sources: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(lake=lake, assets=[silver_defs.build_silver_asset("wider_face")])
    manifest_path = lake.paths.silver_dir("wider_face") / SILVER_MANIFEST
    before = manifest_path.read_text()
    # New rules, so a new build, and rules that reject every box.
    monkeypatch.setattr(target=silver_defs, name="SILVER_LOGIC_VERSION", value="next")
    monkeypatch.setattr(
        target=silver_defs, name="EDGE_TOLERANCE_PIXELS", value=-1_000.0
    )

    result = run_assets(
        assets=[silver_defs.build_silver_asset("wider_face")],
        lake=lake,
        raise_on_error=False,
    )

    assert not result.success
    assert manifest_path.read_text() == before
    builds = lake.paths.silver_dir("wider_face") / "builds"
    assert len(list(builds.iterdir())) == 1


def test_silver_keeps_the_current_build_and_the_one_before(
    lake: CvLakeResource,
    bronze_sources: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    for version in ("a", "b", "c"):
        monkeypatch.setattr(
            target=silver_defs, name="SILVER_LOGIC_VERSION", value=version
        )
        materialize_assets(
            lake=lake, assets=[silver_defs.build_silver_asset("wider_face")]
        )

    builds = lake.paths.silver_dir("wider_face") / "builds"
    assert len(list(builds.iterdir())) == 2
    assert find_silver_files(lake=lake, name="wider_face").exists()


def test_a_silver_run_on_the_same_inputs_writes_nothing(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    first = materialize_assets(
        lake=lake, assets=[silver_defs.build_silver_asset("wider_face")]
    )
    boxes = boxes_file(
        build_dir=find_silver_files(lake=lake, name="wider_face"), split="train"
    )
    written = boxes.stat().st_mtime_ns

    second = materialize_assets(
        lake=lake, assets=[silver_defs.build_silver_asset("wider_face")]
    )

    assert boxes.stat().st_mtime_ns == written
    versions = [
        result.get_asset_materialization_events()[0].materialization.tags
        for result in (first, second)
    ]
    assert versions[0] == versions[1]
    (materialization,) = second.get_asset_materialization_events()
    assert materialization.materialization.metadata["is_reused"].value is True


def test_silver_checks_pass(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    for name in DATASETS:
        result = run_assets(
            assets=[
                silver_defs.build_silver_asset(name),
                *silver_defs.build_silver_checks(name),
            ],
            lake=lake,
        )
        assert result.success
        evaluations = result.get_asset_check_evaluations()
        assert len(evaluations) == len(silver_defs.build_silver_checks(name))
        # The Open Images fixture labels an image that it does not publish.
        assert [item.check_name for item in evaluations if not item.passed] == (
            ["images_have_media_sizes"] if name == "open_images" else []
        )


def test_silver_reads_no_event_file_of_the_curators() -> None:
    for name in DATASETS:
        keys = silver_defs.build_silver_asset(name).dependency_keys
        assert not any(key.path[0] == "studio" for key in keys)


def test_silver_of_an_annotation_only_source_reads_the_images_of_coco(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    asset = silver_defs.build_silver_asset("lvis")
    assert dg.AssetKey(["bronze", "coco"]) in asset.dependency_keys

    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(lake=lake, assets=[asset])
    manifest = read_manifest(
        path=lake.paths.silver_dir("lvis") / SILVER_MANIFEST, model=SilverManifest
    )
    assert manifest.image_roots == {
        "train": str(bronze_sources["coco"]),
        "val": str(bronze_sources["coco"]),
    }


def test_a_new_bronze_of_coco_makes_a_new_silver_of_lvis(
    lake: CvLakeResource, bronze_sources: dict[str, Path], tmp_path: Path
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(lake=lake, assets=[silver_defs.build_silver_asset("lvis")])
    first = read_manifest(
        path=lake.paths.silver_dir("lvis") / SILVER_MANIFEST, model=SilverManifest
    )

    moved = tmp_path / "moved_coco"
    shutil.copytree(bronze_sources["coco"], moved)
    asset = build_bronze_asset(SOURCE_BY_NAME["coco"])
    run_assets(
        lake=lake,
        assets=[asset],
        run_config=dg.RunConfig(
            ops={asset.op.name: {"config": {"source_dir": str(moved)}}}
        ),
    )
    materialize_assets(lake=lake, assets=[silver_defs.build_silver_asset("lvis")])
    second = read_manifest(
        path=lake.paths.silver_dir("lvis") / SILVER_MANIFEST, model=SilverManifest
    )

    assert second.build_id != first.build_id
    assert second.image_roots["train"] == str(moved)


def test_silver_writes_parquet_a_plain_reader_can_open(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    """The layer has to be usable without our code, which is the point of Parquet."""
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(
        lake=lake, assets=[silver_defs.build_silver_asset(name) for name in DATASETS]
    )

    wider = find_silver_files(lake=lake, name="wider_face")
    boxes = pq.read_table(boxes_file(build_dir=wider, split="train"))
    assert boxes.schema == BOX_SCHEMA
    assert boxes.column("attr_invalid").to_pylist() == [False, True]
    # Exact floats, not the integers LightlyStudio stores.
    assert boxes.column("w").to_pylist() == [30.0, 5.0]

    images = pq.read_table(images_file(build_dir=wider, split="train"))
    assert images.schema == IMAGE_SCHEMA
    # b.jpg carries no box and still has a row, so a negative is not lost.
    assert images.column("file_name").to_pylist() == [
        "0--Parade/a.jpg",
        "1--Handshaking/b.jpg",
        "2--Demonstration/c.jpg",
    ]


def test_silver_writes_the_claims_of_each_publisher(
    lake: CvLakeResource, bronze_sources: dict[str, Path]
) -> None:
    materialize_inputs(lake=lake, sources=bronze_sources)
    materialize_assets(
        lake=lake, assets=[silver_defs.build_silver_asset(name) for name in DATASETS]
    )

    for name in DATASETS:
        manifest = read_silver_manifest(paths=lake.paths, name=name)
        build = find_silver_files(lake=lake, name=name)
        for split in manifest.splits:
            assert pq.read_schema(coverage_file(build_dir=build, split=split)) == (
                COVERAGE_SCHEMA
            )
    assert _read_claims(lake=lake, name="lvis") == [
        ("train", "train2017/000000000001.jpg", "license_plate.n.01", "exhaustive"),
        ("train", "train2017/000000000001.jpg", "person.n.01", "partial"),
        ("val", "train2017/000000000002.jpg", "license_plate.n.01", "absent"),
    ]
    # The face of aaa is verified, but a group box covers some faces.
    assert _read_claims(lake=lake, name="open_images") == [
        ("train", "train_d/d1e.jpg", "face.n.01", "exhaustive"),
        ("validation", "aaa.jpg", "face.n.01", "partial"),
        ("validation", "aaa.jpg", "license_plate.n.01", "exhaustive"),
        ("validation", "aaa.jpg", "man.n.01", "absent"),
    ]
    assert _read_claims(lake=lake, name="coco") == [
        ("train", "000000000001.jpg", "person.n.01", "partial"),
    ]
    assert _read_claims(lake=lake, name="wider_face") == []


def _read_claims(lake: CvLakeResource, name: str) -> list[tuple[str, ...]]:
    files = find_silver_files(lake=lake, name=name) / "coverage" / "*.parquet"
    with duckdb.connect() as connection:
        return connection.execute(
            f"select split, file_name, class_name, status from read_parquet('{files}') "
            "order by all"
        ).fetchall()


def test_the_coverage_check_names_each_bad_claim(tmp_path: Path) -> None:
    build_dir = UPath(tmp_path)
    write_split(
        build_dir=build_dir,
        dataset="d",
        split="train",
        images=[SilverImage(file_name="a.jpg", width=10, height=10)],
    )
    key = {"dataset": "d", "split": "train"}
    pq.write_table(
        table=pa.Table.from_pylist(
            mapping=[
                {
                    **key,
                    "file_name": "a.jpg",
                    "class_name": "face.n.01",
                    "status": "partial",
                },
                {
                    **key,
                    "file_name": "a.jpg",
                    "class_name": "cat.n.01",
                    "status": "absent",
                },
                {
                    **key,
                    "file_name": "a.jpg",
                    "class_name": "cat.n.01",
                    "status": "partial",
                },
                {
                    **key,
                    "file_name": "a.jpg",
                    "class_name": "dog.n.01",
                    "status": "absent",
                },
                {
                    **key,
                    "file_name": "a.jpg",
                    "class_name": "face.n.02",
                    "status": "seen",
                },
                {
                    **key,
                    "file_name": "b.jpg",
                    "class_name": "face.n.01",
                    "status": "absent",
                },
            ],
            schema=COVERAGE_SCHEMA,
        ),
        where=coverage_file(build_dir=build_dir, split="train"),
    )

    problems = silver_defs.find_coverage_problems(
        store=LakeStore(root=str(tmp_path), storage_options={}),
        build_dir=build_dir,
        splits=["train"],
        class_names={"face.n.01", "face.n.02", "cat.n.01"},
    )

    assert sorted(problems) == [
        "train:a.jpg: repeated claim on cat.n.01",
        "train:a.jpg: repeated claim on cat.n.01",
        "train:a.jpg: unknown class dog.n.01",
        "train:a.jpg: unknown status seen",
        "train:b.jpg: no image row",
    ]
