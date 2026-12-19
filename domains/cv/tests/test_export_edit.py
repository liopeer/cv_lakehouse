#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Follow an edit in an export dataset through gold, the export and the API.

A curator of the export `person_head` sees a `human_head.n.01` box of LVIS as `head`.
An edit of it takes the root synset `head.n.01`. Gold keeps the finer class, as ADR
0028 rule 28 says, and takes the geometry of the curator. See ADR 0029.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.export_files import export_split_file
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.contract.gold_tables import gold_group_table_file
from lakehouse_cv.contract.manifests import EventMarker
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.gold_api.app import create_app
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.sources.source_registry import SPEC_BY_NAME
from lakehouse_cv.transforms.export_build import (
    ExportBuild,
    ExportInputs,
    build_export,
)
from lakehouse_cv.transforms.gold_merge_build import GoldGroupBuild, build_gold_group
from tests.export_lake import write_spec
from tests.gold_group_lake import (
    GROUP_SETS,
    CuratedRows,
    GroupImage,
    SilverCopy,
    derive_fixture_key,
    write_curated,
    write_group_lake,
)
from tests.gold_merge_fixture import make_box

BUILT_AT = datetime(2026, 12, 19, tzinfo=UTC)
HEAD = "head.n.01"
HUMAN_HEAD = "human_head.n.01"
FACE = "face.n.01"
# The last event of the export dataset that silver/curated folded.
HELD = EventMarker(chain_id="chain", log_sequence=12)

SPEC = ExportSpec.model_validate(
    {
        "name": "person_head",
        "seed": 1,
        "classes": {"person": ["person.n.01"], "head": [HEAD]},
        "splits": {
            "train": {
                "coverage": "lenient",
                "sources": [{"group": "coco", "images": "all"}],
            }
        },
        "studio": True,
    }
)


def _image(*, name: str, class_name: str, curated: CuratedRows) -> GroupImage:
    """An image of LVIS alone, with one box at x 100, and the rows of a curator."""
    return GroupImage(
        name=name,
        copies=(
            SilverCopy(
                dataset="lvis",
                split="train",
                file_name=f"img_{name}.jpg",
                boxes=(
                    make_box(dataset="lvis", box_id=f"{name}-l", class_name=class_name),
                ),
            ),
        ),
        curated=curated,
    )


IMAGES = (
    # The curator moved the head of the export to x 150. The edit takes `head.n.01`.
    _image(
        name="coarse",
        class_name=HUMAN_HEAD,
        curated=CuratedRows(
            boxes=(
                make_box(
                    dataset="curated",
                    box_id="coarse-k",
                    class_name=HEAD,
                    x=150,
                    supersedes=("coarse-l",),
                ),
            )
        ),
    ),
    # A curated class that is no is_a ancestor of the superseded class stays.
    _image(
        name="other",
        class_name=HEAD,
        curated=CuratedRows(
            boxes=(
                make_box(
                    dataset="curated",
                    box_id="other-k",
                    class_name=FACE,
                    supersedes=("other-l",),
                ),
            )
        ),
    ),
)


@pytest.fixture
def store(tmp_path: Path) -> LakeStore:
    return LakeStore(root=str(tmp_path / "lake"), storage_options={})


@pytest.fixture
def gold(store: LakeStore) -> GoldGroupBuild:
    paths = CvLakePaths(store.root)
    inputs = write_group_lake(store=store, images=IMAGES)
    write_curated(
        paths=paths,
        images=IMAGES,
        build_id=inputs.curated_build_id or "curated1",
        last_events={"coco": HELD, "person_head_EXPORT": HELD},
    )
    return build_gold_group(
        store=store,
        paths=paths,
        group="coco",
        specs=[SPEC_BY_NAME[name] for name in GROUP_SETS],
        inputs=inputs,
        code_version="test",
        built_at=BUILT_AT,
    )


@pytest.fixture
def export(store: LakeStore, gold: GoldGroupBuild) -> ExportBuild:
    paths = CvLakePaths(store.root)
    return build_export(
        store=store,
        paths=paths,
        spec=SPEC,
        inputs=ExportInputs(
            spec_build_id=write_spec(paths=paths, spec=SPEC),
            classes_build_id=gold.manifest.classes_build_id,
            trust_build_id=gold.manifest.trust_build_id,
            gold_build_ids={"coco": gold.manifest.build_id},
        ),
        code_version="test",
        built_at=BUILT_AT,
    )


def _read_gold_boxes(store: LakeStore, gold: GoldGroupBuild) -> dict[str, list[dict]]:
    path = gold_group_table_file(
        build_dir=CvLakePaths(store.root).gold_group_build_dir(
            group="coco", build_id=gold.manifest.build_id
        ),
        table="boxes",
    )
    boxes: dict[str, list[dict]] = {}
    for row in pq.read_table(str(path)).to_pylist():
        boxes.setdefault(row["image_key"], []).append(row)
    return boxes


def test_a_coarse_export_edit_keeps_the_fine_gold_class(
    store: LakeStore, gold: GoldGroupBuild
) -> None:
    (box,) = _read_gold_boxes(store, gold)[derive_fixture_key("coarse")]

    assert (box["box_id"], box["class_name"], box["x"]) == (
        "coarse-k",
        HUMAN_HEAD,
        150.0,
    )
    assert {(m["dataset"], m["box_id"]) for m in box["members"]} >= {
        ("curated", "coarse-k")
    }


def test_a_curated_class_beside_the_superseded_class_stays(
    store: LakeStore, gold: GoldGroupBuild
) -> None:
    (box,) = _read_gold_boxes(store, gold)[derive_fixture_key("other")]

    assert (box["box_id"], box["class_name"]) == ("other-k", FACE)


def test_the_export_shows_the_head_with_the_geometry_of_the_curator(
    store: LakeStore, export: ExportBuild
) -> None:
    paths = CvLakePaths(store.root)
    document = json.loads(
        export_split_file(
            export_dir=paths.export_build_dir(
                spec="person_head", build_id=export.manifest.build_id
            ),
            split=SplitRole.TRAIN,
        ).read_bytes()
    )
    image_ids = {image["image_key"]: image["id"] for image in document["images"]}
    # A face is no target, so the image of the face edit has no box to take.
    assert set(image_ids) == {derive_fixture_key("coarse")}
    (annotation,) = document["annotations"]
    assert annotation["category_id"] == SPEC.category_id("head")
    assert annotation["bbox"][0] == 150.0
    assert (annotation["box_id"], annotation["class_name"]) == ("coarse-k", HUMAN_HEAD)


def test_the_export_holds_the_last_event_of_its_dataset(export: ExportBuild) -> None:
    assert export.manifest.last_event == HELD


def test_the_api_serves_the_edited_head_for_the_next_sync(
    store: LakeStore, export: ExportBuild, tmp_path: Path
) -> None:
    client = TestClient(create_app(store, silver_cache_dir=tmp_path / "cache"))

    (served,) = client.get("/v1/meta").json()["exports"]
    (box,) = client.get("/v1/exports/person_head/boxes").json()["rows"]

    assert served["last_event"] == HELD.model_dump()
    assert (box["box_id"], box["class_name"], box["gold_class_name"], box["x"]) == (
        "coarse-k",
        "head",
        HUMAN_HEAD,
        150.0,
    )
    # The next edit of this box supersedes the curated box and the LVIS box.
    assert {member["box_id"] for member in box["members"]} >= {"coarse-k"}
