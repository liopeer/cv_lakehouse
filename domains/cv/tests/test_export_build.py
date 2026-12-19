#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Build exports on a lake of two gold groups. No Dagster runs."""

from __future__ import annotations

import json
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pytest

from lakehouse_core.lake_files import remove_tree
from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.export_files import export_split_file
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.contract.manifests import EXPORT_MANIFEST
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms import export_build
from lakehouse_cv.transforms.export_build import (
    ExportBuild,
    ExportInputs,
    build_export,
)
from lakehouse_cv.transforms.export_gold import GroupGold
from lakehouse_cv.transforms.export_sampling import TooFewImagesError
from tests.export_lake import (
    COCO,
    OPEN_IMAGES,
    SMALL_PERSON_HEAD,
    move_box,
    write_export_lake,
    write_gold_group,
    write_spec,
)

BUILT_AT = datetime(2026, 12, 19, tzinfo=UTC)
HEAD = 1
PERSON = 2
NAME_BY_KEY = {image.image_key: image.name for image in (*OPEN_IMAGES, *COCO)}


@pytest.fixture
def store(tmp_path: Path) -> LakeStore:
    return LakeStore(root=str(tmp_path / "lake"), storage_options={})


@pytest.fixture
def inputs(store: LakeStore) -> ExportInputs:
    return write_export_lake(root=store.root)


def _build(
    *, store: LakeStore, inputs: ExportInputs, spec: ExportSpec = SMALL_PERSON_HEAD
) -> ExportBuild:
    if spec is not SMALL_PERSON_HEAD:
        inputs = ExportInputs(
            spec_build_id=write_spec(paths=CvLakePaths(store.root), spec=spec),
            classes_build_id=inputs.classes_build_id,
            trust_build_id=inputs.trust_build_id,
            gold_build_ids=inputs.gold_build_ids,
        )
    return build_export(
        store=store,
        paths=CvLakePaths(store.root),
        spec=spec,
        inputs=inputs,
        code_version="test",
        built_at=BUILT_AT,
    )


def _read_split(
    *, store: LakeStore, build: ExportBuild, split: SplitRole
) -> dict[str, Any]:
    path = export_split_file(
        export_dir=CvLakePaths(store.root).export_build_dir(
            spec=build.manifest.spec_name, build_id=build.manifest.build_id
        ),
        split=split,
    )
    return json.loads(path.read_bytes())


def _images_by_name(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {NAME_BY_KEY[image["image_key"]]: image for image in document["images"]}


def _box_ids_by_name(document: dict[str, Any]) -> dict[str, list[str]]:
    names = {
        image["id"]: NAME_BY_KEY[image["image_key"]] for image in document["images"]
    }
    found: dict[str, list[str]] = {}
    for annotation in document["annotations"]:
        found.setdefault(names[annotation["image_id"]], []).append(annotation["box_id"])
    return found


def _spec(splits: dict[str, Any], **changes: Any) -> ExportSpec:
    return SMALL_PERSON_HEAD.model_copy(
        update={"splits": SMALL_PERSON_HEAD.splits.model_validate(splits), **changes}
    )


def test_a_build_writes_one_coco_file_per_split(
    store: LakeStore, inputs: ExportInputs
) -> None:
    build = _build(store=store, inputs=inputs)

    manifest = build.manifest
    assert not build.is_reused
    assert manifest.targets == ["head", "person"]
    assert {split: counts.images for split, counts in manifest.splits.items()} == {
        SplitRole.TEST: 2,
        SplitRole.VAL: 2,
        SplitRole.TRAIN: 6,
    }
    assert manifest.splits[SplitRole.TRAIN].images_by_group == {
        "coco": 2,
        "open_images": 4,
    }
    test = _read_split(store=store, build=build, split=SplitRole.TEST)
    assert test["categories"] == [
        {"id": HEAD, "name": "head", "synsets": ["head.n.01"]},
        {"id": PERSON, "name": "person", "synsets": ["person.n.01"]},
    ]
    assert test["info"]["fingerprint"] == manifest.fingerprint
    keys = [
        image["image_key"]
        for split in SplitRole
        for image in _read_split(store=store, build=build, split=split)["images"]
    ]
    assert len(keys) == len(set(keys))


def test_a_second_build_reuses_the_build_and_a_rebuild_gives_the_same_bytes(
    store: LakeStore, inputs: ExportInputs
) -> None:
    first = _build(store=store, inputs=inputs)
    paths = CvLakePaths(store.root)
    export_dir = paths.export_build_dir(
        spec="person_head", build_id=first.manifest.build_id
    )
    before = {
        split: export_split_file(export_dir=export_dir, split=split).read_bytes()
        for split in SplitRole
    }

    second = _build(store=store, inputs=inputs)
    remove_tree(paths.exports_dir("person_head"))
    third = _build(store=store, inputs=inputs)

    assert second.is_reused
    assert second.manifest == first.manifest
    assert not third.is_reused
    assert third.manifest.build_id == first.manifest.build_id
    assert third.manifest.fingerprint == first.manifest.fingerprint
    assert {
        split: export_split_file(export_dir=export_dir, split=split).read_bytes()
        for split in SplitRole
    } == before
    assert (paths.exports_dir("person_head") / EXPORT_MANIFEST).exists()


def test_strict_splits_take_only_covered_images(
    store: LakeStore, inputs: ExportInputs
) -> None:
    build = _build(store=store, inputs=inputs)

    test = _images_by_name(_read_split(store=store, build=build, split=SplitRole.TEST))
    val = _images_by_name(_read_split(store=store, build=build, split=SplitRole.VAL))
    # Images 3 and 7 have no head claim, so a strict split leaves them out.
    assert set(test) <= {"oi00", "oi01", "oi02"}
    assert set(val) <= {"oi04", "oi05", "oi06"}
    for images in (test, val):
        for name, image in images.items():
            # Images 2 and 6 hold no head, as verified: the head is negative there.
            expected = [HEAD] if name in ("oi02", "oi06") else []
            assert image["neg_category_ids"] == expected
            assert image["not_exhaustive_category_ids"] == []


def test_a_strict_split_drops_the_contested_boxes(
    store: LakeStore, inputs: ExportInputs
) -> None:
    spec = _spec(
        {
            "test": {
                "coverage": "strict",
                "sources": [{"group": "open_images", "images": 3, "roles": ["test"]}],
            }
        }
    )

    build = _build(store=store, inputs=inputs, spec=spec)

    document = _read_split(store=store, build=build, split=SplitRole.TEST)
    assert _box_ids_by_name(document)["oi01"] == ["oi01-h", "oi01-p"]
    assert build.manifest.splits[SplitRole.TEST].dropped_contested == 1


def test_a_lenient_split_counts_every_target_as_covered(
    store: LakeStore, inputs: ExportInputs
) -> None:
    spec = _spec(
        {
            "train": {
                "coverage": "lenient",
                "sources": [{"group": "open_images", "images": "all"}],
            }
        }
    )

    build = _build(store=store, inputs=inputs, spec=spec)

    document = _read_split(store=store, build=build, split=SplitRole.TRAIN)
    images = _images_by_name(document)
    assert len(images) == 16
    assert images["oi03"]["neg_category_ids"] == []
    assert images["oi02"]["neg_category_ids"] == [HEAD]
    assert all(not image["not_exhaustive_category_ids"] for image in images.values())
    boxes = _box_ids_by_name(document)
    assert "oi01-q" in boxes["oi01"]
    assert boxes["oi10"] == ["oi10-h", "oi10-p"]
    assert boxes["oi12"] == ["oi12-h", "oi12-p"]
    counts = build.manifest.splits[SplitRole.TRAIN]
    assert counts.contested_kept == 1
    assert counts.dropped_too_coarse == 1
    assert counts.dropped_small == 1
    assert counts.images_by_role == {"test": 4, "train": 8, "val": 4}
    # Every head status comes from a claim on human_head.n.01.
    assert counts.lifted_targets == 14
    assert counts.boxes_by_target == {"head": 14, "person": 17}


def test_a_mask_split_leaves_an_unknown_target_in_neither_list(
    store: LakeStore, inputs: ExportInputs
) -> None:
    spec = _spec(
        {
            "train": {
                "coverage": "mask",
                "sources": [{"group": "coco", "images": "all"}],
            }
        }
    )

    build = _build(store=store, inputs=inputs, spec=spec)

    document = _read_split(store=store, build=build, split=SplitRole.TRAIN)
    images = _images_by_name(document)
    # Image 5 holds no box, so a source with classes leaves it out.
    assert sorted(images) == ["co0", "co1", "co2", "co3", "co4", "co6", "co7"]
    assert all(
        image["neg_category_ids"] == [] and image["not_exhaustive_category_ids"] == []
        for image in images.values()
    )
    counts = build.manifest.splits[SplitRole.TRAIN]
    assert counts.unknown_targets == 7
    # LVIS and COCO box the person of image 0. LVIS is more trusted, so its box stays.
    assert _box_ids_by_name(document)["co0"] == ["co0-m"]
    assert counts.joined_boxes == 1
    annotation = next(
        item for item in document["annotations"] if item["box_id"] == "co0-m"
    )
    assert [member["box_id"] for member in annotation["members"]] == [
        "co0-m",
        "co0-p",
    ]


def test_the_commercial_filter_leaves_out_an_image_without_commercial_use(
    store: LakeStore, inputs: ExportInputs
) -> None:
    spec = _spec(
        {
            "train": {
                "coverage": "lenient",
                "sources": [{"group": "open_images", "images": "all"}],
            }
        },
        filters=SMALL_PERSON_HEAD.filters.model_copy(update={"commercial_use": True}),
    )

    build = _build(store=store, inputs=inputs, spec=spec)

    images = _images_by_name(
        _read_split(store=store, build=build, split=SplitRole.TRAIN)
    )
    assert len(images) == 15
    assert "oi09" not in images


def test_each_file_name_is_relative_to_the_lake_root(
    store: LakeStore, inputs: ExportInputs
) -> None:
    build = _build(store=store, inputs=inputs)

    for split in SplitRole:
        document = _read_split(store=store, build=build, split=split)
        lake_root = document["info"]["lake_root"]
        assert lake_root == build.manifest.lake_root
        for image in document["images"]:
            assert not Path(image["file_name"]).is_absolute()
            assert (Path(lake_root) / image["file_name"]).exists()
            assert image["coco_url"] == f"{lake_root}/{image['file_name']}"
            assert [image["id"] for image in document["images"]] == list(
                range(1, len(document["images"]) + 1)
            )


def test_too_few_eligible_images_fail_and_name_the_count(
    store: LakeStore, inputs: ExportInputs
) -> None:
    spec = _spec(
        {
            "test": {
                "coverage": "strict",
                "sources": [{"group": "open_images", "images": 4, "roles": ["test"]}],
            }
        }
    )

    with pytest.raises(TooFewImagesError, match="asks 4 images .* and 3 are eligible"):
        _build(store=store, inputs=inputs, spec=spec)


def test_the_prefilters_leave_the_export_unchanged(
    store: LakeStore, inputs: ExportInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = SMALL_PERSON_HEAD.model_copy(
        update={
            "filters": SMALL_PERSON_HEAD.filters.model_copy(
                update={"commercial_use": True}
            )
        }
    )
    filtered = _build(store=store, inputs=inputs, spec=spec)
    read_filtered = export_build.read_group_gold

    def read_every_image(
        *,
        connection: duckdb.DuckDBPyConnection,
        paths: CvLakePaths,
        group: str,
        build_id: str,
        relevant_classes: Collection[str],
        targeted_classes: Collection[str],
        commercial_only: bool,
        boxed_only: bool,
    ) -> GroupGold:
        return read_filtered(
            connection=connection,
            paths=paths,
            group=group,
            build_id=build_id,
            relevant_classes=relevant_classes,
            targeted_classes=targeted_classes,
            commercial_only=False,
            boxed_only=False,
        )

    monkeypatch.setattr(export_build, "read_group_gold", read_every_image)
    remove_tree(CvLakePaths(store.root).exports_dir("person_head"))
    unfiltered = _build(store=store, inputs=inputs, spec=spec)

    assert not unfiltered.is_reused
    assert unfiltered.manifest.fingerprint == filtered.manifest.fingerprint
    assert unfiltered.manifest.splits == filtered.manifest.splits


def test_a_build_reads_the_given_gold_build_and_not_the_current_one(
    store: LakeStore, inputs: ExportInputs
) -> None:
    first = _build(store=store, inputs=inputs)
    paths = CvLakePaths(store.root)
    moved = write_gold_group(
        paths=paths,
        group="open_images",
        images=[
            move_box(image=image, box_id=f"{image.name}-p", x=12.0)
            for image in OPEN_IMAGES
        ],
        build_id="open_images2",
    )
    remove_tree(paths.exports_dir("person_head"))

    again = _build(store=store, inputs=inputs)
    newer = _build(
        store=store,
        inputs=ExportInputs(
            spec_build_id=inputs.spec_build_id,
            classes_build_id=inputs.classes_build_id,
            trust_build_id=inputs.trust_build_id,
            gold_build_ids={**inputs.gold_build_ids, "open_images": moved},
        ),
    )

    assert again.manifest.fingerprint == first.manifest.fingerprint
    assert newer.manifest.fingerprint != first.manifest.fingerprint
    assert newer.manifest.gold_build_ids["open_images"] == moved
