#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Build gold/coco from a lake written file by file."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.gold_tables import (
    GOLD_WORK_QUEUE_SCHEMA,
    GROUP_BOX_SCHEMA,
    GROUP_COVERAGE_SCHEMA,
    GROUP_FINDING_SCHEMA,
    GROUP_IMAGE_SCHEMA,
    gold_group_table_file,
)
from lakehouse_cv.contract.merge_vocabulary import BoxResolution, FindingCheck
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.sources.source_registry import SPEC_BY_NAME
from lakehouse_cv.transforms.gold_merge_build import (
    GoldGroupBuild,
    GoldGroupInputs,
    ImageCoverage,
    build_gold_group,
    derive_gold_group_build_id,
)
from lakehouse_cv.transforms.uplift_embedding_check import CropKey
from tests.gold_group_lake import (
    FIXTURE_NAMES,
    GROUP_SETS,
    CuratedRows,
    GroupImage,
    SilverCopy,
    derive_fixture_key,
    write_class_embeddings,
    write_crop_embeddings,
    write_curated,
    write_group_lake,
)
from tests.gold_merge_fixture import GOLD_MERGE_IMAGES, make_box

BUILT_AT = datetime(2026, 12, 19, tzinfo=UTC)
PERSON = "person.n.01"
SPECS = [SPEC_BY_NAME[name] for name in GROUP_SETS]


@pytest.fixture
def store(tmp_path: Path) -> LakeStore:
    return LakeStore(root=str(tmp_path / "lake"), storage_options={})


def _build(store: LakeStore, inputs: GoldGroupInputs) -> GoldGroupBuild:
    return build_gold_group(
        store=store,
        paths=CvLakePaths(store.root),
        group="coco",
        specs=SPECS,
        inputs=inputs,
        code_version="test",
        built_at=BUILT_AT,
    )


def _read(store: LakeStore, build: GoldGroupBuild, table: str) -> list[dict]:
    path = gold_group_table_file(
        build_dir=CvLakePaths(store.root).gold_group_build_dir(
            group="coco", build_id=build.manifest.build_id
        ),
        table=table,
    )
    return pq.read_table(str(path)).to_pylist()


def test_gold_merges_every_fixture_image_as_the_matcher_does(
    store: LakeStore,
) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    boxes = {
        (row["image_key"], row["box_id"]): row
        for row in _read(store=store, build=build, table="boxes")
    }
    for image in GOLD_MERGE_IMAGES:
        if image.image_key not in FIXTURE_NAMES:
            continue
        key = derive_fixture_key(image.image_key)
        found = {box_id: row for (k, box_id), row in boxes.items() if k == key}
        assert set(found) == {box.box_id for box in image.expected}, image.case
        for expected in image.expected:
            row = found[expected.box_id]
            assert row["class_name"] == expected.class_name, image.case
            assert row["resolution"] == expected.resolution.value, image.case
            assert tuple(m["box_id"] for m in row["members"]) == expected.member_ids
            assert row["contested"] == expected.contested, image.case


def test_gold_writes_its_schema_sorted(store: LakeStore) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))
    build_dir = CvLakePaths(store.root).gold_group_build_dir(
        group="coco", build_id=build.manifest.build_id
    )
    for table, schema in (
        ("images", GROUP_IMAGE_SCHEMA),
        ("boxes", GROUP_BOX_SCHEMA),
        ("coverage", GROUP_COVERAGE_SCHEMA),
        ("findings", GROUP_FINDING_SCHEMA),
        ("work_queue", GOLD_WORK_QUEUE_SCHEMA),
    ):
        path = gold_group_table_file(build_dir=build_dir, table=table)
        assert pq.read_schema(str(path)) == schema
    images = [row["image_key"] for row in _read(store, build, "images")]
    assert images == sorted(images)
    boxes = [(row["image_key"], row["box_id"]) for row in _read(store, build, "boxes")]
    assert boxes == sorted(boxes)


def test_an_image_of_one_set_passes_through(store: LakeStore) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    [row] = [
        row
        for row in _read(store=store, build=build, table="boxes")
        if row["box_id"] == "s-c"
    ]
    assert row["resolution"] == BoxResolution.SINGLE.value
    assert row["members"] == [{"dataset": "coco", "box_id": "s-c", "iou": 1.0}]
    assert row["image_key"] == derive_fixture_key("single")
    assert row["commercial_use"] is False
    assert build.counts is not None
    assert build.counts.num_merged_images == len(FIXTURE_NAMES) + 3


def test_an_image_row_names_its_file_and_every_silver_copy(store: LakeStore) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    images = {row["image_key"]: row for row in _read(store, build, "images")}
    first = images[derive_fixture_key("01")]
    assert first["group"] == "coco"
    assert first["image_source"] == "coco"
    assert first["file_name"] == "train2017/img_01.jpg"
    assert first["image_path"] == "bronze/coco/train2017/img_01.jpg"
    assert [source["dataset"] for source in first["source_roles"]] == list(GROUP_SETS)
    # The same bytes in train and val take the stricter role and one set of boxes.
    duplicate = images[derive_fixture_key("duplicate")]
    assert duplicate["role"] == "val"
    assert len(duplicate["source_roles"]) == 2
    box_ids = {row["box_id"] for row in _read(store, build, "boxes")}
    assert "d-b" in box_ids
    assert "d-a" not in box_ids


def test_gold_reports_the_findings_of_the_merge(store: LakeStore) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    findings = {
        (row["check"], row["image_key"], row["box_id"])
        for row in _read(store=store, build=build, table="findings")
    }
    assert (
        FindingCheck.CONTESTED.value,
        derive_fixture_key("04"),
        "04-c",
    ) in findings
    assert (
        FindingCheck.CLASS_CONFLICT.value,
        derive_fixture_key("07"),
        "07-c",
    ) in findings
    assert (
        FindingCheck.ABSENT_WITH_BOX.value,
        derive_fixture_key("absent"),
        "a-c",
    ) in findings
    assert (
        FindingCheck.PART_OUTSIDE_PARENT.value,
        derive_fixture_key("parts"),
        "p-face",
    ) in findings
    assert (
        FindingCheck.PARENT_WITHOUT_PART.value,
        derive_fixture_key("parts"),
        "p-head",
    ) in findings
    assert (
        FindingCheck.SIZE_MISMATCH.value,
        derive_fixture_key("resized"),
        None,
    ) in findings
    assert (
        FindingCheck.DUPLICATE_FILE.value,
        derive_fixture_key("duplicate"),
        None,
    ) in findings


def test_the_work_queue_names_the_classes_that_a_curator_boxes(
    store: LakeStore,
) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    queue = {
        row["image_key"]: row
        for row in _read(store=store, build=build, table="work_queue")
    }
    parts = queue[derive_fixture_key("parts")]
    assert parts["checks"] == [
        FindingCheck.PARENT_WITHOUT_PART.value,
        FindingCheck.PART_OUTSIDE_PARENT.value,
    ]
    assert parts["box_ids"] == ["p-face", "p-head"]
    # The face wants a head around it, and the head wants a face inside it.
    assert parts["wanted_classes"] == ["face.n.01", "head.n.01"]
    contested = queue[derive_fixture_key("04")]
    assert FindingCheck.CONTESTED.value in contested["checks"]
    assert "person.n.01" in contested["wanted_classes"]
    resized = queue[derive_fixture_key("resized")]
    assert resized["wanted_classes"] == []


def test_the_work_queue_puts_val_first_and_more_findings_first(
    store: LakeStore,
) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    queue = _read(store=store, build=build, table="work_queue")
    findings = _read(store=store, build=build, table="findings")
    assert [row["priority"] for row in queue] == list(range(1, len(queue) + 1))
    assert {row["image_key"] for row in queue} == {row["image_key"] for row in findings}
    assert sum(row["finding_count"] for row in queue) == len(findings)
    order = [
        (row["role"] != "val", -row["finding_count"], row["image_key"]) for row in queue
    ]
    assert order == sorted(order)
    assert queue[0]["image_key"] == derive_fixture_key("duplicate")
    assert build.counts is not None
    assert build.counts.num_queued_images == len(queue)


def test_gold_coverage_is_the_union_of_the_claims_and_the_rules(
    store: LakeStore,
) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    coverage = {
        (row["image_key"], row["class_name"]): row["status"]
        for row in _read(store=store, build=build, table="coverage")
    }
    # The rule of coco covers person, and a partial rule writes no row.
    assert coverage[(derive_fixture_key("01"), "person.n.01")] == "exhaustive"
    assert (derive_fixture_key("10"), "person.n.01") in coverage
    assert (derive_fixture_key("parts"), "head.n.01") not in coverage
    assert coverage[(derive_fixture_key("parts"), "face.n.01")] == "exhaustive"
    # A coco baby disproves the absent person of LVIS. The rule of coco stays.
    assert coverage[(derive_fixture_key("absent"), "person.n.01")] == "exhaustive"
    # No other set claims baby there, so the disproved claim leaves it partial.
    assert coverage[(derive_fixture_key("disproved"), "baby.n.01")] == "partial"


def test_a_second_build_on_the_same_inputs_is_reused(store: LakeStore) -> None:
    inputs = write_group_lake(store=store)
    first = _build(store=store, inputs=inputs)

    second = _build(store=store, inputs=inputs)

    assert second.counts is None
    assert second.manifest == first.manifest


def test_a_silver_image_without_a_file_fails(store: LakeStore) -> None:
    inputs = write_group_lake(
        store=store,
        images=(
            GroupImage(
                name="lost",
                copies=(
                    SilverCopy(dataset="coco", split="train", file_name="lost.jpg"),
                ),
            ),
        ),
    )
    # The media build names the file, so drop it from the silver name.
    paths = CvLakePaths(store.root)
    files = paths.media_dir("image_files") / "coco" / "builds" / "files1"
    table = pq.read_table(str(files / "image_files.parquet"))
    pq.write_table(table.slice(length=0), str(files / "image_files.parquet"))

    with pytest.raises(expected_exception=ValueError, match="1 silver images"):
        _build(store=store, inputs=inputs)


def test_the_same_bytes_in_two_image_sources_are_one_image(store: LakeStore) -> None:
    sets = ("open_images", "textocr")
    shared = GroupImage(
        name="shared",
        copies=(
            SilverCopy(
                dataset="open_images",
                split="validation",
                file_name="shared.jpg",
                boxes=(
                    make_box(
                        dataset="open_images", box_id="o-1", class_name="car.n.01"
                    ),
                ),
            ),
            SilverCopy(
                dataset="textocr",
                split="train",
                file_name="shared.jpg",
                boxes=(
                    make_box(dataset="textocr", box_id="t-1", class_name="truck.n.01"),
                ),
            ),
        ),
    )
    words = GroupImage(
        name="words",
        copies=(SilverCopy(dataset="textocr", split="val", file_name="words.jpg"),),
    )
    inputs = write_group_lake(store=store, images=(shared, words), sets=sets)

    build = build_gold_group(
        store=store,
        paths=CvLakePaths(store.root),
        group="open_images",
        specs=[SPEC_BY_NAME[name] for name in sets],
        inputs=inputs,
        code_version="test",
        built_at=BUILT_AT,
    )

    build_dir = CvLakePaths(store.root).gold_group_build_dir(
        group="open_images", build_id=build.manifest.build_id
    )
    images = {
        row["image_key"]: row
        for row in pq.read_table(
            str(gold_group_table_file(build_dir=build_dir, table="images"))
        ).to_pylist()
    }
    assert set(images) == {derive_fixture_key("shared"), derive_fixture_key("words")}
    both = images[derive_fixture_key("shared")]
    assert both["image_source"] == "open_images"
    assert both["file_name"] == "validation/shared.jpg"
    assert both["license"] == SPEC_BY_NAME["open_images"].license
    assert both["role"] == "val"
    assert [(r["dataset"], r["split"]) for r in both["source_roles"]] == [
        ("open_images", "validation"),
        ("textocr", "train"),
    ]
    alone = images[derive_fixture_key("words")]
    assert alone["image_source"] == "textocr"
    assert alone["file_name"] == "train_val_images/train_images/words.jpg"
    assert alone["license"] == SPEC_BY_NAME["textocr"].license
    assert build.counts is not None
    assert build.counts.num_merged_images == 1
    assert build.counts.findings == {FindingCheck.CLASS_CONFLICT.value: 1}


def test_a_group_without_the_silver_of_its_image_source_fails(
    store: LakeStore,
) -> None:
    inputs = write_group_lake(store=store)

    with pytest.raises(expected_exception=ValueError, match=r"\['coco'\]"):
        build_gold_group(
            store=store,
            paths=CvLakePaths(store.root),
            group="coco",
            specs=[SPEC_BY_NAME["lvis"]],
            inputs=inputs,
            code_version="test",
            built_at=BUILT_AT,
        )


def test_the_coverage_of_an_image_knows_only_the_sets_that_hold_it() -> None:
    coverage = ImageCoverage(
        held_sets=frozenset({"coco", "lvis"}),
        claims={("lvis", "person.n.01"): CoverageStatus.ABSENT},
        rules={
            ("lvis", "person.n.01"): CoverageStatus.PARTIAL,
            ("coco", "person.n.01"): CoverageStatus.EXHAUSTIVE,
            ("coco_wholebody", "person.n.01"): CoverageStatus.EXHAUSTIVE,
        },
    )

    assert coverage.find_status(dataset="lvis", class_name="person.n.01") == "absent"
    assert coverage.find_status(dataset="coco", class_name="person.n.01") == (
        "exhaustive"
    )
    assert coverage.find_status(dataset="coco_wholebody", class_name="person.n.01") is (
        None
    )
    assert coverage.find_status(dataset="coco", class_name="car.n.01") is None


def _curated_image(*, name: str, curated: CuratedRows) -> GroupImage:
    """An image of COCO alone, with one person box and the given curated rows."""
    return GroupImage(
        name=name,
        copies=(
            SilverCopy(
                dataset="coco",
                split="train",
                file_name=f"img_{name}.jpg",
                boxes=(
                    make_box(dataset="coco", box_id=f"{name}-c", class_name=PERSON),
                ),
            ),
        ),
        curated=curated,
    )


CURATED_IMAGES = (
    _curated_image(
        name="moved",
        curated=CuratedRows(
            boxes=(
                make_box(
                    dataset="curated",
                    box_id="moved-k",
                    class_name=PERSON,
                    x=150,
                    supersedes=("moved-c",),
                ),
            ),
        ),
    ),
    _curated_image(name="deleted", curated=CuratedRows(deleted=("deleted-c",))),
    _curated_image(
        name="reviewed",
        curated=CuratedRows(reviewed_classes=(PERSON, "car.n.01")),
    ),
    _curated_image(
        name="confirmed",
        curated=CuratedRows(
            reviewed_classes=(PERSON,), confirmed=("confirmed-c", "confirmed-gone")
        ),
    ),
)


def _build_curated(store: LakeStore) -> GoldGroupBuild:
    return _build(
        store=store, inputs=write_group_lake(store=store, images=CURATED_IMAGES)
    )


def _boxes_by_image(store: LakeStore, build: GoldGroupBuild) -> dict[str, list[dict]]:
    boxes: dict[str, list[dict]] = {}
    for row in _read(store=store, build=build, table="boxes"):
        boxes.setdefault(row["image_key"], []).append(row)
    return boxes


def test_a_curated_box_on_an_image_of_one_set_goes_through_the_merge(
    store: LakeStore,
) -> None:
    build = _build_curated(store)

    (row,) = _boxes_by_image(store, build)[derive_fixture_key("moved")]
    assert (row["box_id"], row["dataset"], row["origin"], row["x"]) == (
        "moved-k",
        "curated",
        "curated",
        150.0,
    )
    assert row["resolution"] == BoxResolution.CURATED.value
    assert [(m["dataset"], m["box_id"]) for m in row["members"]] == [
        ("coco", "moved-c"),
        ("curated", "moved-k"),
    ]
    assert build.counts is not None
    assert build.counts.num_merged_images == len(CURATED_IMAGES)


def test_a_deleted_box_leaves_gold(store: LakeStore) -> None:
    build = _build_curated(store)

    assert derive_fixture_key("deleted") not in _boxes_by_image(store, build)


def test_a_review_joins_the_coverage_and_contests_an_unconfirmed_box(
    store: LakeStore,
) -> None:
    build = _build_curated(store)

    coverage = {
        (row["image_key"], row["class_name"]): row["status"]
        for row in _read(store=store, build=build, table="coverage")
    }
    reviewed = derive_fixture_key("reviewed")
    assert coverage[(reviewed, "car.n.01")] == CoverageStatus.EXHAUSTIVE.value
    (row,) = _boxes_by_image(store, build)[reviewed]
    assert row["contested"]
    (confirmed,) = _boxes_by_image(store, build)[derive_fixture_key("confirmed")]
    assert not confirmed["contested"]
    assert [(m["dataset"], m["box_id"]) for m in confirmed["members"]] == [
        ("coco", "confirmed-c"),
        ("curated", "confirmed-c"),
    ]
    findings = {
        (row["check"], row["image_key"], row["box_id"])
        for row in _read(store=store, build=build, table="findings")
    }
    assert (FindingCheck.CONTESTED.value, reviewed, "reviewed-c") in findings
    assert (
        FindingCheck.REVIEW_BOX_MISSING.value,
        derive_fixture_key("confirmed"),
        "confirmed-gone",
    ) in findings
    queue = {
        row["image_key"]: row
        for row in _read(store=store, build=build, table="work_queue")
    }
    assert queue[derive_fixture_key("confirmed")]["wanted_classes"] == [PERSON]


def test_gold_names_the_curated_build_and_its_last_event(store: LakeStore) -> None:
    build = _build_curated(store)

    curated = build.manifest.inputs[-1]
    assert (curated.dataset, curated.silver_build_id) == ("curated", "curated1")
    assert build.manifest.last_event is not None
    assert build.manifest.last_event.log_sequence == 7
    assert curated.last_event == build.manifest.last_event


def test_a_new_curated_build_gives_a_new_gold_build(store: LakeStore) -> None:
    first = _build_curated(store)
    inputs = write_group_lake(store=store, images=CURATED_IMAGES)
    second = _build(
        store=store,
        inputs=replace(
            inputs,
            curated_build_id=write_curated(
                paths=CvLakePaths(store.root), images=(), build_id="curated2"
            ),
        ),
    )

    assert second.manifest.build_id != first.manifest.build_id
    assert derive_fixture_key("deleted") in _boxes_by_image(store, second)


def test_gold_without_a_curated_build_merges_no_curated_row(store: LakeStore) -> None:
    with_curated = _build_curated(store)
    inputs = write_group_lake(store=store, images=CURATED_IMAGES)
    build = _build(store=store, inputs=replace(inputs, curated_build_id=None))

    assert build.manifest.build_id != with_curated.manifest.build_id
    assert "curated" not in {item.dataset for item in build.manifest.inputs}
    assert build.manifest.last_event is None
    assert derive_fixture_key("deleted") in _boxes_by_image(store, build)


PERSON_VECTOR = [1.0, 0.0]
BABY_VECTOR = [0.0, 1.0]
# The COCO person of fixture image 02 wins, and the LVIS baby uplifts it.
UPLIFT_WINNER = CropKey(
    sha256=derive_fixture_key("02"), x=100, y=0, width=100, height=100
)


def test_gold_without_class_embeddings_uplifts_unchecked(store: LakeStore) -> None:
    build = _build(store=store, inputs=write_group_lake(store=store))

    assert build.counts is not None
    assert build.counts.embedding_check["state"] == "unavailable"
    assert build.counts.embedding_check["unchecked"] == 1
    assert build.manifest.class_embeddings_build_id is None


def test_gold_keeps_the_coarse_class_when_the_crop_disagrees(store: LakeStore) -> None:
    inputs = replace(
        write_group_lake(store=store),
        class_embeddings_build_id=write_class_embeddings(
            store=store,
            class_vectors={"person.n.01": PERSON_VECTOR, "baby.n.01": BABY_VECTOR},
        ),
        crop_embeddings_build_id=write_crop_embeddings(
            store=store, crop_vectors={UPLIFT_WINNER: [0.95, 0.05]}
        ),
    )

    build = _build(store=store, inputs=inputs)

    boxes = {
        row["box_id"]: row for row in _read(store=store, build=build, table="boxes")
    }
    assert boxes["02-c"]["class_name"] == "person.n.01"
    assert boxes["02-c"]["resolution"] == BoxResolution.MATCHED.value
    findings = [
        row
        for row in _read(store=store, build=build, table="findings")
        if row["check"] == FindingCheck.UPLIFT_REJECTED_BY_EMBEDDING.value
    ]
    assert [(row["image_key"], row["box_id"]) for row in findings] == [
        (UPLIFT_WINNER.sha256, "02-c")
    ]
    assert build.counts is not None
    summary = build.counts.embedding_check
    assert (summary["state"], summary["checked"], summary["rejected"]) == ("on", 1, 1)
    assert summary["gap_quantiles"]["p50"] < -0.03
    assert build.manifest.crop_embeddings_build_id == "crops1"


def test_gold_uplifts_when_the_crop_agrees(store: LakeStore) -> None:
    inputs = replace(
        write_group_lake(store=store),
        class_embeddings_build_id=write_class_embeddings(
            store=store,
            class_vectors={"person.n.01": PERSON_VECTOR, "baby.n.01": BABY_VECTOR},
        ),
        crop_embeddings_build_id=write_crop_embeddings(
            store=store, crop_vectors={UPLIFT_WINNER: [0.3, 0.7]}
        ),
    )

    build = _build(store=store, inputs=inputs)

    boxes = {
        row["box_id"]: row for row in _read(store=store, build=build, table="boxes")
    }
    assert boxes["02-c"]["class_name"] == "baby.n.01"
    assert build.counts is not None
    assert build.counts.embedding_check["accepted"] == 1


def test_gold_without_crop_embeddings_counts_the_missing_vector(
    store: LakeStore,
) -> None:
    inputs = replace(
        write_group_lake(store=store),
        class_embeddings_build_id=write_class_embeddings(
            store=store, class_vectors={"person.n.01": PERSON_VECTOR}
        ),
    )

    build = _build(store=store, inputs=inputs)

    assert build.counts is not None
    assert build.counts.embedding_check["skipped_no_crop_vector"] == 1


def test_the_embedding_builds_enter_the_gold_build_id(store: LakeStore) -> None:
    inputs = write_group_lake(store=store)

    ids = {
        derive_gold_group_build_id(code_version="test", inputs=variant)
        for variant in (
            inputs,
            replace(inputs, class_embeddings_build_id="text1"),
            replace(inputs, crop_embeddings_build_id="crops1"),
        )
    }

    assert len(ids) == 3
