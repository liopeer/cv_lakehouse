#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Fold the events of the curators into the annotation set `curated`."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from upath import UPath

from lakehouse_cv.contract.box_identity import derive_curated_box_id
from lakehouse_cv.contract.manifests import StudioEventFile, StudioEventsManifest
from lakehouse_cv.contract.studio_events import (
    EVENT_SCHEMA_V1,
    EVENT_SCHEMA_V2,
    V1ImageName,
)
from lakehouse_cv.transforms.curated_set import (
    CuratedSet,
    EventFileRows,
    SkipReason,
    Supersession,
    fold_studio_events,
    read_pinned_events,
    select_recorded_event_files,
)

CHAIN = "chain-a"
OTHER_CHAIN = "chain-b"
IMAGE = "a" * 64
OTHER_IMAGE = "b" * 64
CLASS_NAMES = frozenset({"person.n.01", "man.n.01", "head.n.01", "face.n.01"})

_sequence = iter(range(1, 10_000))


def _box(
    box_id: str,
    *,
    supersedes: list[str],
    class_name: str | None = "person.n.01",
    geometry: tuple[float, float, float, float] = (1.0, 2.0, 30.0, 40.0),
    image_key: str = IMAGE,
    is_deleted: bool = False,
) -> dict:
    x, y, w, h = (None, None, None, None) if is_deleted else geometry
    return {
        "kind": "box",
        "dataset": "coco",
        "image_key": image_key,
        "box_id": box_id,
        "log_sequence": next(_sequence),
        "is_deleted": is_deleted,
        "label_name": None if is_deleted else class_name,
        "class_name": None if is_deleted else class_name,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "supersedes": supersedes,
        "classes": None,
        "box_ids": None,
        "drawn_box_ids": None,
    }


def _review(
    *,
    classes: tuple[str, ...],
    box_ids: tuple[str, ...] = (),
    drawn_box_ids: tuple[str, ...] = (),
    image_key: str = IMAGE,
    studio_image_id: str = "image-1",
    is_deleted: bool = False,
    dataset: str = "person_head_EXPORT",
) -> dict:
    return {
        "kind": "review",
        "dataset": dataset,
        "image_key": image_key,
        "box_id": studio_image_id,
        "log_sequence": next(_sequence),
        "is_deleted": is_deleted,
        "label_name": None,
        "class_name": None,
        "x": None,
        "y": None,
        "w": None,
        "h": None,
        "supersedes": None,
        "classes": list(classes),
        "box_ids": list(box_ids),
        "drawn_box_ids": list(drawn_box_ids),
    }


def _fold(*files: tuple[str, list[dict]]) -> CuratedSet:
    return fold_studio_events(
        [
            EventFileRows(
                chain_id=chain_id,
                rows=pa.Table.from_pylist(mapping=rows, schema=EVENT_SCHEMA_V2),
            )
            for chain_id, rows in files
        ],
        class_names=CLASS_NAMES,
    )


def _curated_id(studio_box_id: str, chain_id: str = CHAIN) -> str:
    return derive_curated_box_id(chain_id=chain_id, studio_box_id=studio_box_id)


def test_a_relabelled_box_is_a_curated_box_that_supersedes_its_member() -> None:
    curated = _fold((CHAIN, [_box("g1", supersedes=["g1"], class_name="man.n.01")]))

    (box,) = curated.boxes
    assert box.box_id == _curated_id("g1")
    assert (box.class_name, box.studio_box_id, box.chain_id) == (
        "man.n.01",
        "g1",
        CHAIN,
    )
    assert curated.supersessions == (
        Supersession(image_key=IMAGE, box_id=box.box_id, superseded_box_id="g1"),
    )


def test_an_edit_of_a_merged_box_supersedes_every_member() -> None:
    curated = _fold((CHAIN, [_box("g1", supersedes=["g1", "lvis-7"])]))

    assert {row.superseded_box_id for row in curated.supersessions} == {
        "g1",
        "lvis-7",
    }


def test_the_last_edit_of_a_box_wins_and_keeps_what_the_first_superseded() -> None:
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1", "m2"])]),
        (CHAIN, [_box("g1", supersedes=["g1"], geometry=(5.0, 5.0, 10.0, 10.0))]),
    )

    (box,) = curated.boxes
    assert (box.x, box.y, box.w, box.h) == (5.0, 5.0, 10.0, 10.0)
    assert {row.superseded_box_id for row in curated.supersessions} == {"g1", "m2"}


def test_a_tombstone_adds_no_box_and_supersedes_the_members() -> None:
    curated = _fold((CHAIN, [_box("g1", supersedes=["g1", "m2"], is_deleted=True)]))

    assert curated.boxes == ()
    assert {(row.box_id, row.superseded_box_id) for row in curated.supersessions} == {
        (None, "g1"),
        (None, "m2"),
    }


def test_a_drawn_box_supersedes_nothing() -> None:
    curated = _fold((CHAIN, [_box("new-1", supersedes=[])]))

    (box,) = curated.boxes
    assert box.box_id == _curated_id("new-1")
    assert curated.supersessions == ()


def test_a_drawn_box_that_a_curator_deleted_leaves_nothing() -> None:
    curated = _fold(
        (CHAIN, [_box("new-1", supersedes=[])]),
        (CHAIN, [_box("new-1", supersedes=[], is_deleted=True)]),
    )

    assert (curated.boxes, curated.supersessions) == ((), ())


def test_an_edit_of_a_curated_box_replaces_it_and_keeps_its_members() -> None:
    """The sync wrote the gold box of the curated id, and a curator edited it again."""
    first = _curated_id("g1")
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1", "m2"])]),
        (CHAIN, [_box(first, supersedes=[first], class_name="head.n.01")]),
    )

    (box,) = curated.boxes
    assert box.box_id == _curated_id(first)
    assert box.class_name == "head.n.01"
    assert {row.superseded_box_id for row in curated.supersessions} == {"g1", "m2"}
    assert {row.box_id for row in curated.supersessions} == {box.box_id}


def test_a_tombstone_of_a_curated_box_keeps_its_members() -> None:
    first = _curated_id("g1")
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1", "m2"])]),
        (CHAIN, [_box(first, supersedes=[first], is_deleted=True)]),
    )

    assert curated.boxes == ()
    assert {(row.box_id, row.superseded_box_id) for row in curated.supersessions} == {
        (None, "g1"),
        (None, "m2"),
    }


def test_an_edit_of_another_box_with_the_same_member_replaces_the_curated_box() -> None:
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1", "m2"])]),
        (CHAIN, [_box("g3", supersedes=["g3", "m2"], class_name="man.n.01")]),
    )

    (box,) = curated.boxes
    assert box.box_id == _curated_id("g3")
    assert {row.superseded_box_id for row in curated.supersessions} == {
        "g1",
        "g3",
        "m2",
    }
    assert {row.box_id for row in curated.supersessions} == {box.box_id}


def test_an_edit_of_the_same_member_in_another_chain_replaces_the_curated_box() -> None:
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1", "m2"])]),
        (OTHER_CHAIN, [_box("g1", supersedes=["g1"], class_name="man.n.01")]),
    )

    (box,) = curated.boxes
    assert box.box_id == _curated_id("g1", chain_id=OTHER_CHAIN)
    assert box.class_name == "man.n.01"
    assert {row.superseded_box_id for row in curated.supersessions} == {"g1", "m2"}


def test_two_chains_on_other_boxes_both_stay() -> None:
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1"])]),
        (OTHER_CHAIN, [_box("g2", supersedes=["g2"])]),
    )

    assert {box.box_id for box in curated.boxes} == {
        _curated_id("g1"),
        _curated_id("g2", chain_id=OTHER_CHAIN),
    }


def test_the_rows_of_a_file_fold_in_the_order_of_the_log() -> None:
    later = _box("g1", supersedes=["g1"], class_name="head.n.01")
    earlier = {**_box("g1", supersedes=["g1"]), "log_sequence": 0}

    (box,) = _fold((CHAIN, [later, earlier])).boxes

    assert box.class_name == "head.n.01"


def test_a_review_gives_coverage_and_confirms_the_boxes() -> None:
    curated = _fold(
        (
            CHAIN,
            [
                _box("drawn-1", supersedes=[]),
                _box("g2", supersedes=["g2"]),
                _review(
                    classes=("person.n.01", "head.n.01"),
                    box_ids=("g1", "g2"),
                    drawn_box_ids=("drawn-1",),
                ),
            ],
        )
    )

    assert curated.coverage == ((IMAGE, "head.n.01"), (IMAGE, "person.n.01"))
    assert set(curated.confirmations) == {
        (IMAGE, "g1"),
        (IMAGE, _curated_id("g2")),
        (IMAGE, _curated_id("drawn-1")),
    }


def test_a_review_in_a_gold_dataset_is_left_out_and_counted() -> None:
    curated = _fold(
        (
            CHAIN,
            [
                _box("g2", supersedes=["g2"]),
                _review(classes=("person.n.01",), box_ids=("g1",), dataset="gold.coco"),
            ],
        )
    )

    assert (curated.coverage, curated.confirmations) == ((), ())
    assert [box.box_id for box in curated.boxes] == [_curated_id("g2")]
    assert curated.skipped_events == {SkipReason.GOLD_REVIEW: 1}


def test_a_withdrawn_review_gives_nothing() -> None:
    curated = _fold(
        (CHAIN, [_review(classes=("person.n.01",), box_ids=("g1",))]),
        (CHAIN, [_review(classes=(), is_deleted=True)]),
    )

    assert (curated.coverage, curated.confirmations) == ((), ())


def test_the_last_review_of_an_image_wins() -> None:
    curated = _fold(
        (CHAIN, [_review(classes=("person.n.01",), box_ids=("g1",))]),
        (CHAIN, [_review(classes=("head.n.01",), box_ids=())]),
    )

    assert curated.coverage == ((IMAGE, "head.n.01"),)
    assert curated.confirmations == ()


def test_reviews_of_two_chains_add_up() -> None:
    curated = _fold(
        (CHAIN, [_review(classes=("person.n.01",))]),
        (OTHER_CHAIN, [_review(classes=("head.n.01",))]),
    )

    assert curated.coverage == ((IMAGE, "head.n.01"), (IMAGE, "person.n.01"))


def test_a_review_does_not_confirm_a_box_that_a_curator_deleted() -> None:
    curated = _fold(
        (
            CHAIN,
            [
                _box("g1", supersedes=["g1"], is_deleted=True),
                _review(classes=("person.n.01",), box_ids=("g1",)),
            ],
        )
    )

    assert curated.confirmations == ()


def test_a_label_outside_the_classes_is_left_out_and_counted() -> None:
    curated = _fold(
        (
            CHAIN,
            [
                _box("g1", supersedes=["g1"], class_name="dog.n.01"),
                _box("g2", supersedes=["g2"], class_name=None),
                _review(classes=("dog.n.01", "person.n.01")),
            ],
        )
    )

    assert curated.boxes == ()
    assert curated.supersessions == ()
    assert curated.coverage == ((IMAGE, "person.n.01"),)
    assert curated.skipped_events == {
        SkipReason.UNKNOWN_CLASS: 2,
        SkipReason.UNKNOWN_REVIEW_CLASS: 1,
    }


def test_an_edit_with_an_unknown_label_keeps_the_earlier_edit() -> None:
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1"])]),
        (CHAIN, [_box("g1", supersedes=["g1"], class_name="dog.n.01")]),
    )

    (box,) = curated.boxes
    assert box.class_name == "person.n.01"


def test_a_box_without_an_area_is_left_out_and_counted() -> None:
    curated = _fold(
        (CHAIN, [_box("g1", supersedes=["g1"], geometry=(1.0, 1.0, 0.0, 5.0))])
    )

    assert curated.boxes == ()
    assert curated.skipped_events == {SkipReason.NO_AREA: 1}


def test_a_version_1_file_folds_as_a_box_that_replaces_its_own_id(
    tmp_path: Path,
) -> None:
    path = tmp_path / "events.parquet"
    pq.write_table(
        table=pa.Table.from_pylist(
            mapping=[
                {
                    "dataset": "coco",
                    "split": "train2017",
                    "file_name": "1.jpg",
                    "box_id": "g1",
                    "log_sequence": 1,
                    "is_deleted": False,
                    "label_name": "head",
                    "x": 1.0,
                    "y": 2.0,
                    "w": 3.0,
                    "h": 4.0,
                }
            ],
            schema=EVENT_SCHEMA_V1,
        ),
        where=path,
    )
    manifest = StudioEventsManifest(
        group="coco", event_files=[_event_file("events.parquet")]
    )

    pinned = read_pinned_events(
        events_dirs={"coco": UPath(tmp_path)},
        manifests=[manifest],
        image_keys={
            V1ImageName(dataset="coco", split="train2017", file_name="1.jpg"): IMAGE
        },
    )
    curated = fold_studio_events(pinned.event_files, class_names=CLASS_NAMES)

    (box,) = curated.boxes
    assert (box.image_key, box.class_name) == (IMAGE, "head.n.01")
    assert curated.supersessions == (
        Supersession(image_key=IMAGE, box_id=box.box_id, superseded_box_id="g1"),
    )


def _event_file(
    path: str,
    event_file_id: str = "000001-x",
    *,
    chain_id: str = CHAIN,
    created_at: str = "2026-01-01T00:00:00Z",
) -> StudioEventFile:
    return StudioEventFile.model_validate(
        {
            "chain_id": chain_id,
            "event_file_id": event_file_id,
            "sequence": 1,
            "parent_event_file_id": None,
            "after_log_sequence": 0,
            "last_log_sequence": 1,
            "created_at": created_at,
            "row_count": 1,
            "file": {
                "path": path,
                "url": "http://studio-sync:8002/x",
                "size": 1,
                "checksum": {"kind": "sha256", "value": "0" * 64},
            },
        }
    )


def test_the_older_chain_folds_first_whatever_the_order_of_the_datasets(
    tmp_path: Path,
) -> None:
    # The new database edits a curated box of the old one. The dataset read first
    # holds only a file of the new chain.
    rows = {
        "other.parquet": _box("ls-3", supersedes=["g3"], image_key=OTHER_IMAGE),
        "old.parquet": _box("ls-1", supersedes=["g1"]),
        "new.parquet": _box(
            "ls-2",
            supersedes=[_curated_id("ls-1", chain_id=CHAIN)],
            class_name="man.n.01",
        ),
    }
    for name, row in rows.items():
        pq.write_table(
            table=pa.Table.from_pylist(mapping=[row], schema=EVENT_SCHEMA_V2),
            where=tmp_path / name,
        )
    later = "2026-02-01T00:00:00Z"

    pinned = read_pinned_events(
        events_dirs={"coco": UPath(tmp_path), "open_images": UPath(tmp_path)},
        manifests=[
            StudioEventsManifest(
                group="coco",
                event_files=[
                    _event_file("other.parquet", chain_id=OTHER_CHAIN, created_at=later)
                ],
            ),
            StudioEventsManifest(
                group="open_images",
                event_files=[
                    _event_file("old.parquet"),
                    _event_file("new.parquet", chain_id=OTHER_CHAIN, created_at=later),
                ],
            ),
        ],
        image_keys={},
    )
    curated = fold_studio_events(pinned.event_files, class_names=CLASS_NAMES)

    assert [box.box_id for box in curated.boxes] == [
        _curated_id("ls-2", chain_id=OTHER_CHAIN),
        _curated_id("ls-3", chain_id=OTHER_CHAIN),
    ]
    assert {row.superseded_box_id for row in curated.supersessions} == {"g1", "g3"}


def test_the_recorded_files_are_the_prefix_of_the_recorded_data_version() -> None:
    manifest = StudioEventsManifest(
        group="coco",
        event_files=[_event_file("a", "000001-a"), _event_file("b", "000002-b")],
    )

    def count_files(selected: StudioEventsManifest) -> str:
        return str(len(selected.event_files))

    recorded = select_recorded_event_files(
        manifest=manifest, data_version="1", digest=count_files
    )

    assert [event_file.event_file_id for event_file in recorded.event_files] == [
        "000001-a"
    ]
    with pytest.raises(ValueError):
        select_recorded_event_files(
            manifest=manifest, data_version="3", digest=count_files
        )
