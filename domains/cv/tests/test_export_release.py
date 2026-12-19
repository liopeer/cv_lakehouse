#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Freeze export builds as numbered releases. No Dagster runs."""

from __future__ import annotations

import json
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.contract.manifests import EXPORT_DIFF, RELEASE_MANIFEST
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms import export_release
from lakehouse_cv.transforms.export_build import ExportInputs, build_export
from lakehouse_cv.transforms.export_release import (
    IdenticalExportReleaseError,
    find_changed_export_release_files,
    list_export_release_numbers,
    write_export_release,
)
from tests.export_lake import (
    OPEN_IMAGES,
    SMALL_PERSON_HEAD,
    move_box,
    write_export_lake,
    write_gold_group,
)

CREATED_AT = datetime(2026, 12, 19, tzinfo=UTC)
ALL_OPEN_IMAGES = SMALL_PERSON_HEAD.model_copy(
    update={
        "splits": SMALL_PERSON_HEAD.splits.model_validate(
            {
                "train": {
                    "coverage": "lenient",
                    "sources": [{"group": "open_images", "images": "all"}],
                }
            }
        )
    }
)


@pytest.fixture
def paths(tmp_path: Path) -> CvLakePaths:
    return CvLakePaths(LakeStore(root=str(tmp_path / "lake"), storage_options={}).root)


def _build(*, paths: CvLakePaths, inputs: ExportInputs, spec: ExportSpec) -> str:
    return build_export(
        store=LakeStore(root=str(paths.root), storage_options={}),
        paths=paths,
        spec=spec,
        inputs=inputs,
        code_version="test",
        built_at=CREATED_AT,
    ).manifest.build_id


def _release(*, paths: CvLakePaths, build_id: str) -> int:
    return write_export_release(
        paths=paths, spec_name="person_head", build_id=build_id, created_at=CREATED_AT
    ).release


def test_the_first_release_pins_every_file(paths: CvLakePaths) -> None:
    inputs = write_export_lake(root=paths.root)
    build_id = _build(paths=paths, inputs=inputs, spec=SMALL_PERSON_HEAD)

    manifest = write_export_release(
        paths=paths, spec_name="person_head", build_id=build_id, created_at=CREATED_AT
    )

    release_dir = paths.export_release_dir(spec="person_head", release=1)
    assert release_dir.name == "r0001"
    assert manifest.build.build_id == build_id
    assert sorted(pinned.path for pinned in manifest.files) == [
        EXPORT_DIFF,
        "test.json",
        "train.json",
        "val.json",
    ]
    assert not (release_dir / "test.json").stat().st_mode & stat.S_IWUSR
    diff = json.loads((release_dir / EXPORT_DIFF).read_bytes())
    assert diff["previous_release"] is None
    assert diff["splits"]["train"]["images_added"] == 6
    assert find_changed_export_release_files(paths) == []


def test_a_release_with_the_rows_of_the_last_release_is_skipped(
    paths: CvLakePaths,
) -> None:
    inputs = write_export_lake(root=paths.root)
    build_id = _build(paths=paths, inputs=inputs, spec=SMALL_PERSON_HEAD)
    _release(paths=paths, build_id=build_id)

    with pytest.raises(IdenticalExportReleaseError):
        _release(paths=paths, build_id=build_id)

    assert list_export_release_numbers(paths=paths, spec_name="person_head") == [1]


def test_changed_gold_gives_the_next_release_with_a_diff(paths: CvLakePaths) -> None:
    inputs = write_export_lake(root=paths.root, spec=ALL_OPEN_IMAGES)
    _release(
        paths=paths, build_id=_build(paths=paths, inputs=inputs, spec=ALL_OPEN_IMAGES)
    )
    moved = [
        move_box(image=image, box_id="oi00-p", x=60.0)
        if image.name == "oi00"
        else image
        for image in OPEN_IMAGES
    ]
    changed = ExportInputs(
        spec_build_id=inputs.spec_build_id,
        classes_build_id=inputs.classes_build_id,
        trust_build_id=inputs.trust_build_id,
        gold_build_ids={
            **inputs.gold_build_ids,
            "open_images": write_gold_group(
                paths=paths, group="open_images", images=moved, build_id="open_images2"
            ),
        },
    )

    release = _release(
        paths=paths, build_id=_build(paths=paths, inputs=changed, spec=ALL_OPEN_IMAGES)
    )

    assert release == 2
    diff = json.loads(
        (
            paths.export_release_dir(spec="person_head", release=2) / EXPORT_DIFF
        ).read_bytes()
    )
    assert diff["previous_release"] == 1
    assert diff["gold_changed"] == ["open_images"]
    assert diff["spec_changed"] is False
    assert diff["splits"][SplitRole.TRAIN.value] == {
        "images_added": 0,
        "images_removed": 0,
        "boxes_added": 1,
        "boxes_removed": 1,
        "images_relabelled": 0,
    }


def test_a_changed_release_file_fails_the_check(paths: CvLakePaths) -> None:
    inputs = write_export_lake(root=paths.root)
    _release(
        paths=paths, build_id=_build(paths=paths, inputs=inputs, spec=SMALL_PERSON_HEAD)
    )
    path = paths.export_release_dir(spec="person_head", release=1) / "val.json"
    path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    path.write_bytes(b"{}")

    assert find_changed_export_release_files(paths) == ["person_head/r0001/val.json"]


def test_a_failed_release_leaves_no_release(
    paths: CvLakePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = write_export_lake(root=paths.root)
    build_id = _build(paths=paths, inputs=inputs, spec=SMALL_PERSON_HEAD)

    def _fail(**_: object) -> None:
        raise OSError("the store went away")

    with monkeypatch.context() as patch:
        patch.setattr(target=export_release, name="write_manifest", value=_fail)
        with pytest.raises(OSError, match="went away"):
            _release(paths=paths, build_id=build_id)

    release_dir = paths.export_release_dir(spec="person_head", release=1)
    assert not (release_dir / RELEASE_MANIFEST).exists()
    assert list_export_release_numbers(paths=paths, spec_name="person_head") == []
    assert _release(paths=paths, build_id=build_id) == 1
    assert (release_dir / RELEASE_MANIFEST).exists()
    assert not release_dir.with_name(".r0001.staging").exists()
