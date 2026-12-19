#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Fetch an export release from a local lake."""

from __future__ import annotations

import json
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.export_fetch.fetch_release import (
    FetchError,
    fetch_export_release,
    main,
)
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.export_build import build_export
from lakehouse_cv.transforms.export_release import write_export_release
from tests.export_lake import SMALL_PERSON_HEAD, write_export_lake

CREATED_AT = datetime(2026, 12, 19, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path) -> LakeStore:
    store = LakeStore(root=str(tmp_path / "lake"), storage_options={})
    paths = CvLakePaths(store.root)
    build = build_export(
        store=store,
        paths=paths,
        spec=SMALL_PERSON_HEAD,
        inputs=write_export_lake(root=store.root),
        code_version="test",
        built_at=CREATED_AT,
    )
    write_export_release(
        paths=paths,
        spec_name="person_head",
        build_id=build.manifest.build_id,
        created_at=CREATED_AT,
    )
    return store


def _fetch(*, store: LakeStore, out_dir: Path, verify: bool = True):
    return fetch_export_release(
        store=store,
        spec_name="person_head",
        release=None,
        out_dir=out_dir,
        workers=4,
        verify=verify,
    )


def test_a_fetch_copies_the_annotations_and_every_image(
    store: LakeStore, tmp_path: Path
) -> None:
    out_dir = tmp_path / "out"

    fetched = _fetch(store=store, out_dir=out_dir)

    assert fetched.release == 1
    assert fetched.downloaded == 10
    assert fetched.kept == 0
    for split in ("test", "val", "train"):
        document = json.loads((out_dir / "annotations" / f"{split}.json").read_bytes())
        for image in document["images"]:
            assert (out_dir / "images" / image["file_name"]).exists()


def test_a_second_fetch_keeps_the_images_it_has(
    store: LakeStore, tmp_path: Path
) -> None:
    out_dir = tmp_path / "out"
    _fetch(store=store, out_dir=out_dir)

    fetched = _fetch(store=store, out_dir=out_dir)

    assert fetched.downloaded == 0
    assert fetched.kept == 10


def test_an_image_that_differs_from_its_key_fails_the_verify(
    store: LakeStore, tmp_path: Path
) -> None:
    out_dir = tmp_path / "out"
    _fetch(store=store, out_dir=out_dir, verify=False)
    image = next(path for path in (out_dir / "images").rglob("*.jpg"))
    # The same size, other bytes: the fetch keeps the file, and the verify fails.
    content = image.read_bytes()
    image.write_bytes(content[:-1] + b"#")

    with pytest.raises(FetchError, match="do not match their image key"):
        _fetch(store=store, out_dir=out_dir)


def test_a_changed_release_file_fails_the_fetch(
    store: LakeStore, tmp_path: Path
) -> None:
    path = (
        CvLakePaths(store.root).export_release_dir(spec="person_head", release=1)
        / "train.json"
    )
    path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    path.write_bytes(b"{}")

    with pytest.raises(FetchError, match="is not the file that release 1 pins"):
        _fetch(store=store, out_dir=tmp_path / "out")
    assert not (tmp_path / "out" / "annotations" / "train.json").exists()


def test_the_command_prints_the_config(
    store: LakeStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CV_LAKEHOUSE_ROOT", str(store.root))
    out_dir = tmp_path.resolve() / "out"
    monkeypatch.chdir(tmp_path)

    code = main(["person_head", "--out", "out", "--print-config"])

    assert code == 0
    data = yaml.safe_load(capsys.readouterr().out)["data"]
    # The fields of COCOObjectDetectionDataArgs in lightly-train, which forbids others.
    assert set(data) == {"format", "train", "val"}
    assert data["format"] == "coco"
    for split in ("train", "val"):
        annotations = Path(data[split]["annotations"])
        images = Path(data[split]["images"])
        assert annotations == out_dir / "annotations" / f"{split}.json"
        assert images.is_absolute()
        for image in json.loads(annotations.read_bytes())["images"]:
            assert (images / image["file_name"]).is_file()
    assert main(["person_head", "--out", "out", "--release", "2"]) == 1
