#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The image files of a bronze copy: hashed once, resumed after a stop, and pinned."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.published_files import Checksum, ChecksumKind, PublishedFile
from lakehouse_cv.contract.media_tables import (
    IMAGE_FILE_SCHEMA,
    MEDIA_IMAGE_SCHEMA,
    image_files_file,
    media_images_file,
)
from lakehouse_cv.sources.source_registry import IMAGE_SOURCES, SOURCE_BY_NAME
from lakehouse_cv.transforms import image_files, vector_cache
from lakehouse_cv.transforms.image_files import (
    ImageFileCount,
    hash_pinned_images,
    list_bronze_images,
    memo_dir,
    merge_media_images,
    select_image_archives,
    write_image_files_build,
)
from tests.test_image_bytes import encode_image, make_image


def _pin(path: str) -> PublishedFile:
    return PublishedFile(
        path=path,
        url=f"https://example.com/{path}",
        size=1,
        checksum=Checksum(kind=ChecksumKind.SHA256, value=f"pin of {path}"),
    )


ARCHIVE = _pin("images.zip")
NESTED = _pin("images/nested.tar.gz")
EMPTY = _pin("empty.zip")
PLAIN = _pin("single.jpg")
LABELS = _pin("labels.json")
PUBLISHED = (ARCHIVE, NESTED, EMPTY, PLAIN, LABELS)


class _Copy:
    """A bronze copy with an unpacked archive, a nested one and two plain files."""

    def __init__(self, tmp_path: Path) -> None:
        self.dir = tmp_path / "copy"
        self.media_dir = UPath(tmp_path / "media")
        self.write("images/a.jpg", encode_image(make_image(0), image_format="JPEG"))
        self.write("images/sub/b.png", encode_image(make_image(1)))
        self.write("images/sub/same.png", encode_image(make_image(1)))
        self.write("images/broken.jpg", b"not an image")
        self.write("images/notes.txt", b"no image")
        self.write("images/nested/c.jpg", encode_image(make_image(2)))
        self.write("single.jpg", encode_image(make_image(3)))
        self.write("labels.json", b"{}")
        self.write("empty/readme.txt", b"no image")

    def write(self, name: str, data: bytes) -> None:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def hash_all(self, workers: int = 2) -> int:
        copy_dir = UPath(self.dir)
        return sum(
            hash_pinned_images(
                copy_dir=copy_dir,
                pinned=pinned,
                memo=memo_dir(media_dir=self.media_dir, owner=pinned.owner),
                workers=workers,
                log=lambda message: None,
            )
            for pinned in list_bronze_images(
                copy_dir=copy_dir, published_files=PUBLISHED
            )
        )

    def build(self, tmp_path: Path) -> tuple[ImageFileCount, UPath]:
        build_dir = UPath(tmp_path / "build")
        count = write_image_files_build(
            store=LakeStore(root=str(tmp_path), storage_options={}),
            image_source="source",
            memos=[
                memo_dir(media_dir=self.media_dir, owner=owner)
                for owner in (ARCHIVE, NESTED, PLAIN)
            ],
            build_dir=build_dir,
        )
        return count, build_dir


@pytest.fixture
def copy(tmp_path: Path) -> _Copy:
    return _Copy(tmp_path)


def test_each_image_belongs_to_the_pinned_file_that_holds_it(copy: _Copy) -> None:
    listing = list_bronze_images(copy_dir=UPath(copy.dir), published_files=PUBLISHED)

    names = {
        pinned.owner.path: [file.file_name for file in pinned.files]
        for pinned in listing
    }
    assert names == {
        "images.zip": [
            "images/a.jpg",
            "images/broken.jpg",
            "images/sub/b.png",
            "images/sub/same.png",
        ],
        "images/nested.tar.gz": ["images/nested/c.jpg"],
        "empty.zip": [],
        "single.jpg": ["single.jpg"],
    }


def test_an_incomplete_copy_fails_the_listing(copy: _Copy) -> None:
    (copy.dir / "single.jpg").unlink()

    with pytest.raises(expected_exception=FileNotFoundError, match="single.jpg"):
        list_bronze_images(copy_dir=UPath(copy.dir), published_files=PUBLISHED)


def test_the_build_names_every_file_and_each_image_once(
    copy: _Copy, tmp_path: Path
) -> None:
    assert copy.hash_all() == 6

    count, build_dir = copy.build(tmp_path)

    assert count == ImageFileCount(num_files=6, num_images=5, num_errors=1)
    files = pq.read_table(image_files_file(build_dir))
    images = pq.read_table(media_images_file(build_dir))
    assert files.schema == IMAGE_FILE_SCHEMA
    assert images.schema == MEDIA_IMAGE_SCHEMA
    names = files.column("file_name").to_pylist()
    assert names == sorted(names)
    rows = {row["file_name"]: row for row in files.to_pylist()}
    data = (copy.dir / "single.jpg").read_bytes()
    assert rows["single.jpg"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert rows["single.jpg"]["size"] == len(data)
    assert rows["images/sub/b.png"]["sha256"] == rows["images/sub/same.png"]["sha256"]
    keys = images.column("sha256").to_pylist()
    assert keys == sorted(set(keys))
    broken = hashlib.sha256(b"not an image").hexdigest()
    errors = {row["sha256"]: row["error"] for row in images.to_pylist()}
    assert errors[broken] is not None


def test_a_second_run_reads_no_file(copy: _Copy) -> None:
    copy.hash_all()

    assert copy.hash_all() == 0


def test_a_stopped_run_keeps_every_closed_part(
    copy: _Copy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(target=image_files, name="FILES_PER_BATCH", value=1)
    monkeypatch.setattr(target=vector_cache, name="ROWS_PER_PART", value=1)
    calls = {"left": 2}
    read_file = image_files._read_file  # noqa: SLF001

    def stop_after_two_files(*, copy_dir: UPath, file: image_files.ListedFile):
        if calls["left"] == 0:
            raise ConnectionError("The disk went away.")
        calls["left"] -= 1
        return read_file(copy_dir=copy_dir, file=file)

    monkeypatch.setattr(
        target=image_files, name="_read_file", value=stop_after_two_files
    )
    with pytest.raises(expected_exception=ConnectionError):
        copy.hash_all(workers=1)
    monkeypatch.setattr(target=image_files, name="_read_file", value=read_file)

    assert copy.hash_all() == 4


def test_a_file_whose_size_changed_fails(copy: _Copy) -> None:
    copy.hash_all()
    copy.write("images/a.jpg", b"other bytes")

    with pytest.raises(expected_exception=ValueError, match="1 resized"):
        copy.hash_all()


def test_a_file_that_is_gone_fails(copy: _Copy) -> None:
    copy.hash_all()
    (copy.dir / "images" / "sub" / "b.png").unlink()

    with pytest.raises(expected_exception=ValueError, match="1 gone"):
        copy.hash_all()


def test_an_archive_whose_images_are_all_gone_fails(copy: _Copy) -> None:
    copy.hash_all()
    (copy.dir / "images" / "nested" / "c.jpg").unlink()

    with pytest.raises(expected_exception=ValueError, match="nested.tar.gz"):
        copy.hash_all()


def test_a_new_file_in_a_completed_memo_fails(copy: _Copy) -> None:
    copy.hash_all()
    copy.write("images/new.jpg", b"new")

    with pytest.raises(expected_exception=ValueError, match="1 new"):
        copy.hash_all()


def test_the_images_of_two_sources_merge_by_sha256(copy: _Copy, tmp_path: Path) -> None:
    copy.hash_all()
    _, build_dir = copy.build(tmp_path)
    target = UPath(tmp_path / "images.parquet")

    count = merge_media_images(
        store=LakeStore(root=str(tmp_path), storage_options={}),
        image_files_builds=[build_dir, build_dir],
        target=target,
    )

    assert count == 5
    assert pq.read_table(target).schema == MEDIA_IMAGE_SCHEMA


@pytest.mark.parametrize(argnames="image_source", argvalues=IMAGE_SOURCES)
def test_each_image_source_names_pinned_archives(image_source: str) -> None:
    source = SOURCE_BY_NAME[image_source]

    selected = select_image_archives(
        published_files=source.published_files, image_archives=source.image_archives
    )

    assert selected
    assert all(published_file.unpacked_path is not None for published_file in selected)


def test_the_open_images_masks_are_no_image_archive() -> None:
    archives = SOURCE_BY_NAME["open_images"].image_archives

    assert "train_0.tar.gz" in archives
    assert not [path for path in archives if "masks" in path]


def test_an_image_archive_without_a_pin_fails() -> None:
    with pytest.raises(expected_exception=ValueError, match="missing.zip"):
        select_image_archives(
            published_files=PUBLISHED, image_archives=["images.zip", "missing.zip"]
        )
