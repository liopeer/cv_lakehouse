#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Take the size of each image from the build of `media/image_files`.

The media build read every header already. Silver reads the sizes from it, and no
image file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.media_tables import image_files_file, media_images_file
from lakehouse_cv.sources.base import ImageSizeReader

MAX_SKIPPED_EXAMPLES = 10

# A width and a height of null name a file that Pillow cannot read.
_SIZE_QUERY = """
select f.file_name, i.width, i.height
from read_parquet($files) f
left join read_parquet($images) i using (sha256)
"""


class MediaImageSizeReader(ImageSizeReader):
    """Look up each size by the name of the file relative to its bronze copy.

    The media build lists every file of the copy. So a file that it lacks is missing,
    as on disk. A file that Pillow cannot read has no size, and the reader skips it.
    """

    def __init__(
        self,
        *,
        copy_dir: UPath,
        size_by_file_name: Mapping[str, tuple[int, int] | None],
    ) -> None:
        self._prefix = str(copy_dir).rstrip("/") + "/"
        self._size_by_file_name = size_by_file_name
        self.num_missing = 0
        self.num_unreadable = 0
        self.examples: list[str] = []

    def read_sizes(self, paths: Sequence[UPath]) -> list[tuple[int, int] | None]:
        return [self._look_up_size(path) for path in paths]

    def _look_up_size(self, path: UPath) -> tuple[int, int] | None:
        name = str(path)
        if not name.startswith(self._prefix):
            raise ValueError(f"{path} is not under the bronze copy {self._prefix}.")
        file_name = name.removeprefix(self._prefix)
        if file_name not in self._size_by_file_name:
            self.num_missing += 1
            self._add_example(f"{file_name}: missing")
            return None
        size = self._size_by_file_name[file_name]
        if size is None:
            self.num_unreadable += 1
            self._add_example(f"{file_name}: unreadable")
        return size

    def _add_example(self, example: str) -> None:
        if len(self.examples) < MAX_SKIPPED_EXAMPLES:
            self.examples.append(example)


def read_media_image_sizes(
    *, store: LakeStore, build_dir: UPath
) -> dict[str, tuple[int, int] | None]:
    """Map each file of a media/image_files build to its size, or None if unreadable."""
    with store.duckdb() as connection:
        table = connection.execute(
            query=_SIZE_QUERY,
            parameters={
                "files": str(image_files_file(build_dir)),
                "images": str(media_images_file(build_dir)),
            },
        ).to_arrow_table()
    return {
        file_name: None if width is None or height is None else (width, height)
        for file_name, width, height in zip(
            table.column("file_name").to_pylist(),
            table.column("width").to_pylist(),
            table.column("height").to_pylist(),
            strict=True,
        )
    }
