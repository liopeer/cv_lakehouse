#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Download an export release and its images to a training machine.

The annotations go to `<out>/annotations/`, and each image to
`<out>/images/<file_name>`. The image directory of lightly-train is then
`<out>/images`. See ADR 0027.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.manifests import RELEASE_MANIFEST, ExportReleaseManifest
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths, CvSettings
from lakehouse_cv.transforms.export_coco import is_lake_relative
from lakehouse_cv.transforms.export_release import (
    list_export_release_numbers,
    read_export_release_manifest,
)
from lakehouse_cv.transforms.gold_release import READ_CHUNK_SIZE

ANNOTATIONS_DIR = "annotations"
IMAGES_DIR = "images"
PROBLEM_EXAMPLES = 5
# lightly-train trains on these splits only, and rejects any other key in the block.
TRAIN_CONFIG_SPLITS = (SplitRole.TRAIN, SplitRole.VAL)


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FetchedRelease:
    release: int
    out_dir: Path
    splits: tuple[SplitRole, ...]
    downloaded: int
    kept: int


@dataclass(frozen=True)
class ReleaseImage:
    file_name: str
    image_key: str


def fetch_export_release(
    *,
    store: LakeStore,
    spec_name: str,
    release: int | None,
    out_dir: Path,
    workers: int,
    verify: bool,
) -> FetchedRelease:
    """Copy the files of a release after their pins check, then every image.

    No release number takes the latest. An image file that exists with the size of the
    lake copy stays. With `verify`, the sha256 of each image must be its image key.
    """
    paths = CvLakePaths(store.root)
    numbers = list_export_release_numbers(paths=paths, spec_name=spec_name)
    if not numbers:
        raise FetchError(f"The export {spec_name} has no release.")
    number = numbers[-1] if release is None else release
    if number not in numbers:
        raise FetchError(f"The export {spec_name} has no release {number}: {numbers}.")
    manifest = read_export_release_manifest(
        paths=paths, spec_name=spec_name, release=number
    )
    release_dir = paths.export_release_dir(spec=spec_name, release=number)
    annotations_dir = out_dir / ANNOTATIONS_DIR
    annotations_dir.mkdir(parents=True, exist_ok=True)
    for pinned in manifest.files:
        target = annotations_dir / pinned.path
        _download(source=release_dir / pinned.path, target=target)
        if target.stat().st_size != pinned.size or _hash_file(target) != pinned.sha256:
            target.unlink()
            raise FetchError(
                f"{release_dir / pinned.path} is not the file that release {number} "
                "pins."
            )
    (annotations_dir / RELEASE_MANIFEST).write_text(manifest.model_dump_json(indent=2))
    images = _list_release_images(manifest=manifest, annotations_dir=annotations_dir)
    images_dir = out_dir / IMAGES_DIR

    def _fetch(image: ReleaseImage) -> tuple[bool, str | None]:
        source = store.resolve(image.file_name)
        target = images_dir / image.file_name
        if target.exists() and target.stat().st_size == source.stat().st_size:
            downloaded = False
        else:
            _download(source=source, target=target)
            downloaded = True
        if verify and _hash_file(target) != image.image_key:
            return downloaded, image.file_name
        return downloaded, None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_fetch, images))
    mismatched = [file_name for _, file_name in results if file_name is not None]
    if mismatched:
        raise FetchError(
            f"{len(mismatched)} images do not match their image key, such as "
            f"{mismatched[:PROBLEM_EXAMPLES]}."
        )
    downloaded = sum(was_downloaded for was_downloaded, _ in results)
    return FetchedRelease(
        release=number,
        out_dir=out_dir,
        splits=tuple(manifest.build.splits),
        downloaded=downloaded,
        kept=len(images) - downloaded,
    )


def render_train_config(fetched: FetchedRelease) -> str:
    """Render the data block of a lightly-train COCO object detection config.

    lightly-train joins `images` and each `file_name`. It resolves a relative `images`
    against the directory of the annotations, so every path is absolute.
    """
    missing = [split for split in TRAIN_CONFIG_SPLITS if split not in fetched.splits]
    if missing:
        raise FetchError(
            f"Release {fetched.release} has no split {missing}. A lightly-train config "
            f"needs {[split.value for split in TRAIN_CONFIG_SPLITS]}."
        )
    out_dir = fetched.out_dir.resolve()
    lines = ["data:", "  format: coco"]
    for split in TRAIN_CONFIG_SPLITS:
        annotations = out_dir / ANNOTATIONS_DIR / f"{split.value}.json"
        lines += [
            f"  {split.value}:",
            f"    annotations: {json.dumps(str(annotations))}",
            f"    images: {json.dumps(str(out_dir / IMAGES_DIR))}",
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download an export release of the lake at CV_LAKEHOUSE_ROOT, with "
            "CV_LAKEHOUSE_STORAGE_OPTIONS, and every image that it names."
        )
    )
    parser.add_argument("spec", help="The export spec, such as person_head.")
    parser.add_argument(
        "--release", type=int, default=None, help="The release number. Default: latest."
    )
    parser.add_argument("--out", type=Path, required=True, help="The local directory.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--verify", action="store_true", help="Check each image against its key."
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the data block of a lightly-train config.",
    )
    arguments = parser.parse_args(argv)
    settings = CvSettings()
    store = LakeStore(root=settings.root, storage_options=settings.storage_options)
    try:
        fetched = fetch_export_release(
            store=store,
            spec_name=arguments.spec,
            release=arguments.release,
            out_dir=arguments.out,
            workers=arguments.workers,
            verify=arguments.verify,
        )
        print(
            f"Release {fetched.release} of {arguments.spec} is in {fetched.out_dir}: "
            f"{fetched.downloaded} images downloaded, {fetched.kept} kept.",
            file=sys.stderr,
        )
        if arguments.print_config:
            print(render_train_config(fetched), end="")
    except FetchError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def _list_release_images(
    *, manifest: ExportReleaseManifest, annotations_dir: Path
) -> list[ReleaseImage]:
    found: dict[str, str] = {}
    for split in manifest.build.splits:
        document = json.loads((annotations_dir / f"{split.value}.json").read_bytes())
        for image in document["images"]:
            file_name = image["file_name"]
            if (
                not is_lake_relative(file_name)
                or ".." in PurePosixPath(file_name).parts
            ):
                raise FetchError(
                    f"The image {file_name} is outside the lake. The fetch reads only "
                    "images inside it."
                )
            found[file_name] = image["image_key"]
    return [
        ReleaseImage(file_name=file_name, image_key=image_key)
        for file_name, image_key in sorted(found.items())
    ]


def _download(*, source: UPath, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with source.open(mode="rb") as reader, partial.open(mode="wb") as writer:
        shutil.copyfileobj(reader, writer, length=READ_CHUNK_SIZE)
    partial.replace(target)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open(mode="rb") as handle:
        while chunk := handle.read(READ_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
