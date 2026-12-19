#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Freeze an export build as a numbered release, with a diff against the last one.

A training run names the release it read, so two runs on one release compare. A release
is a copy of the split files of one build, under `exports/<spec>/releases/rNNNN/`. A
release counts when its manifest is written, and no run changes it. See ADR 0017 and
ADR 0027.
"""

from __future__ import annotations

import json
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self

from upath import UPath

from lakehouse_core.lake_files import copy_file, move_tree, remove_tree
from lakehouse_core.lake_store import is_local
from lakehouse_core.manifest_files import read_manifest, write_manifest
from lakehouse_cv.contract.export_files import export_split_file
from lakehouse_cv.contract.manifests import (
    EXPORT_DIFF,
    RELEASE_MANIFEST,
    ExportDiff,
    ExportManifest,
    ExportReleaseManifest,
    ExportSplitDiff,
    ReleaseFile,
)
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.export_build import read_export_build
from lakehouse_cv.transforms.export_coco import dump_export_json
from lakehouse_cv.transforms.gold_release import compute_sha256

_READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
RELEASE_PREFIX = "r"


class IdenticalExportReleaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class SplitRows:
    """The rows of one split file that a diff compares."""

    labels: Mapping[str, tuple[tuple[int, ...], tuple[int, ...]]]
    boxes: frozenset[tuple[str, str, int, tuple[float, ...]]]

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> Self:
        keys = {image["id"]: image["image_key"] for image in document["images"]}
        return cls(
            labels={
                image["image_key"]: (
                    tuple(image["neg_category_ids"]),
                    tuple(image["not_exhaustive_category_ids"]),
                )
                for image in document["images"]
            },
            boxes=frozenset(
                (
                    keys[annotation["image_id"]],
                    annotation["box_id"],
                    annotation["category_id"],
                    tuple(annotation["bbox"]),
                )
                for annotation in document["annotations"]
            ),
        )


def list_export_release_numbers(*, paths: CvLakePaths, spec_name: str) -> list[int]:
    """List every whole release of an export, lowest first."""
    releases_dir = paths.export_release_dir(spec=spec_name, release=0).parent
    if not releases_dir.exists():
        return []
    return sorted(
        int(path.name.removeprefix(RELEASE_PREFIX))
        for path in releases_dir.iterdir()
        # A failed move leaves a staging directory, whose name starts with a dot.
        if path.name.startswith(RELEASE_PREFIX)
        and path.name.removeprefix(RELEASE_PREFIX).isdigit()
        and (path / RELEASE_MANIFEST).exists()
    )


def read_export_release_manifest(
    *, paths: CvLakePaths, spec_name: str, release: int
) -> ExportReleaseManifest:
    return read_manifest(
        path=paths.export_release_dir(spec=spec_name, release=release)
        / RELEASE_MANIFEST,
        model=ExportReleaseManifest,
    )


def write_export_release(
    *, paths: CvLakePaths, spec_name: str, build_id: str, created_at: datetime
) -> ExportReleaseManifest:
    """Copy the split files of one export build into the next release."""
    build = read_export_build(paths=paths, spec_name=spec_name, build_id=build_id)
    numbers = list_export_release_numbers(paths=paths, spec_name=spec_name)
    previous = (
        read_export_release_manifest(
            paths=paths, spec_name=spec_name, release=numbers[-1]
        )
        if numbers
        else None
    )
    if previous is not None and previous.build.fingerprint == build.fingerprint:
        raise IdenticalExportReleaseError(
            f"The build {build.build_id} holds the rows of release "
            f"{previous.release} of {spec_name}. A new release holds the same rows."
        )
    release = numbers[-1] + 1 if numbers else 1
    release_dir = paths.export_release_dir(spec=spec_name, release=release)
    staging_dir = release_dir.with_name(f".{release_dir.name}.staging")
    remove_tree(staging_dir)
    # A run that failed after the move leaves the directory without a manifest.
    remove_tree(release_dir)

    build_dir = paths.export_build_dir(spec=spec_name, build_id=build.build_id)
    files: list[ReleaseFile] = []
    for split in build.splits:
        target = export_split_file(export_dir=staging_dir, split=split)
        copy_file(
            source=export_split_file(export_dir=build_dir, split=split), target=target
        )
        files.append(_pin_file(staging_dir=staging_dir, path=target))
    diff = compute_export_diff(
        release=release,
        new_dir=staging_dir,
        new_splits=list(build.splits),
        previous=previous,
        previous_dir=(
            None
            if previous is None
            else paths.export_release_dir(spec=spec_name, release=previous.release)
        ),
        new_build=build,
    )
    diff_path = staging_dir / EXPORT_DIFF
    diff_path.write_bytes(dump_export_json(diff.model_dump(mode="json")))
    files.append(_pin_file(staging_dir=staging_dir, path=diff_path))
    manifest = ExportReleaseManifest(
        release=release,
        created_at=created_at,
        spec_name=spec_name,
        build=build,
        files=files,
    )
    # On an object store, a move copies file by file, and `_release.json` sorts first.
    # The manifest goes in after the move, so a release without it is no release.
    move_tree(source=staging_dir, target=release_dir)
    write_manifest(path=release_dir / RELEASE_MANIFEST, manifest=manifest)
    return manifest


def compute_export_diff(
    *,
    release: int,
    new_dir: UPath,
    new_splits: list[SplitRole],
    previous: ExportReleaseManifest | None,
    previous_dir: UPath | None,
    new_build: ExportManifest,
) -> ExportDiff:
    previous_splits = [] if previous is None else list(previous.build.splits)
    splits: dict[SplitRole, ExportSplitDiff] = {}
    for split in sorted(set(new_splits) | set(previous_splits)):
        new_rows = _read_split_rows(
            path=export_split_file(export_dir=new_dir, split=split)
            if split in new_splits
            else None
        )
        old_rows = _read_split_rows(
            path=export_split_file(export_dir=previous_dir, split=split)
            if previous_dir is not None and split in previous_splits
            else None
        )
        shared = new_rows.labels.keys() & old_rows.labels.keys()
        splits[split] = ExportSplitDiff(
            images_added=len(new_rows.labels.keys() - old_rows.labels.keys()),
            images_removed=len(old_rows.labels.keys() - new_rows.labels.keys()),
            boxes_added=len(new_rows.boxes - old_rows.boxes),
            boxes_removed=len(old_rows.boxes - new_rows.boxes),
            images_relabelled=sum(
                new_rows.labels[key] != old_rows.labels[key] for key in shared
            ),
        )
    old_gold = {} if previous is None else previous.build.gold_build_ids
    return ExportDiff(
        release=release,
        previous_release=None if previous is None else previous.release,
        spec_changed=(
            previous is not None
            and previous.build.spec_build_id != new_build.spec_build_id
        ),
        gold_changed=sorted(
            group
            for group in set(old_gold) | set(new_build.gold_build_ids)
            if previous is not None
            and old_gold.get(group) != new_build.gold_build_ids.get(group)
        ),
        splits=splits,
    )


def find_changed_export_release_files(paths: CvLakePaths) -> list[str]:
    """Return every file of every export release that is not what its manifest pins."""
    exports_root = paths.root / "exports"
    if not exports_root.exists():
        return []
    changed: list[str] = []
    for spec_dir in sorted(exports_root.iterdir(), key=lambda path: path.name):
        spec_name = spec_dir.name
        for release in list_export_release_numbers(paths=paths, spec_name=spec_name):
            release_dir = paths.export_release_dir(spec=spec_name, release=release)
            manifest = read_export_release_manifest(
                paths=paths, spec_name=spec_name, release=release
            )
            for pinned in manifest.files:
                path = release_dir / pinned.path
                if not path.exists() or compute_sha256(path) != pinned.sha256:
                    changed.append(f"{spec_name}/{release_dir.name}/{pinned.path}")
    return changed


def _read_split_rows(path: UPath | None) -> SplitRows:
    if path is None:
        return SplitRows(labels={}, boxes=frozenset())
    return SplitRows.from_document(json.loads(path.read_bytes()))


def _pin_file(*, staging_dir: UPath, path: UPath) -> ReleaseFile:
    # An object store has no file modes.
    if is_local(path):
        path.chmod(_READ_ONLY)
    return ReleaseFile(
        path=path.relative_to(staging_dir).as_posix(),
        size=path.stat().st_size,
        sha256=compute_sha256(path),
    )
