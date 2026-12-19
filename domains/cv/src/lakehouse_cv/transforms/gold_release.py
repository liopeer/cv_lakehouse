#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Freeze the val and test rows of the gold groups as a numbered release.

Gold changes with every correction, and a benchmark must not. A release copies the val
and test images of each gold group, with their boxes and their coverage, under a number
that never moves. The curators keep working on the gold above it, and their fixes reach
the next release.

Two releases are equal when the digest of their sorted rows is equal. The sha256 of a
file pins its bytes. See ADR 0026 and ADR 0017.
"""

from __future__ import annotations

import hashlib
import stat
from collections.abc import Mapping
from datetime import datetime

import duckdb
import pyarrow as pa
from upath import UPath

from lakehouse_core.lake_files import move_tree, remove_tree
from lakehouse_core.lake_store import LakeStore, is_local
from lakehouse_core.manifest_files import read_manifest, write_manifest
from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_cv.contract.gold_tables import (
    GROUP_BOX_SCHEMA,
    GROUP_COVERAGE_SCHEMA,
    GROUP_IMAGE_SCHEMA,
    gold_group_table_file,
)
from lakehouse_cv.contract.manifests import (
    RELEASE_FORMAT_VERSION,
    RELEASE_MANIFEST,
    GoldGroupManifest,
    ReleaseFile,
    ReleaseGroup,
    ReleaseManifest,
)
from lakehouse_cv.contract.silver_tables import ROWS_PER_ROW_GROUP
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.layer_builds import read_whole_build

READ_CHUNK_SIZE = 1024 * 1024
_READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
EVAL_ROLES = [role.value for role in SplitRole if role.is_eval]

# The table, its schema, the rows of the release and their order.
_RELEASED_TABLES: tuple[tuple[str, pa.Schema, str, str], ...] = (
    (
        "images",
        GROUP_IMAGE_SCHEMA,
        "select * from read_parquet($images) where list_contains($roles, role)",
        "image_key",
    ),
    (
        "boxes",
        GROUP_BOX_SCHEMA,
        """
        select * from read_parquet($boxes) where image_key in (
            select image_key from read_parquet($images)
            where list_contains($roles, role)
        )
        """,
        "image_key, box_id",
    ),
    (
        "coverage",
        GROUP_COVERAGE_SCHEMA,
        """
        select * from read_parquet($coverage) where image_key in (
            select image_key from read_parquet($images)
            where list_contains($roles, role)
        )
        """,
        "image_key, class_name",
    ),
)


class IdenticalReleaseError(RuntimeError):
    pass


def list_release_numbers(paths: CvLakePaths) -> list[int]:
    """List every release that is complete, lowest first."""
    releases_dir = paths.gold_release_dir(0).parent
    if not releases_dir.exists():
        return []
    return sorted(
        int(path.name)
        for path in releases_dir.iterdir()
        # A failed move leaves a staging directory with a manifest.
        if path.name.isdigit() and (path / RELEASE_MANIFEST).exists()
    )


def read_release_manifest(paths: CvLakePaths, release: int) -> ReleaseManifest:
    return read_manifest(
        path=paths.gold_release_dir(release) / RELEASE_MANIFEST, model=ReleaseManifest
    )


def release_group_dir(*, release_dir: UPath, group: str) -> UPath:
    return release_dir / group


def read_gold_group_build(
    *, paths: CvLakePaths, group: str, build_id: str
) -> GoldGroupManifest:
    manifest = read_whole_build(
        layer_dir=paths.gold_group_dir(group),
        build_id=build_id,
        model=GoldGroupManifest,
    )
    if manifest is None:
        raise FileNotFoundError(
            f"The lake holds no whole build {build_id} of gold/{group}. Materialize "
            "it again."
        )
    return manifest


def write_eval_release(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    gold_build_ids: Mapping[str, str],
    created_at: datetime,
) -> ReleaseManifest:
    """Copy the val and test rows of the given build of each group into a release."""
    if not gold_build_ids:
        raise ValueError("A release needs at least one gold group.")
    numbers = list_release_numbers(paths)
    release = numbers[-1] + 1 if numbers else 1
    release_dir = paths.gold_release_dir(release)
    # A release takes its final name when it is complete, so a run that fails leaves
    # no release behind.
    staging_dir = release_dir.with_name(f".{release_dir.name}.staging")
    remove_tree(staging_dir)

    groups: list[ReleaseGroup] = []
    files: list[ReleaseFile] = []
    fingerprints: list[str] = []
    with store.duckdb() as connection:
        for group, build_id in sorted(gold_build_ids.items()):
            gold = read_gold_group_build(paths=paths, group=group, build_id=build_id)
            groups.append(
                ReleaseGroup(
                    group=group,
                    gold_build_id=gold.build_id,
                    gold_code_version=gold.code_version,
                    inputs=gold.inputs,
                )
            )
            source_dir = paths.gold_group_build_dir(group=group, build_id=build_id)
            parameters: dict[str, object] = {
                name: str(gold_group_table_file(build_dir=source_dir, table=name))
                for name in ("images", "boxes", "coverage")
            }
            parameters["roles"] = EVAL_ROLES
            for table, schema, query, order in _RELEASED_TABLES:
                target = gold_group_table_file(
                    build_dir=release_group_dir(release_dir=staging_dir, group=group),
                    table=table,
                )
                reader = connection.execute(
                    query=f"select * from ({query}) order by {order}",
                    parameters={
                        name: parameters[name]
                        for name in ("images", "boxes", "coverage", "roles")
                        if f"${name}" in query
                    },
                ).to_arrow_reader(ROWS_PER_ROW_GROUP)
                with open_parquet_writer(path=target, schema=schema) as writer:
                    for batch in reader:
                        writer.write_batch(batch.select(schema.names).cast(schema))
                # An object store has no file modes.
                if is_local(target):
                    target.chmod(_READ_ONLY)
                files.append(
                    ReleaseFile(
                        path=target.relative_to(staging_dir).as_posix(),
                        size=target.stat().st_size,
                        sha256=compute_sha256(target),
                    )
                )
                fingerprints.append(
                    f"{group}/{table}="
                    + compute_rows_fingerprint(
                        connection=connection, path=target, order=order
                    )
                )
    rows_fingerprint = hashlib.sha256("\n".join(fingerprints).encode()).hexdigest()
    if numbers:
        last = read_release_manifest(paths=paths, release=numbers[-1])
        if last.rows_fingerprint == rows_fingerprint:
            remove_tree(staging_dir)
            raise IdenticalReleaseError(
                f"The val and test rows are those of release {numbers[-1]}. A new "
                "release would hold the same rows."
            )

    manifest = ReleaseManifest(
        release=release,
        created_at=created_at,
        format_version=RELEASE_FORMAT_VERSION,
        files=files,
        groups=groups,
        rows_fingerprint=rows_fingerprint,
    )
    write_manifest(path=staging_dir / RELEASE_MANIFEST, manifest=manifest)
    move_tree(source=staging_dir, target=release_dir)
    return manifest


def compute_rows_fingerprint(
    *, connection: duckdb.DuckDBPyConnection, path: UPath, order: str
) -> str:
    """Digest the rows of a file in their order, as JSON text."""
    row = connection.execute(
        query=f"""
        select sha256(
            coalesce(string_agg(to_json(t)::varchar, chr(10) order by {order}), '')
        )
        from read_parquet($path) t
        """,
        parameters={"path": str(path)},
    ).fetchone()
    if row is None:
        raise ValueError(f"{path} gives no digest.")
    return row[0]


def find_changed_release_files(paths: CvLakePaths) -> list[str]:
    """Return every file of every release that is not what its manifest pins."""
    changed: list[str] = []
    for release in list_release_numbers(paths):
        release_dir = paths.gold_release_dir(release)
        for pinned in read_release_manifest(paths=paths, release=release).files:
            path = release_dir / pinned.path
            if not path.exists() or compute_sha256(path) != pinned.sha256:
                changed.append(f"{release:04d}/{pinned.path}")
    return changed


def compute_sha256(path: UPath) -> str:
    digest = hashlib.sha256()
    with path.open(mode="rb") as handle:
        while chunk := handle.read(READ_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
