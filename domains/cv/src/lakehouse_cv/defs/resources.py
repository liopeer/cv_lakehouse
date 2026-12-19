#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The resource that gives every CV asset the lake root and its services."""

import os
from pathlib import Path
from typing import Self

import dagster as dg

from lakehouse_core.lake_resource import LakeResource
from lakehouse_cv.settings import CvLakePaths, CvSettings

STORAGE_OPTIONS_VARIABLE = "CV_LAKEHOUSE_STORAGE_OPTIONS"


class CvLakeResource(LakeResource):
    triton_url: str | None = None
    studio_export_url: str | None = None
    settings_dir: str | None = None
    export_specs_dir: str | None = None
    media_read_workers: int = 32

    @classmethod
    def from_env(cls) -> Self:
        settings = CvSettings()
        return cls(
            root=settings.root,
            # The value holds keys, so it reaches the resource as an EnvVar, which the
            # UI shows by name only.
            storage_options=(
                dg.EnvVar(STORAGE_OPTIONS_VARIABLE)
                if STORAGE_OPTIONS_VARIABLE in os.environ
                else "{}"
            ),
            download_workers=settings.download_workers,
            request_timeout_seconds=settings.request_timeout_seconds,
            disk_lease_path=settings.disk_lease_path,
            duckdb_threads=settings.duckdb_threads,
            duckdb_memory_limit=settings.duckdb_memory_limit,
            triton_url=settings.triton_url,
            studio_export_url=settings.studio_export_url,
            settings_dir=settings.settings_dir,
            export_specs_dir=settings.export_specs_dir,
            media_read_workers=settings.media_read_workers,
        )

    @property
    def paths(self) -> CvLakePaths:
        return CvLakePaths(self.store.root)

    @property
    def settings_root(self) -> Path | None:
        return None if self.settings_dir is None else Path(self.settings_dir)

    @property
    def export_specs_root(self) -> Path | None:
        if self.export_specs_dir is not None:
            return Path(self.export_specs_dir)
        root = self.settings_root
        return None if root is None else root / "export_specs"


defs = dg.Definitions(resources={"lake": CvLakeResource.from_env()})
