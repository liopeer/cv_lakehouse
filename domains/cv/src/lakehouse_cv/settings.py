#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Settings and path layout for the CV lake."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict
from upath import UPath

from lakehouse_core.lake_paths import LakePaths
from lakehouse_core.lake_settings import LakeSettings
from lakehouse_cv.contract.manifests import build_dir


class CvSettings(LakeSettings):
    """Read the configuration from the environment.

    Every field maps to an environment variable with the prefix CV_LAKEHOUSE_. For
    example, CV_LAKEHOUSE_ROOT sets the root.
    """

    model_config = SettingsConfigDict(
        env_prefix="CV_LAKEHOUSE_",
        env_file=".env",
        extra="ignore",
    )

    # `host:port` of the MobileCLIP gRPC server in `triton/`, such as localhost:8011.
    # Unset fails the embeddings assets. Silver and gold build without it.
    triton_url: str | None = None
    # The export of `studio/`, such as http://studio-sync:8002. Unset means that the
    # corrections assets fetch nothing, so a lake with no LightlyStudio still builds.
    studio_export_url: str | None = None
    # The settings directory that the deployment repository mounts, such as
    # /etc/cv-lakehouse/settings. Unset fails the settings assets. See ADR 0025.
    settings_dir: str | None = None
    # The export specs, one YAML file each. Unset means `<settings_dir>/export_specs`.
    export_specs_dir: str | None = None
    # The image files that the media assets read and hash at the same time.
    media_read_workers: int = Field(default=32, ge=1, le=256)


class CvLakePaths(LakePaths):
    """Add the directories that only the CV lake has."""

    def corrections_dir(self, name: str) -> UPath:
        return self.root / "bronze" / f"{name}_corrections"

    def embeddings_dir(self, name: str) -> UPath:
        return self.root / "silver" / f"{name}_embeddings"

    def export_spec_dir(self, spec: str) -> UPath:
        return self.config_dir("export_specs") / spec

    def export_build_dir(self, *, spec: str, build_id: str) -> UPath:
        return build_dir(layer_dir=self.exports_dir(spec), build_id=build_id)

    def export_release_dir(self, *, spec: str, release: int) -> UPath:
        return self.exports_dir(spec) / "releases" / f"r{release:04d}"

    def gold_build_dir(self, build_id: str) -> UPath:
        return build_dir(layer_dir=self.gold_dir(), build_id=build_id)

    def gold_group_dir(self, group: str) -> UPath:
        return self.gold_dir() / group

    def gold_group_build_dir(self, *, group: str, build_id: str) -> UPath:
        return build_dir(layer_dir=self.gold_group_dir(group), build_id=build_id)

    def gold_release_dir(self, release: int) -> UPath:
        return self.gold_dir() / "releases" / f"{release:04d}"
