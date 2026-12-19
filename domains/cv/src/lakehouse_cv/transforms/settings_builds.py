#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Validate a settings file of the deployment, and pin its content in the lake.

A downstream asset reads only the copy in the lake, by the build id that Dagster
recorded. The build id is the sha256 of the canonical content, so a comment or a new
key order gives the same build. See ADR 0025.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from upath import UPath

from lakehouse_cv.contract.deployment_settings import (
    dump_canonical_json,
    hash_canonical_content,
)
from lakehouse_cv.contract.manifests import (
    SETTINGS_MANIFEST,
    SettingsManifest,
    build_dir,
)
from lakehouse_cv.transforms.layer_builds import (
    publish_build,
    read_whole_build,
    reuse_whole_build,
)

SETTINGS_JSON = "settings.json"


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject a key that a mapping holds twice. PyYAML keeps the last one silently."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        repeated = sorted({str(key) for key in keys if keys.count(key) > 1})
        if repeated:
            raise yaml.constructor.ConstructorError(
                problem=f"repeated keys {repeated}", problem_mark=node.start_mark
            )
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class SettingsFile[T: BaseModel]:
    path: Path
    size: int
    sha256: str
    settings: T

    @property
    def canonical_sha256(self) -> str:
        return hash_canonical_content(self.settings)


@dataclass(frozen=True)
class SettingsBuild[T: BaseModel]:
    manifest: SettingsManifest
    settings: T
    is_reused: bool


def read_settings_file[T: BaseModel](*, path: Path, model: type[T]) -> SettingsFile[T]:
    content = path.read_bytes()
    data = yaml.load(stream=content, Loader=_UniqueKeyLoader)  # noqa: S506
    return SettingsFile(
        path=path,
        size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        settings=model.model_validate({} if data is None else data),
    )


def pin_settings[T: BaseModel](
    *, layer_dir: UPath, source: SettingsFile[T], code_version: str
) -> SettingsBuild[T]:
    """Write the canonical content to `builds/<sha256>/`, unless a run wrote it."""
    build_id = source.canonical_sha256
    manifest_path = layer_dir / SETTINGS_MANIFEST
    whole = reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=SettingsManifest
    )
    if whole is not None:
        return SettingsBuild(manifest=whole, settings=source.settings, is_reused=True)
    settings_path = build_dir(layer_dir=layer_dir, build_id=build_id) / SETTINGS_JSON
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_bytes(dump_canonical_json(source.settings))
    manifest = SettingsManifest(
        build_id=build_id,
        code_version=code_version,
        source_file=str(source.path),
        source_size=source.size,
        source_sha256=source.sha256,
    )
    publish_build(manifest_path=manifest_path, manifest=manifest)
    return SettingsBuild(manifest=manifest, settings=source.settings, is_reused=False)


def read_settings_build[T: BaseModel](
    *, layer_dir: UPath, build_id: str, model: type[T]
) -> T:
    """Read a pinned settings build, and verify its content against its id."""
    if (
        read_whole_build(layer_dir=layer_dir, build_id=build_id, model=SettingsManifest)
        is None
    ):
        raise FileNotFoundError(
            f"The lake holds no whole settings build {build_id} in {layer_dir}. "
            "Materialize the settings asset again."
        )
    path = build_dir(layer_dir=layer_dir, build_id=build_id) / SETTINGS_JSON
    # The stored bytes are verified, not the model dumped again. A new default in the
    # code then still reads an old build.
    content = path.read_bytes()
    found = hashlib.sha256(content).hexdigest()
    if found != build_id:
        raise ValueError(
            f"{path} holds the content {found}, and its build id is {build_id}."
        )
    return model.model_validate_json(content)
