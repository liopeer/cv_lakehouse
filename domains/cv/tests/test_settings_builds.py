#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""A settings build pins the canonical content, so only a change of content counts."""

from pathlib import Path

import pytest
from upath import UPath
from yaml import YAMLError

from lakehouse_cv.contract.deployment_settings import TrustSettings
from lakehouse_cv.contract.manifests import SETTINGS_MANIFEST, SettingsManifest
from lakehouse_cv.transforms.layer_builds import read_build_manifest
from lakehouse_cv.transforms.settings_builds import (
    SETTINGS_JSON,
    pin_settings,
    read_settings_build,
    read_settings_file,
)

TRUST = """\
match_iou: 0.7
ranks:
  - {dataset: coco, class_name: null, rank: 50}
  - {dataset: lvis, class_name: null, rank: 60}
"""

# The same content: other key order, other spaces, a comment and an explicit default.
TRUST_REWRITTEN = """\
# The trust of the sets.
ranks:
  - rank: 50
    dataset: coco
    class_name: null
  - {rank: 60, class_name: null, dataset: lvis}
uplift_iou: 0.85
match_iou: 0.70
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_comments_and_key_order_keep_the_sha256(tmp_path: Path) -> None:
    first = read_settings_file(
        path=_write(tmp_path / "a.yaml", TRUST), model=TrustSettings
    )
    second = read_settings_file(
        path=_write(tmp_path / "b.yaml", TRUST_REWRITTEN), model=TrustSettings
    )
    assert first.sha256 != second.sha256
    assert first.canonical_sha256 == second.canonical_sha256


def test_a_changed_value_gives_a_new_sha256(tmp_path: Path) -> None:
    first = read_settings_file(
        path=_write(tmp_path / "a.yaml", TRUST), model=TrustSettings
    )
    changed = read_settings_file(
        path=_write(tmp_path / "b.yaml", TRUST.replace("0.7", "0.75")),
        model=TrustSettings,
    )
    assert first.canonical_sha256 != changed.canonical_sha256


def test_a_repeated_key_fails(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.yaml", "match_iou: 0.7\nmatch_iou: 0.8\n")
    with pytest.raises(YAMLError, match="repeated keys"):
        read_settings_file(path=path, model=TrustSettings)


def test_pin_twice_writes_once(tmp_path: Path) -> None:
    layer_dir = UPath(tmp_path / "lake" / "config" / "trust")
    first_source = read_settings_file(
        path=_write(tmp_path / "a.yaml", TRUST), model=TrustSettings
    )
    first = pin_settings(layer_dir=layer_dir, source=first_source, code_version="1")
    assert not first.is_reused
    assert first.manifest.build_id == first_source.canonical_sha256
    settings_path = layer_dir / "builds" / first.manifest.build_id / SETTINGS_JSON
    written_at = settings_path.stat().st_mtime_ns

    second = pin_settings(
        layer_dir=layer_dir,
        source=read_settings_file(
            path=_write(tmp_path / "b.yaml", TRUST_REWRITTEN), model=TrustSettings
        ),
        code_version="1",
    )
    assert second.is_reused
    assert settings_path.stat().st_mtime_ns == written_at
    manifest = read_build_manifest(
        path=layer_dir / SETTINGS_MANIFEST, model=SettingsManifest
    )
    assert manifest is not None
    assert manifest.source_sha256 == first_source.sha256
    assert (
        read_settings_build(
            layer_dir=layer_dir, build_id=manifest.build_id, model=TrustSettings
        )
        == first_source.settings
    )


def test_a_changed_copy_fails_the_read(tmp_path: Path) -> None:
    layer_dir = UPath(tmp_path / "lake" / "config" / "trust")
    source = read_settings_file(
        path=_write(tmp_path / "a.yaml", TRUST), model=TrustSettings
    )
    build = pin_settings(layer_dir=layer_dir, source=source, code_version="1")
    settings_path = layer_dir / "builds" / build.manifest.build_id / SETTINGS_JSON
    settings_path.write_text(settings_path.read_text().replace("0.7", "0.6"))
    with pytest.raises(ValueError, match="holds the content"):
        read_settings_build(
            layer_dir=layer_dir, build_id=build.manifest.build_id, model=TrustSettings
        )


class _TrustWithNewDefault(TrustSettings):
    max_members: int = 4


def test_a_new_default_changes_the_sha256_and_reads_an_old_build(
    tmp_path: Path,
) -> None:
    layer_dir = UPath(tmp_path / "lake" / "config" / "trust")
    path = _write(tmp_path / "a.yaml", TRUST)
    old = read_settings_file(path=path, model=TrustSettings)
    new = read_settings_file(path=path, model=_TrustWithNewDefault)
    assert old.canonical_sha256 != new.canonical_sha256
    build = pin_settings(layer_dir=layer_dir, source=old, code_version="1")
    settings = read_settings_build(
        layer_dir=layer_dir,
        build_id=build.manifest.build_id,
        model=_TrustWithNewDefault,
    )
    assert settings.max_members == 4
