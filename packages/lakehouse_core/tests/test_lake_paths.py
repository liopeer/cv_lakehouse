#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
from upath import UPath

from lakehouse_core.lake_paths import LakePaths


def test_each_layer_and_group_has_its_own_directory() -> None:
    paths = LakePaths(UPath("memory://lake"))
    assert paths.bronze_dir("coco") == UPath("memory://lake/bronze/coco")
    assert paths.silver_dir("coco") == UPath("memory://lake/silver/coco")
    assert paths.gold_dir() == UPath("memory://lake/gold")
    assert paths.exports_dir("person_head") == UPath(
        "memory://lake/exports/person_head"
    )
    assert paths.config_dir("classes") == UPath("memory://lake/config/classes")
    assert paths.media_dir("images") == UPath("memory://lake/media/images")
    assert paths.studio_dir("coco_events") == UPath("memory://lake/studio/coco_events")
