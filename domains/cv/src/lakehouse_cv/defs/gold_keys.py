#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The asset key of each gold group. The settings sensor selects them, so they live
apart from the gold assets."""

import dagster as dg

from lakehouse_cv.contract.pixel_groups import PixelGroup

GOLD_GROUP_KEYS: dict[PixelGroup, dg.AssetKey] = {
    group: dg.AssetKey(["gold", group.value]) for group in PixelGroup
}
