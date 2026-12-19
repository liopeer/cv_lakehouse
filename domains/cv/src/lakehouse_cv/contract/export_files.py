#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The files of an export build and of an export release."""

from upath import UPath

from lakehouse_cv.contract.split_roles import SplitRole


def export_split_file(*, export_dir: UPath, split: SplitRole) -> UPath:
    return export_dir / f"{split.value}.json"
