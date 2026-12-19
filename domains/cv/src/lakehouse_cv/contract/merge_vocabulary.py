#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The words that a merged box and a finding of the merge carry."""

from __future__ import annotations

from enum import StrEnum


class BoxResolution(StrEnum):
    # No box of another set matched.
    SINGLE = "single"
    # Boxes of other sets matched. The class is the class of the winner.
    MATCHED = "matched"
    # A member of a finer class agreed with the winner, so the box takes its class.
    UPLIFTED = "uplifted"
    # A curator drew or confirmed the box.
    CURATED = "curated"


class FindingCheck(StrEnum):
    # A more trusted set covers the class on the image and has no box there.
    CONTESTED = "contested"
    # Two sets box the same object as sibling classes, such as car and truck.
    CLASS_CONFLICT = "class_conflict"
