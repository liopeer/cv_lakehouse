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
    # The crop vector disagrees with a finer class, so the box does not take it.
    UPLIFT_REJECTED_BY_EMBEDDING = "uplift_rejected_by_embedding"
    # A set claims the class absent on the image, and another set boxes it there.
    ABSENT_WITH_BOX = "absent_with_box"
    # A box of a part lies outside every box of its whole on the image.
    PART_OUTSIDE_PARENT = "part_outside_parent"
    # A box of a whole holds no box of a part that a set covers in full there.
    PARENT_WITHOUT_PART = "parent_without_part"
    # The size of an image in silver differs from the size of its file.
    SIZE_MISMATCH = "size_mismatch"
    # One set holds the same bytes under two file names. Gold takes one of them.
    DUPLICATE_FILE = "duplicate_file"
    # A curator confirmed a box on a reviewed image, and gold holds no such box there.
    REVIEW_BOX_MISSING = "review_box_missing"
