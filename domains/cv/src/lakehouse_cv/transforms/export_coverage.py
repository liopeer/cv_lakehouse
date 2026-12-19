#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Decide an image of an export, and its LVIS fields, by the coverage policy.

`neg_category_ids` lists the targets that the image has none of. A box missing there
teaches background. `not_exhaustive_category_ids` lists the targets with boxes that miss
some instances. Every other target without a box is unknown. See ADR 0027.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.export_specs import CoveragePolicy, ExportFilters
from lakehouse_cv.transforms.export_collapse import ExportBox


@dataclass(frozen=True)
class ImageLabels:
    # Sorted by box id.
    boxes: tuple[ExportBox, ...]
    # The targets in the order of the export.
    neg_targets: tuple[str, ...]
    not_exhaustive_targets: tuple[str, ...]
    # The targets without a claim, as the policy saw them.
    unknown_targets: tuple[str, ...]
    dropped_licence: int
    dropped_small: int
    dropped_contested: int
    contested_kept: int


def label_image(
    *,
    policy: CoveragePolicy,
    filters: ExportFilters,
    targets: Sequence[str],
    statuses: Mapping[str, CoverageStatus],
    boxes: Sequence[ExportBox],
    image_commercial_use: bool,
) -> ImageLabels | None:
    """Return the labels of one image, or None when the image leaves the export.

    A target without a status is unknown.
    """
    if filters.commercial_use and not image_commercial_use:
        return None
    kept = list(boxes)
    demoted: set[str] = set()
    if filters.commercial_use:
        demoted = {box.target for box in kept if not box.commercial_use}
        kept = [box for box in kept if box.commercial_use]
    dropped_licence = len(boxes) - len(kept)
    small = [box for box in kept if min(box.w, box.h) < filters.min_box_side_px]
    sized = [box for box in kept if min(box.w, box.h) >= filters.min_box_side_px]
    dropped_small = len(small)
    demoted |= {box.target for box in small}
    if policy == CoveragePolicy.STRICT:
        final = [box for box in sized if not box.contested]
    else:
        final = sized
    dropped_contested = len(sized) - len(final)

    resolved = {
        target: CoverageStatus.PARTIAL if target in demoted else statuses.get(target)
        for target in targets
    }
    boxed = {box.target for box in final}
    neg: list[str] = []
    not_exhaustive: list[str] = []
    for target in targets:
        status = resolved[target]
        has_box = target in boxed
        if policy == CoveragePolicy.STRICT:
            if status == CoverageStatus.EXHAUSTIVE or (
                status == CoverageStatus.ABSENT and not has_box
            ):
                if not has_box:
                    neg.append(target)
            else:
                return None
        elif policy == CoveragePolicy.LENIENT:
            if has_box:
                continue
            if target in demoted:
                not_exhaustive.append(target)
            else:
                neg.append(target)
        elif has_box:
            if status != CoverageStatus.EXHAUSTIVE:
                not_exhaustive.append(target)
        elif status in (CoverageStatus.EXHAUSTIVE, CoverageStatus.ABSENT):
            neg.append(target)
    return ImageLabels(
        boxes=tuple(sorted(final, key=lambda box: box.box_id)),
        neg_targets=tuple(neg),
        not_exhaustive_targets=tuple(not_exhaustive),
        unknown_targets=tuple(target for target in targets if resolved[target] is None),
        dropped_licence=dropped_licence,
        dropped_small=dropped_small,
        dropped_contested=dropped_contested,
        contested_kept=sum(box.contested for box in final),
    )
