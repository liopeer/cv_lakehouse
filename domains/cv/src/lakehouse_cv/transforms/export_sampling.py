#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Sample the splits of an export by the hash rank of each image.

The rank depends on the seed and the image key only, so a larger count keeps every image
of a smaller one. The splits fill in the order test, val, train, and an image goes to
one split only. See ADR 0027.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from lakehouse_cv.contract.export_specs import (
    CoveragePolicy,
    ExportSpec,
    SourceSelection,
)
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.transforms.export_coverage import ImageLabels

OVERLAP_EXAMPLES = 5


@dataclass(frozen=True)
class CandidateImage:
    image_key: str
    group: str
    # The merged role of gold.
    role: SplitRole


@dataclass(frozen=True)
class SelectedImage:
    image: CandidateImage
    labels: ImageLabels


class ImageLabeler(Protocol):
    def __call__(
        self, *, image: CandidateImage, policy: CoveragePolicy
    ) -> ImageLabels | None:
        """Return the labels of the image, or None when the policy leaves it out."""
        ...


class TooFewImagesError(ValueError):
    def __init__(
        self, *, spec: str, split: SplitRole, group: str, asked: int, eligible: int
    ) -> None:
        super().__init__(
            f"The split {split} of the export {spec} asks {asked} images of the group "
            f"{group}, and {eligible} are eligible."
        )
        self.spec = spec
        self.split = split
        self.group = group
        self.asked = asked
        self.eligible = eligible


class OverlappingSplitsError(ValueError):
    pass


def rank_image(*, seed: int, image_key: str) -> str:
    return hashlib.sha256(f"{seed}\0{image_key}".encode()).hexdigest()


def fill_splits(
    *,
    spec: ExportSpec,
    candidates_by_group: Mapping[str, Sequence[CandidateImage]],
    label: ImageLabeler,
) -> dict[SplitRole, list[SelectedImage]]:
    """Fill each split of the spec, and check that no image is in two splits.

    A source walks the images of its group by rank, and calls `label` only on an image
    that it can take. An image key in two groups goes to the first source that takes it.
    """
    ranked: dict[str, list[CandidateImage]] = {}
    taken: set[str] = set()
    splits: dict[SplitRole, list[SelectedImage]] = {}
    for role, split in spec.splits.in_fill_order():
        selected: list[SelectedImage] = []
        for source in split.sources:
            group = source.group.value
            if group not in ranked:
                ranked[group] = sorted(
                    candidates_by_group.get(group, ()),
                    key=lambda image: rank_image(
                        seed=spec.seed, image_key=image.image_key
                    ),
                )
            asked = None if source.images == "all" else source.images
            count = 0
            for image in ranked[group]:
                if count == asked:
                    break
                if image.image_key in taken:
                    continue
                if source.roles is not None and image.role not in source.roles:
                    continue
                labels = label(image=image, policy=split.coverage)
                if labels is None:
                    continue
                if source.select == SourceSelection.WITH_CLASSES and not labels.boxes:
                    continue
                taken.add(image.image_key)
                selected.append(SelectedImage(image=image, labels=labels))
                count += 1
            if asked is not None and count < asked:
                raise TooFewImagesError(
                    spec=spec.name, split=role, group=group, asked=asked, eligible=count
                )
        splits[role] = selected
    assert_disjoint_splits(
        {
            role: [image.image.image_key for image in images]
            for role, images in splits.items()
        }
    )
    return splits


def assert_disjoint_splits(image_keys_by_split: Mapping[str, Collection[str]]) -> None:
    """Fail when an image key is in two splits, or twice in one split."""
    split_of: dict[str, str] = {}
    overlaps: list[str] = []
    for split, image_keys in image_keys_by_split.items():
        for image_key in image_keys:
            if image_key in split_of:
                overlaps.append(f"{image_key} in {split_of[image_key]} and {split}")
            split_of[image_key] = split
    if overlaps:
        raise OverlappingSplitsError(
            f"{len(overlaps)} images are in two splits, such as "
            f"{'; '.join(overlaps[:OVERLAP_EXAMPLES])}."
        )
