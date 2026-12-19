#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The spec of one export, from the deployment settings. See ADR 0027."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.split_roles import SplitRole

EXPORT_NAME_PATTERN = r"^[a-z0-9_]+$"
SYNSET_PATTERN = re.compile(r"^[a-z0-9_.'-]+\.[nvasr]\.[0-9]{2}$")
# The order in which the splits take their images. An image goes to one split only.
SPLIT_FILL_ORDER = (SplitRole.TEST, SplitRole.VAL, SplitRole.TRAIN)
# The LightlyStudio dataset of a spec with `studio: true` is `<spec>_EXPORT`. See ADR
# 0029.
STUDIO_EXPORT_SUFFIX = "_EXPORT"


class CoveragePolicy(StrEnum):
    # An image must cover every target class. A contested box is left out.
    STRICT = "strict"
    # An image stays, and each unknown target class is recorded on it.
    MASK = "mask"
    # An image stays, and every target class counts as covered.
    LENIENT = "lenient"


class SourceSelection(StrEnum):
    # An image with at least one box of a target class.
    WITH_CLASSES = "with_classes"
    # Any image that the coverage policy keeps.
    RANDOM = "random"


class ExportSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: PixelGroup
    # Strict, so that a YAML `yes` is not one image.
    images: Annotated[int, Field(strict=True, gt=0)] | Literal["all"]
    select: SourceSelection = SourceSelection.WITH_CLASSES
    # The merged roles of gold that the source takes. None takes every role.
    roles: list[SplitRole] | None = Field(default=None, min_length=1)


class ExportSplit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    coverage: CoveragePolicy
    sources: list[ExportSource] = Field(min_length=1)


class ExportSplits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    test: ExportSplit | None = None
    val: ExportSplit | None = None
    train: ExportSplit | None = None

    @model_validator(mode="after")
    def reject_no_split(self) -> Self:
        if not self.in_fill_order():
            raise ValueError("An export spec needs at least one split.")
        return self

    def in_fill_order(self) -> list[tuple[SplitRole, ExportSplit]]:
        named = {
            SplitRole.TEST: self.test,
            SplitRole.VAL: self.val,
            SplitRole.TRAIN: self.train,
        }
        return [
            (role, split)
            for role in SPLIT_FILL_ORDER
            if (split := named[role]) is not None
        ]


class ExportFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # True keeps only the images and boxes that allow commercial use.
    commercial_use: bool = False
    # A box with a shorter side leaves the export after the collapse.
    min_box_side_px: float = Field(default=0.0, ge=0.0)


class ExportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=EXPORT_NAME_PATTERN)
    seed: int
    # Each target class and the synsets whose is_a subtrees it takes. The category id of
    # a target is its position in the sorted target names, from 1.
    classes: dict[str, list[str]] = Field(min_length=1)
    filters: ExportFilters = ExportFilters()
    splits: ExportSplits
    # True syncs the export to LightlyStudio as an editable dataset.
    studio: bool = False

    @model_validator(mode="after")
    def reject_bad_classes(self) -> Self:
        problems: list[str] = []
        owner: dict[str, str] = {}
        for target, synsets in self.classes.items():
            if not re.match(EXPORT_NAME_PATTERN, target):
                problems.append(f"The target name {target!r} is not [a-z0-9_]+.")
            if not synsets:
                problems.append(f"The target {target} names no synset.")
            for synset in synsets:
                if not SYNSET_PATTERN.match(synset):
                    problems.append(f"The target {target} names {synset!r}.")
                if synset in owner:
                    problems.append(
                        f"The synset {synset} is in {owner[synset]} and in {target}."
                    )
                owner[synset] = target
        if problems:
            raise ValueError(" ".join(problems))
        return self

    @property
    def target_names(self) -> list[str]:
        return sorted(self.classes)

    @property
    def studio_dataset(self) -> str:
        return name_export_studio_dataset(self.name)

    def root_synset(self, target: str) -> str:
        """Return the first synset of a target. An edit in LightlyStudio takes it."""
        return self.classes[target][0]

    def category_id(self, target: str) -> int:
        return self.target_names.index(target) + 1


def name_export_studio_dataset(spec_name: str) -> str:
    return f"{spec_name}{STUDIO_EXPORT_SUFFIX}"
