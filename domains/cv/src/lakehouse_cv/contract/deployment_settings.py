#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The settings that the deployment repository mounts as files. See ADR 0025.

The content of a settings file is its validated model, defaults included. Comments, the
key order and the spaces of the YAML file are no part of it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The annotation set of the curator edits. It always wins, so it takes no rank.
CURATED_DATASET = "curated"
TRUST_FILE = "trust.yaml"
STUDIO_FILE = "studio.yaml"
EXPORT_SPEC_SUFFIX = ".yaml"


class TrustRank(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: str
    # The root of the class subtree. None is the default of the set.
    class_name: str | None
    rank: int


class ClassOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    class_name: str
    match_iou: float | None = Field(default=None, gt=0.0, le=1.0)
    uplift_iou: float | None = Field(default=None, gt=0.0, le=1.0)


class TrustSettings(BaseModel):
    """The trust of each annotation set per class subtree, and the IoU thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_iou: float = Field(default=0.70, gt=0.0, le=1.0)
    uplift_iou: float = Field(default=0.85, gt=0.0, le=1.0)
    ranks: list[TrustRank] = Field(default_factory=list)
    class_overrides: list[ClassOverride] = Field(default_factory=list)

    @model_validator(mode="after")
    def reject_repeated_and_curated_ranks(self) -> Self:
        seen: set[tuple[str, str | None]] = set()
        for rank in self.ranks:
            if rank.dataset == CURATED_DATASET:
                raise ValueError(
                    f"{CURATED_DATASET} takes no rank: it always wins over every set."
                )
            key = (rank.dataset, rank.class_name)
            if key in seen:
                raise ValueError(f"Two ranks name the set and the class {key}.")
            seen.add(key)
        overridden = [override.class_name for override in self.class_overrides]
        repeated = sorted({name for name in overridden if overridden.count(name) > 1})
        if repeated:
            raise ValueError(f"Two class overrides name {repeated}.")
        return self


class StudioClassSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # The classes that a gold dataset in LightlyStudio shows. None means the union of
    # the target classes of every export spec.
    classes: list[str] | None = None


class ExportSpecDraft(BaseModel):
    """The fields of an export spec that every reader needs.

    The export milestone replaces it with a strict model, so it keeps every other field.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    # Each target class and the synsets whose subtrees it takes.
    classes: dict[str, list[str]]


def dump_canonical_json(model: BaseModel) -> bytes:
    return json.dumps(
        model.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def hash_canonical_content(model: BaseModel) -> str:
    return hashlib.sha256(dump_canonical_json(model)).hexdigest()
