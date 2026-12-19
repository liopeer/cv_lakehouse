#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The query parameters that select gold rows."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lakehouse_cv.contract.merge_vocabulary import FindingCheck
from lakehouse_cv.contract.split_roles import SplitRole

DRAFT_RELEASE = "draft"
DEFAULT_ROW_LIMIT = 1_000
MAX_ROW_LIMIT = 100_000


class ShardSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # One of `num_shards` shards. An image stays in its shard across gold builds.
    shard: int | None = Field(default=None, ge=0)
    num_shards: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def reject_incomplete_shard(self) -> Self:
        if (self.shard is None) != (self.num_shards is None):
            raise ValueError("Give `shard` and `num_shards` together.")
        if (
            self.shard is not None
            and self.num_shards is not None
            and self.shard >= self.num_shards
        ):
            raise ValueError("`shard` must be less than `num_shards`.")
        return self


class ImageSelection(ShardSelection):
    """Select images. A parameter that is given more than once matches any value."""

    # The gold groups, such as `coco`.
    group: list[str] = Field(default_factory=list)
    # The annotation sets: an image matches when one of them holds it.
    source: list[str] = Field(default_factory=list)
    role: list[SplitRole] = Field(default_factory=list)
    # Which val and test rows: the number of a release, or `draft` for the gold that
    # the curators work on. A request that can return such rows must name one, so no
    # benchmark moves to other rows without a change on its side. Train rows are
    # always those of the current gold.
    release: str | None = Field(default=None, pattern=r"^(draft|[0-9]+)$")
    commercial_use: bool | None = None


class ImageFilter(ImageSelection):
    """Select one page of images."""

    limit: int = Field(default=DEFAULT_ROW_LIMIT, ge=1, le=MAX_ROW_LIMIT)
    # The `next_after` of the page before. Rows come in the order of their key.
    after: str | None = None


class BoxFilter(ImageFilter):
    class_name: list[str] = Field(default_factory=list)
    # Classes that each box maps to: the nearest is_a ancestor or the class itself. A
    # box with none of them above it is left out. `class_name` then names these.
    collapse_to: list[str] = Field(default_factory=list)


class WorkQueueFilter(BaseModel):
    """Select one page of the work queue of one gold group."""

    model_config = ConfigDict(extra="forbid")

    group: str
    # Images with a finding of one of these checks.
    check: list[FindingCheck] = Field(default_factory=list)
    limit: int = Field(default=DEFAULT_ROW_LIMIT, ge=1, le=MAX_ROW_LIMIT)
    # The `next_after` of the page before: the priority of its last row.
    after: int | None = Field(default=None, ge=0)


class SilverFilter(ShardSelection):
    """Select one page of a read-only view of one silver set."""

    limit: int = Field(default=DEFAULT_ROW_LIMIT, ge=1, le=MAX_ROW_LIMIT)
    after: str | None = None
