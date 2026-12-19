#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#

from collections.abc import Mapping
from dataclasses import dataclass

from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_cv.contract.split_roles import SplitRole


@dataclass(frozen=True)
class DatasetSpec:
    """What a dataset is, and the role in gold of each split.

    The class of each source category is a row of `config/source_class_map.csv`, not
    a field here. Two splits can share a role.
    """

    name: str
    homepage: str
    license: str
    commercial_use: bool
    splits: tuple[str, ...]
    split_roles: Mapping[str, SplitRole]
    notes: str = ""

    def __post_init__(self) -> None:
        if set(self.split_roles) != set(self.splits):
            raise ValueError(f"{self.name} needs one role for each of {self.splits}")

    @property
    def split_roles_sha256_fingerprint(self) -> str:
        """A role change marks gold stale."""
        pairs = sorted(f"{split}={role}" for split, role in self.split_roles.items())
        return sha256_fingerprint([self.name, *pairs])
