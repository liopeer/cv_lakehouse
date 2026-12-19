#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Check an uplift of a gold box against its crop vector. See ADR 0030.

A finer class passes when the crop is no farther from its text vector than from the
text vector of the coarse class, less a margin.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Self

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from lakehouse_cv.contract.silver_tables import EMBEDDING_COLUMN

GAP_QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)

type Vector = NDArray[np.float32]


class UpliftOutcome(StrEnum):
    # A finer class passed the check.
    ACCEPTED = "accepted"
    # Every finer class failed, so the box keeps the class of the winner.
    REJECTED = "rejected"
    # The coarse class or a finer class has no text vector. The uplift happens.
    NO_CLASS_VECTOR = "skipped_no_class_vector"
    # The winner box has no crop vector. The uplift happens.
    NO_CROP_VECTOR = "skipped_no_crop_vector"
    # The check is off, or `config/class_embeddings` has no build. The uplift happens.
    UNCHECKED = "unchecked"


@dataclass(frozen=True)
class CropKey:
    """A box on the pixel grid, as the crop writer rounds it in `CROP_SQL`."""

    sha256: str
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def rounded_from_box(
        cls, *, sha256: str, x: float, y: float, w: float, h: float
    ) -> Self:
        # Python's `round` rounds half to even, as `round_even` in `CROP_SQL` does.
        return cls(
            sha256=sha256,
            x=min(round(x), math.ceil(x + w) - 1),
            y=min(round(y), math.ceil(y + h) - 1),
            width=max(1, round(w)),
            height=max(1, round(h)),
        )


@dataclass(frozen=True)
class CandidateScore:
    fine: str
    cos_fine: float
    cos_coarse: float

    @property
    def gap(self) -> float:
        return self.cos_fine - self.cos_coarse


@dataclass(frozen=True)
class UpliftDecision:
    # The class that the box takes.
    class_name: str
    outcome: UpliftOutcome
    # The candidates that failed, most specific first.
    rejected: tuple[CandidateScore, ...] = ()
    accepted: CandidateScore | None = None

    @property
    def scores(self) -> tuple[CandidateScore, ...]:
        accepted = () if self.accepted is None else (self.accepted,)
        return (*self.rejected, *accepted)


@dataclass(frozen=True)
class EmbeddingIndex:
    # L2-normalised.
    class_vectors: Mapping[str, Vector]
    crop_vectors: Mapping[CropKey, Vector] = field(default_factory=dict)

    @classmethod
    def from_class_embeddings(cls, class_embeddings: pa.Table) -> Self:
        """Take the L2-normalised mean of the prompt vectors of each class."""
        sums: dict[str, Vector] = {}
        for name, vector in zip(
            class_embeddings.column("class_name").to_pylist(),
            class_embeddings.column(EMBEDDING_COLUMN).to_pylist(),
            strict=True,
        ):
            row = np.asarray(vector, dtype=np.float32)
            sums[name] = sums[name] + row if name in sums else row
        return cls(
            class_vectors={
                name: normalized
                for name, total in sorted(sums.items())
                if (normalized := _normalize(total)) is not None
            }
        )

    def with_crop_vectors(self, crop_vectors: Mapping[CropKey, Vector]) -> Self:
        return replace(self, crop_vectors=crop_vectors)

    def find_crop_vector(self, key: CropKey) -> Vector | None:
        return self.crop_vectors.get(key)


def check_uplift(
    *,
    crop_vector: Vector | None,
    coarse: str,
    fine_candidates: Sequence[str],
    class_vectors: Mapping[str, Vector],
    margin: float,
) -> UpliftDecision:
    """Take the first candidate whose cosine is at least the coarse cosine less margin.

    The candidates come most specific first. A missing vector skips the check, and the
    most specific candidate that is still open wins.
    """
    if not fine_candidates:
        raise ValueError(f"An uplift of {coarse} needs a finer class.")
    normalized = None if crop_vector is None else _normalize(crop_vector)
    if normalized is None:
        return UpliftDecision(
            class_name=fine_candidates[0], outcome=UpliftOutcome.NO_CROP_VECTOR
        )
    coarse_vector = class_vectors.get(coarse)
    if coarse_vector is None:
        return UpliftDecision(
            class_name=fine_candidates[0], outcome=UpliftOutcome.NO_CLASS_VECTOR
        )
    cos_coarse = float(normalized @ coarse_vector)
    rejected: list[CandidateScore] = []
    for fine in fine_candidates:
        fine_vector = class_vectors.get(fine)
        if fine_vector is None:
            return UpliftDecision(
                class_name=fine,
                outcome=UpliftOutcome.NO_CLASS_VECTOR,
                rejected=tuple(rejected),
            )
        score = CandidateScore(
            fine=fine, cos_fine=float(normalized @ fine_vector), cos_coarse=cos_coarse
        )
        if score.cos_fine >= cos_coarse - margin:
            return UpliftDecision(
                class_name=fine,
                outcome=UpliftOutcome.ACCEPTED,
                rejected=tuple(rejected),
                accepted=score,
            )
        rejected.append(score)
    return UpliftDecision(
        class_name=coarse, outcome=UpliftOutcome.REJECTED, rejected=tuple(rejected)
    )


def describe_rejection(*, coarse: str, score: CandidateScore, margin: float) -> str:
    return (
        f"from {coarse} to {score.fine}: cos_fine {score.cos_fine:.4f}, "
        f"cos_coarse {score.cos_coarse:.4f}, margin {margin:.4f}"
    )


@dataclass
class UpliftCheckTally:
    """The outcomes of every uplift of one gold build, and the gaps of every score."""

    outcomes: Counter[UpliftOutcome] = field(default_factory=Counter)
    num_rejected_candidates: int = 0
    gaps: list[float] = field(default_factory=list)

    def record(self, decisions: Iterable[UpliftDecision]) -> None:
        for decision in decisions:
            self.outcomes[decision.outcome] += 1
            self.num_rejected_candidates += len(decision.rejected)
            self.gaps += [score.gap for score in decision.scores]

    def summarize(self) -> dict[str, Any]:
        """Count each outcome, and give the quantiles of cos_fine - cos_coarse."""
        gaps = np.asarray(self.gaps, dtype=np.float64)
        return {
            "checked": self.outcomes[UpliftOutcome.ACCEPTED]
            + self.outcomes[UpliftOutcome.REJECTED],
            **{outcome.value: self.outcomes[outcome] for outcome in UpliftOutcome},
            "rejected_candidates": self.num_rejected_candidates,
            "num_gaps": len(self.gaps),
            "gap_quantiles": (
                {
                    f"p{round(q * 100):02d}": round(float(np.quantile(gaps, q)), 4)
                    for q in GAP_QUANTILES
                }
                if self.gaps
                else {}
            ),
        }


def _normalize(vector: Vector) -> Vector | None:
    norm = float(np.linalg.norm(vector))
    return None if norm == 0.0 or not math.isfinite(norm) else vector / norm
