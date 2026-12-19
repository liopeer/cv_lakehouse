#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The embedding check of an uplift: the crop vector agrees with the finer class."""

import duckdb
import numpy as np
import pyarrow as pa
import pytest

from lakehouse_cv.contract.class_embeddings import CLASS_EMBEDDING_SCHEMA
from lakehouse_cv.contract.media_tables import CROP_SQL
from lakehouse_cv.transforms.uplift_embedding_check import (
    CandidateScore,
    CropKey,
    EmbeddingIndex,
    UpliftCheckTally,
    UpliftDecision,
    UpliftOutcome,
    check_uplift,
)

COARSE = "person.n.01"
FINE = "baby.n.01"
FINER = "newborn.n.01"
CLASS_VECTORS = {
    COARSE: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    FINE: np.array([0.0, 1.0, 0.0], dtype=np.float32),
    FINER: np.array([0.0, 0.0, 1.0], dtype=np.float32),
}


def _crop(x: float, y: float, z: float) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float32)


def test_a_fine_class_within_the_margin_passes() -> None:
    decision = check_uplift(
        crop_vector=_crop(0.62, 0.6, 0.0),
        coarse=COARSE,
        fine_candidates=[FINE],
        class_vectors=CLASS_VECTORS,
        margin=0.03,
    )

    assert decision.class_name == FINE
    assert decision.outcome == UpliftOutcome.ACCEPTED
    assert decision.rejected == ()
    assert decision.accepted is not None
    assert decision.accepted.gap == pytest.approx(
        (0.6 - 0.62) / np.hypot(0.62, 0.6), abs=1e-6
    )


def test_a_fine_class_beyond_the_margin_fails_and_the_box_stays_coarse() -> None:
    decision = check_uplift(
        crop_vector=_crop(0.8, 0.2, 0.0),
        coarse=COARSE,
        fine_candidates=[FINE],
        class_vectors=CLASS_VECTORS,
        margin=0.03,
    )

    assert decision.class_name == COARSE
    assert decision.outcome == UpliftOutcome.REJECTED
    assert [score.fine for score in decision.rejected] == [FINE]
    assert decision.accepted is None


def test_the_second_candidate_passes_when_the_most_specific_fails() -> None:
    decision = check_uplift(
        crop_vector=_crop(0.6, 0.6, 0.1),
        coarse=COARSE,
        fine_candidates=[FINER, FINE],
        class_vectors=CLASS_VECTORS,
        margin=0.03,
    )

    assert decision.class_name == FINE
    assert decision.outcome == UpliftOutcome.ACCEPTED
    assert [score.fine for score in decision.rejected] == [FINER]
    assert [score.fine for score in decision.scores] == [FINER, FINE]


def test_no_crop_vector_skips_the_check_and_takes_the_most_specific() -> None:
    decision = check_uplift(
        crop_vector=None,
        coarse=COARSE,
        fine_candidates=[FINER, FINE],
        class_vectors=CLASS_VECTORS,
        margin=0.03,
    )

    assert decision == UpliftDecision(
        class_name=FINER, outcome=UpliftOutcome.NO_CROP_VECTOR
    )


def test_no_coarse_class_vector_skips_the_check() -> None:
    decision = check_uplift(
        crop_vector=_crop(1.0, 0.0, 0.0),
        coarse=COARSE,
        fine_candidates=[FINE],
        class_vectors={FINE: CLASS_VECTORS[FINE]},
        margin=0.03,
    )

    assert decision == UpliftDecision(
        class_name=FINE, outcome=UpliftOutcome.NO_CLASS_VECTOR
    )


def test_a_candidate_without_a_class_vector_takes_the_uplift() -> None:
    decision = check_uplift(
        crop_vector=_crop(1.0, 0.0, 0.0),
        coarse=COARSE,
        fine_candidates=[FINER, FINE],
        class_vectors={COARSE: CLASS_VECTORS[COARSE], FINER: CLASS_VECTORS[FINER]},
        margin=0.03,
    )

    assert decision.class_name == FINE
    assert decision.outcome == UpliftOutcome.NO_CLASS_VECTOR
    assert [score.fine for score in decision.rejected] == [FINER]


def test_the_class_vector_is_the_normalised_mean_of_its_prompts() -> None:
    table = pa.Table.from_pylist(
        mapping=[
            {
                "class_name": COARSE,
                "template": template,
                "prompt": template,
                "embedding_model": "mobileclip_s0",
                "embedding_version": "1",
                "embedding": vector,
            }
            for template, vector in (
                ("display_name", [1.0, 0.0, 0.0]),
                ("gloss", [0.0, 1.0, 0.0]),
            )
        ],
        schema=CLASS_EMBEDDING_SCHEMA,
    )

    index = EmbeddingIndex.from_class_embeddings(table)

    np.testing.assert_allclose(
        index.class_vectors[COARSE], [2**-0.5, 2**-0.5, 0.0], rtol=1e-6
    )
    assert (
        index.find_crop_vector(CropKey(sha256="a", x=0, y=0, width=1, height=1)) is None
    )


@pytest.mark.parametrize(
    ("x", "y", "w", "h"),
    [
        (10.0, 20.0, 30.0, 40.0),
        (10.5, 11.5, 2.5, 3.5),
        (0.4, 0.2, 0.3, 0.2),
        (399.6, 199.7, 0.3, 0.2),
        (12.49999, 7.50001, 99.5, 0.49),
    ],
)
def test_the_crop_key_rounds_as_the_crop_writer(
    x: float, y: float, w: float, h: float
) -> None:
    (row,) = (
        duckdb.connect()
        .execute(
            query=f"select {CROP_SQL} from (select $x as x, $y as y, $w as w, $h as h)",
            parameters={"x": x, "y": y, "w": w, "h": h},
        )
        .fetchall()
    )

    key = CropKey.rounded_from_box(sha256="a", x=x, y=y, w=w, h=h)

    assert row == (key.x, key.y, key.width, key.height)


def test_the_tally_counts_outcomes_and_gaps() -> None:
    tally = UpliftCheckTally()
    score = CandidateScore(fine=FINE, cos_fine=0.2, cos_coarse=0.3)

    tally.record(
        [
            UpliftDecision(
                class_name=COARSE, outcome=UpliftOutcome.REJECTED, rejected=(score,)
            ),
            UpliftDecision(class_name=FINE, outcome=UpliftOutcome.NO_CROP_VECTOR),
        ]
    )

    summary = tally.summarize()
    assert summary["checked"] == 1
    assert summary["rejected"] == 1
    assert summary["skipped_no_crop_vector"] == 1
    assert summary["rejected_candidates"] == 1
    assert summary["gap_quantiles"]["p50"] == pytest.approx(-0.1)
