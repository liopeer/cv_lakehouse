#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Each coverage policy fills the LVIS fields of ADR 0027, cell by cell."""

from dataclasses import replace

import pytest

from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.export_specs import CoveragePolicy, ExportFilters
from lakehouse_cv.transforms.export_collapse import ExportBox
from lakehouse_cv.transforms.export_coverage import ImageLabels, label_image
from tests.export_fixture import IMAGE_KEY

EXHAUSTIVE = CoverageStatus.EXHAUSTIVE
ABSENT = CoverageStatus.ABSENT
PARTIAL = CoverageStatus.PARTIAL
STRICT = CoveragePolicy.STRICT
MASK = CoveragePolicy.MASK
LENIENT = CoveragePolicy.LENIENT
NO_FILTERS = ExportFilters()

# The result of one target: left out, neither, neg or not_exhaustive.
LEFT_OUT = "left out"
NEITHER = "neither"
NEG = "neg"
NOT_EXHAUSTIVE = "not exhaustive"


def make_export_box(
    *,
    box_id: str = "b1",
    target: str = "person",
    side: float = 100.0,
    contested: bool = False,
    commercial_use: bool = True,
) -> ExportBox:
    return ExportBox(
        box_id=box_id,
        image_key=IMAGE_KEY,
        target=target,
        class_name="person.n.01",
        dataset="coco",
        x=0.0,
        y=0.0,
        w=side,
        h=side,
        members=(),
        contested=contested,
        commercial_use=commercial_use,
    )


def _describe(labels: ImageLabels | None) -> str:
    if labels is None:
        return LEFT_OUT
    if labels.neg_targets == ("person",):
        return NEG
    if labels.not_exhaustive_targets == ("person",):
        return NOT_EXHAUSTIVE
    return NEITHER


@pytest.mark.parametrize(
    ("status", "has_box", "strict", "mask", "lenient"),
    [
        (EXHAUSTIVE, True, NEITHER, NEITHER, NEITHER),
        (EXHAUSTIVE, False, NEG, NEG, NEG),
        (ABSENT, False, NEG, NEG, NEG),
        (ABSENT, True, LEFT_OUT, NOT_EXHAUSTIVE, NEITHER),
        (PARTIAL, True, LEFT_OUT, NOT_EXHAUSTIVE, NEITHER),
        (PARTIAL, False, LEFT_OUT, NEITHER, NEG),
        (None, True, LEFT_OUT, NOT_EXHAUSTIVE, NEITHER),
        (None, False, LEFT_OUT, NEITHER, NEG),
    ],
)
def test_each_policy_fills_the_table(
    status: CoverageStatus | None, has_box: bool, strict: str, mask: str, lenient: str
) -> None:
    boxes = [make_export_box()] if has_box else []
    statuses = {} if status is None else {"person": status}
    results = {
        policy: _describe(
            label_image(
                policy=policy,
                filters=NO_FILTERS,
                targets=["person"],
                statuses=statuses,
                boxes=boxes,
                image_commercial_use=True,
            )
        )
        for policy in (STRICT, MASK, LENIENT)
    }
    assert results == {STRICT: strict, MASK: mask, LENIENT: lenient}


def test_mask_records_the_unknown_targets() -> None:
    labels = label_image(
        policy=MASK,
        filters=NO_FILTERS,
        targets=["head", "person"],
        statuses={"person": EXHAUSTIVE},
        boxes=[make_export_box()],
        image_commercial_use=True,
    )
    assert labels is not None
    assert labels.unknown_targets == ("head",)
    assert (labels.neg_targets, labels.not_exhaustive_targets) == ((), ())


def test_strict_drops_a_contested_box_and_mask_keeps_it() -> None:
    contested = make_export_box(contested=True)
    statuses = {"person": EXHAUSTIVE}
    strict = label_image(
        policy=STRICT,
        filters=NO_FILTERS,
        targets=["person"],
        statuses=statuses,
        boxes=[contested],
        image_commercial_use=True,
    )
    mask = label_image(
        policy=MASK,
        filters=NO_FILTERS,
        targets=["person"],
        statuses=statuses,
        boxes=[contested],
        image_commercial_use=True,
    )
    assert strict is not None and mask is not None
    assert (strict.boxes, strict.neg_targets, strict.dropped_contested) == (
        (),
        ("person",),
        1,
    )
    assert (mask.boxes, mask.contested_kept) == ((contested,), 1)


def test_the_licence_filter_leaves_an_image_out() -> None:
    assert (
        label_image(
            policy=LENIENT,
            filters=ExportFilters(commercial_use=True),
            targets=["person"],
            statuses={},
            boxes=[],
            image_commercial_use=False,
        )
        is None
    )


@pytest.mark.parametrize(
    ("policy", "expected"),
    [(STRICT, LEFT_OUT), (MASK, NEITHER), (LENIENT, NOT_EXHAUSTIVE)],
)
def test_a_box_without_licence_makes_its_target_partial(
    policy: CoveragePolicy, expected: str
) -> None:
    labels = label_image(
        policy=policy,
        filters=ExportFilters(commercial_use=True),
        targets=["person"],
        statuses={"person": EXHAUSTIVE},
        boxes=[make_export_box(commercial_use=False)],
        image_commercial_use=True,
    )
    assert _describe(labels) == expected
    if labels is not None:
        assert (labels.boxes, labels.dropped_licence) == ((), 1)


def test_a_small_box_leaves_and_its_target_keeps_its_status() -> None:
    small = make_export_box(side=3.0)
    large = replace(make_export_box(box_id="b2"), w=4.0, h=50.0)
    labels = label_image(
        policy=MASK,
        filters=ExportFilters(min_box_side_px=4),
        targets=["person"],
        statuses={"person": EXHAUSTIVE},
        boxes=[small, large],
        image_commercial_use=True,
    )
    assert labels is not None
    assert (labels.boxes, labels.dropped_small) == ((large,), 1)

    only_small = label_image(
        policy=MASK,
        filters=ExportFilters(min_box_side_px=4),
        targets=["person"],
        statuses={"person": EXHAUSTIVE},
        boxes=[small],
        image_commercial_use=True,
    )
    assert _describe(only_small) == NEG
