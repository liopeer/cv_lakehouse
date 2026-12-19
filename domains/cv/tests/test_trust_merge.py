#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The trust merge picks a member box, refines its class, and drops nothing."""

import math

import numpy as np
import pytest

from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.deployment_settings import TrustSettings
from lakehouse_cv.contract.merge_vocabulary import BoxResolution, FindingCheck
from lakehouse_cv.transforms.trust_merge import (
    ImageMerge,
    MappedCoverage,
    MergeBox,
    TrustPolicy,
    merge_image,
)
from lakehouse_cv.transforms.uplift_embedding_check import (
    CropKey,
    EmbeddingIndex,
    UpliftOutcome,
)
from tests.gold_merge_fixture import (
    GOLD_MERGE_IMAGES,
    GROUP_SETS,
    TRUST,
    FixtureImage,
    build_class_tree,
    make_box,
)


def _policy() -> TrustPolicy:
    return TrustPolicy.from_settings(
        trust=TRUST, tree=build_class_tree(), set_names=GROUP_SETS
    )


def _merge(image: FixtureImage) -> ImageMerge:
    return merge_image(
        image_key=image.image_key,
        boxes=image.boxes,
        coverage=MappedCoverage(statuses=image.coverage),
        policy=_policy(),
        image_commercial_use=True,
    )


@pytest.mark.parametrize(
    "image", GOLD_MERGE_IMAGES, ids=[image.case for image in GOLD_MERGE_IMAGES]
)
def test_each_fixture_image_merges_as_expected(image: FixtureImage) -> None:
    merge = _merge(image)
    found = [
        (
            box.box_id,
            box.class_name,
            box.resolution,
            tuple(member.box_id for member in box.members),
            box.contested,
        )
        for box in merge.boxes
    ]
    assert found == [
        (
            box.box_id,
            box.class_name,
            box.resolution,
            box.member_ids,
            box.contested,
        )
        for box in image.expected
    ]
    conflicts = [
        finding
        for finding in merge.findings
        if finding.check == FindingCheck.CLASS_CONFLICT
    ]
    assert len(conflicts) == image.expected_conflicts
    contested = {
        finding.box_id
        for finding in merge.findings
        if finding.check == FindingCheck.CONTESTED
    }
    assert contested == {box.box_id for box in image.expected if box.contested}


def test_every_box_lands_in_one_merged_box() -> None:
    for image in GOLD_MERGE_IMAGES:
        merge = _merge(image)
        member_ids = [member.box_id for box in merge.boxes for member in box.members]
        assert sorted(member_ids) == sorted(box.box_id for box in image.boxes)


def test_the_geometry_is_the_winner_box() -> None:
    for image in GOLD_MERGE_IMAGES:
        by_id = {box.box_id: box for box in image.boxes}
        for merged in _merge(image).boxes:
            source = by_id[merged.box_id]
            assert (merged.x, merged.y, merged.w, merged.h) == (
                source.x,
                source.y,
                source.w,
                source.h,
            )
            winner = next(m for m in merged.members if m.box_id == merged.box_id)
            assert winner.iou == 1.0


def test_commercial_use_needs_the_winner_the_class_and_the_image() -> None:
    curated = next(image for image in GOLD_MERGE_IMAGES if image.image_key == "09")
    # The curated box is commercial, and the class comes from a non commercial set.
    assert not _merge(curated).boxes[0].commercial_use
    single = make_box(dataset="curated", box_id="k", class_name="person.n.01")
    policy = _policy()
    assert (
        merge_image(
            image_key="k",
            boxes=[single],
            coverage=MappedCoverage(statuses={}),
            policy=policy,
            image_commercial_use=True,
        )
        .boxes[0]
        .commercial_use
    )
    assert (
        not merge_image(
            image_key="k",
            boxes=[single],
            coverage=MappedCoverage(statuses={}),
            policy=policy,
            image_commercial_use=False,
        )
        .boxes[0]
        .commercial_use
    )


def test_a_claim_on_a_coarser_class_covers_the_finer_class() -> None:
    baby = make_box(dataset="coco", box_id="b", class_name="baby.n.01")
    merge = merge_image(
        image_key="b",
        boxes=[baby],
        coverage=MappedCoverage(
            statuses={("lvis", "person.n.01"): CoverageStatus.EXHAUSTIVE}
        ),
        policy=TrustPolicy.from_settings(
            trust=TrustSettings.model_validate(
                {
                    "ranks": [
                        {"dataset": "coco", "class_name": None, "rank": 50},
                        {"dataset": "lvis", "class_name": None, "rank": 60},
                    ]
                }
            ),
            tree=build_class_tree(),
            set_names=["coco", "lvis"],
        ),
        image_commercial_use=True,
    )
    assert merge.boxes[0].contested
    assert merge.boxes[0].resolution == BoxResolution.SINGLE


def test_a_finer_claim_wins_over_the_coarser_one() -> None:
    baby = make_box(dataset="coco", box_id="b", class_name="baby.n.01")
    merge = merge_image(
        image_key="b",
        boxes=[baby],
        coverage=MappedCoverage(
            statuses={
                ("lvis", "person.n.01"): CoverageStatus.EXHAUSTIVE,
                ("lvis", "baby.n.01"): CoverageStatus.PARTIAL,
            }
        ),
        policy=TrustPolicy.from_settings(
            trust=TrustSettings.model_validate(
                {
                    "ranks": [
                        {"dataset": "coco", "class_name": None, "rank": 50},
                        {"dataset": "lvis", "class_name": None, "rank": 60},
                    ]
                }
            ),
            tree=build_class_tree(),
            set_names=["coco", "lvis"],
        ),
        image_commercial_use=True,
    )
    assert not merge.boxes[0].contested


def test_claims_at_an_equal_number_of_steps_resolve_by_class_name() -> None:
    parents = {
        "man.n.01": frozenset({"adult.n.01", "male.n.02"}),
        "adult.n.01": frozenset({"person.n.01"}),
        "male.n.02": frozenset({"person.n.01"}),
    }
    tree = ClassTree(
        names=frozenset({"man.n.01", "adult.n.01", "male.n.02", "person.n.01"}),
        targets=frozenset(),
        is_a_parents=parents,
        ancestors={
            "man.n.01": frozenset({"adult.n.01", "male.n.02", "person.n.01"}),
            "adult.n.01": frozenset({"person.n.01"}),
            "male.n.02": frozenset({"person.n.01"}),
        },
    )
    merge = merge_image(
        image_key="m",
        boxes=[make_box(dataset="coco", box_id="m", class_name="man.n.01")],
        coverage=MappedCoverage(
            statuses={
                ("lvis", "adult.n.01"): CoverageStatus.EXHAUSTIVE,
                ("lvis", "male.n.02"): CoverageStatus.ABSENT,
            }
        ),
        policy=TrustPolicy.from_settings(
            trust=TrustSettings.model_validate(
                {
                    "ranks": [
                        {"dataset": "coco", "class_name": None, "rank": 50},
                        {"dataset": "lvis", "class_name": None, "rank": 60},
                    ]
                }
            ),
            tree=tree,
            set_names=["coco", "lvis"],
        ),
        image_commercial_use=True,
    )
    assert merge.boxes[0].contested


def test_the_rank_takes_the_nearest_ranked_subtree() -> None:
    policy = _policy()
    assert policy.rank(dataset="lvis", class_name="baby.n.01") == 40
    assert policy.rank(dataset="lvis", class_name="person.n.01") == 60
    assert policy.rank(dataset="coco_wholebody", class_name="face.n.01") == 70
    assert policy.rank(dataset="curated", class_name="car.n.01") == math.inf


def test_the_thresholds_take_the_override_of_the_finer_class() -> None:
    policy = _policy()
    assert policy.match_iou(first="face.n.01", second="body_part.n.01") == 0.5
    assert policy.match_iou(first="body_part.n.01", second="face.n.01") == 0.5
    assert policy.match_iou(first="person.n.01", second="baby.n.01") == 0.70
    assert policy.uplift_iou("face.n.01") == 0.85


def test_a_set_without_a_default_rank_fails() -> None:
    with pytest.raises(ValueError, match="pp4av has no default rank"):
        TrustPolicy.from_settings(
            trust=TRUST, tree=build_class_tree(), set_names=[*GROUP_SETS, "pp4av"]
        )


def test_an_unknown_class_in_the_trust_fails() -> None:
    trust = TrustSettings.model_validate(
        {
            "ranks": [{"dataset": "coco", "class_name": None, "rank": 50}],
            "class_overrides": [{"class_name": "dragon.n.01", "match_iou": 0.5}],
        }
    )
    with pytest.raises(ValueError, match="dragon"):
        TrustPolicy.from_settings(
            trust=trust, tree=build_class_tree(), set_names=["coco"]
        )


_PERSON = "person.n.01"
# A review of person on the image: curated covers person in full there.
_REVIEWED = MappedCoverage(statuses={("curated", _PERSON): CoverageStatus.EXHAUSTIVE})


def _merge_reviewed(
    *,
    boxes: list[MergeBox],
    confirmed: frozenset[str] = frozenset(),
    deleted: frozenset[str] = frozenset(),
) -> ImageMerge:
    return merge_image(
        image_key="reviewed",
        boxes=boxes,
        coverage=_REVIEWED,
        policy=_policy(),
        image_commercial_use=True,
        deleted_box_ids=deleted,
        confirmed_box_ids=confirmed,
    )


def test_a_review_contests_a_box_that_it_did_not_confirm() -> None:
    merge = _merge_reviewed(
        boxes=[make_box(dataset="coco", box_id="c", class_name=_PERSON)]
    )

    (box,) = merge.boxes
    assert box.contested
    assert [(f.check, f.box_id) for f in merge.findings] == [
        (FindingCheck.CONTESTED, "c")
    ]


def test_a_confirmed_box_stays_and_gets_the_member_curated() -> None:
    merge = _merge_reviewed(
        boxes=[make_box(dataset="coco", box_id="c", class_name=_PERSON)],
        confirmed=frozenset({"c"}),
    )

    (box,) = merge.boxes
    assert not box.contested
    assert box.resolution == BoxResolution.SINGLE
    assert [(m.dataset, m.box_id, m.iou) for m in box.members] == [
        ("coco", "c", 1.0),
        ("curated", "c", 1.0),
    ]
    assert merge.findings == ()


def test_a_confirmed_member_gets_its_iou_with_the_winner() -> None:
    merge = _merge_reviewed(
        boxes=[
            make_box(dataset="coco", box_id="c", class_name=_PERSON),
            make_box(dataset="lvis", box_id="l", class_name=_PERSON, x=105),
        ],
        confirmed=frozenset({"c"}),
    )

    (box,) = merge.boxes
    ious = {(m.dataset, m.box_id): m.iou for m in box.members}
    assert ious[("curated", "c")] == ious[("coco", "c")]
    assert ious[("curated", "c")] < 1.0


def test_a_confirmed_box_that_gold_lacks_gives_a_finding() -> None:
    merge = _merge_reviewed(
        boxes=[make_box(dataset="coco", box_id="c", class_name=_PERSON)],
        confirmed=frozenset({"c", "gone"}),
    )

    assert [(f.check, f.box_id) for f in merge.findings] == [
        (FindingCheck.REVIEW_BOX_MISSING, "gone")
    ]


def test_a_deleted_box_leaves_without_a_vote() -> None:
    merge = _merge_reviewed(
        boxes=[
            make_box(dataset="coco", box_id="c", class_name=_PERSON),
            make_box(dataset="lvis", box_id="l", class_name="baby.n.01", x=101),
        ],
        confirmed=frozenset({"c", "l"}),
        deleted=frozenset({"l"}),
    )

    (box,) = merge.boxes
    assert (box.box_id, box.class_name) == ("c", _PERSON)
    assert {m.box_id for m in box.members} == {"c"}
    assert merge.findings == ()


def test_a_curated_box_supersedes_the_box_of_the_only_other_set() -> None:
    merge = _merge_reviewed(
        boxes=[
            make_box(dataset="coco", box_id="c", class_name=_PERSON),
            make_box(
                dataset="curated",
                box_id="k",
                class_name=_PERSON,
                x=140,
                supersedes=("c",),
            ),
        ]
    )

    (box,) = merge.boxes
    assert (box.box_id, box.resolution, box.x) == ("k", BoxResolution.CURATED, 140)
    assert [(m.dataset, m.box_id) for m in box.members] == [
        ("coco", "c"),
        ("curated", "k"),
    ]
    assert not box.contested


ORGANISM = "organism.n.01"
PERSON = "person.n.01"
BABY = "baby.n.01"
CLASS_VECTORS = {
    ORGANISM: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    PERSON: np.array([0.0, 1.0, 0.0], dtype=np.float32),
    BABY: np.array([0.0, 0.0, 1.0], dtype=np.float32),
}
# The LVIS baby uplifts the COCO person on fixture image 02.
UPLIFT_IMAGE = next(image for image in GOLD_MERGE_IMAGES if image.image_key == "02")
CURATED_IMAGE = next(image for image in GOLD_MERGE_IMAGES if image.image_key == "09")


def _embeddings(
    *, image_key: str, winner_x: float, crop: list[float] | None
) -> EmbeddingIndex:
    key = CropKey.rounded_from_box(sha256=image_key, x=winner_x, y=0, w=100, h=100)
    return EmbeddingIndex(
        class_vectors=CLASS_VECTORS,
        crop_vectors={} if crop is None else {key: np.array(crop, dtype=np.float32)},
    )


def _merge_with(
    *,
    image_key: str,
    boxes: tuple,
    embeddings: EmbeddingIndex | None,
    policy: TrustPolicy | None = None,
) -> ImageMerge:
    return merge_image(
        image_key=image_key,
        boxes=boxes,
        coverage=MappedCoverage(statuses={}),
        policy=policy or _policy(),
        image_commercial_use=True,
        embeddings=embeddings,
    )


def test_an_uplift_that_the_crop_agrees_with_happens() -> None:
    merge = _merge_with(
        image_key="02",
        boxes=UPLIFT_IMAGE.boxes,
        embeddings=_embeddings(image_key="02", winner_x=100, crop=[0.0, 0.6, 0.62]),
    )

    assert merge.boxes[0].class_name == BABY
    assert merge.boxes[0].resolution == BoxResolution.UPLIFTED
    assert [d.outcome for d in merge.uplift_decisions] == [UpliftOutcome.ACCEPTED]
    assert not merge.findings


def test_an_uplift_that_the_crop_rejects_stays_coarse_with_a_finding() -> None:
    merge = _merge_with(
        image_key="02",
        boxes=UPLIFT_IMAGE.boxes,
        embeddings=_embeddings(image_key="02", winner_x=100, crop=[0.0, 0.9, 0.1]),
    )

    assert merge.boxes[0].class_name == PERSON
    assert merge.boxes[0].resolution == BoxResolution.MATCHED
    assert [d.outcome for d in merge.uplift_decisions] == [UpliftOutcome.REJECTED]
    (finding,) = merge.findings
    assert finding.check == FindingCheck.UPLIFT_REJECTED_BY_EMBEDDING
    assert finding.box_id == "02-c"
    assert finding.detail.startswith(f"from {PERSON} to {BABY}: cos_fine 0.1104")
    assert "margin 0.0300" in finding.detail


def test_a_coarser_candidate_passes_when_the_finest_fails() -> None:
    boxes = (
        make_box(dataset="lvis", box_id="o", class_name=ORGANISM),
        make_box(dataset="coco", box_id="p", class_name=PERSON, x=102),
        make_box(dataset="coco_wholebody", box_id="b", class_name=BABY, x=104),
    )

    merge = _merge_with(
        image_key="o",
        boxes=boxes,
        embeddings=_embeddings(image_key="o", winner_x=100, crop=[0.6, 0.6, 0.1]),
    )

    assert [(box.box_id, box.class_name) for box in merge.boxes] == [("o", PERSON)]
    assert merge.boxes[0].resolution == BoxResolution.UPLIFTED
    (finding,) = merge.findings
    assert f"to {BABY}" in finding.detail


@pytest.mark.parametrize(
    ("embeddings", "outcome"),
    [
        (
            _embeddings(image_key="02", winner_x=100, crop=None),
            UpliftOutcome.NO_CROP_VECTOR,
        ),
        (
            EmbeddingIndex(class_vectors={}).with_crop_vectors(
                _embeddings(image_key="02", winner_x=100, crop=[0, 1, 0]).crop_vectors
            ),
            UpliftOutcome.NO_CLASS_VECTOR,
        ),
        (None, UpliftOutcome.UNCHECKED),
    ],
    ids=["no crop vector", "no class vector", "no class embeddings"],
)
def test_a_missing_vector_skips_the_check_and_the_uplift_happens(
    embeddings: EmbeddingIndex | None, outcome: UpliftOutcome
) -> None:
    merge = _merge_with(image_key="02", boxes=UPLIFT_IMAGE.boxes, embeddings=embeddings)

    assert merge.boxes[0].class_name == BABY
    assert [d.outcome for d in merge.uplift_decisions] == [outcome]
    assert not merge.findings


def test_the_check_off_lets_every_uplift_happen() -> None:
    policy = TrustPolicy.from_settings(
        trust=TRUST.model_copy(update={"embedding_check": False}),
        tree=build_class_tree(),
        set_names=GROUP_SETS,
    )

    merge = _merge_with(
        image_key="02",
        boxes=UPLIFT_IMAGE.boxes,
        embeddings=_embeddings(image_key="02", winner_x=100, crop=[0.0, 0.9, 0.1]),
        policy=policy,
    )

    assert merge.boxes[0].class_name == BABY
    assert [d.outcome for d in merge.uplift_decisions] == [UpliftOutcome.UNCHECKED]


def test_a_curated_box_takes_the_finer_class_without_a_check() -> None:
    merge = _merge_with(
        image_key="09",
        boxes=CURATED_IMAGE.boxes,
        embeddings=_embeddings(image_key="09", winner_x=102, crop=[0.0, 1.0, 0.0]),
    )

    assert merge.boxes[0].class_name == BABY
    assert merge.uplift_decisions == ()
    assert not merge.findings
