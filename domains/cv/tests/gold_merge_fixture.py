#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Ten images of the coco group, each with one case of the trust merge.

Each box is 100 by 100 px at y 0. A shift along x of d px gives the IoU
(100 - d) / (100 + d) with the box at x 100.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pyarrow as pa

from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.config_tables import CLASS_EDGE_SCHEMA, CLASS_SCHEMA
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.deployment_settings import TrustSettings
from lakehouse_cv.contract.merge_vocabulary import BoxResolution
from lakehouse_cv.transforms.trust_merge import MergeBox

IS_A_EDGES = (
    ("organism.n.01", "entity.n.01"),
    ("person.n.01", "organism.n.01"),
    ("baby.n.01", "person.n.01"),
    ("motor_vehicle.n.01", "entity.n.01"),
    ("car.n.01", "motor_vehicle.n.01"),
    ("truck.n.01", "motor_vehicle.n.01"),
    ("body_part.n.01", "entity.n.01"),
    ("head.n.01", "body_part.n.01"),
    ("human_head.n.01", "head.n.01"),
    ("face.n.01", "body_part.n.01"),
)
PART_OF_EDGES = (("face.n.01", "head.n.01"),)

GROUP_SETS = ("coco", "lvis", "coco_wholebody", "curated")
COMMERCIAL_USE = {
    "coco": False,
    "lvis": False,
    "coco_wholebody": False,
    "curated": True,
    "open_images": True,
    "textocr": True,
}

# The dev settings, with one more rank: LVIS babies are loose, so COCO wins their
# geometry and the class of a matched LVIS baby uplifts a COCO person.
TRUST = TrustSettings.model_validate(
    {
        "match_iou": 0.70,
        "uplift_iou": 0.85,
        "ranks": [
            {"dataset": "coco", "class_name": None, "rank": 50},
            {"dataset": "lvis", "class_name": None, "rank": 60},
            {"dataset": "lvis", "class_name": "baby.n.01", "rank": 40},
            {"dataset": "coco_wholebody", "class_name": None, "rank": 40},
            {"dataset": "coco_wholebody", "class_name": "face.n.01", "rank": 70},
            {"dataset": "wider_face", "class_name": None, "rank": 50},
            {"dataset": "open_images", "class_name": None, "rank": 50},
            {"dataset": "textocr", "class_name": None, "rank": 50},
        ],
        "class_overrides": [
            {"class_name": "face.n.01", "match_iou": 0.5, "uplift_iou": None}
        ],
    }
)


def build_class_tree() -> ClassTree:
    names = sorted({name for edge in IS_A_EDGES for name in edge})
    classes = pa.Table.from_pylist(
        mapping=[
            {
                "class_name": name,
                "display_name": name,
                "description": name,
                "origin": "wordnet",
                "is_target": name in {"person.n.01", "head.n.01"},
            }
            for name in names
        ],
        schema=CLASS_SCHEMA,
    )
    edges = pa.Table.from_pylist(
        mapping=[
            *(
                {"child": child, "parent": parent, "relation": "is_a"}
                for child, parent in IS_A_EDGES
            ),
            *(
                {"child": child, "parent": parent, "relation": "part_of"}
                for child, parent in PART_OF_EDGES
            ),
        ],
        schema=CLASS_EDGE_SCHEMA,
    )
    return ClassTree.from_tables(classes=classes, class_edges=edges)


def make_box(
    *,
    dataset: str,
    box_id: str,
    class_name: str,
    x: float = 100.0,
    supersedes: tuple[str, ...] = (),
) -> MergeBox:
    return MergeBox(
        dataset=dataset,
        box_id=box_id,
        class_name=class_name,
        x=x,
        y=0.0,
        w=100.0,
        h=100.0,
        commercial_use=COMMERCIAL_USE[dataset],
        supersedes=supersedes,
    )


@dataclass(frozen=True)
class ExpectedBox:
    box_id: str
    class_name: str
    resolution: BoxResolution
    member_ids: tuple[str, ...]
    contested: bool = False


@dataclass(frozen=True)
class FixtureImage:
    image_key: str
    case: str
    boxes: tuple[MergeBox, ...]
    expected: tuple[ExpectedBox, ...]
    coverage: dict[tuple[str, str], CoverageStatus] = field(default_factory=dict)
    expected_conflicts: int = 0


PERSON = "person.n.01"
BABY = "baby.n.01"
EXHAUSTIVE = CoverageStatus.EXHAUSTIVE

GOLD_MERGE_IMAGES = (
    FixtureImage(
        image_key="01",
        case="three sets box one person",
        boxes=(
            make_box(dataset="coco", box_id="01-c", class_name=PERSON),
            make_box(dataset="lvis", box_id="01-l", class_name=PERSON, x=102),
            make_box(dataset="coco_wholebody", box_id="01-w", class_name=PERSON, x=104),
        ),
        expected=(
            ExpectedBox(
                box_id="01-l",
                class_name=PERSON,
                resolution=BoxResolution.MATCHED,
                member_ids=("01-c", "01-l", "01-w"),
            ),
        ),
    ),
    FixtureImage(
        image_key="02",
        case="a matched LVIS baby at IoU 0.905 uplifts the COCO person",
        boxes=(
            make_box(dataset="coco", box_id="02-c", class_name=PERSON),
            make_box(dataset="lvis", box_id="02-l", class_name=BABY, x=105),
        ),
        expected=(
            ExpectedBox(
                box_id="02-c",
                class_name=BABY,
                resolution=BoxResolution.UPLIFTED,
                member_ids=("02-c", "02-l"),
            ),
        ),
    ),
    FixtureImage(
        image_key="03",
        case="an LVIS baby at IoU 0.786 matches and does not uplift",
        boxes=(
            make_box(dataset="coco", box_id="03-c", class_name=PERSON),
            make_box(dataset="lvis", box_id="03-l", class_name=BABY, x=112),
        ),
        expected=(
            ExpectedBox(
                box_id="03-c",
                class_name=PERSON,
                resolution=BoxResolution.MATCHED,
                member_ids=("03-c", "03-l"),
            ),
        ),
    ),
    FixtureImage(
        image_key="04",
        case="at IoU 0.6 the COCO person stays single, and LVIS contests it",
        boxes=(
            make_box(dataset="coco", box_id="04-c", class_name=PERSON),
            make_box(dataset="lvis", box_id="04-l", class_name=PERSON, x=125),
        ),
        coverage={("lvis", PERSON): EXHAUSTIVE, ("coco", PERSON): EXHAUSTIVE},
        expected=(
            ExpectedBox(
                box_id="04-c",
                class_name=PERSON,
                resolution=BoxResolution.SINGLE,
                member_ids=("04-c",),
                contested=True,
            ),
            ExpectedBox(
                box_id="04-l",
                class_name=PERSON,
                resolution=BoxResolution.SINGLE,
                member_ids=("04-l",),
            ),
        ),
    ),
    FixtureImage(
        image_key="05",
        case="two LVIS boxes on one COCO box: the higher IoU joins",
        boxes=(
            make_box(dataset="coco", box_id="05-c", class_name=PERSON),
            make_box(dataset="lvis", box_id="05-l1", class_name=PERSON, x=89),
            make_box(dataset="lvis", box_id="05-l2", class_name=PERSON, x=105),
        ),
        expected=(
            ExpectedBox(
                box_id="05-l1",
                class_name=PERSON,
                resolution=BoxResolution.SINGLE,
                member_ids=("05-l1",),
            ),
            ExpectedBox(
                box_id="05-l2",
                class_name=PERSON,
                resolution=BoxResolution.MATCHED,
                member_ids=("05-c", "05-l2"),
            ),
        ),
    ),
    FixtureImage(
        image_key="06",
        case="two LVIS boxes at an equal IoU: the lower box id joins",
        boxes=(
            make_box(dataset="coco", box_id="06-c", class_name=PERSON),
            make_box(dataset="lvis", box_id="06-l2", class_name=PERSON, x=90),
            make_box(dataset="lvis", box_id="06-l1", class_name=PERSON, x=110),
        ),
        expected=(
            ExpectedBox(
                box_id="06-l1",
                class_name=PERSON,
                resolution=BoxResolution.MATCHED,
                member_ids=("06-c", "06-l1"),
            ),
            ExpectedBox(
                box_id="06-l2",
                class_name=PERSON,
                resolution=BoxResolution.SINGLE,
                member_ids=("06-l2",),
            ),
        ),
    ),
    FixtureImage(
        image_key="07",
        case="a car and a truck conflict and do not merge",
        boxes=(
            make_box(dataset="coco", box_id="07-c", class_name="car.n.01"),
            make_box(dataset="lvis", box_id="07-l", class_name="truck.n.01", x=105),
        ),
        expected=(
            ExpectedBox(
                box_id="07-c",
                class_name="car.n.01",
                resolution=BoxResolution.SINGLE,
                member_ids=("07-c",),
            ),
            ExpectedBox(
                box_id="07-l",
                class_name="truck.n.01",
                resolution=BoxResolution.SINGLE,
                member_ids=("07-l",),
            ),
        ),
        expected_conflicts=1,
    ),
    FixtureImage(
        image_key="08",
        case="faces match at IoU 0.6 by the override of 0.5",
        boxes=(
            make_box(dataset="coco_wholebody", box_id="08-w", class_name="face.n.01"),
            make_box(dataset="lvis", box_id="08-l", class_name="face.n.01", x=125),
        ),
        expected=(
            ExpectedBox(
                box_id="08-w",
                class_name="face.n.01",
                resolution=BoxResolution.MATCHED,
                member_ids=("08-l", "08-w"),
            ),
        ),
    ),
    FixtureImage(
        image_key="09",
        case="a curated person supersedes its members and takes the finer class",
        boxes=(
            make_box(dataset="coco", box_id="09-c", class_name=PERSON),
            make_box(dataset="lvis", box_id="09-l", class_name=BABY, x=105),
            make_box(
                dataset="curated",
                box_id="09-k",
                class_name=PERSON,
                x=102,
                supersedes=("09-c", "09-l"),
            ),
        ),
        expected=(
            ExpectedBox(
                box_id="09-k",
                class_name=BABY,
                resolution=BoxResolution.CURATED,
                member_ids=("09-c", "09-k", "09-l"),
            ),
        ),
    ),
    FixtureImage(
        image_key="10",
        case="LVIS has no box and covers person partially: the box stays",
        boxes=(make_box(dataset="coco_wholebody", box_id="10-w", class_name=PERSON),),
        coverage={("lvis", PERSON): CoverageStatus.PARTIAL},
        expected=(
            ExpectedBox(
                box_id="10-w",
                class_name=PERSON,
                resolution=BoxResolution.SINGLE,
                member_ids=("10-w",),
            ),
        ),
    ),
)
