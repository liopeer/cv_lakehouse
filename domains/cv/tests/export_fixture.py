#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""A small class tree, trust and gold boxes for the tests of the exports.

Each box is 100 by 100 px at y 0. A shift along x of d px gives the IoU
(100 - d) / (100 + d) with the box at x 100.
"""

from __future__ import annotations

import pyarrow as pa

from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.config_tables import CLASS_EDGE_SCHEMA, CLASS_SCHEMA
from lakehouse_cv.contract.deployment_settings import TrustSettings
from lakehouse_cv.transforms.export_collapse import ExportBox, GoldBox, GoldMember
from lakehouse_cv.transforms.export_targets import TargetMap
from lakehouse_cv.transforms.trust_merge import TrustPolicy

IS_A_EDGES = (
    ("organism.n.01", "entity.n.01"),
    ("person.n.01", "organism.n.01"),
    ("man.n.01", "person.n.01"),
    ("woman.n.01", "person.n.01"),
    ("body_part.n.01", "entity.n.01"),
    ("head.n.01", "body_part.n.01"),
    ("human_head.n.01", "head.n.01"),
    ("face.n.01", "body_part.n.01"),
    ("car.n.01", "entity.n.01"),
)
PART_OF_EDGES = (("face.n.01", "head.n.01"),)
PERSON_HEAD = {"person": ["person.n.01"], "head": ["head.n.01"]}
IMAGE_KEY = "a" * 64

TRUST = TrustSettings.model_validate(
    {
        "ranks": [
            {"dataset": "coco", "class_name": None, "rank": 50},
            {"dataset": "lvis", "class_name": None, "rank": 60},
            {"dataset": "open_images", "class_name": None, "rank": 50},
            {"dataset": "textocr", "class_name": None, "rank": 50},
            {"dataset": "coco_wholebody", "class_name": None, "rank": 40},
        ]
    }
)


def build_export_tree() -> ClassTree:
    tables = build_export_class_tables()
    return ClassTree.from_tables(
        classes=tables["classes"], class_edges=tables["class_edges"]
    )


def build_export_class_tables() -> dict[str, pa.Table]:
    names = sorted({name for edge in IS_A_EDGES for name in edge})
    classes = pa.Table.from_pylist(
        mapping=[
            {
                "class_name": name,
                "display_name": name,
                "description": name,
                "origin": "wordnet",
                "is_target": False,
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
    return {"classes": classes, "class_edges": edges}


def build_person_head_map() -> TargetMap:
    return TargetMap.from_spec_classes(
        spec_classes=PERSON_HEAD, tree=build_export_tree()
    )


def build_trust_policy() -> TrustPolicy:
    return TrustPolicy.from_settings(
        trust=TRUST, tree=build_export_tree(), set_names=["coco", "lvis"]
    )


def make_gold_box(
    *,
    dataset: str,
    box_id: str,
    class_name: str,
    x: float = 100.0,
    contested: bool = False,
    commercial_use: bool = True,
) -> GoldBox:
    return GoldBox(
        box_id=box_id,
        image_key=IMAGE_KEY,
        dataset=dataset,
        class_name=class_name,
        x=x,
        y=0.0,
        w=100.0,
        h=100.0,
        members=(GoldMember(dataset=dataset, box_id=box_id, iou=1.0),),
        contested=contested,
        commercial_use=commercial_use,
    )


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
