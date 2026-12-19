#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""A lake with gold/open_images and gold/coco for the exports, written file by file.

Each image file exists in the lake, and its image key is the sha256 of its bytes. Every
person box is 50 by 100 px, and every head box 20 by 20 px.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
from upath import UPath

from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_cv.contract.config_tables import CLASS_TABLES, class_table_file
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.contract.gold_tables import (
    GROUP_BOX_SCHEMA,
    GROUP_COVERAGE_SCHEMA,
    GROUP_FINDING_SCHEMA,
    GROUP_IMAGE_SCHEMA,
    gold_group_table_file,
)
from lakehouse_cv.contract.manifests import (
    CLASSES_MANIFEST,
    GOLD_MANIFEST,
    ClassesManifest,
    GoldGroupManifest,
    GoldInput,
    build_dir,
)
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.export_build import ExportInputs
from lakehouse_cv.transforms.layer_builds import publish_build
from lakehouse_cv.transforms.settings_builds import SettingsFile, pin_settings
from tests.export_fixture import TRUST, build_export_class_tables

GROUP_SETS = {
    "open_images": ("open_images", "textocr"),
    "coco": ("coco", "coco_wholebody", "lvis"),
}
LICENSES = {"open_images": "CC BY 2.0", "coco": "CC BY 4.0"}
CLASSES_BUILD_ID = "classes1"


@dataclass(frozen=True)
class FixtureBox:
    box_id: str
    class_name: str
    dataset: str
    x: float = 10.0
    side: float | None = None
    contested: bool = False

    @property
    def size(self) -> tuple[float, float]:
        if self.side is not None:
            return self.side, self.side
        if self.class_name in ("head.n.01", "human_head.n.01"):
            return 20.0, 20.0
        return 50.0, 100.0


@dataclass(frozen=True)
class FixtureImage:
    name: str
    group: str
    role: str
    boxes: tuple[FixtureBox, ...] = ()
    claims: Mapping[str, str] = field(default_factory=dict)
    commercial_use: bool = True

    @property
    def content(self) -> bytes:
        return f"pixels of {self.name}".encode()

    @property
    def image_key(self) -> str:
        return hashlib.sha256(self.content).hexdigest()

    @property
    def image_path(self) -> str:
        return f"bronze/{self.group}/{self.role}/{self.name}.jpg"


def _open_images_image(index: int) -> FixtureImage:
    name = f"oi{index:02d}"
    role = "test" if index < 4 else "val" if index < 8 else "train"
    person = FixtureBox(
        box_id=f"{name}-p",
        class_name="man.n.01" if index % 2 == 0 else "person.n.01",
        dataset="open_images",
    )
    head = FixtureBox(
        box_id=f"{name}-h", class_name="human_head.n.01", dataset="open_images", x=20.0
    )
    boxes = [person]
    # Images 2 and 6 hold no head, and Open Images verified that.
    if index not in (2, 6):
        boxes.append(head)
    claims = {"person.n.01": "exhaustive"}
    if index in (2, 6):
        claims["human_head.n.01"] = "absent"
    # Images 3 and 7 have no head claim, so their heads are unknown.
    elif index not in (3, 7):
        claims["human_head.n.01"] = "exhaustive"
    extras = {
        1: FixtureBox(
            box_id="oi01-q",
            class_name="person.n.01",
            dataset="open_images",
            x=200.0,
            contested=True,
        ),
        10: FixtureBox(
            box_id="oi10-o", class_name="organism.n.01", dataset="open_images"
        ),
        11: FixtureBox(box_id="oi11-f", class_name="face.n.01", dataset="open_images"),
        12: FixtureBox(
            box_id="oi12-s",
            class_name="human_head.n.01",
            dataset="open_images",
            x=300.0,
            side=2.0,
        ),
    }
    if index in extras:
        boxes.append(extras[index])
    return FixtureImage(
        name=name,
        group="open_images",
        role=role,
        boxes=tuple(boxes),
        claims=claims,
        commercial_use=index != 9,
    )


def _coco_image(index: int) -> FixtureImage:
    name = f"co{index}"
    boxes: list[FixtureBox] = []
    # Image 5 holds no box, so a source with classes never takes it.
    if index != 5:
        boxes.append(
            FixtureBox(box_id=f"{name}-p", class_name="person.n.01", dataset="coco")
        )
    # LVIS boxes the person of image 0 as a man, 5 px off. The export joins the two.
    if index == 0:
        boxes.append(
            FixtureBox(box_id="co0-m", class_name="man.n.01", dataset="lvis", x=15.0)
        )
    return FixtureImage(
        name=name,
        group="coco",
        role="val" if index == 7 else "train",
        boxes=tuple(boxes),
        claims={"person.n.01": "exhaustive"},
    )


OPEN_IMAGES = tuple(_open_images_image(index) for index in range(16))
COCO = tuple(_coco_image(index) for index in range(8))
IMAGES_BY_GROUP = {"open_images": OPEN_IMAGES, "coco": COCO}

SMALL_PERSON_HEAD = ExportSpec.model_validate(
    {
        "name": "person_head",
        "seed": 7,
        "classes": {"person": ["person.n.01"], "head": ["head.n.01"]},
        "filters": {"commercial_use": False, "min_box_side_px": 4},
        "splits": {
            "test": {
                "coverage": "strict",
                "sources": [{"group": "open_images", "images": 2, "roles": ["test"]}],
            },
            "val": {
                "coverage": "strict",
                "sources": [{"group": "open_images", "images": 2, "roles": ["val"]}],
            },
            "train": {
                "coverage": "lenient",
                "sources": [
                    {"group": "open_images", "images": 4},
                    {"group": "coco", "images": 2},
                ],
            },
        },
    }
)


def write_export_lake(
    *, root: UPath, spec: ExportSpec = SMALL_PERSON_HEAD
) -> ExportInputs:
    paths = CvLakePaths(root)
    return ExportInputs(
        spec_build_id=write_spec(paths=paths, spec=spec),
        classes_build_id=_write_classes(paths),
        trust_build_id=pin_settings(
            layer_dir=paths.config_dir("trust"),
            source=SettingsFile(
                path=Path("trust.yaml"), size=0, sha256="", settings=TRUST
            ),
            code_version="test",
        ).manifest.build_id,
        gold_build_ids={
            group: write_gold_group(paths=paths, group=group, images=images)
            for group, images in IMAGES_BY_GROUP.items()
        },
    )


def write_spec(*, paths: CvLakePaths, spec: ExportSpec) -> str:
    return pin_settings(
        layer_dir=paths.export_spec_dir(spec.name),
        source=SettingsFile(
            path=Path(f"{spec.name}.yaml"), size=0, sha256="", settings=spec
        ),
        code_version="test",
    ).manifest.build_id


def move_box(*, image: FixtureImage, box_id: str, x: float) -> FixtureImage:
    return replace(
        image,
        boxes=tuple(
            replace(box, x=x) if box.box_id == box_id else box for box in image.boxes
        ),
    )


def write_gold_group(
    *,
    paths: CvLakePaths,
    group: str,
    images: Sequence[FixtureImage],
    build_id: str | None = None,
) -> str:
    build_id = build_id or f"{group}1"
    target = paths.gold_group_build_dir(group=group, build_id=build_id)
    for image in images:
        image_file = paths.root / image.image_path
        image_file.parent.mkdir(parents=True, exist_ok=True)
        image_file.write_bytes(image.content)
    ordered = sorted(images, key=lambda image: image.image_key)
    _write_table(
        path=gold_group_table_file(build_dir=target, table="images"),
        rows=[_image_row(image) for image in ordered],
        schema=GROUP_IMAGE_SCHEMA,
    )
    _write_table(
        path=gold_group_table_file(build_dir=target, table="boxes"),
        rows=[
            _box_row(image=image, box=box)
            for image in ordered
            for box in sorted(image.boxes, key=lambda box: box.box_id)
        ],
        schema=GROUP_BOX_SCHEMA,
    )
    _write_table(
        path=gold_group_table_file(build_dir=target, table="coverage"),
        rows=[
            {"image_key": image.image_key, "class_name": name, "status": status}
            for image in ordered
            for name, status in sorted(image.claims.items())
        ],
        schema=GROUP_COVERAGE_SCHEMA,
    )
    _write_table(
        path=gold_group_table_file(build_dir=target, table="findings"),
        rows=[],
        schema=GROUP_FINDING_SCHEMA,
    )
    publish_build(
        manifest_path=paths.gold_group_dir(group) / GOLD_MANIFEST,
        manifest=GoldGroupManifest(
            build_id=build_id,
            built_at=datetime(2026, 12, 1, tzinfo=UTC),
            code_version="test",
            group=group,
            inputs=[
                GoldInput(
                    dataset=name,
                    silver_build_id=f"{name}1",
                    silver_code_version="test",
                    license=LICENSES[group],
                    commercial_use=True,
                )
                for name in GROUP_SETS[group]
            ],
            trust_build_id="trust1",
            classes_build_id=CLASSES_BUILD_ID,
            coverage_rules_build_id="rules1",
            image_files_build_ids={group: "files1"},
        ),
    )
    return build_id


def _image_row(image: FixtureImage) -> dict:
    return {
        "image_key": image.image_key,
        "group": image.group,
        "role": image.role,
        "source_roles": [
            {
                "dataset": image.group,
                "split": image.role,
                "file_name": f"{image.name}.jpg",
                "role": image.role,
            }
        ],
        "image_source": image.group,
        "file_name": f"{image.role}/{image.name}.jpg",
        "image_path": image.image_path,
        "width": 400,
        "height": 300,
        "license": LICENSES[image.group],
        "commercial_use": image.commercial_use,
    }


def _box_row(*, image: FixtureImage, box: FixtureBox) -> dict:
    width, height = box.size
    return {
        "box_id": box.box_id,
        "image_key": image.image_key,
        "dataset": box.dataset,
        "class_name": box.class_name,
        "source_class": box.class_name,
        "x": box.x,
        "y": 10.0,
        "w": width,
        "h": height,
        "resolution": "single",
        "members": [{"dataset": box.dataset, "box_id": box.box_id, "iou": 1.0}],
        "contested": box.contested,
        "origin": "source",
        "is_class_corrected": False,
        "is_geometry_corrected": False,
        "commercial_use": image.commercial_use,
    }


def _write_classes(paths: CvLakePaths) -> str:
    tables = build_export_class_tables()
    layer_dir = paths.config_dir("classes")
    target = build_dir(layer_dir=layer_dir, build_id=CLASSES_BUILD_ID)
    for table in CLASS_TABLES:
        found = (
            tables[table.name] if table.name in tables else table.schema.empty_table()
        )
        with open_parquet_writer(
            path=class_table_file(build_dir=target, table=table.name),
            schema=found.schema,
        ) as writer:
            writer.write_table(found)
    publish_build(
        manifest_path=layer_dir / CLASSES_MANIFEST,
        manifest=ClassesManifest(
            build_id=CLASSES_BUILD_ID,
            code_version="test",
            tables=[table.name for table in CLASS_TABLES],
        ),
    )
    return CLASSES_BUILD_ID


def _write_table(*, path: UPath, rows: list[dict], schema: pa.Schema) -> None:
    with open_parquet_writer(path=path, schema=schema) as writer:
        writer.write_table(pa.Table.from_pylist(mapping=rows, schema=schema))
