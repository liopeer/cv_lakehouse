#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Write one split of an export as COCO JSON, with the LVIS fields on each image.

`file_name` is the path of the image relative to the lake root, and `coco_url` the full
location. The export copies no image bytes. See ADR 0027.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fsspec.core import split_protocol
from upath import UPath

from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.transforms.export_coverage import ImageLabels
from lakehouse_cv.transforms.export_gold import ExportImageRow
from lakehouse_cv.transforms.export_targets import TargetMap


@dataclass(frozen=True)
class ExportedImage:
    row: ExportImageRow
    group: str
    labels: ImageLabels


def is_lake_relative(image_path: str) -> bool:
    protocol, path = split_protocol(image_path)
    return protocol is None and not pathlib.PurePosixPath(path).is_absolute()


def locate_image(*, lake_root: str, image_path: str) -> str:
    if not is_lake_relative(image_path):
        return image_path
    return f"{lake_root.rstrip('/')}/{image_path}"


def render_coco_split(
    *,
    spec_name: str,
    split: SplitRole,
    build_id: str,
    fingerprint: str,
    lake_root: str,
    target_map: TargetMap,
    images: Sequence[ExportedImage],
) -> dict[str, Any]:
    """Render one split. Images take their ids in image key order, from 1."""
    ordered = sorted(images, key=lambda image: image.row.image_key)
    license_ids = {
        name: number
        for number, name in enumerate(
            sorted({image.row.license for image in ordered}), start=1
        )
    }
    coco_images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, image in enumerate(ordered, start=1):
        row = image.row
        labels = image.labels
        coco_images.append(
            {
                "id": image_id,
                "file_name": row.image_path,
                "coco_url": locate_image(
                    lake_root=lake_root, image_path=row.image_path
                ),
                "width": row.width,
                "height": row.height,
                "license": license_ids[row.license],
                "image_key": row.image_key,
                "group": image.group,
                "role": row.role.value,
                "source_roles": [dict(source) for source in row.source_roles],
                "neg_category_ids": _category_ids(
                    target_map=target_map, targets=labels.neg_targets
                ),
                "not_exhaustive_category_ids": _category_ids(
                    target_map=target_map, targets=labels.not_exhaustive_targets
                ),
            }
        )
        for box in labels.boxes:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": target_map.category_id(box.target),
                    "bbox": [box.x, box.y, box.w, box.h],
                    "area": box.w * box.h,
                    "iscrowd": 0,
                    "box_id": box.box_id,
                    "class_name": box.class_name,
                    "dataset": box.dataset,
                    "members": [
                        {
                            "dataset": member.dataset,
                            "box_id": member.box_id,
                            "gold_box_id": member.gold_box_id,
                        }
                        for member in box.members
                    ],
                    "contested": box.contested,
                }
            )
    return {
        "info": {
            "description": f"The {split.value} split of the export {spec_name}.",
            "spec": spec_name,
            "split": split.value,
            "build_id": build_id,
            "fingerprint": fingerprint,
            "lake_root": lake_root,
        },
        "licenses": [
            {"id": number, "name": name} for name, number in license_ids.items()
        ],
        "categories": [
            {
                "id": target_map.category_id(target),
                "name": target,
                "synsets": list(target_map.synsets[target]),
            }
            for target in target_map.targets
        ],
        "images": coco_images,
        "annotations": annotations,
    }


def write_coco_split(*, path: UPath, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dump_export_json(document))


def dump_export_json(document: object) -> bytes:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def compute_export_fingerprint(
    *,
    target_map: TargetMap,
    images_by_split: Mapping[SplitRole, Sequence[ExportedImage]],
) -> str:
    """Digest the sorted rows of every split, with what a trainer reads of each.

    Build ids, code versions and the lake root stay out.
    """
    rows = [
        [
            split.value,
            image.row.image_key,
            image.row.image_path,
            # A trainer scales each bbox by the size of its image.
            image.row.width,
            image.row.height,
            _category_ids(target_map=target_map, targets=image.labels.neg_targets),
            _category_ids(
                target_map=target_map, targets=image.labels.not_exhaustive_targets
            ),
            [
                [
                    target_map.category_id(box.target),
                    [box.x, box.y, box.w, box.h],
                    box.box_id,
                ]
                for box in sorted(image.labels.boxes, key=lambda box: box.box_id)
            ],
        ]
        for split in sorted(images_by_split)
        for image in sorted(
            images_by_split[split], key=lambda image: image.row.image_key
        )
    ]
    return hashlib.sha256(dump_export_json(rows)).hexdigest()


def _category_ids(*, target_map: TargetMap, targets: Sequence[str]) -> list[int]:
    return sorted(target_map.category_id(target) for target in targets)
