#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""A lake with the inputs of a gold group, written file by file. No Dagster runs.

The images of the merge fixture, and a few more for the findings of gold. The sha256 of
an image is the sha256 of its fixture name.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
from upath import UPath

from lakehouse_core.bronze_manifest import BRONZE_MANIFEST, BronzeMode
from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import write_manifest
from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_cv.contract.class_embeddings import (
    CLASS_EMBEDDING_SCHEMA,
    class_embeddings_file,
)
from lakehouse_cv.contract.config_tables import (
    CLASS_EDGE_SCHEMA,
    CLASS_SCHEMA,
    CLASS_TABLES,
    class_table_file,
)
from lakehouse_cv.contract.coverage_rules import (
    COVERAGE_RULE_SCHEMA,
    coverage_rules_file,
)
from lakehouse_cv.contract.manifests import (
    CLASS_EMBEDDINGS_MANIFEST,
    CLASSES_MANIFEST,
    COVERAGE_RULES_MANIFEST,
    CURATED_MANIFEST,
    MEDIA_MANIFEST,
    SILVER_MANIFEST,
    ClassEmbeddingsManifest,
    ClassesManifest,
    CoverageRulesManifest,
    CuratedManifest,
    CvBronzeManifest,
    EventMarker,
    MediaManifest,
    MediaVectorsManifest,
    SilverManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import (
    IMAGE_FILE_SCHEMA,
    MEDIA_CROP_EMBEDDING_SCHEMA,
    MEDIA_IMAGE_SCHEMA,
    image_files_file,
    media_images_file,
    vectors_file,
)
from lakehouse_cv.contract.silver_tables import (
    BOX_SCHEMA,
    COVERAGE_SCHEMA,
    CURATED_DATASET,
    IMAGE_SCHEMA,
    boxes_file,
    coverage_file,
    images_file,
)
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.sources.source_registry import IMAGE_SOURCE_BY_DATASET, SPEC_BY_NAME
from lakehouse_cv.transforms.curated_set import (
    CuratedBox,
    CuratedSet,
    Supersession,
    write_curated_set,
)
from lakehouse_cv.transforms.embeddings import EMBEDDING_MODEL
from lakehouse_cv.transforms.gold_merge_build import (
    GoldGroupBuild,
    GoldGroupInputs,
    build_gold_group,
)
from lakehouse_cv.transforms.layer_builds import publish_build
from lakehouse_cv.transforms.settings_builds import SettingsFile, pin_settings
from lakehouse_cv.transforms.trust_merge import MergeBox
from lakehouse_cv.transforms.uplift_embedding_check import CropKey
from tests.gold_merge_fixture import (
    GOLD_MERGE_IMAGES,
    IS_A_EDGES,
    PART_OF_EDGES,
    TRUST,
    build_class_tree,
    make_box,
)

GROUP_SETS = ("coco", "coco_wholebody", "lvis")
IMAGE_WIDTH = 400
IMAGE_HEIGHT = 200


def derive_fixture_key(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SilverCopy:
    """One silver image of a set, its boxes and its claims."""

    dataset: str
    split: str
    file_name: str
    boxes: tuple[MergeBox, ...] = ()
    claims: Mapping[str, str] = field(default_factory=dict)
    width: int = IMAGE_WIDTH
    height: int = IMAGE_HEIGHT


@dataclass(frozen=True)
class CuratedRows:
    """The rows of `silver/curated` on one image."""

    boxes: tuple[MergeBox, ...] = ()
    # The boxes that a curator deleted.
    deleted: tuple[str, ...] = ()
    # The classes and the boxes of a review.
    reviewed_classes: tuple[str, ...] = ()
    confirmed: tuple[str, ...] = ()


@dataclass(frozen=True)
class GroupImage:
    name: str
    copies: tuple[SilverCopy, ...]
    # The size of the file. None is the size of every copy.
    file_size: tuple[int, int] | None = None
    curated: CuratedRows = CuratedRows()


def _copies_of_fixture(name: str) -> tuple[SilverCopy, ...]:
    image = next(image for image in GOLD_MERGE_IMAGES if image.image_key == name)
    held = sorted(
        (
            {box.dataset for box in image.boxes}
            | {dataset for dataset, _ in image.coverage}
        )
        - {CURATED_DATASET}
    )
    return tuple(
        SilverCopy(
            dataset=dataset,
            split="train",
            file_name=f"img_{name}.jpg",
            boxes=tuple(box for box in image.boxes if box.dataset == dataset),
            claims={
                class_name: status.value
                for (claim_set, class_name), status in image.coverage.items()
                if claim_set == dataset
            },
        )
        for dataset in held
    )


FIXTURE_NAMES = tuple(image.image_key for image in GOLD_MERGE_IMAGES)


def _curated_of_fixture(name: str) -> CuratedRows:
    image = next(image for image in GOLD_MERGE_IMAGES if image.image_key == name)
    return CuratedRows(
        boxes=tuple(box for box in image.boxes if box.dataset == CURATED_DATASET)
    )


EXTRA_IMAGES = (
    GroupImage(
        name="single",
        copies=(
            SilverCopy(
                dataset="coco",
                split="train",
                file_name="img_single.jpg",
                boxes=(
                    make_box(dataset="coco", box_id="s-c", class_name="person.n.01"),
                ),
            ),
        ),
    ),
    GroupImage(
        name="duplicate",
        copies=(
            SilverCopy(
                dataset="coco",
                split="train",
                file_name="img_dup_a.jpg",
                boxes=(
                    make_box(dataset="coco", box_id="d-a", class_name="person.n.01"),
                ),
            ),
            SilverCopy(
                dataset="coco",
                split="val",
                file_name="img_dup_b.jpg",
                boxes=(
                    make_box(dataset="coco", box_id="d-b", class_name="person.n.01"),
                ),
            ),
        ),
    ),
    GroupImage(
        name="absent",
        copies=(
            SilverCopy(
                dataset="coco",
                split="train",
                file_name="img_absent.jpg",
                boxes=(make_box(dataset="coco", box_id="a-c", class_name="baby.n.01"),),
            ),
            SilverCopy(
                dataset="lvis",
                split="train",
                file_name="img_absent.jpg",
                claims={"person.n.01": "absent"},
            ),
        ),
    ),
    GroupImage(
        name="disproved",
        copies=(
            SilverCopy(
                dataset="coco_wholebody",
                split="train",
                file_name="img_disproved.jpg",
                boxes=(
                    make_box(
                        dataset="coco_wholebody", box_id="x-w", class_name="baby.n.01"
                    ),
                ),
            ),
            SilverCopy(
                dataset="lvis",
                split="train",
                file_name="img_disproved.jpg",
                claims={"baby.n.01": "absent"},
            ),
        ),
    ),
    GroupImage(
        name="parts",
        copies=(
            SilverCopy(
                dataset="lvis",
                split="train",
                file_name="img_parts.jpg",
                boxes=(
                    make_box(dataset="lvis", box_id="p-head", class_name="head.n.01"),
                ),
                claims={"face.n.01": "exhaustive"},
            ),
            SilverCopy(
                dataset="coco_wholebody",
                split="train",
                file_name="img_parts.jpg",
                boxes=(
                    MergeBox(
                        dataset="coco_wholebody",
                        box_id="p-face",
                        class_name="face.n.01",
                        x=300.0,
                        y=0.0,
                        w=20.0,
                        h=20.0,
                        commercial_use=False,
                    ),
                ),
            ),
        ),
    ),
    GroupImage(
        name="resized",
        copies=(
            SilverCopy(dataset="coco", split="train", file_name="img_resized.jpg"),
        ),
        file_size=(IMAGE_WIDTH + 20, IMAGE_HEIGHT),
    ),
)

GROUP_IMAGES = (
    *(
        GroupImage(
            name=name,
            copies=_copies_of_fixture(name),
            curated=_curated_of_fixture(name),
        )
        for name in FIXTURE_NAMES
    ),
    *EXTRA_IMAGES,
)

COVERAGE_RULES = (
    ("coco", "car.n.01", "exhaustive"),
    ("coco", "person.n.01", "exhaustive"),
    ("coco_wholebody", "face.n.01", "partial"),
    ("coco_wholebody", "person.n.01", "exhaustive"),
    ("lvis", "baby.n.01", "partial"),
    ("lvis", "face.n.01", "partial"),
    ("lvis", "head.n.01", "partial"),
    ("lvis", "person.n.01", "partial"),
    ("lvis", "truck.n.01", "partial"),
)

# The image root of every split of the sets of each image source.
IMAGE_ROOTS = {
    "coco": "bronze/coco/train2017",
    "open_images": "bronze/open_images/validation",
    "textocr": "bronze/textocr/train_val_images/train_images",
}


def write_group_lake(
    *,
    store: LakeStore,
    images: Sequence[GroupImage] = GROUP_IMAGES,
    sets: Sequence[str] = GROUP_SETS,
    silver_suffix: str = "1",
) -> GoldGroupInputs:
    """Write every input of a gold group. A new suffix writes new silver builds."""
    paths = CvLakePaths(store.root)
    sources = sorted({IMAGE_SOURCE_BY_DATASET[name] for name in sets})
    return GoldGroupInputs(
        silver_build_ids={
            name: _write_silver(
                paths=paths, name=name, images=images, build_id=f"{name}{silver_suffix}"
            )
            for name in sets
        },
        trust_build_id=_write_trust(paths),
        classes_build_id=_write_classes(paths),
        coverage_rules_build_id=_write_rules(paths),
        image_files_build_ids={
            source: _write_image_files(paths=paths, images=images, source=source)
            for source in sources
        },
        curated_build_id=write_curated(
            paths=paths, images=images, build_id=f"curated{silver_suffix}"
        ),
    )


def write_curated(
    *,
    paths: CvLakePaths,
    images: Sequence[GroupImage],
    build_id: str,
    last_events: Mapping[str, EventMarker] | None = None,
) -> str:
    """Write the curated rows of the images as a build of `silver/curated`.

    Without `last_events`, the build holds event 7 of the dataset of the group.
    """
    rows = [(derive_fixture_key(image.name), image.curated) for image in images]
    curated = CuratedSet(
        boxes=tuple(
            sorted(
                (
                    CuratedBox(
                        box_id=box.box_id,
                        image_key=key,
                        class_name=box.class_name,
                        source_class=box.class_name,
                        x=box.x,
                        y=box.y,
                        w=box.w,
                        h=box.h,
                        studio_dataset="gold.coco",
                        chain_id="chain",
                        studio_box_id=box.box_id,
                        log_sequence=1,
                    )
                    for key, curated in rows
                    for box in curated.boxes
                ),
                key=lambda box: box.box_id,
            )
        ),
        supersessions=tuple(
            sorted(
                [
                    *(
                        Supersession(
                            image_key=key, box_id=box.box_id, superseded_box_id=other
                        )
                        for key, curated in rows
                        for box in curated.boxes
                        for other in box.supersedes
                    ),
                    *(
                        Supersession(
                            image_key=key, box_id=None, superseded_box_id=other
                        )
                        for key, curated in rows
                        for other in curated.deleted
                    ),
                ],
                key=lambda row: (row.image_key, row.superseded_box_id),
            )
        ),
        coverage=tuple(
            sorted(
                (key, class_name)
                for key, curated in rows
                for class_name in curated.reviewed_classes
            )
        ),
        confirmations=tuple(
            sorted(
                (key, box_id) for key, curated in rows for box_id in curated.confirmed
            )
        ),
    )
    layer_dir = paths.silver_dir(CURATED_DATASET)
    write_curated_set(
        curated=curated,
        curated_build_dir=build_dir(layer_dir=layer_dir, build_id=build_id),
    )
    publish_build(
        manifest_path=layer_dir / CURATED_MANIFEST,
        manifest=CuratedManifest(
            build_id=build_id,
            code_version="test",
            classes_build_id="classes1",
            event_builds={"coco": "none"},
            last_events=dict(last_events)
            if last_events is not None
            else {"coco": EventMarker(chain_id="chain", log_sequence=7)},
        ),
    )
    return build_id


def write_class_embeddings(
    *, store: LakeStore, class_vectors: Mapping[str, Sequence[float]]
) -> str:
    """Write one prompt vector per class as `config/class_embeddings`."""
    layer_dir = CvLakePaths(store.root).config_dir("class_embeddings")
    _write_table(
        path=class_embeddings_file(build_dir(layer_dir=layer_dir, build_id="text1")),
        table=pa.Table.from_pylist(
            mapping=[
                {
                    "class_name": name,
                    "template": "display_name",
                    "prompt": f"a photo of a {name}",
                    "embedding_model": EMBEDDING_MODEL,
                    "embedding_version": "1",
                    "embedding": list(vector),
                }
                for name, vector in sorted(class_vectors.items())
            ],
            schema=CLASS_EMBEDDING_SCHEMA,
        ),
    )
    publish_build(
        manifest_path=layer_dir / CLASS_EMBEDDINGS_MANIFEST,
        manifest=ClassEmbeddingsManifest(
            build_id="text1",
            code_version="test",
            classes_build_id="classes1",
            embedding_model=EMBEDDING_MODEL,
            embedding_version="1",
        ),
    )
    return "text1"


def write_crop_embeddings(
    *, store: LakeStore, crop_vectors: Mapping[CropKey, Sequence[float]]
) -> str:
    """Write the given crop vectors as `media/crop_embeddings`."""
    layer_dir = CvLakePaths(store.root).media_dir("crop_embeddings")
    _write_table(
        path=vectors_file(build_dir(layer_dir=layer_dir, build_id="crops1")),
        table=pa.Table.from_pylist(
            mapping=[
                {
                    "sha256": key.sha256,
                    "crop_x": key.x,
                    "crop_y": key.y,
                    "crop_width": key.width,
                    "crop_height": key.height,
                    "embedding_model": EMBEDDING_MODEL,
                    "embedding_version": "1/test",
                    "embedding": list(vector),
                }
                for key, vector in sorted(
                    crop_vectors.items(), key=lambda item: item[0].sha256
                )
            ],
            schema=MEDIA_CROP_EMBEDDING_SCHEMA,
        ),
    )
    publish_build(
        manifest_path=layer_dir / MEDIA_MANIFEST,
        manifest=MediaVectorsManifest(
            build_id="crops1",
            code_version="test",
            embedding_model=EMBEDDING_MODEL,
            embedding_version="1/test",
        ),
    )
    return "crops1"


def _write_table(*, path: UPath, table: pa.Table) -> None:
    with open_parquet_writer(path=path, schema=table.schema) as writer:
        writer.write_table(table)


def _write_classes(paths: CvLakePaths) -> str:
    tree_tables = _class_tree_tables()
    layer_dir = paths.config_dir("classes")
    target = build_dir(layer_dir=layer_dir, build_id="classes1")
    for table in CLASS_TABLES:
        _write_table(
            path=class_table_file(build_dir=target, table=table.name),
            table=tree_tables.get(table.name, table.schema.empty_table()),
        )
    publish_build(
        manifest_path=layer_dir / CLASSES_MANIFEST,
        manifest=ClassesManifest(
            build_id="classes1",
            code_version="test",
            tables=[table.name for table in CLASS_TABLES],
        ),
    )
    return "classes1"


def _class_tree_tables() -> dict[str, pa.Table]:
    tree = build_class_tree()
    return {
        "classes": pa.Table.from_pylist(
            mapping=[
                {
                    "class_name": name,
                    "display_name": name,
                    "description": name,
                    "origin": "wordnet",
                    "is_target": False,
                }
                for name in sorted(tree.names)
            ],
            schema=CLASS_SCHEMA,
        ),
        "class_edges": pa.Table.from_pylist(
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
        ),
    }


def _write_rules(paths: CvLakePaths) -> str:
    layer_dir = paths.config_dir("coverage_rules")
    _write_table(
        path=coverage_rules_file(build_dir(layer_dir=layer_dir, build_id="rules1")),
        table=pa.Table.from_pylist(
            mapping=[
                {"dataset": d, "class_name": c, "status": s, "reason": "test"}
                for d, c, s in COVERAGE_RULES
            ],
            schema=COVERAGE_RULE_SCHEMA,
        ),
    )
    publish_build(
        manifest_path=layer_dir / COVERAGE_RULES_MANIFEST,
        manifest=CoverageRulesManifest(
            build_id="rules1", code_version="test", classes_build_id="classes1"
        ),
    )
    return "rules1"


def _write_trust(paths: CvLakePaths) -> str:
    build = pin_settings(
        layer_dir=paths.config_dir("trust"),
        source=SettingsFile(path=Path("trust.yaml"), size=0, sha256="", settings=TRUST),
        code_version="test",
    )
    return build.manifest.build_id


def _write_image_files(
    *, paths: CvLakePaths, images: Sequence[GroupImage], source: str
) -> str:
    copy_path = f"bronze/{source}"
    splits = list(SPEC_BY_NAME[source].splits)
    write_manifest(
        path=paths.bronze_dir(source) / BRONZE_MANIFEST,
        manifest=CvBronzeManifest(
            dataset=source,
            mode=BronzeMode.DOWNLOAD,
            homepage="",
            license="CC BY 4.0",
            commercial_use=True,
            path=copy_path,
            splits=splits,
            image_roots=dict.fromkeys(splits, IMAGE_ROOTS[source]),
        ),
    )
    layer_dir = paths.media_dir("image_files") / source
    target = build_dir(layer_dir=layer_dir, build_id="files1")
    prefix = IMAGE_ROOTS[source].removeprefix(copy_path + "/") + "/"
    held = [
        image
        for image in images
        if any(IMAGE_SOURCE_BY_DATASET[copy.dataset] == source for copy in image.copies)
    ]
    files = sorted(
        {
            (prefix + copy.file_name, derive_fixture_key(image.name))
            for image in held
            for copy in image.copies
            if IMAGE_SOURCE_BY_DATASET[copy.dataset] == source
        }
    )
    _write_table(
        path=image_files_file(target),
        table=pa.Table.from_pylist(
            mapping=[
                {"image_source": source, "file_name": f, "size": 1, "sha256": s}
                for f, s in files
            ],
            schema=IMAGE_FILE_SCHEMA,
        ),
    )
    _write_table(
        path=media_images_file(target),
        table=pa.Table.from_pylist(
            mapping=[
                {
                    "sha256": derive_fixture_key(image.name),
                    "width": (image.file_size or (IMAGE_WIDTH, IMAGE_HEIGHT))[0],
                    "height": (image.file_size or (IMAGE_WIDTH, IMAGE_HEIGHT))[1],
                    "format": "JPEG",
                    "exif_orientation": None,
                    "phash": 0,
                    "error": None,
                }
                for image in sorted(held, key=lambda image: image.name)
            ],
            schema=MEDIA_IMAGE_SCHEMA,
        ),
    )
    publish_build(
        manifest_path=layer_dir / MEDIA_MANIFEST,
        manifest=MediaManifest(build_id="files1", code_version="test"),
    )
    return "files1"


def build_fixture_group(
    *,
    store: LakeStore,
    images: Sequence[GroupImage] = GROUP_IMAGES,
    silver_suffix: str = "1",
) -> GoldGroupBuild:
    """Write the inputs and build gold/coco on them."""
    return build_gold_group(
        store=store,
        paths=CvLakePaths(store.root),
        group="coco",
        specs=[SPEC_BY_NAME[name] for name in GROUP_SETS],
        inputs=write_group_lake(
            store=store, images=images, silver_suffix=silver_suffix
        ),
        code_version="test",
        built_at=datetime(2026, 12, 19, tzinfo=UTC),
    )


def _write_silver(
    *, paths: CvLakePaths, name: str, images: Sequence[GroupImage], build_id: str
) -> str:
    layer_dir = paths.silver_dir(name)
    target = build_dir(layer_dir=layer_dir, build_id=build_id)
    spec = SPEC_BY_NAME[name]
    splits = spec.splits
    for split in splits:
        copies = [
            copy
            for image in images
            for copy in image.copies
            if copy.dataset == name and copy.split == split
        ]
        key = {"dataset": name, "split": split}
        _write_table(
            path=images_file(build_dir=target, split=split),
            table=pa.Table.from_pylist(
                mapping=[
                    {
                        **key,
                        "file_name": copy.file_name,
                        "width": copy.width,
                        "height": copy.height,
                    }
                    for copy in copies
                ],
                schema=IMAGE_SCHEMA,
            ),
        )
        _write_table(
            path=boxes_file(build_dir=target, split=split),
            table=pa.Table.from_pylist(
                mapping=[
                    {
                        **key,
                        "file_name": copy.file_name,
                        "box_id": box.box_id,
                        "box_index": index,
                        "class_name": box.class_name,
                        "source_class": box.class_name.split(".")[0],
                        "x": box.x,
                        "y": box.y,
                        "w": box.w,
                        "h": box.h,
                        "origin": "source",
                        "is_class_corrected": False,
                        "is_geometry_corrected": False,
                    }
                    for copy in copies
                    for index, box in enumerate(copy.boxes)
                ],
                schema=BOX_SCHEMA,
            ),
        )
        _write_table(
            path=coverage_file(build_dir=target, split=split),
            table=pa.Table.from_pylist(
                mapping=[
                    {
                        **key,
                        "file_name": copy.file_name,
                        "class_name": class_name,
                        "status": status,
                    }
                    for copy in copies
                    for class_name, status in sorted(copy.claims.items())
                ],
                schema=COVERAGE_SCHEMA,
            ),
        )
    image_root = IMAGE_ROOTS[IMAGE_SOURCE_BY_DATASET[name]]
    publish_build(
        manifest_path=layer_dir / SILVER_MANIFEST,
        manifest=SilverManifest(
            dataset=name,
            code_version="test",
            build_id=build_id,
            license=spec.license,
            commercial_use=spec.commercial_use,
            image_roots=dict.fromkeys(splits, image_root),
            splits=list(splits),
        ),
    )
    return build_id
