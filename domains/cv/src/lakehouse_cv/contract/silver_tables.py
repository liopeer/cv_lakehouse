#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The Parquet schema that silver writes.

Three files per split. One row per image, one row per box, and one row per claim of the
publisher, each joining back to the image on `(dataset, split, file_name)`. A row per
box alone would lose an image that carries no box, and a detector needs those
negatives.

The asset `silver/<dataset>_embeddings` writes two more files per split: the
MobileCLIP vectors, one per image and one per box crop. A vector is 2 KB next to a box
row of a few dozen bytes, and most queries over silver want the boxes and not the
vectors. Silver then builds without a Triton server.

An embedding file is sorted by its id, in small row groups, so a reader of a few ids
skips the rest of the file. A crop embedding row holds the pixel crop that made its
vector. The footer names the model. ADR 0013 records why.

Every dataset writes the same columns. A source that knows nothing about `attr_blur`
leaves it null, which costs almost nothing in Parquet and keeps a multi dataset
`read_parquet([...])` free of `union_by_name`. DuckDB refuses a strict scan over files
whose schemas disagree, so one column set is what keeps a merge across datasets
simple.

The schema here is the write time validation. The COCO path had none.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pyarrow as pa
from upath import UPath

from lakehouse_core.table_spec import Layer, TableSpec

# Per box attributes, keyed by column name. A source declares the ones it fills in its
# `DatasetSpec`. Which ones a dataset really filled is a question for its Parquet, and
# the manifest does not answer it.
#
# LightlyStudio cannot show these yet: its `CreateObjectDetection` carries only a class
# name, a confidence and a box, and its public `Annotation` exposes no metadata. They
# are here for queries and for training, not for the GUI.
ATTRIBUTE_COLUMNS: tuple[pa.Field, ...] = (
    # WIDER FACE grades every face on five axes and flags the ones it rejected.
    pa.field(name="attr_blur", type=pa.int32()),
    pa.field(name="attr_expression", type=pa.int32()),
    pa.field(name="attr_illumination", type=pa.int32()),
    pa.field(name="attr_occlusion", type=pa.int32()),
    pa.field(name="attr_pose", type=pa.int32()),
    pa.field(name="attr_invalid", type=pa.bool_()),
    # Open Images marks a box that covers a crowd, and one that bounds a depiction.
    # COCO marks a crowd box with iscrowd.
    pa.field(name="attr_is_group_of", type=pa.bool_()),
    pa.field(name="attr_is_depiction", type=pa.bool_()),
    # TextOCR and HierText mark a word that no one can read. HierText also marks a
    # handwritten word and a vertical word.
    pa.field(name="attr_is_illegible", type=pa.bool_()),
    pa.field(name="attr_is_handwritten", type=pa.bool_()),
    pa.field(name="attr_is_vertical", type=pa.bool_()),
)

IMAGE_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="width", type=pa.int32(), nullable=False),
        pa.field(name="height", type=pa.int32(), nullable=False),
    ]
)

BOX_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="box_index", type=pa.int32(), nullable=False),
        # A synset of `config/classes`, such as `person.n.01`.
        pa.field(name="class_name", type=pa.string(), nullable=False),
        pa.field(name="source_class", type=pa.string()),
        pa.field(name="x", type=pa.float64(), nullable=False),
        pa.field(name="y", type=pa.float64(), nullable=False),
        pa.field(name="w", type=pa.float64(), nullable=False),
        pa.field(name="h", type=pa.float64(), nullable=False),
        pa.field(name="confidence", type=pa.float64()),
        *ATTRIBUTE_COLUMNS,
        # Always `source`, false and false: silver folds no curator edit (ADR 0028).
        # A change of the columns rebuilds every silver set, so they stay. Gold
        # copies `origin` and drops the two flags.
        pa.field(name="origin", type=pa.string(), nullable=False),
        pa.field(name="is_class_corrected", type=pa.bool_(), nullable=False),
        pa.field(name="is_geometry_corrected", type=pa.bool_(), nullable=False),
    ]
)

# The claims of the publisher per image: what a missing box of a class means there. See
# ADR 0023 and ADR 0031.
COVERAGE_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="class_name", type=pa.string(), nullable=False),
        # A value of `CoverageStatus`.
        pa.field(name="status", type=pa.string(), nullable=False),
    ]
)

# A variable length list, not a fixed size one. DuckDB reads a fixed size list as
# `FLOAT[512]`, and LightlyStudio's `sample_embedding.embedding` column is `FLOAT[]`, so
# a fixed size list would need a cast on every insert.
EMBEDDING_COLUMN = "embedding"
_EMBEDDING_FIELD = pa.field(
    name=EMBEDDING_COLUMN, type=pa.list_(pa.float32()), nullable=False
)

EMBEDDING_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="image_id", type=pa.string(), nullable=False),
        _EMBEDDING_FIELD,
    ]
)

# The box rounded onto the pixel grid, as the server cropped it. A box that moves less
# than half a pixel keeps its crop, and therefore its vector.
CROP_COLUMNS: tuple[pa.Field, ...] = (
    pa.field(name="crop_x", type=pa.int32(), nullable=False),
    pa.field(name="crop_y", type=pa.int32(), nullable=False),
    pa.field(name="crop_width", type=pa.int32(), nullable=False),
    pa.field(name="crop_height", type=pa.int32(), nullable=False),
)

CROP_EMBEDDING_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="split", type=pa.string(), nullable=False),
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="box_index", type=pa.int32(), nullable=False),
        *CROP_COLUMNS,
        _EMBEDDING_FIELD,
    ]
)

# The footer keys that name the model of every vector in an embedding file, and the
# version of the code around it.
EMBEDDING_MODEL_METADATA_KEY = b"embedding_model"
EMBEDDING_VERSION_METADATA_KEY = b"embedding_version"
# A row group of 1024 vectors is 2 MB. A page of a few thousand ids reads a few of them.
EMBEDDING_ROWS_PER_ROW_GROUP = 1024

SILVER_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="images",
        layer=Layer.SILVER,
        schema=IMAGE_SCHEMA,
        key=("dataset", "split", "file_name"),
        description="One row per image, boxed or not.",
    ),
    TableSpec(
        name="boxes",
        layer=Layer.SILVER,
        schema=BOX_SCHEMA,
        key=("box_id",),
        description="One row per box on a synset, flagged boxes included.",
    ),
    TableSpec(
        name="coverage",
        layer=Layer.SILVER,
        schema=COVERAGE_SCHEMA,
        key=("dataset", "split", "file_name", "class_name"),
        description="One row per claim of the publisher on an image and a synset.",
    ),
    TableSpec(
        name="embeddings",
        layer=Layer.SILVER,
        schema=EMBEDDING_SCHEMA,
        key=("image_id",),
        description="One MobileCLIP vector per image, sorted by `image_id`.",
    ),
    TableSpec(
        name="crop_embeddings",
        layer=Layer.SILVER,
        schema=CROP_EMBEDDING_SCHEMA,
        key=("box_id",),
        description="One MobileCLIP vector per box crop, sorted by `box_id`.",
    ),
)

# The annotation set of the curators. See ADR 0028. Its tables are keyed by the image
# key, the sha256 of the image bytes, as no split or file name names its images.
CURATED_DATASET = "curated"

CURATED_BOX_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
        pa.field(name="class_name", type=pa.string(), nullable=False),
        # The label in LightlyStudio.
        pa.field(name="source_class", type=pa.string()),
        pa.field(name="x", type=pa.float64(), nullable=False),
        pa.field(name="y", type=pa.float64(), nullable=False),
        pa.field(name="w", type=pa.float64(), nullable=False),
        pa.field(name="h", type=pa.float64(), nullable=False),
        pa.field(name="origin", type=pa.string(), nullable=False),
        # The last event of the box: its LightlyStudio dataset, database and box id.
        pa.field(name="studio_dataset", type=pa.string(), nullable=False),
        pa.field(name="chain_id", type=pa.string(), nullable=False),
        pa.field(name="studio_box_id", type=pa.string(), nullable=False),
        pa.field(name="log_sequence", type=pa.int64(), nullable=False),
    ]
)

# A box of another set that a curated box replaces. `box_id` is null for a tombstone.
SUPERSESSION_SCHEMA = pa.schema(
    [
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string()),
        pa.field(name="superseded_box_id", type=pa.string(), nullable=False),
    ]
)

CURATED_COVERAGE_SCHEMA = pa.schema(
    [
        pa.field(name="dataset", type=pa.string(), nullable=False),
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="class_name", type=pa.string(), nullable=False),
        pa.field(name="status", type=pa.string(), nullable=False),
    ]
)

# A box that a curator saw on a reviewed image, and kept.
CONFIRMATION_SCHEMA = pa.schema(
    [
        pa.field(name="image_key", type=pa.string(), nullable=False),
        pa.field(name="box_id", type=pa.string(), nullable=False),
    ]
)

CURATED_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="boxes",
        layer=Layer.SILVER,
        schema=CURATED_BOX_SCHEMA,
        key=("box_id",),
        description="One row per box that a curator edited or drew, and kept.",
    ),
    TableSpec(
        name="supersessions",
        layer=Layer.SILVER,
        schema=SUPERSESSION_SCHEMA,
        key=("image_key", "superseded_box_id"),
        description="One row per box of another set that a curated box replaces.",
    ),
    TableSpec(
        name="coverage",
        layer=Layer.SILVER,
        schema=CURATED_COVERAGE_SCHEMA,
        key=("image_key", "class_name"),
        description="One row per class that a curator reviewed on an image.",
    ),
    TableSpec(
        name="confirmations",
        layer=Layer.SILVER,
        schema=CONFIRMATION_SCHEMA,
        key=("image_key", "box_id"),
        description="One row per box on a reviewed image.",
    ),
)


def curated_table_file(*, build_dir: UPath, name: str) -> UPath:
    return build_dir / f"{name}.parquet"


# Rows buffered before a row group is written. A large split never lands in memory.
ROWS_PER_ROW_GROUP = 8192


def images_file(build_dir: UPath, split: str) -> UPath:
    return build_dir / "images" / f"{split}.parquet"


def boxes_file(build_dir: UPath, split: str) -> UPath:
    return build_dir / "boxes" / f"{split}.parquet"


def coverage_file(build_dir: UPath, split: str) -> UPath:
    return build_dir / "coverage" / f"{split}.parquet"


def embeddings_file(build_dir: UPath, split: str) -> UPath:
    return build_dir / "embeddings" / f"{split}.parquet"


def crop_embeddings_file(build_dir: UPath, split: str) -> UPath:
    return build_dir / "crop_embeddings" / f"{split}.parquet"


class BoxOrigin:
    # The publisher of the dataset annotated the box.
    SOURCE = "source"
    # A curator edited or drew the box in LightlyStudio.
    CURATED = "curated"


@dataclass(frozen=True)
class SilverBox:
    """One box on a synset, in pixel XYWH, clipped to its image.

    `box_id` names the box across layers and tools. `box_index` only numbers the boxes
    of one image, and shifts when a box drops.
    """

    box_id: str
    box_index: int
    class_name: str
    source_class: str
    x: float
    y: float
    w: float
    h: float
    confidence: float | None = None
    attrs: Mapping[str, int | bool | None] = field(default_factory=dict)


@dataclass(frozen=True)
class SilverCoverage:
    class_name: str
    status: str


@dataclass(frozen=True)
class SilverImage:
    """One image, the boxes that survived normalisation, and the claims on it."""

    file_name: str
    width: int
    height: int
    boxes: tuple[SilverBox, ...] = ()
    coverage: tuple[SilverCoverage, ...] = ()
