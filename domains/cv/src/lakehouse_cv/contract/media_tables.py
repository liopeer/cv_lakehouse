#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The Parquet schema that the group `media` writes. See ADR 0024.

The key of an image is the sha256 of its bytes. `image_files` maps each file of a
bronze source to its sha256. `images` holds one row of facts per sha256. The vectors
are keyed by the sha256, the crop for a crop vector, the model and the version.
"""

from __future__ import annotations

import posixpath

import pyarrow as pa
from upath import UPath

from lakehouse_core.table_spec import Layer, TableSpec
from lakehouse_cv.contract.silver_tables import CROP_COLUMNS, EMBEDDING_COLUMN

IMAGE_FILE_SCHEMA = pa.schema(
    [
        # The bronze source that holds the file.
        pa.field(name="image_source", type=pa.string(), nullable=False),
        # Relative to the bronze copy, as `BronzeManifest.path` locates it.
        pa.field(name="file_name", type=pa.string(), nullable=False),
        pa.field(name="size", type=pa.int64(), nullable=False),
        pa.field(name="sha256", type=pa.string(), nullable=False),
    ]
)

# A file that Pillow cannot read has an error and no facts.
MEDIA_IMAGE_SCHEMA = pa.schema(
    [
        pa.field(name="sha256", type=pa.string(), nullable=False),
        # As stored. The EXIF orientation is not applied.
        pa.field(name="width", type=pa.int32()),
        pa.field(name="height", type=pa.int32()),
        pa.field(name="format", type=pa.string()),
        # The EXIF tag 274, from 1 to 8. Null when the file has none.
        pa.field(name="exif_orientation", type=pa.int8()),
        pa.field(name="phash", type=pa.uint64()),
        pa.field(name="error", type=pa.string()),
    ]
)

_VECTOR_FIELDS: tuple[pa.Field, ...] = (
    pa.field(name="embedding_model", type=pa.string(), nullable=False),
    # The version of the code and the preprocessing of the server.
    pa.field(name="embedding_version", type=pa.string(), nullable=False),
    pa.field(name=EMBEDDING_COLUMN, type=pa.list_(pa.float32()), nullable=False),
)

MEDIA_IMAGE_EMBEDDING_SCHEMA = pa.schema(
    [pa.field(name="sha256", type=pa.string(), nullable=False), *_VECTOR_FIELDS]
)

MEDIA_CROP_EMBEDDING_SCHEMA = pa.schema(
    [
        pa.field(name="sha256", type=pa.string(), nullable=False),
        *CROP_COLUMNS,
        *_VECTOR_FIELDS,
    ]
)

NEAR_DUPLICATE_SCHEMA = pa.schema(
    [
        # The smaller sha256 first. The same bytes in two groups pair with themselves.
        pa.field(name="sha256_a", type=pa.string(), nullable=False),
        pa.field(name="sha256_b", type=pa.string(), nullable=False),
        pa.field(name="groups_a", type=pa.list_(pa.string()), nullable=False),
        pa.field(name="groups_b", type=pa.list_(pa.string()), nullable=False),
        pa.field(name="hamming", type=pa.int8(), nullable=False),
        # Null when an image has no vector.
        pa.field(name="cosine", type=pa.float32()),
    ]
)

MEDIA_TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="image_files",
        layer=Layer.MEDIA,
        schema=IMAGE_FILE_SCHEMA,
        key=("image_source", "file_name"),
        description="One row per image file of a bronze source, with its sha256.",
    ),
    TableSpec(
        name="images",
        layer=Layer.MEDIA,
        schema=MEDIA_IMAGE_SCHEMA,
        key=("sha256",),
        description="One row per distinct image: its size, format and pHash.",
    ),
    TableSpec(
        name="image_embeddings",
        layer=Layer.MEDIA,
        schema=MEDIA_IMAGE_EMBEDDING_SCHEMA,
        key=("sha256",),
        description="One MobileCLIP vector per image, sorted by `sha256`.",
    ),
    TableSpec(
        name="crop_embeddings",
        layer=Layer.MEDIA,
        schema=MEDIA_CROP_EMBEDDING_SCHEMA,
        key=("sha256", "crop_x", "crop_y", "crop_width", "crop_height"),
        description="One MobileCLIP vector per crop of an image, sorted by `sha256`.",
    ),
    TableSpec(
        name="near_duplicates",
        layer=Layer.MEDIA,
        schema=NEAR_DUPLICATE_SCHEMA,
        key=("sha256_a", "sha256_b"),
        description="Pairs of images of two pixel groups with a close pHash.",
    ),
)

# The box on the pixel grid, from a silver or a gold box row. `round_even` rounds half
# to even, as Python's `round` does. A box under half a pixel still names one pixel, so
# the crop on the server has an area. A crop starts no later than the last pixel of its
# box. Rounding otherwise moves a sliver at the image border off the image, and the
# server then crops nothing.
CROP_SQL = """
least(round_even(x, 0), ceil(x + w) - 1)::integer as crop_x,
least(round_even(y, 0), ceil(y + h) - 1)::integer as crop_y,
greatest(1, round_even(w, 0))::integer as crop_width,
greatest(1, round_even(h, 0))::integer as crop_height
"""


def derive_bronze_prefix(*, image_root: str, bronze_path: str) -> str:
    """Return the path of an image root under its bronze copy, with a final slash.

    Both are locations as the manifests store them. A root that is the copy itself
    gives an empty prefix.
    """
    root = image_root.rstrip("/")
    copy = bronze_path.rstrip("/")
    if root == copy:
        return ""
    if not root.startswith(copy + "/"):
        raise ValueError(f"The image root {image_root} is not under {bronze_path}.")
    return posixpath.normpath(root.removeprefix(copy + "/")) + "/"


def derive_bronze_file_name(
    *, image_root: str, bronze_path: str, file_name: str
) -> str:
    """Return the name of a silver file relative to its bronze copy."""
    prefix = derive_bronze_prefix(image_root=image_root, bronze_path=bronze_path)
    return prefix + file_name


def image_files_file(build_dir: UPath) -> UPath:
    return build_dir / "image_files.parquet"


def media_images_file(build_dir: UPath) -> UPath:
    return build_dir / "images.parquet"


def vectors_file(build_dir: UPath) -> UPath:
    return build_dir / "vectors.parquet"


def near_duplicates_file(build_dir: UPath) -> UPath:
    return build_dir / "near_duplicates.parquet"
