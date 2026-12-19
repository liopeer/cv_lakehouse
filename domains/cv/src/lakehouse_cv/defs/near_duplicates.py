#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The near duplicates: images of two pixel groups with a close pHash. See ADR 0024."""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

import dagster as dg

from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_cv.contract.manifests import (
    MEDIA_MANIFEST,
    MediaManifest,
    MediaVectorsManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import (
    MEDIA_TABLES,
    image_files_file,
    media_images_file,
    near_duplicates_file,
    vectors_file,
)
from lakehouse_cv.contract.pixel_groups import PIXEL_GROUP_BY_IMAGE_SOURCE
from lakehouse_cv.defs.media import MEDIA_IMAGES_KEY
from lakehouse_cv.defs.media_embeddings import IMAGE_EMBEDDINGS_KEY, IMAGE_FILES_PREFIX
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import (
    read_optional_upstream_build_id,
    read_upstream_build_id,
)
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_media_build,
    reuse_whole_build,
)
from lakehouse_cv.transforms.near_duplicates import (
    PHASH_CANDIDATE_DISTANCE,
    write_near_duplicates,
)

NEAR_DUPLICATES_KEY = dg.AssetKey(["media", "near_duplicates"])
# Bump this when the rules of the search change.
NEAR_DUPLICATES_LOGIC_VERSION = "1"


def build_near_duplicates_asset() -> dg.AssetsDefinition:
    code_version = sha256_fingerprint(
        [
            "near_duplicates",
            NEAR_DUPLICATES_LOGIC_VERSION,
            str(PHASH_CANDIDATE_DISTANCE),
            *(f"{s}={g}" for s, g in sorted(PIXEL_GROUP_BY_IMAGE_SOURCE.items())),
        ]
    )

    @dg.asset(
        key=NEAR_DUPLICATES_KEY,
        deps=[MEDIA_IMAGES_KEY, IMAGE_EMBEDDINGS_KEY],
        group_name="media",
        kinds={"media", "parquet"},
        code_version=code_version,
        description=(
            f"Pairs of images of two pixel groups whose pHashes differ by at most "
            f"{PHASH_CANDIDATE_DISTANCE} bits, and the same bytes in two groups. The "
            "cosine of the image vectors is null while media/image_embeddings has no "
            "build."
        ),
        metadata=build_table_schema_metadata(
            [table for table in MEDIA_TABLES if table.name == "near_duplicates"]
        ),
    )
    def _near_duplicates(
        context: dg.AssetExecutionContext, lake: CvLakeResource
    ) -> dg.MaterializeResult:
        images_build_id = read_upstream_build_id(context=context, key=MEDIA_IMAGES_KEY)
        vectors_build_id = read_optional_upstream_build_id(
            context=context, key=IMAGE_EMBEDDINGS_KEY
        )
        input_builds = {MEDIA_IMAGES_KEY.to_user_string(): images_build_id}
        if vectors_build_id is not None:
            input_builds[IMAGE_EMBEDDINGS_KEY.to_user_string()] = vectors_build_id
        build_id = derive_build_id(
            [code_version, *(f"{k}={v}" for k, v in sorted(input_builds.items()))]
        )
        media_dir = lake.paths.media_dir("near_duplicates")
        manifest_path = media_dir / MEDIA_MANIFEST
        if reuse_whole_build(
            manifest_path=manifest_path, build_id=build_id, model=MediaManifest
        ):
            return dg.MaterializeResult(
                data_version=dg.DataVersion(build_id),
                metadata={"build_id": build_id, "is_reused": True},
            )
        images_dir = lake.paths.media_dir("images")
        images = read_media_build(
            layer_dir=images_dir, build_id=images_build_id, model=MediaManifest
        )
        image_files = [
            image_files_file(
                build_dir(
                    layer_dir=lake.paths.media_dir("image_files")
                    / key.removeprefix(IMAGE_FILES_PREFIX),
                    build_id=source_build_id,
                )
            )
            for key, source_build_id in images.input_builds.items()
            if key.startswith(IMAGE_FILES_PREFIX)
        ]
        image_vectors = None
        if vectors_build_id is not None:
            vectors_dir = lake.paths.media_dir("image_embeddings")
            read_media_build(
                layer_dir=vectors_dir,
                build_id=vectors_build_id,
                model=MediaVectorsManifest,
            )
            image_vectors = vectors_file(
                build_dir(layer_dir=vectors_dir, build_id=vectors_build_id)
            )
        count = write_near_duplicates(
            store=lake.store,
            image_files=image_files,
            images=media_images_file(
                build_dir(layer_dir=images_dir, build_id=images_build_id)
            ),
            image_vectors=image_vectors,
            group_by_image_source=PIXEL_GROUP_BY_IMAGE_SOURCE,
            target=near_duplicates_file(
                build_dir(layer_dir=media_dir, build_id=build_id)
            ),
        )
        publish_build(
            manifest_path=manifest_path,
            manifest=MediaManifest(
                build_id=build_id, code_version=code_version, input_builds=input_builds
            ),
        )
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={
                "build_id": build_id,
                "is_reused": False,
                "dagster/row_count": count.num_pairs,
                "num_same_bytes": count.num_same_bytes,
                "num_low_information_hashes": count.num_low_information_hashes,
                "has_cosine": image_vectors is not None,
            },
        )

    return _near_duplicates


defs = dg.Definitions(assets=[build_near_duplicates_asset()])
