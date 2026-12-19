#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The media assets: the image files of each bronze source, and the images by sha256.

See ADR 0024. The key of an image is the sha256 of its bytes.
"""

# Dagster resolves the config and resource annotations at runtime, so this module
# must not postpone its annotations.

import hashlib
from collections.abc import Sequence

import dagster as dg

from lakehouse_core.bronze_manifest import BRONZE_MANIFEST
from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_cv.contract.manifests import (
    MEDIA_MANIFEST,
    CvBronzeManifest,
    MediaManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import MEDIA_TABLES, media_images_file
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import read_upstream_build_id
from lakehouse_cv.sources.source_registry import IMAGE_SOURCES, SOURCE_BY_NAME
from lakehouse_cv.transforms.image_bytes import MEDIA_BYTES_VERSION
from lakehouse_cv.transforms.image_files import (
    hash_pinned_images,
    list_bronze_images,
    memo_dir,
    merge_media_images,
    select_image_archives,
    write_image_files_build,
)
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_media_build,
    reuse_whole_build,
)

# Bump these when the rules of an asset change, but not the facts of a file.
IMAGE_FILES_LOGIC_VERSION = "1"
MEDIA_IMAGES_LOGIC_VERSION = "1"

MEDIA_IMAGES_KEY = dg.AssetKey(["media", "images"])


def build_image_files_key(image_source: str) -> dg.AssetKey:
    return dg.AssetKey(["media", "image_files", image_source])


def _select_tables(names: Sequence[str]) -> dict[str, dg.TableSchemaMetadataValue]:
    return build_table_schema_metadata(
        [table for table in MEDIA_TABLES if table.name in names]
    )


def build_image_files_asset(image_source: str) -> dg.AssetsDefinition:
    code_version = sha256_fingerprint(
        ["image_files", IMAGE_FILES_LOGIC_VERSION, MEDIA_BYTES_VERSION]
    )
    bronze_key = dg.AssetKey(["bronze", image_source])

    @dg.asset(
        key=build_image_files_key(image_source),
        deps=[bronze_key],
        group_name="media",
        kinds={"media", "parquet"},
        code_version=code_version,
        description=(
            f"Every image file in the image archives of bronze {image_source}, with "
            "its size and sha256, and the facts of each distinct image. A run reads "
            "only a new file."
        ),
        metadata=_select_tables(["image_files", "images"]),
    )
    def _image_files(
        context: dg.AssetExecutionContext, lake: CvLakeResource
    ) -> dg.MaterializeResult:
        bronze = CvBronzeManifest.model_validate_json(
            (lake.paths.bronze_dir(image_source) / BRONZE_MANIFEST).read_text()
        )
        copy_dir = lake.store.resolve(bronze.path)
        media_dir = lake.paths.media_dir("image_files") / image_source
        image_archives = select_image_archives(
            published_files=bronze.published_files,
            image_archives=SOURCE_BY_NAME[image_source].image_archives,
        )
        pins = hashlib.sha256(
            "\n".join(
                published_file.model_dump_json() for published_file in image_archives
            ).encode("utf-8")
        ).hexdigest()
        build_id = derive_build_id([code_version, pins])

        memos = []
        num_read = 0
        # Every run lists the files again, so a copy that changed fails here.
        listing = list_bronze_images(copy_dir=copy_dir, published_files=image_archives)
        context.log.info(
            f"Listed {sum(len(pinned.files) for pinned in listing):,} image files "
            f"in {len(listing)} archives of {image_source}."
        )
        for pinned in listing:
            memo = memo_dir(media_dir=media_dir, owner=pinned.owner)
            memos.append(memo)
            with lake.disk_lease.hold(
                target=copy_dir,
                reason=f"Hashing {image_source} {pinned.owner.path}",
                log=context.log,
            ):
                num_read += hash_pinned_images(
                    copy_dir=copy_dir,
                    pinned=pinned,
                    memo=memo,
                    workers=lake.media_read_workers,
                    log=context.log.info,
                )

        manifest_path = media_dir / MEDIA_MANIFEST
        if reuse_whole_build(
            manifest_path=manifest_path, build_id=build_id, model=MediaManifest
        ):
            return dg.MaterializeResult(
                data_version=dg.DataVersion(build_id),
                metadata={"build_id": build_id, "is_reused": True},
            )
        count = write_image_files_build(
            store=lake.store,
            image_source=image_source,
            memos=memos,
            build_dir=build_dir(layer_dir=media_dir, build_id=build_id),
        )
        publish_build(
            manifest_path=manifest_path,
            manifest=MediaManifest(
                build_id=build_id,
                code_version=code_version,
                input_builds={bronze_key.to_user_string(): pins},
            ),
        )
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={
                "build_id": build_id,
                "is_reused": False,
                "dagster/row_count": count.num_files,
                "num_images": count.num_images,
                "num_errors": count.num_errors,
                "num_read": num_read,
            },
        )

    return _image_files


class MediaImagesConfig(dg.Config):
    # The image sources to join. None joins every source. A lake that holds only some
    # sources names them here, as the asset does not guess from the disk.
    image_sources: list[str] | None = None


def build_media_images_asset() -> dg.AssetsDefinition:
    code_version = sha256_fingerprint(["images", MEDIA_IMAGES_LOGIC_VERSION])

    @dg.asset(
        key=MEDIA_IMAGES_KEY,
        deps=[build_image_files_key(source) for source in IMAGE_SOURCES],
        group_name="media",
        kinds={"media", "parquet"},
        code_version=code_version,
        description=(
            "One row per distinct image of every source, by sha256: its size, format, "
            "EXIF orientation and pHash. An image source with no build fails the run."
        ),
        metadata=_select_tables(["images"]),
    )
    def _images(
        context: dg.AssetExecutionContext,
        config: MediaImagesConfig,
        lake: CvLakeResource,
    ) -> dg.MaterializeResult:
        unknown = set(config.image_sources or []) - set(IMAGE_SOURCES)
        if unknown:
            raise dg.Failure(description=f"No such image source: {sorted(unknown)}")
        selected = [
            source
            for source in IMAGE_SOURCES
            if config.image_sources is None or source in config.image_sources
        ]
        input_builds = {
            source: read_upstream_build_id(
                context=context, key=build_image_files_key(source)
            )
            for source in selected
        }
        build_id = derive_build_id(
            [code_version, *(f"{s}={b}" for s, b in sorted(input_builds.items()))]
        )
        media_dir = lake.paths.media_dir("images")
        manifest_path = media_dir / MEDIA_MANIFEST
        if reuse_whole_build(
            manifest_path=manifest_path, build_id=build_id, model=MediaManifest
        ):
            return dg.MaterializeResult(
                data_version=dg.DataVersion(build_id),
                metadata={"build_id": build_id, "is_reused": True},
            )
        image_files_builds = []
        for source, source_build_id in input_builds.items():
            layer_dir = lake.paths.media_dir("image_files") / source
            read_media_build(
                layer_dir=layer_dir, build_id=source_build_id, model=MediaManifest
            )
            image_files_builds.append(
                build_dir(layer_dir=layer_dir, build_id=source_build_id)
            )
        num_images = merge_media_images(
            store=lake.store,
            image_files_builds=image_files_builds,
            target=media_images_file(build_dir(layer_dir=media_dir, build_id=build_id)),
        )
        publish_build(
            manifest_path=manifest_path,
            manifest=MediaManifest(
                build_id=build_id,
                code_version=code_version,
                input_builds={
                    build_image_files_key(source).to_user_string(): source_build_id
                    for source, source_build_id in input_builds.items()
                },
            ),
        )
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={
                "build_id": build_id,
                "is_reused": False,
                "dagster/row_count": num_images,
                "image_sources": selected,
            },
        )

    return _images


defs = dg.Definitions(
    assets=[
        *(build_image_files_asset(source) for source in IMAGE_SOURCES),
        build_media_images_asset(),
    ]
)
