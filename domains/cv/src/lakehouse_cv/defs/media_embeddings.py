#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The media vectors: one MobileCLIP vector per image, and one per crop of a silver box.

Both assets fail when no Triton server is set. The vectors come from a cache per model
and version, so a run embeds only a key that the cache lacks. See ADR 0024.
"""

# Dagster resolves the config and resource annotations at runtime, so this module
# must not postpone its annotations.

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager

import dagster as dg
from upath import UPath

from lakehouse_core.bronze_manifest import BRONZE_MANIFEST
from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.lake_store import build_reader_locator
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.manifests import (
    MEDIA_MANIFEST,
    CvBronzeManifest,
    MediaManifest,
    MediaVectorsManifest,
    SilverManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import (
    MEDIA_TABLES,
    derive_bronze_prefix,
    image_files_file,
    media_images_file,
    vectors_file,
)
from lakehouse_cv.contract.silver_tables import boxes_file
from lakehouse_cv.defs.media import MEDIA_IMAGES_KEY
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import read_upstream_build_id
from lakehouse_cv.sources.source_registry import IMAGE_SOURCE_BY_DATASET, SOURCE_BY_NAME
from lakehouse_cv.transforms.embedding_files import EMBEDDING_VERSION
from lakehouse_cv.transforms.embeddings import EMBEDDING_MODEL, TritonEmbedder
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_media_build,
    read_silver_build,
    read_silver_manifest,
    reuse_whole_build,
    silver_build_dir,
)
from lakehouse_cv.transforms.media_vectors import (
    MEDIA_CROP_VECTORS,
    MEDIA_IMAGE_VECTORS,
    MediaVectorInputs,
    MediaVectorTable,
    SplitRoot,
    describe_media_version,
    list_legacy_pools,
    media_cache_dir,
    write_media_vectors,
)

# Long enough for a request that waits in the queue of Triton.
PRESIGNED_URL_SECONDS = 3600
# Bump this when the rules of the vector assets change, but not a vector.
MEDIA_VECTORS_LOGIC_VERSION = "1"

IMAGE_EMBEDDINGS_KEY = dg.AssetKey(["media", "image_embeddings"])
CROP_EMBEDDINGS_KEY = dg.AssetKey(["media", "crop_embeddings"])
IMAGE_FILES_PREFIX = "media/image_files/"


class CropEmbeddingsConfig(dg.Config):
    # The silver datasets whose boxes need a vector. None takes every dataset. A lake
    # that holds only some datasets names them here.
    datasets: list[str] | None = None


def _derive_code_version(table: MediaVectorTable) -> str:
    # The server URL is not part of it: moving the server leaves the vectors as they
    # were. The preprocessing is part of the build id, as only the server knows it.
    return sha256_fingerprint(
        [table.name, MEDIA_VECTORS_LOGIC_VERSION, EMBEDDING_MODEL, EMBEDDING_VERSION]
    )


def _open_embedder(lake: CvLakeResource) -> TritonEmbedder:
    if lake.triton_url is None:
        raise dg.Failure(
            description="CV_LAKEHOUSE_TRITON_URL is unset, so nothing can embed."
        )
    return TritonEmbedder(lake.triton_url)


def _read_bronze_manifest(lake: CvLakeResource, image_source: str) -> CvBronzeManifest:
    return read_manifest(
        path=lake.paths.bronze_dir(image_source) / BRONZE_MANIFEST,
        model=CvBronzeManifest,
    )


def _derive_split_roots(
    lake: CvLakeResource, silver: SilverManifest
) -> list[SplitRoot]:
    image_source = IMAGE_SOURCE_BY_DATASET[silver.dataset]
    bronze = _read_bronze_manifest(lake=lake, image_source=image_source)
    return [
        SplitRoot(
            dataset=silver.dataset,
            split=split,
            image_source=image_source,
            prefix=derive_bronze_prefix(
                image_root=silver.image_roots[split], bronze_path=bronze.path
            ),
        )
        for split in silver.splits
    ]


def _list_legacy_pools(
    *, lake: CvLakeResource, table: MediaVectorTable, silvers: Sequence[SilverManifest]
) -> list[UPath]:
    legacy_version = sha256_fingerprint([EMBEDDING_MODEL, EMBEDDING_VERSION])
    return [
        pool
        for silver in silvers
        for pool in list_legacy_pools(
            table=table,
            cache_dir=lake.paths.embeddings_dir(silver.dataset)
            / "cache"
            / legacy_version,
            splits=silver.splits,
        )
    ]


def _read_current_silvers(lake: CvLakeResource) -> list[SilverManifest]:
    """Read the silver manifests that exist, to find the silver caches to copy.

    The copy is a memo that a sample check guards, so it reads outside the lineage.
    """
    silvers = []
    for name in SOURCE_BY_NAME:
        try:
            silvers.append(read_silver_manifest(paths=lake.paths, name=name))
        except FileNotFoundError:
            continue
    return silvers


def _write_vectors(
    *,
    context: dg.AssetExecutionContext,
    lake: CvLakeResource,
    table: MediaVectorTable,
    input_builds: dict[str, str],
    read_inputs: Callable[[MediaManifest], MediaVectorInputs],
) -> dg.MaterializeResult:
    """Build the vectors of one table, from `media/images` and other inputs."""
    embedder = _open_embedder(lake)
    preprocessing = embedder.read_preprocessing()
    code_version = _derive_code_version(table)
    images_build_id = read_upstream_build_id(context=context, key=MEDIA_IMAGES_KEY)
    input_builds = {MEDIA_IMAGES_KEY.to_user_string(): images_build_id, **input_builds}
    build_id = derive_build_id(
        [
            code_version,
            preprocessing,
            *(f"{key}={value}" for key, value in sorted(input_builds.items())),
        ]
    )
    media_dir = lake.paths.media_dir(table.name)
    manifest_path = media_dir / MEDIA_MANIFEST
    if reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=MediaVectorsManifest
    ):
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={"build_id": build_id, "is_reused": True},
        )
    images = read_media_build(
        layer_dir=lake.paths.media_dir("images"),
        build_id=images_build_id,
        model=MediaManifest,
    )
    copy_dirs = {
        source: lake.store.resolve(
            _read_bronze_manifest(lake=lake, image_source=source).path
        )
        for source in _list_image_sources(images)
    }

    def hold_disk(image_source: str) -> AbstractContextManager[None]:
        return lake.disk_lease.hold(
            target=copy_dirs[image_source],
            reason=f"Embedding {table.name} of {image_source}",
            log=context.log,
        )

    count = write_media_vectors(
        store=lake.store,
        embedder=embedder,
        table=table,
        inputs=read_inputs(images),
        preprocessing=preprocessing,
        cache_dir=media_cache_dir(media_dir=media_dir, preprocessing=preprocessing),
        target=vectors_file(build_dir(layer_dir=media_dir, build_id=build_id)),
        # A lake on an object store reaches Triton as presigned URLs, made batch by
        # batch, just before each request.
        locators={
            source: build_reader_locator(
                copy_dir, expires_seconds=PRESIGNED_URL_SECONDS
            )
            for source, copy_dir in copy_dirs.items()
        },
        hold_disk=hold_disk,
        log=context.log.info,
    )
    publish_build(
        manifest_path=manifest_path,
        manifest=MediaVectorsManifest(
            build_id=build_id,
            code_version=code_version,
            input_builds=input_builds,
            embedding_model=EMBEDDING_MODEL,
            embedding_version=describe_media_version(preprocessing),
        ),
    )
    return dg.MaterializeResult(
        data_version=dg.DataVersion(build_id),
        metadata={
            "build_id": build_id,
            "is_reused": False,
            "dagster/row_count": count.written,
            "num_seeded": count.seeded,
            "num_embedded": count.embedded,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_version": describe_media_version(preprocessing),
        },
    )


def _list_image_sources(images: MediaManifest) -> list[str]:
    return [
        key.removeprefix(IMAGE_FILES_PREFIX)
        for key in images.input_builds
        if key.startswith(IMAGE_FILES_PREFIX)
    ]


def _list_image_files(lake: CvLakeResource, images: MediaManifest) -> list[UPath]:
    return [
        image_files_file(
            build_dir(
                layer_dir=lake.paths.media_dir("image_files") / source,
                build_id=images.input_builds[IMAGE_FILES_PREFIX + source],
            )
        )
        for source in _list_image_sources(images)
    ]


def _read_images_file(lake: CvLakeResource, images: MediaManifest) -> UPath:
    return media_images_file(
        build_dir(layer_dir=lake.paths.media_dir("images"), build_id=images.build_id)
    )


def build_image_embeddings_asset() -> dg.AssetsDefinition:
    table = MEDIA_IMAGE_VECTORS

    @dg.asset(
        key=IMAGE_EMBEDDINGS_KEY,
        deps=[MEDIA_IMAGES_KEY],
        group_name="media",
        kinds={"media", "parquet"},
        code_version=_derive_code_version(table),
        description=(
            f"One {EMBEDDING_MODEL} vector per image of media/images, by sha256. An "
            "image that Pillow cannot read gets none. Needs CV_LAKEHOUSE_TRITON_URL."
        ),
        metadata=build_table_schema_metadata(
            [spec for spec in MEDIA_TABLES if spec.name == table.name]
        ),
    )
    def _image_embeddings(
        context: dg.AssetExecutionContext, lake: CvLakeResource
    ) -> dg.MaterializeResult:
        def read_inputs(images: MediaManifest) -> MediaVectorInputs:
            silvers = _read_current_silvers(lake)
            return MediaVectorInputs(
                image_files=_list_image_files(lake=lake, images=images),
                images=_read_images_file(lake=lake, images=images),
                split_roots=[
                    root
                    for silver in silvers
                    for root in _derive_split_roots(lake=lake, silver=silver)
                ],
                legacy_pools=_list_legacy_pools(
                    lake=lake, table=table, silvers=silvers
                ),
            )

        return _write_vectors(
            context=context,
            lake=lake,
            table=table,
            input_builds={},
            read_inputs=read_inputs,
        )

    return _image_embeddings


def build_crop_embeddings_asset() -> dg.AssetsDefinition:
    table = MEDIA_CROP_VECTORS

    @dg.asset(
        key=CROP_EMBEDDINGS_KEY,
        deps=[MEDIA_IMAGES_KEY, *(dg.AssetKey(["silver", n]) for n in SOURCE_BY_NAME)],
        group_name="media",
        kinds={"media", "parquet"},
        code_version=_derive_code_version(table),
        description=(
            f"One {EMBEDDING_MODEL} vector per crop of a silver box, by sha256 and "
            "crop. Needs CV_LAKEHOUSE_TRITON_URL."
        ),
        metadata=build_table_schema_metadata(
            [spec for spec in MEDIA_TABLES if spec.name == table.name]
        ),
    )
    def _crop_embeddings(
        context: dg.AssetExecutionContext,
        config: CropEmbeddingsConfig,
        lake: CvLakeResource,
    ) -> dg.MaterializeResult:
        unknown = set(config.datasets or []) - set(SOURCE_BY_NAME)
        if unknown:
            raise dg.Failure(description=f"No such dataset: {sorted(unknown)}")
        silver_build_ids = {
            name: read_upstream_build_id(
                context=context, key=dg.AssetKey(["silver", name])
            )
            for name in SOURCE_BY_NAME
            if config.datasets is None or name in config.datasets
        }

        def read_inputs(images: MediaManifest) -> MediaVectorInputs:
            silvers = [
                read_silver_build(paths=lake.paths, name=name, build_id=build_id)
                for name, build_id in silver_build_ids.items()
            ]
            return MediaVectorInputs(
                image_files=_list_image_files(lake=lake, images=images),
                images=_read_images_file(lake=lake, images=images),
                split_roots=[
                    root
                    for silver in silvers
                    for root in _derive_split_roots(lake=lake, silver=silver)
                ],
                boxes=[
                    boxes_file(
                        build_dir=silver_build_dir(paths=lake.paths, manifest=silver),
                        split=split,
                    )
                    for silver in silvers
                    for split in silver.splits
                ],
                legacy_pools=_list_legacy_pools(
                    lake=lake, table=table, silvers=silvers
                ),
            )

        return _write_vectors(
            context=context,
            lake=lake,
            table=table,
            input_builds={
                f"silver/{name}": build_id
                for name, build_id in silver_build_ids.items()
            },
            read_inputs=read_inputs,
        )

    return _crop_embeddings


defs = dg.Definitions(
    assets=[build_image_embeddings_asset(), build_crop_embeddings_asset()]
)
