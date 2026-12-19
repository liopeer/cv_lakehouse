#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The read only HTTP API over the gold groups.

Start it with `make api`, or in the app image with
`uvicorn --factory lakehouse_cv.gold_api.app:create_app_from_env`. Nothing here
authenticates, so keep it on a private network.

Every request reads `gold/<group>/_gold.json` again, so a gold build shows up with no
restart.

`/v1/silver/<set>/...` serves the current build of one silver set, for the read-only
views of LightlyStudio (ADR 0028 rule 32). `/v1/exports/<spec>/...` serves the latest
build of an export with `studio: true`, for its editable dataset (ADR 0029).
"""

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Query, Response
from pydantic import BaseModel

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.deployment_settings import StudioClassSettings
from lakehouse_cv.contract.manifests import (
    RELEASE_FORMAT_VERSION,
    SETTINGS_MANIFEST,
    GoldClass,
    GoldGroupManifest,
    ReleaseManifest,
    SettingsManifest,
)
from lakehouse_cv.gold_api.arrow_responses import build_rows_response
from lakehouse_cv.gold_api.export_queries import (
    ExportClass,
    ExportViewCache,
    ExportViewFiles,
    ServedExport,
    count_export_images,
    find_served_export,
    list_served_exports,
    read_export_page,
)
from lakehouse_cv.gold_api.gold_queries import (
    IMAGE_VECTORS_NAME,
    GoldTable,
    count_gold_images,
    find_media_vectors,
    list_box_classes,
    map_classes_to_nearest,
    read_gold_catalog,
    read_gold_page,
    read_work_queue_page,
)
from lakehouse_cv.gold_api.row_filters import (
    DRAFT_RELEASE,
    BoxFilter,
    ImageFilter,
    ImageSelection,
    ShardSelection,
    SilverFilter,
    WorkQueueFilter,
)
from lakehouse_cv.gold_api.silver_queries import (
    ServedSilverSet,
    SilverBuildChangedError,
    SilverViewCache,
    SilverViewFiles,
    count_silver_images,
    find_served_silver_set,
    list_served_silver_sets,
    list_silver_classes,
    read_silver_page,
)
from lakehouse_cv.settings import CvLakePaths, CvSettings
from lakehouse_cv.transforms.class_tables import read_built_class_tables
from lakehouse_cv.transforms.gold_release import (
    list_release_numbers,
    read_release_manifest,
)
from lakehouse_cv.transforms.layer_builds import read_silver_manifest
from lakehouse_cv.transforms.settings_builds import read_settings_build

VECTOR_TABLES = (GoldTable.EMBEDDINGS, GoldTable.CROP_EMBEDDINGS)


class ServedGold(BaseModel):
    """The current build of every gold group, and the model of the vectors."""

    groups: list[GoldGroupManifest]
    # The model and the version of the image vectors, or None when none are served.
    embedding_model: str | None
    embedding_version: str | None
    # The silver sets of the read-only views.
    silver_sets: list[ServedSilverSet] = []
    # The exports of the editable export datasets.
    exports: list[ServedExport] = []


def create_app_from_env() -> FastAPI:
    settings = CvSettings()
    return create_app(
        LakeStore(
            root=settings.root,
            storage_options=settings.storage_options,
            duckdb_threads=settings.duckdb_threads,
            duckdb_memory_limit=settings.duckdb_memory_limit,
        )
    )


def create_app(store: LakeStore, silver_cache_dir: Path | None = None) -> FastAPI:
    """Serve gold. `silver_cache_dir` keeps the silver and export views, else a temp
    directory.
    """
    app = FastAPI(title="cv_lakehouse gold")
    paths = CvLakePaths(store.root)
    cache_dir = silver_cache_dir or Path(tempfile.mkdtemp(prefix="silver_views_"))
    silver_views = SilverViewCache(store=store, cache_dir=cache_dir)
    export_views = ExportViewCache(store=store, cache_dir=cache_dir / "exports")
    # A build of config/classes never changes, so its tree is read once.
    trees: dict[str, ClassTree] = {}
    display_names: dict[str, dict[str, str]] = {}

    def read_catalog() -> dict[str, GoldGroupManifest]:
        catalog = read_gold_catalog(paths)
        if not catalog:
            raise HTTPException(status_code=503, detail="Gold is not materialized.")
        return catalog

    def load_classes(build_id: str) -> ClassTree:
        if build_id not in trees:
            tables = read_built_class_tables(paths=paths, build_id=build_id)
            trees[build_id] = ClassTree.from_tables(
                classes=tables["classes"], class_edges=tables["class_edges"]
            )
            display_names[build_id] = {
                row["class_name"]: row["display_name"]
                for row in tables["classes"].to_pylist()
            }
        return trees[build_id]

    def describe_classes(*, names: list[str], build_ids: set[str]) -> list[GoldClass]:
        known: dict[str, str] = {}
        for build_id in sorted(build_ids):
            load_classes(build_id)
            known |= display_names[build_id]
        return [
            GoldClass(class_name=name, display_name=known.get(name, name))
            for name in names
        ]

    def read_release_or_404(release: int) -> ReleaseManifest:
        if release not in list_release_numbers(paths):
            raise HTTPException(status_code=404, detail=f"No release {release}.")
        return read_release_manifest(paths=paths, release=release)

    def read_release(release: int) -> ReleaseManifest:
        manifest = read_release_or_404(release)
        if manifest.format_version != RELEASE_FORMAT_VERSION:
            raise HTTPException(
                status_code=410,
                detail=(
                    f"Release {release} holds the rows before the gold groups, and the "
                    "API no longer serves them. Name a newer release, or `draft`."
                ),
            )
        return manifest

    def resolve_release(row_filter: ImageSelection) -> ReleaseManifest | None:
        """Return the release that holds the val and test rows, or None for gold."""
        reads_eval_rows = not row_filter.role or any(
            role.is_eval for role in row_filter.role
        )
        if not reads_eval_rows or row_filter.release == DRAFT_RELEASE:
            return None
        if row_filter.release is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "This request can return val and test rows. Name their release "
                    "with `release`: a number, or `draft`."
                ),
            )
        return read_release(int(row_filter.release))

    def respond_with_rows(
        *, table: GoldTable, row_filter: ImageFilter, accept: str | None
    ) -> Response:
        catalog = read_catalog()
        release = resolve_release(row_filter)
        if release is not None and table in VECTOR_TABLES:
            raise HTTPException(
                status_code=400,
                detail="A release holds no vector. Ask for `release=draft`.",
            )
        class_maps = None
        if isinstance(row_filter, BoxFilter) and row_filter.collapse_to:
            class_maps = {
                group: map_classes_to_nearest(
                    tree=load_classes(manifest.classes_build_id),
                    targets=row_filter.collapse_to,
                )
                for group, manifest in catalog.items()
            }
        page = read_gold_page(
            store=store,
            paths=paths,
            catalog=catalog,
            release=release,
            table=table,
            row_filter=row_filter,
            class_maps=class_maps,
        )
        return build_rows_response(
            rows=page.rows, next_after=page.next_after, accept=accept
        )

    def locate_silver_view(dataset: str) -> SilverViewFiles:
        served = find_served_silver_set(paths=paths, name=dataset)
        if served is None:
            raise HTTPException(
                status_code=404,
                detail=f"No silver {dataset} with a build of its image files.",
            )
        try:
            return silver_views.locate(served)
        except SilverBuildChangedError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    def respond_with_silver_rows(
        *, dataset: str, table: str, row_filter: SilverFilter, accept: str | None
    ) -> Response:
        files = locate_silver_view(dataset)
        page = read_silver_page(
            store=store,
            files=files,
            table=table,
            limit=row_filter.limit,
            after=row_filter.after,
            shard=row_filter.shard,
            num_shards=row_filter.num_shards,
        )
        return build_rows_response(
            rows=page.rows, next_after=page.next_after, accept=accept
        )

    def find_export_or_404(spec: str) -> ServedExport:
        served = find_served_export(paths=paths, name=spec)
        if served is None:
            raise HTTPException(
                status_code=404,
                detail=f"No export {spec} with a build of a spec with `studio: true`.",
            )
        return served

    def locate_export_view(spec: str) -> ExportViewFiles:
        return export_views.locate(find_export_or_404(spec))

    def respond_with_export_rows(
        *, spec: str, table: str, row_filter: SilverFilter, accept: str | None
    ) -> Response:
        files = locate_export_view(spec)
        page = read_export_page(
            store=store,
            files=files,
            table=table,
            limit=row_filter.limit,
            after=row_filter.after,
            shard=row_filter.shard,
            num_shards=row_filter.num_shards,
        )
        return build_rows_response(
            rows=page.rows, next_after=page.next_after, accept=accept
        )

    @app.get("/healthz")
    def check_health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/meta")
    def read_meta() -> ServedGold:
        catalog = read_catalog()
        vectors = find_media_vectors(paths=paths, name=IMAGE_VECTORS_NAME)
        return ServedGold(
            groups=[catalog[group] for group in sorted(catalog)],
            embedding_model=None
            if vectors is None
            else vectors.manifest.embedding_model,
            embedding_version=(
                None if vectors is None else vectors.manifest.embedding_version
            ),
            silver_sets=list_served_silver_sets(paths),
            exports=list_served_exports(paths),
        )

    @app.get("/v1/releases")
    def list_releases() -> list[ReleaseManifest]:
        return [
            read_release_manifest(paths=paths, release=release)
            for release in list_release_numbers(paths)
        ]

    @app.get("/v1/releases/{release}")
    def read_one_release(release: int) -> ReleaseManifest:
        # The manifest of a release of the format 1 still names its pinned files.
        return read_release_or_404(release)

    @app.get("/v1/classes")
    def list_classes(
        group: Annotated[list[str] | None, Query()] = None,
    ) -> list[GoldClass]:
        catalog = {
            name: manifest
            for name, manifest in read_gold_catalog(paths).items()
            if not group or name in group
        }
        return describe_classes(
            names=list_box_classes(store=store, paths=paths, catalog=catalog),
            build_ids={manifest.classes_build_id for manifest in catalog.values()},
        )

    @app.get("/v1/studio_classes")
    def list_studio_classes() -> list[GoldClass]:
        """The classes that LightlyStudio shows: config/studio, else the targets."""
        catalog = read_gold_catalog(paths)
        build_ids = {manifest.classes_build_id for manifest in catalog.values()}
        names = read_studio_class_names(paths)
        if names is None:
            names = sorted(
                {
                    target
                    for build_id in build_ids
                    for target in load_classes(build_id).targets
                }
            )
        return describe_classes(names=names, build_ids=build_ids)

    @app.get("/v1/images")
    def list_images(
        row_filter: Annotated[ImageFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_rows(
            table=GoldTable.IMAGES, row_filter=row_filter, accept=accept
        )

    @app.get("/v1/images/count")
    def count_images(
        selection: Annotated[ImageSelection, Query()],
    ) -> dict[str, int]:
        count = count_gold_images(
            store=store,
            paths=paths,
            catalog=read_catalog(),
            release=resolve_release(selection),
            selection=selection,
        )
        return {"count": count}

    @app.get("/v1/boxes")
    def list_boxes(
        row_filter: Annotated[BoxFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_rows(
            table=GoldTable.BOXES, row_filter=row_filter, accept=accept
        )

    @app.get("/v1/embeddings")
    def list_embeddings(
        row_filter: Annotated[ImageFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_rows(
            table=GoldTable.EMBEDDINGS, row_filter=row_filter, accept=accept
        )

    @app.get("/v1/crop_embeddings")
    def list_crop_embeddings(
        row_filter: Annotated[BoxFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_rows(
            table=GoldTable.CROP_EMBEDDINGS, row_filter=row_filter, accept=accept
        )

    @app.get("/v1/work_queue")
    def list_work_queue(
        row_filter: Annotated[WorkQueueFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        manifest = read_catalog().get(row_filter.group)
        if manifest is None:
            raise HTTPException(
                status_code=404, detail=f"Gold has no group {row_filter.group}."
            )
        page = read_work_queue_page(
            store=store, paths=paths, manifest=manifest, row_filter=row_filter
        )
        if page is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"The current build of gold/{row_filter.group} has no work queue. "
                    "Materialize the group again."
                ),
            )
        return build_rows_response(
            rows=page.rows, next_after=page.next_after, accept=accept
        )

    @app.get("/v1/silver")
    def list_silver_sets() -> list[ServedSilverSet]:
        return list_served_silver_sets(paths)

    @app.get("/v1/silver/{dataset}/images")
    def list_silver_images(
        dataset: str,
        row_filter: Annotated[SilverFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_silver_rows(
            dataset=dataset, table="images", row_filter=row_filter, accept=accept
        )

    @app.get("/v1/silver/{dataset}/images/count")
    def count_silver_view_images(
        dataset: str, selection: Annotated[ShardSelection, Query()]
    ) -> dict[str, int]:
        files = locate_silver_view(dataset)
        count = count_silver_images(
            store=store,
            files=files,
            shard=selection.shard,
            num_shards=selection.num_shards,
        )
        return {"count": count}

    @app.get("/v1/silver/{dataset}/boxes")
    def list_silver_boxes(
        dataset: str,
        row_filter: Annotated[SilverFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_silver_rows(
            dataset=dataset, table="boxes", row_filter=row_filter, accept=accept
        )

    @app.get("/v1/silver/{dataset}/classes")
    def list_silver_view_classes(dataset: str) -> list[GoldClass]:
        files = locate_silver_view(dataset)
        silver = read_silver_manifest(paths=paths, name=dataset)
        return describe_classes(
            names=list_silver_classes(store=store, files=files),
            build_ids=(
                set() if silver.classes_build_id is None else {silver.classes_build_id}
            ),
        )

    @app.get("/v1/exports")
    def list_exports() -> list[ServedExport]:
        return list_served_exports(paths)

    @app.get("/v1/exports/{spec}/images")
    def list_export_images(
        spec: str,
        row_filter: Annotated[SilverFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_export_rows(
            spec=spec, table="images", row_filter=row_filter, accept=accept
        )

    @app.get("/v1/exports/{spec}/images/count")
    def count_export_view_images(
        spec: str, selection: Annotated[ShardSelection, Query()]
    ) -> dict[str, int]:
        files = locate_export_view(spec)
        count = count_export_images(
            store=store,
            files=files,
            shard=selection.shard,
            num_shards=selection.num_shards,
        )
        return {"count": count}

    @app.get("/v1/exports/{spec}/boxes")
    def list_export_boxes(
        spec: str,
        row_filter: Annotated[SilverFilter, Query()],
        accept: Annotated[str | None, Header()] = None,
    ) -> Response:
        return respond_with_export_rows(
            spec=spec, table="boxes", row_filter=row_filter, accept=accept
        )

    @app.get("/v1/exports/{spec}/classes")
    def list_export_classes(spec: str) -> list[ExportClass]:
        return find_export_or_404(spec).classes

    return app


def read_studio_class_names(paths: CvLakePaths) -> list[str] | None:
    """Return the classes of the current build of config/studio, or None."""
    layer_dir = paths.config_dir("studio")
    path = layer_dir / SETTINGS_MANIFEST
    if not path.exists():
        return None
    manifest = read_manifest(path=path, model=SettingsManifest)
    settings = read_settings_build(
        layer_dir=layer_dir, build_id=manifest.build_id, model=StudioClassSettings
    )
    return settings.classes
