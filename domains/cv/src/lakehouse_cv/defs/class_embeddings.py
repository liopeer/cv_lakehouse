#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The asset `config/class_embeddings`: a text vector per class and prompt template.

A new build needs the Triton server, and fails without it. No export reads it.
"""

# Dagster resolves the resource annotations at runtime, so this module must not
# postpone its annotations.

import dagster as dg

from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_cv.contract.class_embeddings import (
    CLASS_EMBEDDINGS_TABLE,
    class_embeddings_file,
)
from lakehouse_cv.contract.manifests import (
    CLASS_EMBEDDINGS_MANIFEST,
    ClassEmbeddingsManifest,
    build_dir,
)
from lakehouse_cv.defs.config import CONFIG_CLASSES_KEY
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import read_upstream_build_id
from lakehouse_cv.transforms.class_embeddings import (
    PROMPT_TEMPLATES,
    TEXT_EMBEDDING_VERSION,
    build_class_prompts,
    embed_class_prompts,
)
from lakehouse_cv.transforms.class_tables import read_class_tables
from lakehouse_cv.transforms.embeddings import EMBEDDING_MODEL, TritonEmbedder
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_classes_build,
    reuse_whole_build,
)

CLASS_EMBEDDINGS_LOGIC_VERSION = "1"

CONFIG_CLASS_EMBEDDINGS_KEY = dg.AssetKey(["config", "class_embeddings"])


def derive_class_embeddings_code_version() -> str:
    # The server URL stays out: moving the server leaves the vectors as they were.
    return sha256_fingerprint(
        [
            CLASS_EMBEDDINGS_LOGIC_VERSION,
            EMBEDDING_MODEL,
            TEXT_EMBEDDING_VERSION,
            *(f"{name}={text}" for name, text in PROMPT_TEMPLATES.items()),
        ]
    )


@dg.asset(
    key=CONFIG_CLASS_EMBEDDINGS_KEY,
    deps=[CONFIG_CLASSES_KEY],
    group_name="config",
    kinds={"config", "parquet"},
    code_version=derive_class_embeddings_code_version(),
    description=(
        f"One {EMBEDDING_MODEL} text vector per class and prompt template. "
        "Needs CV_LAKEHOUSE_TRITON_URL."
    ),
    metadata=build_table_schema_metadata([CLASS_EMBEDDINGS_TABLE]),
)
def config_class_embeddings(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    code_version = derive_class_embeddings_code_version()
    classes_build_id = read_upstream_build_id(context=context, key=CONFIG_CLASSES_KEY)
    build_id = derive_build_id([code_version, classes_build_id])
    layer_dir = lake.paths.config_dir("class_embeddings")
    manifest_path = layer_dir / CLASS_EMBEDDINGS_MANIFEST
    if reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=ClassEmbeddingsManifest
    ):
        context.log.info(f"Build {build_id} is whole, so this run writes nothing.")
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={"build_id": build_id, "is_reused": True},
        )
    if lake.triton_url is None:
        raise dg.Failure(
            description="CV_LAKEHOUSE_TRITON_URL is unset, so nothing can embed."
        )
    read_classes_build(paths=lake.paths, build_id=classes_build_id)
    classes = read_class_tables(
        build_dir(layer_dir=lake.paths.config_dir("classes"), build_id=classes_build_id)
    )["classes"]
    prompts = build_class_prompts(classes)
    table = embed_class_prompts(
        prompts=prompts, embedder=TritonEmbedder(lake.triton_url)
    )
    staged_dir = build_dir(layer_dir=layer_dir, build_id=build_id)
    with open_parquet_writer(
        path=class_embeddings_file(staged_dir), schema=table.schema
    ) as writer:
        writer.write_table(table)
    publish_build(
        manifest_path=manifest_path,
        manifest=ClassEmbeddingsManifest(
            build_id=build_id,
            code_version=code_version,
            classes_build_id=classes_build_id,
            embedding_model=EMBEDDING_MODEL,
            embedding_version=TEXT_EMBEDDING_VERSION,
        ),
    )
    return dg.MaterializeResult(
        data_version=dg.DataVersion(build_id),
        metadata={
            "build_id": build_id,
            "is_reused": False,
            "num_classes": classes.num_rows,
            "num_prompts": table.num_rows,
        },
    )


defs = dg.Definitions(assets=[config_class_embeddings])
