#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The reference asset: the CSV files of the classes, checked, as Parquet.

The CSV files are in the image of the code location, so they are a part of the code
version. A change to a file marks this asset stale, and its new build marks every
reader stale. See ADR 0019.
"""

import dagster as dg

from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_cv.contract.manifests import (
    REFERENCE_MANIFEST,
    ReferenceManifest,
    build_dir,
)
from lakehouse_cv.contract.reference_tables import (
    REFERENCE_TABLES,
    reference_table_file,
)
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.transforms.class_tables import (
    REFERENCE_CSV_DIR,
    find_reference_problems,
    read_reference_csv_texts,
    read_reference_tables,
)
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    reuse_whole_build,
)

REFERENCE_LOGIC_VERSION = "1"

REFERENCE_CLASSES_KEY = dg.AssetKey(["reference", "classes"])


def derive_reference_code_version() -> str:
    return sha256_fingerprint(
        [REFERENCE_LOGIC_VERSION, *read_reference_csv_texts(REFERENCE_CSV_DIR)]
    )


@dg.asset(
    key=REFERENCE_CLASSES_KEY,
    group_name="reference",
    kinds={"reference", "parquet"},
    code_version=derive_reference_code_version(),
    description=(
        "The classes, their is_a and part_of edges, and the class of each source "
        "category, from the CSV files in git."
    ),
    metadata=build_table_schema_metadata(REFERENCE_TABLES),
)
def reference_classes(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    tables = read_reference_tables(REFERENCE_CSV_DIR)
    problems = find_reference_problems(tables)
    if problems:
        raise dg.Failure(
            description=f"The reference CSV files hold {len(problems)} problems.",
            metadata={"problems": problems},
        )
    code_version = derive_reference_code_version()
    build_id = derive_build_id([code_version])
    layer_dir = lake.paths.reference_dir("classes")
    manifest_path = layer_dir / REFERENCE_MANIFEST
    if reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=ReferenceManifest
    ):
        context.log.info(f"Build {build_id} is whole, so this run writes nothing.")
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={"build_id": build_id, "is_reused": True},
        )
    staged_dir = build_dir(layer_dir=layer_dir, build_id=build_id)
    for name, table in tables.items():
        with open_parquet_writer(
            path=reference_table_file(build_dir=staged_dir, table=name),
            schema=table.schema,
        ) as writer:
            writer.write_table(table)
    publish_build(
        manifest_path=manifest_path,
        manifest=ReferenceManifest(
            build_id=build_id, code_version=code_version, tables=list(tables)
        ),
    )
    return dg.MaterializeResult(
        data_version=dg.DataVersion(build_id),
        metadata={
            "build_id": build_id,
            "is_reused": False,
            **{f"num_{name}": table.num_rows for name, table in tables.items()},
        },
    )


defs = dg.Definitions(assets=[reference_classes])
