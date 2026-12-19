#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The config assets: WordNet as published, the class tables built on it, and the
coverage rules.

The decision CSV files are in the image of the code location, so they are a part of the
code version. WordNet and the bronze of LVIS and Open Images are inputs, and their
manifests name the build. See ADR 0019, ADR 0020 and ADR 0031.
"""

import dagster as dg

from lakehouse_core.bronze_asset import build_bronze_asset
from lakehouse_core.bronze_manifest import BRONZE_MANIFEST, BronzeManifest
from lakehouse_core.column_schemas import build_table_schema_metadata
from lakehouse_core.fingerprints import sha256_fingerprint
from lakehouse_core.manifest_files import read_manifest
from lakehouse_core.parquet_files import open_parquet_writer
from lakehouse_core.table_spec import Layer
from lakehouse_cv.contract.config_tables import (
    CLASS_TABLES,
    class_table_file,
)
from lakehouse_cv.contract.coverage_rules import (
    COVERAGE_RULES_TABLE,
    coverage_rules_file,
)
from lakehouse_cv.contract.manifests import (
    CLASSES_MANIFEST,
    COVERAGE_RULES_MANIFEST,
    ClassesManifest,
    CoverageRulesManifest,
    build_dir,
)
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import read_upstream_build_id
from lakehouse_cv.sources.lvis import read_lvis_synsets
from lakehouse_cv.sources.open_images import read_open_images_groups
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.sources.wordnet import (
    WordNetSource,
    read_noun_synsets,
    wordnet_dict_dir,
)
from lakehouse_cv.transforms.class_tables import (
    CONFIG_CSV_DIR,
    ClassDecisions,
    SourceCategories,
    build_class_tables,
    find_class_problems,
    read_class_tables,
    read_decision_csv_texts,
)
from lakehouse_cv.transforms.coverage_rules import (
    COVERAGE_RULES_CSV,
    expand_coverage_rules,
    find_coverage_rule_problems,
    read_coverage_rule_rows,
)
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_classes_build,
    reuse_whole_build,
)

CLASSES_LOGIC_VERSION = "2"
COVERAGE_RULES_LOGIC_VERSION = "1"

CONFIG_CLASSES_KEY = dg.AssetKey(["config", "classes"])
CONFIG_COVERAGE_RULES_KEY = dg.AssetKey(["config", "coverage_rules"])
WORDNET_KEY = dg.AssetKey(["config", "wordnet"])
# The bronze whose category lists name classes.
CATEGORY_BRONZE_NAMES = ("lvis", "open_images")

config_wordnet = build_bronze_asset(source=WordNetSource(), layer=Layer.CONFIG)


def derive_classes_code_version() -> str:
    return sha256_fingerprint(
        [CLASSES_LOGIC_VERSION, *read_decision_csv_texts(CONFIG_CSV_DIR)]
    )


@dg.asset(
    key=CONFIG_CLASSES_KEY,
    deps=[
        WORDNET_KEY,
        *(dg.AssetKey(["bronze", name]) for name in CATEGORY_BRONZE_NAMES),
    ],
    group_name="config",
    kinds={"config", "parquet"},
    code_version=derive_classes_code_version(),
    description=(
        "The classes as WordNet synsets, their is_a, part_of and grouped_in edges, "
        "and the class of each source category."
    ),
    metadata=build_table_schema_metadata(CLASS_TABLES),
)
def config_classes(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    manifest_paths = {
        "wordnet": lake.paths.config_dir("wordnet") / BRONZE_MANIFEST,
        **{
            name: lake.paths.bronze_dir(name) / BRONZE_MANIFEST
            for name in CATEGORY_BRONZE_NAMES
        },
    }
    code_version = derive_classes_code_version()
    # Bronze pins every file it names, so the manifests name the inputs.
    build_id = derive_build_id(
        [code_version, *(path.read_text() for path in manifest_paths.values())]
    )
    layer_dir = lake.paths.config_dir("classes")
    manifest_path = layer_dir / CLASSES_MANIFEST
    if reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=ClassesManifest
    ):
        context.log.info(f"Build {build_id} is whole, so this run writes nothing.")
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={"build_id": build_id, "is_reused": True},
        )
    copy_dirs = {
        name: lake.store.resolve(read_manifest(path=path, model=BronzeManifest).path)
        for name, path in manifest_paths.items()
    }
    wordnet = read_noun_synsets(wordnet_dict_dir(copy_dirs["wordnet"]))
    decisions = ClassDecisions.read_csv_files(CONFIG_CSV_DIR)
    tables = build_class_tables(
        wordnet=wordnet,
        decisions=decisions,
        categories=SourceCategories(
            lvis_synsets=read_lvis_synsets(copy_dirs["lvis"]),
            open_images_groups=read_open_images_groups(copy_dirs["open_images"]),
        ),
    )
    problems = find_class_problems(tables=tables, decisions=decisions, wordnet=wordnet)
    if problems:
        raise dg.Failure(
            description=f"The class tables hold {len(problems)} problems.",
            metadata={"problems": problems[:50]},
        )
    staged_dir = build_dir(layer_dir=layer_dir, build_id=build_id)
    for name, table in tables.items():
        with open_parquet_writer(
            path=class_table_file(build_dir=staged_dir, table=name),
            schema=table.schema,
        ) as writer:
            writer.write_table(table)
    publish_build(
        manifest_path=manifest_path,
        manifest=ClassesManifest(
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


def derive_coverage_rules_code_version() -> str:
    return sha256_fingerprint(
        [COVERAGE_RULES_LOGIC_VERSION, COVERAGE_RULES_CSV.read_text()]
    )


# Its own asset, so a change of a rule leaves the data version of the classes as it is.
@dg.asset(
    key=CONFIG_COVERAGE_RULES_KEY,
    deps=[CONFIG_CLASSES_KEY],
    group_name="config",
    kinds={"config", "parquet"},
    code_version=derive_coverage_rules_code_version(),
    description=(
        "What a missing box means, per set and class: exhaustive, absent or partial."
    ),
    metadata=build_table_schema_metadata([COVERAGE_RULES_TABLE]),
)
def config_coverage_rules(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    code_version = derive_coverage_rules_code_version()
    classes_build_id = read_upstream_build_id(context=context, key=CONFIG_CLASSES_KEY)
    build_id = derive_build_id([code_version, classes_build_id])
    layer_dir = lake.paths.config_dir("coverage_rules")
    manifest_path = layer_dir / COVERAGE_RULES_MANIFEST
    if reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=CoverageRulesManifest
    ):
        context.log.info(f"Build {build_id} is whole, so this run writes nothing.")
        return dg.MaterializeResult(
            data_version=dg.DataVersion(build_id),
            metadata={"build_id": build_id, "is_reused": True},
        )
    read_classes_build(paths=lake.paths, build_id=classes_build_id)
    class_tables = read_class_tables(
        build_dir(layer_dir=lake.paths.config_dir("classes"), build_id=classes_build_id)
    )
    rows = read_coverage_rule_rows(COVERAGE_RULES_CSV)
    rules = expand_coverage_rules(
        rows=rows, source_class_map=class_tables["source_class_map"]
    )
    problems = find_coverage_rule_problems(
        rules=rules,
        rows=rows,
        class_names=set(class_tables["classes"].column("class_name").to_pylist()),
        dataset_names=set(SOURCE_BY_NAME),
    )
    if problems:
        raise dg.Failure(
            description=f"The coverage rules hold {len(problems)} problems.",
            metadata={"problems": problems[:50]},
        )
    staged_dir = build_dir(layer_dir=layer_dir, build_id=build_id)
    with open_parquet_writer(
        path=coverage_rules_file(staged_dir), schema=rules.schema
    ) as writer:
        writer.write_table(rules)
    publish_build(
        manifest_path=manifest_path,
        manifest=CoverageRulesManifest(
            build_id=build_id,
            code_version=code_version,
            classes_build_id=classes_build_id,
        ),
    )
    return dg.MaterializeResult(
        data_version=dg.DataVersion(build_id),
        metadata={
            "build_id": build_id,
            "is_reused": False,
            "num_rules": rules.num_rows,
        },
    )


defs = dg.Definitions(assets=[config_wordnet, config_classes, config_coverage_rules])
