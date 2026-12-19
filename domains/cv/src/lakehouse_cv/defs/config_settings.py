#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The settings of the deployment as config assets, and the sensor that watches them.

Each asset validates one mounted file and pins its canonical content in the lake. Its
data version is the sha256 of that content. See ADR 0025.
"""

import re
from collections.abc import Sequence
from pathlib import Path

import dagster as dg
from pydantic import BaseModel, ValidationError
from upath import UPath
from yaml import YAMLError

from lakehouse_cv.contract.deployment_settings import (
    EXPORT_SPEC_SUFFIX,
    STUDIO_FILE,
    TRUST_FILE,
    StudioClassSettings,
    TrustSettings,
)
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.defs.gold_keys import GOLD_GROUP_KEYS
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.defs.upstream_builds import DATA_VERSION_TAG
from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.settings_builds import (
    SettingsFile,
    pin_settings,
    read_settings_file,
)

SETTINGS_LOGIC_VERSION = "1"

TRUST_KEY = dg.AssetKey(["config", "trust"])
STUDIO_KEY = dg.AssetKey(["config", "studio"])
EXPORT_SPECS_KEY = dg.AssetKey(["config", "export_specs"])
EXPORT_SPEC_PARTITIONS_NAME = "export_specs"
EXPORT_SPEC_PARTITIONS = dg.DynamicPartitionsDefinition(
    name=EXPORT_SPEC_PARTITIONS_NAME
)
EXPORT_SPEC_NAME = re.compile(r"^[a-z0-9_]+$")


def find_settings_file(*, lake: CvLakeResource, file_name: str) -> Path:
    root = lake.settings_root
    if root is None:
        raise dg.Failure(
            description="Set CV_LAKEHOUSE_SETTINGS_DIR to the mounted settings."
        )
    return root / file_name


def find_export_spec_file(*, lake: CvLakeResource, spec: str) -> Path:
    root = lake.export_specs_root
    if root is None:
        raise dg.Failure(
            description=(
                "Set CV_LAKEHOUSE_EXPORT_SPECS_DIR or CV_LAKEHOUSE_SETTINGS_DIR to the "
                "mounted settings."
            )
        )
    return root / f"{spec}{EXPORT_SPEC_SUFFIX}"


def read_validated_settings[T: BaseModel](
    *, path: Path, model: type[T]
) -> SettingsFile[T]:
    if not path.exists():
        raise dg.Failure(description=f"The settings file {path} does not exist.")
    try:
        return read_settings_file(path=path, model=model)
    except (YAMLError, ValidationError) as error:
        raise dg.Failure(description=f"{path} is not valid: {error}") from error


def materialize_settings(
    *, context: dg.AssetExecutionContext, layer_dir: UPath, source: SettingsFile
) -> dg.MaterializeResult:
    build = pin_settings(
        layer_dir=layer_dir, source=source, code_version=SETTINGS_LOGIC_VERSION
    )
    if build.is_reused:
        context.log.info(
            f"Build {build.manifest.build_id} is whole, so this run writes nothing."
        )
    return dg.MaterializeResult(
        data_version=dg.DataVersion(build.manifest.build_id),
        metadata={
            "build_id": build.manifest.build_id,
            "is_reused": build.is_reused,
            "source_file": str(source.path),
            "source_sha256": source.sha256,
        },
    )


@dg.asset(
    key=TRUST_KEY,
    group_name="config",
    kinds={"config", "yaml"},
    code_version=SETTINGS_LOGIC_VERSION,
    description=(
        "The trust of each annotation set per class subtree, and the IoU thresholds "
        "of the merge, from the deployment settings."
    ),
)
def config_trust(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    source = read_validated_settings(
        path=find_settings_file(lake=lake, file_name=TRUST_FILE), model=TrustSettings
    )
    unknown = sorted(
        {rank.dataset for rank in source.settings.ranks} - set(SOURCE_BY_NAME)
    )
    if unknown:
        raise dg.Failure(description=f"The trust ranks name unknown sets {unknown}.")
    return materialize_settings(
        context=context, layer_dir=lake.paths.config_dir("trust"), source=source
    )


@dg.asset(
    key=STUDIO_KEY,
    group_name="config",
    kinds={"config", "yaml"},
    code_version=SETTINGS_LOGIC_VERSION,
    description="The classes that LightlyStudio shows, from the deployment settings.",
)
def config_studio(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    source = read_validated_settings(
        path=find_settings_file(lake=lake, file_name=STUDIO_FILE),
        model=StudioClassSettings,
    )
    return materialize_settings(
        context=context, layer_dir=lake.paths.config_dir("studio"), source=source
    )


@dg.asset(
    key=EXPORT_SPECS_KEY,
    partitions_def=EXPORT_SPEC_PARTITIONS,
    group_name="config",
    kinds={"config", "yaml"},
    code_version=SETTINGS_LOGIC_VERSION,
    description="One export spec per partition, from the deployment settings.",
)
def config_export_specs(
    context: dg.AssetExecutionContext, lake: CvLakeResource
) -> dg.MaterializeResult:
    spec = context.partition_key
    source = read_validated_settings(
        path=find_export_spec_file(lake=lake, spec=spec), model=ExportSpec
    )
    if source.settings.name != spec:
        raise dg.Failure(
            description=f"{source.path} names the spec {source.settings.name}."
        )
    return materialize_settings(
        context=context, layer_dir=lake.paths.export_spec_dir(spec), source=source
    )


def read_latest_data_version(
    *, instance: dg.DagsterInstance, key: dg.AssetKey, partition: str | None = None
) -> str | None:
    records = instance.fetch_materializations(
        records_filter=dg.AssetRecordsFilter(
            asset_key=key, asset_partitions=None if partition is None else [partition]
        ),
        limit=1,
    ).records
    materialization = records[0].asset_materialization if records else None
    tags = None if materialization is None else materialization.tags
    return None if tags is None else tags.get(DATA_VERSION_TAG)


def request_changed_settings(
    *,
    context: dg.SensorEvaluationContext,
    name: str,
    path: Path,
    model: type[BaseModel],
    key: dg.AssetKey,
    partition: str | None = None,
    downstream: Sequence[dg.AssetKey] = (),
) -> list[dg.RunRequest]:
    try:
        new_sha = read_settings_file(path=path, model=model).canonical_sha256
    except (OSError, YAMLError, ValidationError) as error:
        context.log.warning(f"Skipped the settings {name}: {error}")
        return []
    old_sha = read_latest_data_version(
        instance=context.instance, key=key, partition=partition
    )
    if new_sha == old_sha:
        return []
    return [
        dg.RunRequest(
            run_key=f"{name}:{new_sha}:{old_sha}",
            asset_selection=[key, *downstream],
            partition_key=partition,
        )
    ]


# The daemon runs no sensor of this code location before someone turns it on.
@dg.sensor(
    name="settings_sensor",
    minimum_interval_seconds=60,
    default_status=dg.DefaultSensorStatus.STOPPED,
    target=[TRUST_KEY, STUDIO_KEY, EXPORT_SPECS_KEY, *GOLD_GROUP_KEYS.values()],
    description=(
        "Materialize a settings asset when the canonical content of its mounted file "
        "changes, and add a partition for each new export spec."
    ),
)
def settings_sensor(
    context: dg.SensorEvaluationContext, lake: CvLakeResource
) -> dg.SensorResult | dg.SkipReason:
    settings_root = lake.settings_root
    if settings_root is None:
        return dg.SkipReason("CV_LAKEHOUSE_SETTINGS_DIR is unset.")
    run_requests = [
        *request_changed_settings(
            context=context,
            name="trust",
            path=settings_root / TRUST_FILE,
            model=TrustSettings,
            key=TRUST_KEY,
            downstream=list(GOLD_GROUP_KEYS.values()),
        ),
        *request_changed_settings(
            context=context,
            name="studio",
            path=settings_root / STUDIO_FILE,
            model=StudioClassSettings,
            key=STUDIO_KEY,
        ),
    ]
    specs_root = lake.export_specs_root
    spec_files = (
        sorted(specs_root.glob(f"*{EXPORT_SPEC_SUFFIX}"))
        if specs_root is not None and specs_root.exists()
        else []
    )
    spec_paths: dict[str, Path] = {}
    for path in spec_files:
        if EXPORT_SPEC_NAME.match(path.stem):
            spec_paths[path.stem] = path
        else:
            context.log.warning(f"Skipped {path}: a spec name matches [a-z0-9_]+.")
    known = set(context.instance.get_dynamic_partitions(EXPORT_SPEC_PARTITIONS_NAME))
    for missing in sorted(known - spec_paths.keys()):
        context.log.warning(
            f"The export spec {missing} has no file. Its partition stays."
        )
    new_specs = [spec for spec in spec_paths if spec not in known]
    for spec, path in spec_paths.items():
        run_requests += request_changed_settings(
            context=context,
            name=f"export_specs/{spec}",
            path=path,
            model=ExportSpec,
            key=EXPORT_SPECS_KEY,
            partition=spec,
        )
    return dg.SensorResult(
        run_requests=run_requests,
        dynamic_partitions_requests=(
            [EXPORT_SPEC_PARTITIONS.build_add_request(new_specs)] if new_specs else []
        ),
    )


defs = dg.Definitions(
    assets=[config_trust, config_studio, config_export_specs],
    sensors=[settings_sensor],
)
