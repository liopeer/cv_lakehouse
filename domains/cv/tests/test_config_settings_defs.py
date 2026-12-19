#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The settings assets pin the mounted files, and the sensor runs them on a change."""

import shutil
from pathlib import Path

import dagster as dg
import pytest

from lakehouse_cv.contract.deployment_settings import TrustSettings
from lakehouse_cv.contract.export_specs import ExportSpec
from lakehouse_cv.defs import config_settings
from lakehouse_cv.defs.gold_keys import GOLD_GROUP_KEYS
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.transforms.settings_builds import read_settings_build
from tests.lake_runs import run_assets

DEV_SETTINGS = Path(__file__).parents[3] / "dev" / "settings"


@pytest.fixture
def settings_dir(tmp_path: Path) -> Path:
    return Path(shutil.copytree(DEV_SETTINGS, tmp_path / "settings"))


@pytest.fixture
def settings_lake(tmp_path: Path, settings_dir: Path) -> CvLakeResource:
    return CvLakeResource(
        root=str(tmp_path / "lake"),
        download_workers=2,
        request_timeout_seconds=5.0,
        settings_dir=str(settings_dir),
    )


def _evaluate_sensor(
    *, instance: dg.DagsterInstance, lake: CvLakeResource
) -> dg.SensorResult:
    context = dg.build_sensor_context(instance=instance, resources={"lake": lake})
    result = config_settings.settings_sensor(context)
    assert isinstance(result, dg.SensorResult)
    for request in result.dynamic_partitions_requests or []:
        assert isinstance(request, dg.AddDynamicPartitionsRequest)
        instance.add_dynamic_partitions(
            partitions_def_name=request.partitions_def_name,
            partition_keys=list(request.partition_keys),
        )
    return result


def _materialize_requests(
    *, instance: dg.DagsterInstance, lake: CvLakeResource, result: dg.SensorResult
) -> None:
    assets = {
        config_settings.TRUST_KEY: config_settings.config_trust,
        config_settings.STUDIO_KEY: config_settings.config_studio,
        config_settings.EXPORT_SPECS_KEY: config_settings.config_export_specs,
    }
    for request in result.run_requests or []:
        assert request.asset_selection is not None
        # A test lake holds no silver, so the gold groups of a trust run stay out.
        assert dg.materialize(
            assets=[assets[key] for key in request.asset_selection if key in assets],
            resources={"lake": lake},
            partition_key=request.partition_key,
            instance=instance,
        ).success


def test_the_trust_asset_pins_the_canonical_content(
    settings_lake: CvLakeResource,
) -> None:
    result = run_assets(lake=settings_lake, assets=[config_settings.config_trust])
    materialization = result.asset_materializations_for_node("config__trust")[0]
    assert materialization.tags is not None
    build_id = materialization.tags["dagster/data_version"]
    settings = read_settings_build(
        layer_dir=settings_lake.paths.config_dir("trust"),
        build_id=build_id,
        model=TrustSettings,
    )
    assert settings.match_iou == 0.70


def test_an_unknown_set_fails_the_trust_asset(
    settings_lake: CvLakeResource, settings_dir: Path
) -> None:
    trust = settings_dir / "trust.yaml"
    trust.write_text(trust.read_text().replace("dataset: coco,", "dataset: koko,"))
    result = run_assets(
        lake=settings_lake, assets=[config_settings.config_trust], raise_on_error=False
    )
    assert not result.success


def test_unset_settings_fail_the_asset(tmp_path: Path) -> None:
    lake = CvLakeResource(
        root=str(tmp_path / "lake"), download_workers=2, request_timeout_seconds=5.0
    )
    result = run_assets(
        lake=lake, assets=[config_settings.config_studio], raise_on_error=False
    )
    assert not result.success


def test_the_sensor_adds_specs_and_runs_each_change_once(
    dagster_instance: dg.DagsterInstance,
    settings_lake: CvLakeResource,
    settings_dir: Path,
) -> None:
    first = _evaluate_sensor(instance=dagster_instance, lake=settings_lake)
    assert dagster_instance.get_dynamic_partitions("export_specs") == ["person_head"]
    assert sorted(
        (request.run_key or "").split(":")[0] for request in first.run_requests or []
    ) == ["export_specs/person_head", "studio", "trust"]
    [trust] = [
        request
        for request in first.run_requests or []
        if (request.run_key or "").startswith("trust:")
    ]
    assert trust.asset_selection == [
        config_settings.TRUST_KEY,
        *GOLD_GROUP_KEYS.values(),
    ]
    _materialize_requests(instance=dagster_instance, lake=settings_lake, result=first)

    # Nothing changed, so nothing runs.
    assert not _evaluate_sensor(
        instance=dagster_instance, lake=settings_lake
    ).run_requests

    # A comment changes no content.
    studio = settings_dir / "studio.yaml"
    studio.write_text("# A comment.\n" + studio.read_text())
    assert not _evaluate_sensor(
        instance=dagster_instance, lake=settings_lake
    ).run_requests

    studio.write_text("classes: [person.n.01]\n")
    changed = _evaluate_sensor(instance=dagster_instance, lake=settings_lake)
    assert [request.asset_selection for request in changed.run_requests or []] == [
        [config_settings.STUDIO_KEY]
    ]


def test_the_sensor_keeps_a_partition_without_a_file(
    dagster_instance: dg.DagsterInstance,
    settings_lake: CvLakeResource,
    settings_dir: Path,
) -> None:
    _evaluate_sensor(instance=dagster_instance, lake=settings_lake)
    (settings_dir / "export_specs" / "person_head.yaml").unlink()
    (settings_dir / "export_specs" / "Bad-Name.yaml").write_text("name: bad\n")
    result = _evaluate_sensor(instance=dagster_instance, lake=settings_lake)
    assert not result.dynamic_partitions_requests
    assert dagster_instance.get_dynamic_partitions("export_specs") == ["person_head"]


def _materialize_spec(
    *, instance: dg.DagsterInstance, lake: CvLakeResource
) -> dg.ExecuteInProcessResult:
    instance.add_dynamic_partitions(
        partitions_def_name="export_specs", partition_keys=["person_head"]
    )
    return dg.materialize(
        assets=[config_settings.config_export_specs],
        resources={"lake": lake},
        partition_key="person_head",
        instance=instance,
        raise_on_error=False,
    )


def test_the_spec_asset_pins_the_strict_spec(
    dagster_instance: dg.DagsterInstance, settings_lake: CvLakeResource
) -> None:
    result = _materialize_spec(instance=dagster_instance, lake=settings_lake)
    assert result.success
    materialization = result.asset_materializations_for_node("config__export_specs")[0]
    assert materialization.tags is not None
    spec = read_settings_build(
        layer_dir=settings_lake.paths.export_spec_dir("person_head"),
        build_id=materialization.tags["dagster/data_version"],
        model=ExportSpec,
    )
    assert spec.splits.train is not None


def test_an_unknown_group_fails_the_spec_asset(
    dagster_instance: dg.DagsterInstance,
    settings_lake: CvLakeResource,
    settings_dir: Path,
) -> None:
    spec = settings_dir / "export_specs" / "person_head.yaml"
    spec.write_text(spec.read_text().replace("group: coco", "group: imagenet"))
    assert not _materialize_spec(instance=dagster_instance, lake=settings_lake).success


def test_the_sensor_skips_an_invalid_file_and_runs_the_others(
    dagster_instance: dg.DagsterInstance,
    settings_lake: CvLakeResource,
    settings_dir: Path,
) -> None:
    (settings_dir / "trust.yaml").write_text("match_iou: 2.0\n")
    result = _evaluate_sensor(instance=dagster_instance, lake=settings_lake)
    assert sorted(
        (request.run_key or "").split(":")[0] for request in result.run_requests or []
    ) == ["export_specs/person_head", "studio"]


def test_the_sensor_runs_nothing_without_the_settings_dir(
    dagster_instance: dg.DagsterInstance, tmp_path: Path
) -> None:
    lake = CvLakeResource(
        root=str(tmp_path / "lake"),
        download_workers=2,
        request_timeout_seconds=5.0,
        settings_dir=str(tmp_path / "missing"),
    )
    result = _evaluate_sensor(instance=dagster_instance, lake=lake)
    assert not result.run_requests
    assert not result.dynamic_partitions_requests


def test_the_export_specs_dir_is_read_apart_from_the_settings_dir(
    dagster_instance: dg.DagsterInstance, tmp_path: Path, settings_dir: Path
) -> None:
    specs_dir = Path(shutil.move(settings_dir / "export_specs", tmp_path / "specs"))
    lake = CvLakeResource(
        root=str(tmp_path / "lake"),
        download_workers=2,
        request_timeout_seconds=5.0,
        settings_dir=str(settings_dir),
        export_specs_dir=str(specs_dir),
    )
    _evaluate_sensor(instance=dagster_instance, lake=lake)
    assert dagster_instance.get_dynamic_partitions("export_specs") == ["person_head"]
    assert dg.materialize(
        assets=[config_settings.config_export_specs],
        resources={"lake": lake},
        partition_key="person_head",
        instance=dagster_instance,
    ).success
