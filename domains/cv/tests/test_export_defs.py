#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The export assets materialize person_head on a lake of two gold groups."""

import json
from collections.abc import Collection
from pathlib import Path

import dagster as dg
import pytest
import yaml

from lakehouse_cv.contract.export_files import export_split_file
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.defs import config_settings, exports
from lakehouse_cv.defs.config import CONFIG_CLASSES_KEY
from lakehouse_cv.defs.gold_keys import GOLD_GROUP_KEYS
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.transforms.export_build import ExportInputs, read_export_manifest
from lakehouse_cv.transforms.export_release import list_export_release_numbers
from tests.export_lake import SMALL_PERSON_HEAD, write_export_lake

SPEC = "person_head"


@pytest.fixture
def export_lake(tmp_path: Path) -> CvLakeResource:
    specs_dir = tmp_path / "settings" / "export_specs"
    specs_dir.mkdir(parents=True)
    (specs_dir / f"{SPEC}.yaml").write_text(
        yaml.safe_dump(SMALL_PERSON_HEAD.model_dump(mode="json"))
    )
    return CvLakeResource(
        root=str(tmp_path / "lake"),
        download_workers=2,
        request_timeout_seconds=5.0,
        settings_dir=str(tmp_path / "settings"),
    )


def _record_upstream_builds(
    *,
    instance: dg.DagsterInstance,
    lake: CvLakeResource,
    inputs: ExportInputs,
    groups: Collection[str] | None = None,
) -> None:
    """Materialize stand-ins that report the builds that the fixture wrote."""
    builds = {
        CONFIG_CLASSES_KEY: inputs.classes_build_id,
        config_settings.TRUST_KEY: inputs.trust_build_id,
        **{
            GOLD_GROUP_KEYS[PixelGroup(group)]: build_id
            for group, build_id in inputs.gold_build_ids.items()
            if groups is None or group in groups
        },
    }

    def _stand_in(key: dg.AssetKey, build_id: str) -> dg.AssetsDefinition:
        @dg.asset(key=key)
        def _asset() -> dg.MaterializeResult:
            return dg.MaterializeResult(data_version=dg.DataVersion(build_id))

        return _asset

    assert dg.materialize(
        assets=[
            _stand_in(key=key, build_id=build_id) for key, build_id in builds.items()
        ],
        resources={"lake": lake},
        instance=instance,
    ).success


def materialize_export(
    *, instance: dg.DagsterInstance, lake: CvLakeResource
) -> dg.ExecuteInProcessResult:
    return dg.materialize(
        assets=[config_settings.config_export_specs, exports.exports_build],
        resources={"lake": lake},
        partition_key=SPEC,
        instance=instance,
    )


def test_the_export_build_materializes_person_head(
    dagster_instance: dg.DagsterInstance, export_lake: CvLakeResource
) -> None:
    inputs = write_export_lake(root=export_lake.paths.root)
    _record_upstream_builds(instance=dagster_instance, lake=export_lake, inputs=inputs)
    dagster_instance.add_dynamic_partitions(
        partitions_def_name=config_settings.EXPORT_SPEC_PARTITIONS_NAME,
        partition_keys=[SPEC],
    )

    first = materialize_export(instance=dagster_instance, lake=export_lake)
    second = materialize_export(instance=dagster_instance, lake=export_lake)

    assert first.success and second.success
    materialization = first.asset_materializations_for_node("exports__build")[0]
    assert materialization.partition == SPEC
    assert materialization.metadata["num_images_train"].value == 6
    manifest = read_export_manifest(paths=export_lake.paths, spec_name=SPEC)
    assert materialization.tags is not None
    assert materialization.tags["dagster/data_version"] == manifest.build_id
    assert manifest.gold_build_ids == dict(inputs.gold_build_ids)
    export_dir = export_lake.paths.export_build_dir(
        spec=SPEC, build_id=manifest.build_id
    )
    test = json.loads(
        export_split_file(export_dir=export_dir, split=SplitRole.TEST).read_bytes()
    )
    assert len(test["images"]) == 2
    rerun = second.asset_materializations_for_node("exports__build")[0]
    assert rerun.metadata["is_reused"].value is True


def test_the_export_build_fails_without_a_gold_build(
    dagster_instance: dg.DagsterInstance, export_lake: CvLakeResource
) -> None:
    inputs = write_export_lake(root=export_lake.paths.root)
    _record_upstream_builds(
        instance=dagster_instance, lake=export_lake, inputs=inputs, groups=["coco"]
    )
    dagster_instance.add_dynamic_partitions(
        partitions_def_name=config_settings.EXPORT_SPEC_PARTITIONS_NAME,
        partition_keys=[SPEC],
    )

    result = dg.materialize(
        assets=[config_settings.config_export_specs, exports.exports_build],
        resources={"lake": export_lake},
        partition_key=SPEC,
        instance=dagster_instance,
        raise_on_error=False,
    )

    assert not result.success
    failure = next(
        event
        for event in result.all_events
        if event.event_type == dg.DagsterEventType.STEP_FAILURE
    )
    assert "gold/open_images has no build" in str(failure.step_failure_data.error)


def test_the_export_release_publishes_once_per_change(
    dagster_instance: dg.DagsterInstance, export_lake: CvLakeResource
) -> None:
    inputs = write_export_lake(root=export_lake.paths.root)
    _record_upstream_builds(instance=dagster_instance, lake=export_lake, inputs=inputs)
    dagster_instance.add_dynamic_partitions(
        partitions_def_name=config_settings.EXPORT_SPEC_PARTITIONS_NAME,
        partition_keys=[SPEC],
    )
    assert materialize_export(instance=dagster_instance, lake=export_lake).success

    def _release() -> dg.ExecuteInProcessResult:
        return dg.materialize(
            assets=[exports.exports_release, exports.export_releases_are_unchanged],
            resources={"lake": export_lake},
            partition_key=SPEC,
            instance=dagster_instance,
        )

    first = _release()
    second = _release()

    materialization = first.asset_materializations_for_node("exports__release")[0]
    assert materialization.metadata["release"].value == 1
    assert all(item.passed for item in first.get_asset_check_evaluations())
    assert second.success
    assert second.asset_materializations_for_node("exports__release") == []
    assert list_export_release_numbers(paths=export_lake.paths, spec_name=SPEC) == [1]
