#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The settings models accept the files of the deployment, and reject a mistake."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from lakehouse_cv.contract.deployment_settings import (
    ExportSpecDraft,
    StudioClassSettings,
    TrustSettings,
    dump_canonical_json,
    hash_canonical_content,
)
from lakehouse_cv.transforms.settings_builds import read_settings_file

DEV_SETTINGS = Path(__file__).parents[3] / "dev" / "settings"


def test_the_dev_settings_are_valid() -> None:
    trust = read_settings_file(path=DEV_SETTINGS / "trust.yaml", model=TrustSettings)
    studio = read_settings_file(
        path=DEV_SETTINGS / "studio.yaml", model=StudioClassSettings
    )
    spec = read_settings_file(
        path=DEV_SETTINGS / "export_specs" / "person_head.yaml", model=ExportSpecDraft
    )
    assert trust.settings.match_iou == 0.70
    assert len(trust.settings.ranks) == 12
    assert studio.settings.classes == ["person.n.01", "head.n.01"]
    assert spec.settings.name == "person_head"
    assert spec.settings.classes == {"person": ["person.n.01"], "head": ["head.n.01"]}
    # The draft keeps the fields that the export milestone reads.
    assert b'"splits"' in dump_canonical_json(spec.settings)


def test_a_repeated_rank_fails() -> None:
    rank = {"dataset": "coco", "class_name": None, "rank": 50}
    with pytest.raises(ValidationError, match="Two ranks"):
        TrustSettings.model_validate({"ranks": [rank, rank]})


def test_a_repeated_class_override_fails() -> None:
    override = {"class_name": "face.n.01", "match_iou": 0.5}
    with pytest.raises(ValidationError, match="Two class overrides"):
        TrustSettings.model_validate({"class_overrides": [override, override]})


def test_a_rank_for_curated_fails() -> None:
    with pytest.raises(ValidationError, match="curated takes no rank"):
        TrustSettings.model_validate(
            {"ranks": [{"dataset": "curated", "class_name": None, "rank": 99}]}
        )


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_a_threshold_outside_the_unit_interval_fails(value: float) -> None:
    with pytest.raises(ValidationError):
        TrustSettings.model_validate({"match_iou": value})
    with pytest.raises(ValidationError):
        TrustSettings.model_validate(
            {"class_overrides": [{"class_name": "face.n.01", "uplift_iou": value}]}
        )


def test_an_unknown_trust_key_fails() -> None:
    with pytest.raises(ValidationError):
        TrustSettings.model_validate({"match_iuo": 0.5})


def test_the_canonical_content_holds_the_defaults() -> None:
    assert hash_canonical_content(TrustSettings()) == hash_canonical_content(
        TrustSettings.model_validate({"match_iou": 0.7, "uplift_iou": 0.85})
    )
    assert hash_canonical_content(TrustSettings()) != hash_canonical_content(
        TrustSettings.model_validate({"match_iou": 0.71})
    )
