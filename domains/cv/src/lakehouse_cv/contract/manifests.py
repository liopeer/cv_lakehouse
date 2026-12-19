#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The manifests that the CV layers write next to their output."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field
from upath import UPath

from lakehouse_core.bronze_manifest import BronzeManifest
from lakehouse_core.published_files import PublishedFile
from lakehouse_cv.contract.split_roles import SplitRole

SILVER_MANIFEST = "_silver.json"
EMBEDDINGS_MANIFEST = "_embeddings.json"
GOLD_MANIFEST = "_gold.json"
CORRECTIONS_MANIFEST = "_corrections.json"
RELEASE_MANIFEST = "_release.json"
# The copy of the manifest inside a build directory. A run writes it after every other
# file of the build, so a build that holds it is whole.
BUILD_MANIFEST = "_build.json"
CLASSES_MANIFEST = "_classes.json"
MEDIA_MANIFEST = "_media.json"
COVERAGE_RULES_MANIFEST = "_coverage_rules.json"
SETTINGS_MANIFEST = "_settings.json"
CLASS_EMBEDDINGS_MANIFEST = "_class_embeddings.json"
EXPORT_MANIFEST = "_export.json"
# A release of an export names the files of its manifest `_release.json`, as an eval
# release does, and holds this diff against the release before it.
EXPORT_DIFF = "diff.json"


class CvBronzeManifest(BronzeManifest):
    """A bronze copy, and the splits and image roots that are on disk."""

    splits: list[str]
    image_roots: dict[str, str] = Field(default_factory=dict)

    def materialization_metadata(self) -> dict[str, str | int | float | list[str]]:
        return {"splits": list(self.splits)}


class CorrectionEventFile(BaseModel):
    # The LightlyStudio database that logged the events. A new database starts a new
    # chain.
    chain_id: str
    event_file_id: str
    # The position of the file in its chain, from 1.
    sequence: int
    parent_event_file_id: str | None
    # The file covers the log entries after the one and up to the other.
    after_log_sequence: int
    last_log_sequence: int
    created_at: datetime
    row_count: int
    # The pin: the size and the checksum that the download verified.
    file: PublishedFile


class EventMarker(BaseModel):
    """The last log entry of a LightlyStudio database that a layer holds."""

    chain_id: str
    log_sequence: int


class CorrectionsManifest(BaseModel):
    """The curator edits of one dataset, in the order that bronze took them."""

    dataset: str
    event_files: list[CorrectionEventFile] = Field(default_factory=list)

    @property
    def last_event(self) -> EventMarker | None:
        if not self.event_files:
            return None
        last = self.event_files[-1]
        return EventMarker(chain_id=last.chain_id, log_sequence=last.last_log_sequence)


def builds_dir(layer_dir: UPath) -> UPath:
    return layer_dir / "builds"


def build_dir(*, layer_dir: UPath, build_id: str) -> UPath:
    return builds_dir(layer_dir) / build_id


class BuildManifest(BaseModel):
    """The manifest of a layer that writes each run to a new directory."""

    # The directory under `builds/` that holds the files of this run. A digest of the
    # code version and the inputs, so equal inputs give an equal build.
    build_id: str


class ClassesManifest(BuildManifest):
    """The class tables, checked and written from the CSV files in git."""

    code_version: str
    tables: list[str]


class CoverageRulesManifest(BuildManifest):
    """The coverage rules, expanded on the classes of one build and checked."""

    code_version: str
    classes_build_id: str


class GoldClass(BaseModel):
    class_name: str
    display_name: str


class ClassEmbeddingsManifest(BuildManifest):
    """The text vectors of the classes of one build."""

    code_version: str
    classes_build_id: str
    embedding_model: str
    embedding_version: str


class SilverManifest(BuildManifest):
    """One normalized dataset.

    A manifest describes the layer, and does not report on the data in it. Anything
    counted or derived from the Parquet -- a class tally, a size histogram, which
    `attr_*` columns a dataset fills -- belongs to whoever reads the layer, and is one
    DuckDB query away.
    """

    dataset: str
    code_version: str
    license: str
    commercial_use: bool
    # Keyed by the source's own split names, which are also the Parquet file stems.
    image_roots: dict[str, str]
    splits: list[str]
    # The last curator edit that this silver folded, or None for the bare source.
    last_event: EventMarker | None = None
    # The build of config/classes that this silver read. None before silver read it.
    classes_build_id: str | None = None


class EmbeddingsManifest(BuildManifest):
    """The vectors of one silver build: one per image, and one per box crop."""

    dataset: str
    code_version: str
    embedding_model: str
    embedding_version: str
    # The silver build whose rows the vectors cover.
    silver_build_id: str
    splits: list[str]


class MediaManifest(BuildManifest):
    """One build of a media asset."""

    code_version: str
    # The id of each input that the build id digests, by its asset key.
    input_builds: dict[str, str] = Field(default_factory=dict)


class MediaVectorsManifest(MediaManifest):
    """The vectors of the media images, or of the crops of every silver box."""

    embedding_model: str
    # The version of the code, and the preprocessing that the server reports.
    embedding_version: str


class GoldSplit(BaseModel):
    split: str
    role: SplitRole
    # Relative to the lake root, so gold names a pixel on any machine and in any store.
    image_root: str


class GoldDataset(BaseModel):
    dataset: str
    license: str
    commercial_use: bool
    silver_code_version: str
    silver_build_id: str
    # The last curator edit that gold holds. The sync leaves a box with a later edit.
    last_event: EventMarker | None = None
    splits: list[GoldSplit]


class GoldManifest(BuildManifest):
    """The pointer to the gold build that a reader takes.

    Gold has no versions. It is the latest pure function of silver, and a rebuild from
    the same silver gives the same rows.
    """

    # When the run happened. A fact about the run, and not about the data.
    built_at: datetime
    code_version: str
    datasets: list[GoldDataset]
    # The build of config/classes, and the target classes that gold holds. Empty for a
    # build before gold read the classes.
    classes_build_id: str | None = None
    target_classes: list[GoldClass] = Field(default_factory=list)


class GoldInput(BaseModel):
    """One annotation set that a gold group merged."""

    dataset: str
    silver_build_id: str
    silver_code_version: str
    license: str
    commercial_use: bool
    # The last curator edit that the silver build folded.
    last_event: EventMarker | None = None


class GoldGroupManifest(BuildManifest):
    """The pointer to the build of one gold group that a reader takes. See ADR 0026."""

    built_at: datetime
    code_version: str
    group: str
    inputs: list[GoldInput]
    trust_build_id: str
    classes_build_id: str
    coverage_rules_build_id: str
    # The build of media/image_files of each image source of the group.
    image_files_build_ids: dict[str, str]


class ReleaseFile(BaseModel):
    # Relative to the release directory.
    path: str
    size: int
    sha256: str


class ReleaseManifest(BaseModel):
    """One frozen copy of the val and test rows of every dataset.

    A benchmark names the release it ran on, so two results on one release compare.
    The manifest says what the release was built from, and pins every file. An eval
    release is the only frozen copy of gold.
    """

    release: int
    created_at: datetime
    gold_build_id: str
    gold_code_version: str
    # The datasets as gold held them, with only their val and test splits. Each names
    # the silver build that it came from.
    datasets: list[GoldDataset]
    files: list[ReleaseFile]


class SettingsManifest(BuildManifest):
    """One settings file of the deployment, validated and pinned.

    The build id is the sha256 of the canonical content. The source fields name the
    file of the first run that gave this content.
    """

    code_version: str
    source_file: str
    source_size: int
    source_sha256: str


class ExportSplitCounts(BaseModel):
    """What one split of an export holds, and what the export left out of it."""

    images: int
    boxes_by_target: dict[str, int]
    images_by_group: dict[str, int]
    # The merged gold role of the images. A train split can hold public eval images.
    images_by_role: dict[str, int]
    # The image and target pairs without a claim, as the policy saw them.
    unknown_targets: int
    # The image and target pairs whose status the export lifted from finer classes.
    lifted_targets: int
    joined_boxes: int
    dropped_too_coarse: int
    dropped_licence: int
    dropped_small: int
    dropped_contested: int
    contested_kept: int


class ExportManifest(BuildManifest):
    """One build of an export: a COCO JSON file per split. See ADR 0027."""

    built_at: datetime
    code_version: str
    spec_name: str
    # The sha256 of the canonical spec, which is the build id of config/export_specs.
    spec_build_id: str
    classes_build_id: str
    trust_build_id: str
    gold_build_ids: dict[str, str]
    # The root that each `file_name` is relative to.
    lake_root: str
    # The digest of the sorted rows of every split, without the ids of the builds.
    fingerprint: str
    # The target names, in the order of their category ids from 1.
    targets: list[str]
    splits: dict[SplitRole, ExportSplitCounts]


class ExportSplitDiff(BaseModel):
    images_added: int
    images_removed: int
    # A box counts as changed by its box id, its category and its geometry.
    boxes_added: int
    boxes_removed: int
    # The images on both sides whose LVIS lists differ.
    images_relabelled: int


class ExportDiff(BaseModel):
    """What a release of an export changes against the release before it."""

    release: int
    previous_release: int | None
    spec_changed: bool
    gold_changed: list[str]
    splits: dict[SplitRole, ExportSplitDiff]


class ExportReleaseManifest(BaseModel):
    """One frozen copy of an export build under a number that never moves."""

    release: int
    created_at: datetime
    spec_name: str
    build: ExportManifest
    files: list[ReleaseFile]
