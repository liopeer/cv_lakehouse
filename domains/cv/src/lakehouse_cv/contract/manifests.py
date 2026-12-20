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
STUDIO_EVENTS_MANIFEST = "_events.json"
EXPORT_EVENTS_MANIFEST = "_export_events.json"
RELEASE_MANIFEST = "_release.json"
# The copy of the manifest inside a build directory. A run writes it after every other
# file of the build, so a build that holds it is whole.
BUILD_MANIFEST = "_build.json"
CLASSES_MANIFEST = "_classes.json"
MEDIA_MANIFEST = "_media.json"
COVERAGE_RULES_MANIFEST = "_coverage_rules.json"
SETTINGS_MANIFEST = "_settings.json"
CURATED_MANIFEST = "_curated.json"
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


class StudioEventFile(BaseModel):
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
    # The version of `contract/studio_events.py` that the file holds.
    schema_version: int = 1


class EventMarker(BaseModel):
    """The last log entry of a LightlyStudio database that a layer holds."""

    chain_id: str
    log_sequence: int


class StudioEventsManifest(BaseModel):
    """The event files of one LightlyStudio dataset, in the order that the asset pinned
    them.
    """

    # The gold group, or the export dataset `<spec>_EXPORT`.
    group: str
    event_files: list[StudioEventFile] = Field(default_factory=list)

    @property
    def last_event(self) -> EventMarker | None:
        if not self.event_files:
            return None
        last = self.event_files[-1]
        return EventMarker(chain_id=last.chain_id, log_sequence=last.last_log_sequence)


class ExportEventsManifest(BaseModel):
    """The event files of every export dataset. See ADR 0029."""

    datasets: list[StudioEventsManifest] = Field(default_factory=list)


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
    # The build of config/classes that this silver read. None before silver read it.
    classes_build_id: str | None = None
    # The build of media/image_files that gave the image sizes. None for a source
    # that publishes the sizes.
    image_files_build_id: str | None = None
    # The images that the labels name and that silver leaves out, because the media
    # build lacks them or has no size for them. None without a media build.
    num_images_missing: int | None = None
    num_images_unreadable: int | None = None


class CuratedManifest(BuildManifest):
    """The annotation set of the curators. See ADR 0028."""

    code_version: str
    classes_build_id: str
    # The data version of `studio/<group>_events` that the build folded, by group.
    event_builds: dict[str, str]
    # The build of `media/image_files/<source>` that resolved the files of version 1
    # events, by image source. Empty without a version 1 event.
    image_files_builds: dict[str, str] = Field(default_factory=dict)
    # The last event that the build folded, by group. A group without an event has none.
    last_events: dict[str, EventMarker] = Field(default_factory=dict)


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
    """A split of a release of the format 1, before the gold groups."""

    split: str
    role: SplitRole
    image_root: str


class GoldDataset(BaseModel):
    """A dataset of a release of the format 1, before the gold groups."""

    dataset: str
    license: str
    commercial_use: bool
    silver_code_version: str
    silver_build_id: str
    last_event: EventMarker | None = None
    splits: list[GoldSplit]


class GoldInput(BaseModel):
    """One annotation set that a gold group merged."""

    dataset: str
    silver_build_id: str
    silver_code_version: str
    license: str
    commercial_use: bool
    # The last curator edit of the group that the input holds. Only `curated` has one.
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
    # The builds that the uplift check read. None when the asset had no build.
    class_embeddings_build_id: str | None = None
    crop_embeddings_build_id: str | None = None
    # The last curator edit of the group that gold holds. The LightlyStudio sync keeps
    # a box with a later edit.
    last_event: EventMarker | None = None


class ReleaseFile(BaseModel):
    # Relative to the release directory.
    path: str
    size: int
    sha256: str


class ReleaseGroup(BaseModel):
    """One gold group as a release took it."""

    group: str
    gold_build_id: str
    gold_code_version: str
    inputs: list[GoldInput]


# The format of the releases of the gold groups. A release of the format 1 holds files
# per dataset and split, and the API no longer serves it.
RELEASE_FORMAT_VERSION = 2


class ReleaseManifest(BaseModel):
    """One frozen copy of the val and test rows of every gold group.

    A benchmark names the release it ran on, so two results on one release compare.
    The manifest says what the release was built from, and pins every file. An eval
    release is the only frozen copy of gold.
    """

    release: int
    created_at: datetime
    format_version: int = 1
    files: list[ReleaseFile]
    # The format 2: the groups, and the digest of the sorted rows of every file.
    groups: list[ReleaseGroup] = Field(default_factory=list)
    rows_fingerprint: str | None = None
    # The format 1: the gold build and the datasets as gold held them.
    gold_build_id: str | None = None
    gold_code_version: str | None = None
    datasets: list[GoldDataset] = Field(default_factory=list)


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
    # The last event of the LightlyStudio dataset of the export that every gold build
    # merged. None when one of them merged none. See ADR 0029.
    last_event: EventMarker | None = None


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
