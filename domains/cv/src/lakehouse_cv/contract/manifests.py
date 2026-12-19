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
    """The event files of one gold group, in the order that the asset pinned them."""

    group: str
    event_files: list[StudioEventFile] = Field(default_factory=list)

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
    # Always None: silver folds no curator edit (ADR 0028). A manifest from before
    # holds the last edit that it folded. Gold reads it until it merges
    # `silver/curated`.
    last_event: EventMarker | None = None
    # The build of config/classes that this silver read. None before silver read it.
    classes_build_id: str | None = None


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
