#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Fold the event files of the curators into the annotation set `curated`.

See ADR 0028 rules 17 to 25. The fold is a pure function of the event rows and the
class names. The rest of this module reads the pinned files that the fold takes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

import pyarrow as pa
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.parquet_files import open_parquet_writer, read_parquet_table
from lakehouse_cv.contract.box_identity import derive_curated_box_id
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.manifests import (
    StudioEventFile,
    StudioEventsManifest,
    build_dir,
)
from lakehouse_cv.contract.media_tables import (
    derive_bronze_file_name,
    image_files_file,
)
from lakehouse_cv.contract.silver_tables import (
    CONFIRMATION_SCHEMA,
    CURATED_BOX_SCHEMA,
    CURATED_COVERAGE_SCHEMA,
    CURATED_DATASET,
    SUPERSESSION_SCHEMA,
    BoxOrigin,
    curated_table_file,
)
from lakehouse_cv.contract.studio_events import (
    GOLD_STUDIO_DATASET_PREFIX,
    EventKind,
    V1ImageName,
    read_event_table,
)
from lakehouse_cv.settings import CvLakePaths


class SkipReason(StrEnum):
    UNKNOWN_KIND = "unknown_kind"
    # The label names no synset of `config/classes`.
    UNKNOWN_CLASS = "unknown_class"
    NO_AREA = "no_area"
    UNKNOWN_REVIEW_CLASS = "unknown_review_class"
    # A version 1 row of a file that the lake does not hold.
    UNKNOWN_IMAGE = "unknown_image"
    # A review in a gold dataset, from before ADR 0038. Only an export takes a review.
    GOLD_REVIEW = "gold_review"


@dataclass(frozen=True)
class EventFileRows:
    """The rows of one event file, in `EVENT_SCHEMA_V2`, and the chain of the file."""

    chain_id: str
    rows: pa.Table


@dataclass(frozen=True)
class CuratedBox:
    box_id: str
    image_key: str
    class_name: str
    source_class: str | None
    x: float
    y: float
    w: float
    h: float
    studio_dataset: str
    chain_id: str
    studio_box_id: str
    log_sequence: int


@dataclass(frozen=True)
class Supersession:
    image_key: str
    # None for a tombstone.
    box_id: str | None
    superseded_box_id: str


@dataclass(frozen=True)
class CuratedSet:
    """The tables of `silver/curated`, each sorted by its key."""

    boxes: tuple[CuratedBox, ...] = ()
    supersessions: tuple[Supersession, ...] = ()
    # (image_key, class_name) pairs that a curator reviewed.
    coverage: tuple[tuple[str, str], ...] = ()
    # (image_key, box_id) pairs that a review kept.
    confirmations: tuple[tuple[str, str], ...] = ()
    skipped_events: Mapping[str, int] = field(default_factory=dict)


@dataclass
class _LiveBox:
    image_key: str
    # None for a tombstone.
    box: CuratedBox | None
    supersedes: set[str]


@dataclass(frozen=True)
class _Review:
    chain_id: str
    image_key: str
    classes: tuple[str, ...]
    box_ids: tuple[str, ...]
    drawn_box_ids: tuple[str, ...]


class _CuratedFold:
    def __init__(self, class_names: Set[str]) -> None:
        self._class_names = class_names
        self._live: dict[str, _LiveBox] = {}
        # The live curated box or tombstone that supersedes each box of another set.
        self._holder_by_member: dict[str, str] = {}
        self._curated_ids: set[str] = set()
        # The last review of each LightlyStudio image, by chain and image id.
        self._reviews: dict[tuple[str, str], _Review] = {}
        self.skipped = Counter[str]()

    def apply(self, *, chain_id: str, row: dict) -> None:
        if row["kind"] == EventKind.BOX:
            self._apply_box_event(chain_id=chain_id, row=row)
        elif row["kind"] == EventKind.REVIEW:
            self._apply_review_event(chain_id=chain_id, row=row)
        else:
            self.skipped[SkipReason.UNKNOWN_KIND] += 1

    def _apply_box_event(self, *, chain_id: str, row: dict) -> None:
        curated_id = derive_curated_box_id(
            chain_id=chain_id, studio_box_id=row["box_id"]
        )
        box = None
        if not row["is_deleted"]:
            box = self._build_box(chain_id=chain_id, curated_id=curated_id, row=row)
            if box is None:
                return
        self._curated_ids.add(curated_id)
        targets = set(row["supersedes"] or [])
        replaced = {curated_id, *(targets & self._live.keys())} | {
            self._holder_by_member[target]
            for target in targets
            if target in self._holder_by_member
        }
        inherited: set[str] = set()
        for replaced_id in replaced:
            entry = self._live.pop(replaced_id, None)
            if entry is None:
                continue
            inherited |= entry.supersedes
            for member in entry.supersedes:
                self._holder_by_member.pop(member, None)
        members = (targets - self._curated_ids) | inherited
        self._live[curated_id] = _LiveBox(
            image_key=row["image_key"], box=box, supersedes=members
        )
        for member in members:
            self._holder_by_member[member] = curated_id

    def _build_box(
        self, *, chain_id: str, curated_id: str, row: dict
    ) -> CuratedBox | None:
        if row["class_name"] not in self._class_names:
            self.skipped[SkipReason.UNKNOWN_CLASS] += 1
            return None
        geometry = (row["x"], row["y"], row["w"], row["h"])
        if any(value is None for value in geometry) or row["w"] <= 0 or row["h"] <= 0:
            self.skipped[SkipReason.NO_AREA] += 1
            return None
        return CuratedBox(
            box_id=curated_id,
            image_key=row["image_key"],
            class_name=row["class_name"],
            source_class=row["label_name"],
            x=row["x"],
            y=row["y"],
            w=row["w"],
            h=row["h"],
            studio_dataset=row["dataset"],
            chain_id=chain_id,
            studio_box_id=row["box_id"],
            log_sequence=row["log_sequence"],
        )

    def _apply_review_event(self, *, chain_id: str, row: dict) -> None:
        if row["dataset"].startswith(GOLD_STUDIO_DATASET_PREFIX):
            self.skipped[SkipReason.GOLD_REVIEW] += 1
            return
        key = (chain_id, row["box_id"])
        if row["is_deleted"]:
            self._reviews.pop(key, None)
            return
        self._reviews[key] = _Review(
            chain_id=chain_id,
            image_key=row["image_key"],
            classes=tuple(row["classes"] or ()),
            box_ids=tuple(row["box_ids"] or ()),
            drawn_box_ids=tuple(row["drawn_box_ids"] or ()),
        )

    def build_curated_set(self) -> CuratedSet:
        coverage: set[tuple[str, str]] = set()
        confirmations: set[tuple[str, str]] = set()
        for review in self._reviews.values():
            for class_name in review.classes:
                if class_name in self._class_names:
                    coverage.add((review.image_key, class_name))
                else:
                    self.skipped[SkipReason.UNKNOWN_REVIEW_CLASS] += 1
            confirmations.update(
                (review.image_key, box_id)
                for box_id in self._select_confirmed_box_ids(review)
            )
        return CuratedSet(
            boxes=tuple(
                sorted(
                    (entry.box for entry in self._live.values() if entry.box),
                    key=lambda box: (box.image_key, box.box_id),
                )
            ),
            supersessions=tuple(
                sorted(
                    (
                        Supersession(
                            image_key=entry.image_key,
                            box_id=None if entry.box is None else curated_id,
                            superseded_box_id=member,
                        )
                        for curated_id, entry in self._live.items()
                        for member in entry.supersedes
                    ),
                    key=lambda row: (row.image_key, row.superseded_box_id),
                )
            ),
            coverage=tuple(sorted(coverage)),
            confirmations=tuple(sorted(confirmations)),
            skipped_events=dict(sorted(self.skipped.items())),
        )

    def _select_confirmed_box_ids(self, review: _Review) -> list[str]:
        """Return the lake id of each box on a review that still exists.

        A box of the lake that a curator edited in the same chain is now a curated
        box. A box that a curator deleted later is gone.
        """
        confirmed: list[str] = []
        for box_id, is_drawn in (
            *((box_id, False) for box_id in review.box_ids),
            *((box_id, True) for box_id in review.drawn_box_ids),
        ):
            curated_id = derive_curated_box_id(
                chain_id=review.chain_id, studio_box_id=box_id
            )
            entry = self._live.get(curated_id)
            if entry is not None and entry.box is None:
                continue
            confirmed.append(curated_id if entry is not None or is_drawn else box_id)
        return confirmed


def fold_studio_events(
    event_files: Sequence[EventFileRows], *, class_names: Set[str]
) -> CuratedSet:
    """Fold the chains in the order of their first file, and the rows of each chain
    by the log. `read_pinned_events` gives the older chain first.

    One database logs the edits of every dataset in one log, so an edit of an export
    and an edit of a gold dataset fold in the order that the curators made them.
    """
    rows_by_chain: dict[str, list[dict]] = {}
    for event_file in event_files:
        rows_by_chain.setdefault(event_file.chain_id, []).extend(
            event_file.rows.to_pylist()
        )
    fold = _CuratedFold(class_names)
    for chain_id, rows in rows_by_chain.items():
        for row in sorted(rows, key=lambda row: row["log_sequence"]):
            fold.apply(chain_id=chain_id, row=row)
    return fold.build_curated_set()


def select_recorded_event_files(
    *,
    manifest: StudioEventsManifest,
    data_version: str,
    digest: Callable[[StudioEventsManifest], str],
) -> StudioEventsManifest:
    """Return the manifest as it was when its asset reported this data version.

    The manifest only grows, so a later run of the asset keeps the files of an earlier
    data version as its first files.
    """
    for count in range(len(manifest.event_files) + 1):
        prefix = manifest.model_copy(
            update={"event_files": manifest.event_files[:count]}
        )
        if digest(prefix) == data_version:
            return prefix
    raise ValueError(
        f"studio/{manifest.group}_events holds no files of data version {data_version}."
    )


def collect_v1_image_names(
    *, events_dir: UPath, event_files: Sequence[StudioEventFile]
) -> set[V1ImageName]:
    names: set[V1ImageName] = set()
    for event_file in event_files:
        if event_file.schema_version != 1:
            continue
        table = read_parquet_table(
            events_dir / event_file.file.path, columns=["dataset", "split", "file_name"]
        )
        names.update(
            V1ImageName(
                dataset=row["dataset"], split=row["split"], file_name=row["file_name"]
            )
            for row in table.to_pylist()
        )
    return names


@dataclass(frozen=True)
class V1ImageSource:
    """Where the files of a set of version 1 events are in `media/image_files`."""

    image_source: str
    # The root of each split under the bronze copy of the image source. None when the
    # file names are already relative to the bronze copy.
    image_roots: Mapping[str, str] | None
    bronze_path: str


def resolve_v1_image_keys(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    names: Set[V1ImageName],
    sources: Mapping[str, V1ImageSource],
    image_files_builds: Mapping[str, str],
) -> dict[V1ImageName, str]:
    """Look up the sha256 of each file in the build of its image source."""
    wanted: dict[str, dict[str, V1ImageName]] = {}
    for name in names:
        source = sources.get(name.dataset)
        if source is None:
            continue
        if source.image_roots is None:
            bronze_file_name = name.file_name
        elif name.split in source.image_roots:
            bronze_file_name = derive_bronze_file_name(
                image_root=source.image_roots[name.split],
                bronze_path=source.bronze_path,
                file_name=name.file_name,
            )
        else:
            continue
        wanted.setdefault(source.image_source, {})[bronze_file_name] = name
    image_keys: dict[V1ImageName, str] = {}
    for image_source, by_file_name in sorted(wanted.items()):
        path = image_files_file(
            build_dir(
                layer_dir=paths.media_dir("image_files") / image_source,
                build_id=image_files_builds[image_source],
            )
        )
        with store.duckdb() as connection:
            connection.register("wanted", pa.table({"file_name": sorted(by_file_name)}))
            rows = connection.execute(
                query="""
                select f.file_name, f.sha256
                from read_parquet($path) f join wanted using (file_name)
                """,
                parameters={"path": str(path)},
            ).fetchall()
        image_keys.update(
            {by_file_name[file_name]: sha256 for file_name, sha256 in rows}
        )
    return image_keys


@dataclass(frozen=True)
class PinnedEvents:
    """The rows of every folded file, and the version 1 rows that found no image."""

    event_files: tuple[EventFileRows, ...]
    num_unresolved: int


def read_pinned_events(
    *,
    events_dirs: Mapping[str, UPath],
    manifests: Sequence[StudioEventsManifest],
    image_keys: Mapping[V1ImageName, str],
) -> PinnedEvents:
    """Read the files of each chain, the older chain first, and then in the order of
    each manifest.

    A new database starts a new chain, and its edits come after the edits of the old
    database. A chain begins with its oldest file in any dataset.
    """
    chain_starts: dict[str, datetime] = {}
    for manifest in manifests:
        for event_file in manifest.event_files:
            start = chain_starts.get(event_file.chain_id, event_file.created_at)
            chain_starts[event_file.chain_id] = min(start, event_file.created_at)
    pinned_files = sorted(
        (
            (manifest.group, event_file)
            for manifest in manifests
            for event_file in manifest.event_files
        ),
        key=lambda pinned: (
            chain_starts[pinned[1].chain_id],
            pinned[1].chain_id,
        ),
    )
    event_files: list[EventFileRows] = []
    num_unresolved = 0
    for group, event_file in pinned_files:
        table = read_event_table(
            events_dirs[group] / event_file.file.path,
            resolve_image_key=image_keys.get,
        )
        num_unresolved += table.num_unresolved
        event_files.append(EventFileRows(chain_id=event_file.chain_id, rows=table.rows))
    return PinnedEvents(event_files=tuple(event_files), num_unresolved=num_unresolved)


def write_curated_set(*, curated: CuratedSet, curated_build_dir: UPath) -> None:
    tables = {
        "boxes": pa.Table.from_pylist(
            mapping=[
                {
                    "dataset": CURATED_DATASET,
                    "image_key": box.image_key,
                    "box_id": box.box_id,
                    "class_name": box.class_name,
                    "source_class": box.source_class,
                    "x": box.x,
                    "y": box.y,
                    "w": box.w,
                    "h": box.h,
                    "origin": BoxOrigin.CURATED,
                    "studio_dataset": box.studio_dataset,
                    "chain_id": box.chain_id,
                    "studio_box_id": box.studio_box_id,
                    "log_sequence": box.log_sequence,
                }
                for box in curated.boxes
            ],
            schema=CURATED_BOX_SCHEMA,
        ),
        "supersessions": pa.Table.from_pylist(
            mapping=[
                {
                    "image_key": row.image_key,
                    "box_id": row.box_id,
                    "superseded_box_id": row.superseded_box_id,
                }
                for row in curated.supersessions
            ],
            schema=SUPERSESSION_SCHEMA,
        ),
        "coverage": pa.Table.from_pylist(
            mapping=[
                {
                    "dataset": CURATED_DATASET,
                    "image_key": image_key,
                    "class_name": class_name,
                    "status": CoverageStatus.EXHAUSTIVE.value,
                }
                for image_key, class_name in curated.coverage
            ],
            schema=CURATED_COVERAGE_SCHEMA,
        ),
        "confirmations": pa.Table.from_pylist(
            mapping=[
                {"image_key": image_key, "box_id": box_id}
                for image_key, box_id in curated.confirmations
            ],
            schema=CONFIRMATION_SCHEMA,
        ),
    }
    for name, table in tables.items():
        with open_parquet_writer(
            path=curated_table_file(build_dir=curated_build_dir, name=name),
            schema=table.schema,
        ) as writer:
            writer.write_table(table)
