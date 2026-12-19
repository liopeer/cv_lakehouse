#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Build one export: sample gold by the spec, and write a COCO JSON file per split.

The build is a pure function of the spec, the classes, the trust and the gold builds
that Dagster recorded. See ADR 0015 and ADR 0027.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import duckdb

from lakehouse_core.lake_store import LakeStore
from lakehouse_core.manifest_files import read_manifest
from lakehouse_cv.contract.class_tree import ClassTree
from lakehouse_cv.contract.deployment_settings import TrustSettings
from lakehouse_cv.contract.export_files import export_split_file
from lakehouse_cv.contract.export_specs import (
    CoveragePolicy,
    ExportSpec,
    SourceSelection,
)
from lakehouse_cv.contract.manifests import (
    EXPORT_MANIFEST,
    CuratedManifest,
    EventMarker,
    ExportManifest,
    ExportSplitCounts,
    GoldGroupManifest,
)
from lakehouse_cv.contract.silver_tables import CURATED_DATASET
from lakehouse_cv.contract.split_roles import SplitRole
from lakehouse_cv.settings import CvLakePaths
from lakehouse_cv.transforms.class_tables import read_built_class_tables
from lakehouse_cv.transforms.export_coco import (
    ExportedImage,
    compute_export_fingerprint,
    render_coco_split,
    write_coco_split,
)
from lakehouse_cv.transforms.export_collapse import ImageCollapse, collapse_image_boxes
from lakehouse_cv.transforms.export_coverage import ImageLabels, label_image
from lakehouse_cv.transforms.export_gold import (
    ExportImageRow,
    GroupGold,
    read_group_gold,
    read_image_rows,
)
from lakehouse_cv.transforms.export_sampling import (
    CandidateImage,
    ImageLabeler,
    SelectedImage,
    fill_splits,
)
from lakehouse_cv.transforms.export_targets import (
    TargetCoverage,
    TargetMap,
    resolve_target_coverage,
)
from lakehouse_cv.transforms.layer_builds import (
    derive_build_id,
    publish_build,
    read_whole_build,
    reuse_whole_build,
)
from lakehouse_cv.transforms.settings_builds import read_settings_build
from lakehouse_cv.transforms.trust_merge import TrustPolicy


@dataclass(frozen=True)
class ExportInputs:
    """The build of every input of an export, as Dagster recorded it."""

    spec_build_id: str
    classes_build_id: str
    trust_build_id: str
    # The build of each gold group that the spec names.
    gold_build_ids: Mapping[str, str]


@dataclass(frozen=True)
class ExportBuild:
    manifest: ExportManifest
    is_reused: bool


class ExportLabeler(ImageLabeler):
    """Collapse the gold boxes of an image, resolve its claims, and label it."""

    def __init__(
        self,
        *,
        spec: ExportSpec,
        target_map: TargetMap,
        tree: ClassTree,
        golds: Mapping[str, GroupGold],
        policies: Mapping[str, TrustPolicy],
    ) -> None:
        self.spec = spec
        self.target_map = target_map
        self.tree = tree
        self.golds = golds
        self.policies = policies

    def resolve_image(
        self, image: CandidateImage
    ) -> tuple[ImageCollapse, TargetCoverage]:
        gold = self.golds[image.group]
        collapse = collapse_image_boxes(
            boxes=gold.find_boxes(image.image_key),
            target_map=self.target_map,
            policy=self.policies[image.group],
        )
        coverage = resolve_target_coverage(
            claims=gold.find_claims(image.image_key),
            target_map=self.target_map,
            tree=self.tree,
        )
        return collapse, coverage

    def __call__(
        self, *, image: CandidateImage, policy: CoveragePolicy
    ) -> ImageLabels | None:
        collapse, coverage = self.resolve_image(image)
        return label_image(
            policy=policy,
            filters=self.spec.filters,
            targets=self.target_map.targets,
            statuses=coverage.statuses,
            boxes=collapse.boxes,
            image_commercial_use=image.image_key
            not in self.golds[image.group].non_commercial_keys,
        )


def list_export_groups(spec: ExportSpec) -> list[str]:
    """List the gold groups of the spec, in the order that the splits fill."""
    groups: list[str] = []
    for _, split in spec.splits.in_fill_order():
        for source in split.sources:
            if source.group.value not in groups:
                groups.append(source.group.value)
    return groups


def derive_export_build_id(*, code_version: str, inputs: ExportInputs) -> str:
    return derive_build_id(
        [
            code_version,
            f"spec/{inputs.spec_build_id}",
            f"classes/{inputs.classes_build_id}",
            f"trust/{inputs.trust_build_id}",
            *(
                f"gold/{group}/{build_id}"
                for group, build_id in sorted(inputs.gold_build_ids.items())
            ),
        ]
    )


def read_export_manifest(*, paths: CvLakePaths, spec_name: str) -> ExportManifest:
    path = paths.exports_dir(spec_name) / EXPORT_MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"The export {spec_name} has no build: no {path}")
    return read_manifest(path=path, model=ExportManifest)


def read_export_build(
    *, paths: CvLakePaths, spec_name: str, build_id: str
) -> ExportManifest:
    manifest = read_whole_build(
        layer_dir=paths.exports_dir(spec_name), build_id=build_id, model=ExportManifest
    )
    if manifest is None:
        raise FileNotFoundError(
            f"The lake holds no whole build {build_id} of the export {spec_name}. "
            "Materialize the export build again."
        )
    return manifest


def build_export(
    *,
    store: LakeStore,
    paths: CvLakePaths,
    spec: ExportSpec,
    inputs: ExportInputs,
    code_version: str,
    built_at: datetime,
) -> ExportBuild:
    groups = list_export_groups(spec)
    missing = sorted(set(groups) - inputs.gold_build_ids.keys())
    if missing:
        raise ValueError(f"No gold build is given for the groups {missing}.")
    inputs = ExportInputs(
        spec_build_id=inputs.spec_build_id,
        classes_build_id=inputs.classes_build_id,
        trust_build_id=inputs.trust_build_id,
        gold_build_ids={group: inputs.gold_build_ids[group] for group in groups},
    )
    build_id = derive_export_build_id(code_version=code_version, inputs=inputs)
    manifest_path = paths.exports_dir(spec.name) / EXPORT_MANIFEST
    whole = reuse_whole_build(
        manifest_path=manifest_path, build_id=build_id, model=ExportManifest
    )
    if whole is not None:
        return ExportBuild(manifest=whole, is_reused=True)

    trust = read_settings_build(
        layer_dir=paths.config_dir("trust"),
        build_id=inputs.trust_build_id,
        model=TrustSettings,
    )
    class_tables = read_built_class_tables(
        paths=paths, build_id=inputs.classes_build_id
    )
    tree = ClassTree.from_tables(
        classes=class_tables["classes"], class_edges=class_tables["class_edges"]
    )
    if spec.studio:
        problems = find_studio_class_problems(spec=spec, tree=tree)
        if problems:
            raise ValueError(" ".join(problems))
    target_map = TargetMap.from_spec_classes(spec_classes=spec.classes, tree=tree)
    golds = {
        group: _read_gold_group_build(
            paths=paths, group=group, build_id=inputs.gold_build_ids[group]
        )
        for group in groups
    }
    policies = {
        group: TrustPolicy.from_settings(
            trust=trust,
            tree=tree,
            set_names=[item.dataset for item in manifest.inputs],
        )
        for group, manifest in golds.items()
    }
    with store.duckdb() as connection:
        selected, counts = _sample_splits(
            connection=connection,
            paths=paths,
            spec=spec,
            inputs=inputs,
            target_map=target_map,
            tree=tree,
            policies=policies,
        )
        rows = _read_selected_rows(
            connection=connection, paths=paths, inputs=inputs, selected=selected
        )
    images_by_split = {
        split: [
            ExportedImage(
                row=rows[image.image.image_key],
                group=image.image.group,
                labels=image.labels,
            )
            for image in images
        ]
        for split, images in selected.items()
    }
    fingerprint = compute_export_fingerprint(
        target_map=target_map, images_by_split=images_by_split
    )
    lake_root = str(store.root)
    export_dir = paths.export_build_dir(spec=spec.name, build_id=build_id)
    for split, images in images_by_split.items():
        write_coco_split(
            path=export_split_file(export_dir=export_dir, split=split),
            document=render_coco_split(
                spec_name=spec.name,
                split=split,
                build_id=build_id,
                fingerprint=fingerprint,
                lake_root=lake_root,
                target_map=target_map,
                images=images,
            ),
        )
    manifest = ExportManifest(
        build_id=build_id,
        built_at=built_at,
        code_version=code_version,
        spec_name=spec.name,
        spec_build_id=inputs.spec_build_id,
        classes_build_id=inputs.classes_build_id,
        trust_build_id=inputs.trust_build_id,
        gold_build_ids=dict(inputs.gold_build_ids),
        lake_root=lake_root,
        fingerprint=fingerprint,
        targets=list(target_map.targets),
        splits=counts,
        last_event=find_held_studio_event(
            paths=paths, golds=golds.values(), studio_dataset=spec.studio_dataset
        ),
    )
    publish_build(manifest_path=manifest_path, manifest=manifest)
    return ExportBuild(manifest=manifest, is_reused=False)


def find_studio_class_problems(*, spec: ExportSpec, tree: ClassTree) -> list[str]:
    """List each synset that is not an is_a descendant of the root of its target.

    An edit in LightlyStudio takes the root synset of its target, so a synset beside
    the root would take a class that is not its own. See ADR 0029.
    """
    return [
        f"The target {target} of the studio export {spec.name} names {synset}, which "
        f"is no is_a descendant of its first synset {spec.root_synset(target)}."
        for target, synsets in sorted(spec.classes.items())
        for synset in synsets[1:]
        if not tree.is_ancestor(ancestor=spec.root_synset(target), name=synset)
    ]


def find_held_studio_event(
    *, paths: CvLakePaths, golds: Iterable[GoldGroupManifest], studio_dataset: str
) -> EventMarker | None:
    """Return the last event of the dataset that every gold build merged, or None.

    The earliest marker of one chain wins. A gold build whose curated build is gone, or
    that merged no event of the dataset, holds none.
    """
    markers: list[EventMarker] = []
    for gold in golds:
        curated_input = next(
            (item for item in gold.inputs if item.dataset == CURATED_DATASET), None
        )
        if curated_input is None:
            return None
        curated = read_whole_build(
            layer_dir=paths.silver_dir(CURATED_DATASET),
            build_id=curated_input.silver_build_id,
            model=CuratedManifest,
        )
        marker = None if curated is None else curated.last_events.get(studio_dataset)
        if marker is None:
            return None
        markers.append(marker)
    if not markers or len({marker.chain_id for marker in markers}) > 1:
        return None
    return min(markers, key=lambda marker: marker.log_sequence)


def _read_gold_group_build(
    *, paths: CvLakePaths, group: str, build_id: str
) -> GoldGroupManifest:
    manifest = read_whole_build(
        layer_dir=paths.gold_group_dir(group),
        build_id=build_id,
        model=GoldGroupManifest,
    )
    if manifest is None:
        raise FileNotFoundError(
            f"The lake holds no whole build {build_id} of gold/{group}. Materialize "
            "it again."
        )
    return manifest


def _sample_splits(
    *,
    connection: duckdb.DuckDBPyConnection,
    paths: CvLakePaths,
    spec: ExportSpec,
    inputs: ExportInputs,
    target_map: TargetMap,
    tree: ClassTree,
    policies: Mapping[str, TrustPolicy],
) -> tuple[dict[SplitRole, list[SelectedImage]], dict[SplitRole, ExportSplitCounts]]:
    """Fill the splits. The rows of gold stay in memory only inside this function."""
    sources_by_group: dict[str, list[SourceSelection]] = {}
    for _, split in spec.splits.in_fill_order():
        for source in split.sources:
            sources_by_group.setdefault(source.group.value, []).append(source.select)
    golds = {
        group: read_group_gold(
            connection=connection,
            paths=paths,
            group=group,
            build_id=inputs.gold_build_ids[group],
            relevant_classes=target_map.select_relevant_classes(),
            targeted_classes=target_map.target_by_class.keys(),
            commercial_only=spec.filters.commercial_use,
            boxed_only=all(
                select == SourceSelection.WITH_CLASSES for select in selections
            ),
        )
        for group, selections in sources_by_group.items()
    }
    labeler = ExportLabeler(
        spec=spec, target_map=target_map, tree=tree, golds=golds, policies=policies
    )
    selected = fill_splits(
        spec=spec,
        candidates_by_group={group: gold.candidates for group, gold in golds.items()},
        label=labeler,
    )
    counts = {
        split: _count_split(labeler=labeler, images=images)
        for split, images in selected.items()
    }
    return selected, counts


def _count_split(
    *, labeler: ExportLabeler, images: Sequence[SelectedImage]
) -> ExportSplitCounts:
    boxes: Counter[str] = Counter()
    joined = too_coarse = lifted = 0
    for image in images:
        collapse, coverage = labeler.resolve_image(image.image)
        joined += collapse.joined
        too_coarse += collapse.too_coarse
        lifted += len(coverage.lifted)
        boxes.update(box.target for box in image.labels.boxes)
    return ExportSplitCounts(
        images=len(images),
        boxes_by_target={
            target: boxes[target] for target in labeler.target_map.targets
        },
        images_by_group=dict(sorted(Counter(i.image.group for i in images).items())),
        images_by_role=dict(
            sorted(Counter(i.image.role.value for i in images).items())
        ),
        unknown_targets=sum(len(i.labels.unknown_targets) for i in images),
        lifted_targets=lifted,
        joined_boxes=joined,
        dropped_too_coarse=too_coarse,
        dropped_licence=sum(i.labels.dropped_licence for i in images),
        dropped_small=sum(i.labels.dropped_small for i in images),
        dropped_contested=sum(i.labels.dropped_contested for i in images),
        contested_kept=sum(i.labels.contested_kept for i in images),
    )


def _read_selected_rows(
    *,
    connection: duckdb.DuckDBPyConnection,
    paths: CvLakePaths,
    inputs: ExportInputs,
    selected: Mapping[SplitRole, Sequence[SelectedImage]],
) -> dict[str, ExportImageRow]:
    keys_by_group: dict[str, set[str]] = {}
    for images in selected.values():
        for image in images:
            keys_by_group.setdefault(image.image.group, set()).add(
                image.image.image_key
            )
    rows = {
        row.image_key: row
        for group, image_keys in keys_by_group.items()
        for row in read_image_rows(
            connection=connection,
            paths=paths,
            group=group,
            build_id=inputs.gold_build_ids[group],
            image_keys=image_keys,
        )
    }
    missing = sorted(
        key for keys in keys_by_group.values() for key in keys if key not in rows
    )
    if missing:
        raise ValueError(
            f"Gold has no image row for {len(missing)} selected images, such as "
            f"{missing[:3]}."
        )
    return rows
