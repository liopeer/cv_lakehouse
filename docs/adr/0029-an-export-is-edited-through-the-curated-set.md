<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0029: An export is edited through the curated set

- Status: accepted. The classes of a review in rule 16 are superseded by 0038.
- Date: 2026-12-19

## Context

ADR 0027 rule 1 says that LightlyStudio shows a spec with `studio: true` as an editable
dataset. ADR 0028 makes every edit and review of a curator a row of `silver/curated`,
which gold merges. An export holds no geometry of its own (ADR 0027 rule 13), so an
edit of an export box is an edit of the gold boxes and of the silver boxes in it.

- A curator of an export sees target names, such as `head`. Gold and `silver/curated`
  hold synsets.
- A target can name several synsets. A label edit can take only one of them.
- A new export build samples other images. Gold never removes an image, but an export
  does.
- The sync reads only the HTTP API of the lakehouse. The API serves gold and silver.
- The sync keeps a box that a curator edited after the last edit that the lake holds.
  An export holds an edit only after `silver/curated`, gold and the export run again.

## Decision

### The dataset

1. A spec with `studio: true` gets the LightlyStudio dataset `<spec>_EXPORT`. Over the
   cap of one dataset, its shards are `<spec>_EXPORT.<k>-of-<N>`, by the shard of the
   image key.
2. The dataset shows the latest build of the export, `exports/<spec>/_export.json`.
   The spec of that build decides `studio`.
3. Each image takes the tag `role/<split>` of its export split.
4. Each export box shows its target name as its label.
5. The first synset of a target is its root. With `studio: true`, every other synset
   of a target is an `is_a` descendant of the root, or the export build fails.
6. The sample id of an export image is the md5 of `export/<spec>/<image key>`, and of
   an export box the md5 of `export/<spec>/<box id>`, each written as a UUID.
7. An image that the latest build lacks leaves the dataset, unless the log holds an
   entry of the image after the last event that the export holds.
8. A spec that loses `studio: true` is no longer synced. Its dataset stays as it is.

### The API

9. The gold API serves the latest build of each studio export under
   `/v1/exports/<spec>/`: the images, their count, the boxes and the classes.
   `/v1/meta` and `/v1/exports` list each studio export.
10. The API turns the COCO JSON files of a build into tables once, in a local
    directory. The directory is a cache and holds no pin.
11. An export box carries its members: each member of each gold box in its cluster,
    with the id of that gold box.
12. The classes of an export map each target name to its root synset.
13. The export manifest holds `last_event`: the earliest last event of `<spec>_EXPORT`
    among the builds of `silver/curated` that its gold builds merged. A gold build
    without such an event gives none. Events of two chains give none.

### The events

14. The sync stores the member box ids of each export box. An edit supersedes them.
15. An edit of an export box takes the root synset of its label. A drawn box takes the
    root synset of its label, and supersedes nothing.
16. A review of an export image holds the root synsets of the targets. It confirms the
    id of every gold box in each export box on the image.
17. The export of `studio/` publishes the events of `<spec>_EXPORT` under that name.
    It lists every export dataset that the sync planned.
18. One asset, `studio/export_events`, pins the files of every export dataset by the
    rules of ADR 0022. A spec comes and goes in the settings, so the asset reads the
    list of datasets from the export of `studio/`.
19. `silver/curated` folds the files of the export datasets with the files of the gold
    datasets. It folds the rows of one chain in the order of the log. This replaces the
    order in ADR 0028 rule 17.

## Consequences

- An edit in an export reaches the export after `studio/export_events`,
  `silver/curated`, the gold groups and the export build run.
- A coarse edit of a fine gold box keeps the fine class: ADR 0028 rule 28 applies to
  the root synset of the label.
- A new export build gives new sample ids to the boxes whose winner changed. The sync
  removes the old samples.
- The same image in a gold dataset and in an export dataset has two samples. An edit of
  each gives a curated box. The later edit in the log supersedes the earlier one.
- A target with synsets beside each other, such as `vehicle: [car.n.01, truck.n.01]`,
  cannot be shown in LightlyStudio. Name a common ancestor first.
