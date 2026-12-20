<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0038: Each LightlyStudio dataset mirrors its layer, and only an export takes a review

- Status: accepted
- Date: 2026-12-20

## Context

ADR 0028 rule 30 shows the classes of `config/studio` in a gold dataset, and maps each
gold box to the nearest of them. ADR 0025 enters `studio.yaml` as `config/studio`.

- A curator of a gold dataset sees a few coarse classes, not what gold holds. A box of
  any other class is not in the dataset, so a curator cannot fix it.
- A review in a gold dataset claims `exhaustive` for the classes of `config/studio`. A
  change of `studio.yaml` changes what a later review claims. An export has fixed
  target classes, so a review there claims a clear thing.
- ADR 0029 rule 16 makes an export review state the root synset of each target. ADR 0027
  rule 15 makes an `exhaustive` claim on an ancestor `partial` for a finer synset. A
  target with two synsets then gets `partial` from a review.
- The sync splits a gold group of more than 500000 images into shards. Gold of Open
  Images holds 1.9M images and 15.3M boxes. The sync wrote each Studio dataset in one
  transaction. The database is Postgres on a spinning disk.

## Decision

1. Each LightlyStudio dataset mirrors its layer. `gold.<group>` shows every class that
   gold holds for the group. The label of a box is its synset.
2. The sync reads the classes of a group from `/v1/classes?group=<group>`. It maps no
   box to another class.
3. The asset `config/studio`, the settings file `studio.yaml` and `/v1/studio_classes`
   go away. The settings directory holds `trust.yaml` only.
4. A gold dataset has no review tag. The sync deletes the tag `lakehouse/reviewed` of a
   gold dataset, with its links, and logs no review for it.
5. An edit in a gold dataset still reaches gold: a move, a relabel, a deletion and a
   drawn box (ADR 0028 rules 10 to 12).
6. Only a dataset `<spec>_EXPORT` takes a review. A review claims `exhaustive` of
   `curated` for every synset of every target of the spec, on that image. This replaces
   the classes in ADR 0029 rule 16.
7. `/v1/exports/<spec>/classes` serves every synset of each target as `synsets`.
8. `silver/curated` leaves out a review event of a dataset `gold.*`, and counts it. A
   pinned event file never changes, so its old reviews stay in it. A box event of a
   gold dataset still counts.
9. A gold group is one LightlyStudio dataset, whatever its size. A stored plan of shards
   that hold no image gives way to one dataset. A stored plan of shards that hold
   images stays, so no image moves.
10. A read-only dataset and an export dataset keep the cap and the shards of ADR 0029
    rule 1 and ADR 0035 rule 7.
11. The sync writes a dataset in batches of images, one transaction each. A batch is
    shard `k + N * j` of `N * M` for shard `k` of `N`, so it holds every box of its
    images. `CV_LAKEHOUSE_STUDIO_IMAGES_PER_BATCH` sets the batch size.
12. A batch removes only the boxes and the images of its own shard. The vectors of a
    batch load in a transaction of their own.

## Rejected for now

- Dagster partitions of gold, by a bucket of `sha256(image_key)` that matches the
  shards of the sync. A rebuild of a group then rewrites one bucket. Gold builds in
  minutes today, so the partitions add work and no gain yet.
- One Studio dataset per shard of a gold group. A curator then searches one group in
  several datasets, and an image lands in a dataset by its hash.

## Consequences

- A gold dataset of Coco shows more than 1000 labels, as LVIS has about 1200 classes.
  A curator can fix a box of any class.
- The labels of `config/studio` that gold does not hold stay as rows of LightlyStudio
  without a box. Delete them by hand.
- A review in a gold dataset before this record gives no coverage after the next build of
  `silver/curated`.
- A sync of Open Images takes about 40 batches. A sync that fails in a batch keeps the
  batches before it, and the next run starts again.
- A view between two batches shows a part of the new gold.
- This record supersedes ADR 0025 rules 2 and 4 for `studio.yaml` and `config/studio`,
  ADR 0028 rule 30, ADR 0028 rules 14 and 23 for gold datasets, and ADR 0029 rule 16
  for the classes of a review.
