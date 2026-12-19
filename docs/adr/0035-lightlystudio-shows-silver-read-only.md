<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0035: LightlyStudio shows silver read-only through the gold API

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0028 rules 32 to 35 show each silver set in LightlyStudio as a read-only dataset.
The sync of `studio/` reads only the HTTP API of the lakehouse, so the API needs to
serve silver. Silver keys an image by its set, its split and its file name. Gold keys
it by the sha256 of its bytes (ADR 0024).

Rule 35 names the sample id of a read-only box by its box id. The sample id of a gold
sample digests the group and the key (`gold/<group>/<key>`), and the id of a read-only
image needs a key too.

## Decision

1. The API serves the current build of a silver set under `/v1/silver/<set>/`: the
   images, their count, the boxes and the classes. `/v1/meta` and `/v1/silver` list
   each set that has a silver build and a build of its image files.
2. A silver image carries its image key from the current `media/image_files` of its
   image source. A silver image without a file there is left out.
3. One set can hold the same bytes twice. The view keeps the copy of the strictest
   role, then the lowest split and file name, as gold does (ADR 0026 rule 7). The boxes
   of the other copy are left out.
4. A silver box has no members. The view serves `members` empty, so a reader of gold
   reads a view in the same schema.
5. The API joins a silver build with its image files once, into a local directory, and
   pages from that file. The directory is a cache and holds no pin. A new view of a
   set deletes the view of its older build.
6. The sample id of a read-only image is the md5 of `READONLY/<set>/<image key>`, and
   of a read-only box the md5 of `READONLY/<set>/<box id>`, each written as a UUID. This
   replaces the key in ADR 0028 rule 35.
7. A read-only dataset is `<set>_READONLY`. Over the cap of one dataset, its shards are
   `<set>_READONLY.<k>-of-<N>`, by the shard of the image key.
8. A read-only dataset shows every box of its set, under the classes of its set. It
   gets no vector.

## Consequences

- The first request of a silver build after a new build takes the time of one join.
  Open Images has about 2M images.
- The view of Open Images takes about 2.5 GB of local disk, mostly its boxes.
- A silver set shows its own class list. LVIS shows about 1200 classes.
- The same image in a read-only dataset and in a gold dataset has two samples.
