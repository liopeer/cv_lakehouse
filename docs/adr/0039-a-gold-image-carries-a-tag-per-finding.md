<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0039: A gold image in LightlyStudio carries a tag per finding

- Status: accepted
- Date: 2026-12-20

## Context

ADR 0036 writes the findings of a gold group to a work queue, one row per image. A
curator of `gold.<group>` works in LightlyStudio and filters images by tag. The sync
writes a dataset in batches of one shard each (ADR 0038 rule 11). `/v1/work_queue`
served one group whole, with no shard.

## Decision

1. The sync links the tag `finding/<check>` to an image of a `gold.<group>` dataset for
   each check of the image in the work queue.
2. The lake owns every tag that starts with `finding/`, as it owns `role/`. A batch
   removes a link of such a tag from an image of the batch that the queue no longer
   names. It removes no other tag.
3. A read-only dataset and an export dataset get no finding tag.
4. `/v1/work_queue` takes `shard` and `num_shards`, with the rule of ADR 0011. Each batch
   reads the queue of its own shard, in its own transaction.
5. A gold build without a queue tells no finding. The sync then keeps the finding links
   of the dataset. A gold API before the shards of the queue answers 404 or 422. The
   sync then keeps the links too, and logs a warning.
6. The sync creates a tag of a check when the queue first names the check. A tag that
   no image carries stays.
7. The sync writes the links under its own origin, so the edit log records nothing. The
   lake reads no finding tag back.

## Consequences

- A curator selects the images of one check by its tag, such as `finding/contested`.
- A link that a curator adds to or removes from a finding tag lasts until the next sync.
- A studio release with this record runs against an older gold API, without finding
  tags. Deploy the studio release first, as ADR 0038 needs. The tags come with the app
  release.
