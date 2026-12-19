<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0034: Gold merges the curated set into every group

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0028 makes the edits and the reviews of the curators one annotation set,
`silver/curated`. Rules 26 to 28 say how gold treats a curated box, a superseded box and
a confirmation. Some details stay open:

- A tombstone supersedes boxes and holds no box. Rule 26 gives a superseded box a vote,
  but a tombstone has no class to refine.
- A gold image of one set passes through in SQL (ADR 0026 rule 11). A curated box on
  such an image never meets the box that it supersedes.
- Rule 27 adds the member `curated` to a confirmed box, and says nothing of its IoU.
- Rule 29 names the dataset of a group by the group. The sync of LightlyStudio names it
  `gold.<group>`, as the datasets from before the groups hold the bare names.
- The silver of a publisher still writes `origin`, `is_class_corrected` and
  `is_geometry_corrected`, and silver manifests hold `last_event`.

## Decision

1. Each gold group reads the build of `silver/curated` that Dagster recorded. It joins
   the curated rows on the image keys of the group. The build id of gold digests it.
   If `silver/curated` has no build, gold merges no curated row, and its build id
   records `none`.
2. An image with any curated row goes through the merge of one image, also when one set
   holds it.
3. A box that a tombstone supersedes leaves the merge with no vote.
4. The member `curated` of a confirmed box has the box id and the IoU of the confirmed
   member. A confirmed box is never contested.
5. A confirmation of a box that gold holds on no member of the image gives the finding
   `review_box_missing`. A confirmation of a deleted box gives none.
6. A curated box has the licence `curated`, with commercial use. The licence of the
   image and of the class donor still apply (ADR 0026).
7. `_gold.json` holds `last_event`, the last event of the group that `silver/curated`
   folded. The input `curated` holds it too. Silver inputs hold none.
8. The asset `studio/<group>_events` fetches the events of the LightlyStudio dataset
   `gold.<group>`. The export names the events of every shard of a group by that name.
   This replaces the name in ADR 0028 rule 29.
9. Silver keeps its three columns of origin. A change would rebuild every set. Gold
   copies `origin`, `source` or `curated`, and drops the two flags.
10. `SilverManifest` loses `last_event`. A manifest that holds it still reads.

## Consequences

- An edit or a review reaches gold after `studio/<group>_events`, `silver/curated` and
  the gold group run.
- A new event file of one group gives a new build of `silver/curated`, and every gold
  group builds again.
- The events of the datasets from before the groups stay in LightlyStudio. No asset
  fetches them.
- A reader of the gold boxes loses `is_class_corrected` and `is_geometry_corrected`.
