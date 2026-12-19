<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0021: The layers hold annotations, and config and media sit beside them

- Status: accepted. Rule 10 is superseded by 0024.
- Date: 2026-12-19

## Context

The lake grew layers for things that are not annotations.

- The class vocabulary is the layer `reference` (ADR 0019).
- The vectors are the asset `silver/<dataset>_embeddings`, but they are a cache of a pure
  function (ADR 0015).
- The curator events are in bronze, but no publisher distributes them (ADR 0014).

The merge of several annotation sets on the same pixels needs a clear meaning for each
layer. A reader has to know in which step a box is normalised, merged or sampled.

## Decision

### The layers

1. The layers hold annotations, and only annotations.

   | Layer | Content |
   | --- | --- |
   | `bronze/<source>` | The raw annotations of a publisher, pinned. |
   | `silver/<set>` | One annotation set, normalised: synsets, pixel XYWH, flags, coverage. |
   | `gold/<group>` | The merge of every set on the same pixels. |
   | `exports/<spec>` | The sampled export of a spec, with the target classes. |

2. A silver asset reads one annotation set. It never reads another set, and it never
   merges.
3. Gold merges across sets. Gold does not know the target classes.
4. An export collapses the classes to its targets and samples. It creates no geometry.

### The neighbours

5. The group `config` holds the inputs that steer the layers: the classes, the coverage
   rules, the trust and the export specs.
6. The group `media` holds the facts about the pixels and the caches: the image files,
   the image hashes, the vectors and the near duplicates.
7. A group is a Dagster group and a path prefix under the lake root, as a layer is.
8. `Layer` in core holds `BRONZE`, `SILVER`, `GOLD`, `EXPORTS`, `CONFIG` and `MEDIA`.
   `REFERENCE` goes away.

### The renames

9. `reference/wordnet` becomes `config/wordnet`. `reference/classes` becomes
   `config/classes`.
10. `silver/<dataset>_embeddings` stays until a later record moves the vectors to
    `media`.

## Consequences

- The asset keys and the paths of the class tables change. The first run builds them
  again under `config/`. No later build reads `reference/`.
- A reader finds a step by its layer: normalise in silver, merge in gold, sample in
  exports.
- An input from outside the DAG can sit in any group. ADR 0022 gives the rules for it.
- This record supersedes the layer names of ADR 0019 (rules 7 and 9) and of ADR 0020
  (rules 8 and 9). The other rules of both records stay.
