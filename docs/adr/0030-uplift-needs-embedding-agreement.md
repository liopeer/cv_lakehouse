<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0030: An uplift needs the agreement of the crop and class embeddings

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0026 merges the sets of a pixel group. A merged box takes the most specific class of
the members that agree with the winner at the uplift IoU. Only the IoU decides that
uplift. A loose LVIS box of a fine class can match a COCO person by chance, and the
person then takes the fine class.

`media/crop_embeddings` holds a MobileCLIP vector per crop of a silver box (ADR 0024).
`config/class_embeddings` holds a MobileCLIP text vector per class and prompt template.
Both live in one space, so a cosine compares a crop with a class.

## Decision

### The check

1. The vector of a class is the L2-normalised mean of the vectors of its prompts.
2. The crop vector of a box is the vector of the crop of the winner. The crop rounds the
   box to whole pixels as the crop writer does.
3. The candidates of an uplift are the member classes below the class of the winner on
   the `is_a` chain, most specific first.
4. A candidate f passes when cos(v, f) is at least cos(v, c) less the margin. v is the
   crop vector, and c is the class of the winner.
5. The first candidate that passes gives the class. When no candidate passes, the box
   keeps the class of the winner.
6. Each candidate that fails writes the finding `uplift_rejected_by_embedding`. The
   detail names both classes, both cosines and the margin.
7. A curated winner needs no check. A curator saw the box.

### A missing vector

8. A missing crop vector or class vector skips the check, and the uplift happens.
9. The run counts every uplift by its outcome: accepted, rejected, skipped for a missing
   crop vector, skipped for a missing class vector, or unchecked.
10. The check compares only vectors of the same model. The crop and text versions can
    differ.

### The settings and the inputs

11. `config/trust` holds `embedding_check`, default true, and `embedding_uplift_margin`,
    default 0.03.
12. Gold reads `config/class_embeddings` and `media/crop_embeddings` when they have a
    build. The build id of each, or `none`, enters the build id of gold. This extends
    rule 2 of ADR 0026.
13. Without a build of `config/class_embeddings`, every uplift is unchecked. Gold never
    waits for the Triton server, so the exports stay off the embedding path.
14. The gold metadata holds the state of the check, the count of each outcome and the
    quantiles of cos(v, f) less cos(v, c) over every compared candidate.

## Consequences

- A new build of either embedding asset rebuilds every gold group.
- The new defaults change the canonical content of `config/trust`, so every gold group
  rebuilds once.
- MobileCLIP cosines between a crop and a class are close, about 0.2 to 0.3. The margin
  needs tuning on the quantiles of the gold metadata.
- The query of the shared images loads a crop vector only for a box with a finer class
  of another set on its image.
- A crop vector of a silver build that gold does not read can be missing. That uplift
  happens unchecked, and the count shows it.
