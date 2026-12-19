<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0036: Gold orders its findings in a work queue

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0026 rule 18 writes one row per finding. A group such as `gold/open_images` holds
many findings on many images. A curator reviews an image, not a finding. A curator also
needs the class to box, and the detail of a finding is free text.

## Decision

1. A gold build writes a fifth file, `work_queue.parquet`. This adds to rule 3 of
   ADR 0026.
2. The queue holds one row per image with at least one finding. An image without a
   finding has no row.
3. A row holds the role, the image path, the distinct checks, the number of findings,
   the box ids that the findings name, and `wanted_classes`.
4. `wanted_classes` is the part class for `parent_without_part`, the classes of the
   parent boxes for `part_outside_parent`, and the box class for `contested`. For
   `review_box_missing`, it is the classes that the curator reviewed on the image,
   as gold holds no class for the missing box. Any other check adds no class.
5. `priority` is the place of the image in the queue, from 1. Test comes before val,
   and val before train. Within a role, more findings come first, then the lower
   `image_key`.
6. The gold build computes the queue in DuckDB from its own images and findings. The
   queue is part of the build, so it is a pure function of the same inputs.
7. The findings table keeps its schema. The wanted classes exist only in the build and
   in the queue.
8. An eval release copies no queue.
9. The gold API serves the queue of one group at `/v1/work_queue`, paged by `priority`.

## Consequences

- A curator, or the LightlyStudio sync, reads the images in the order to review them.
- A new finding on another image changes the `priority` of later images. A consumer
  pages within one build.
- A build from before this record has no queue. The API answers 409 for it until the
  group is built again.
