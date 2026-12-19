<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0026: Gold is the trust merge of the sets on the same pixels

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0021 gives gold one job: merge every annotation set on the same pixels. Gold was the
union of the silver sets, on the target classes (ADR 0018, ADR 0032). COCO, LVIS and
COCO-WholeBody box the same objects on the same images. Open Images and TextOCR share
about 25k images. A consumer of the union sees one object up to three times.

ADR 0024 keys an image by the sha256 of its bytes. ADR 0023 and ADR 0031 decide the
coverage claims. ADR 0025 pins the trust of each set as `config/trust`. The box matcher
and the trust merge of one image exist as pure code.

## Decision

### The assets

1. Gold has one asset per pixel group: `gold/coco`, `gold/open_images`,
   `gold/hiertext`, `gold/wider_face` and `gold/pp4av`. A group holds the sets whose
   image source is in the group.
2. An asset reads the silver build of each set, `config/trust`, `config/classes`,
   `config/coverage_rules` and `media/image_files/<source>` of each image source. The
   build id digests the code version and the build id of each input.
3. A build writes `gold/<group>/builds/<id>/` with four files: `images.parquet`,
   `boxes.parquet`, `coverage.parquet` and `findings.parquet`. `gold/<group>/_gold.json`
   names the current build.
4. Gold does not know the target classes. A box keeps the synset of the merge. The
   exports collapse the synsets to their targets.
5. Gold holds no flagged box, as before.

### The images

6. The key of an image is the sha256 of its file, from `media/image_files`. A silver
   image without a file fails the run, with the count.
7. One set can hold the same bytes under two names. Gold takes the copy with the
   strictest role, then the lowest split and name. The finding `duplicate_file` names
   the other copy.
8. The role of an image is the strictest role of every silver copy: test, then val, then
   train. `source_roles` lists every copy with its set, split, file name and role.
9. The file of an image comes from the set that has the name of the group, else from
   the set with the lowest name. The licence is the licence of its image source.
10. The width and the height come from that silver copy. The finding `size_mismatch`
    names a copy whose size differs from the file. An EXIF orientation of 5 to 8 can
    swap the sides without a finding.

### The boxes

11. An image of one set passes through. Each box is `single`, with itself as its member.
12. An image of two or more sets goes through the merge of one image. The coverage of a
    set is its claim on the image, then its rule. A set that does not hold the image has
    no coverage there.
13. The merge picks the geometry of one silver box, and never averages. `box_id` is the
    box id of the winner. `members` lists every member with its IoU to the winner.
14. A box is `contested` when a more trusted set covers its class in full on the image
    and has no box there. A box is never dropped because another set lacks it.

### The coverage

15. `coverage` holds one row per image and class that a set claims. The row joins the
    claims of every set that holds the image: exhaustive wins over partial, and partial
    wins over absent.
16. A rule of `partial` writes no row. A class without a row is unknown or partial, so a
    missing box there means nothing.
17. A box of the class, or of an `is_a` descendant, disproves a claim of absence. The
    claim counts as partial, and the finding `absent_with_box` names the box.

### The findings

18. `findings` holds one row per finding, with a check, the image, the box and a detail:

    | Check | Meaning |
    | --- | --- |
    | `contested` | A more trusted set covers the class in full and has no box here. |
    | `class_conflict` | Two sets box one object as sibling classes. |
    | `absent_with_box` | A set claims the class absent, and gold has a box of it. |
    | `part_outside_parent` | A box of a part lies outside every box of its whole. |
    | `parent_without_part` | A box of a whole holds no box of a part that gold covers in full. |
    | `size_mismatch` | The size in silver differs from the size of the file. |
    | `duplicate_file` | One set holds the same bytes twice. |

19. A part lies inside a whole when 80 % of its area does. A `part_of` edge holds for the
    `is_a` descendants of its part and of its whole.

### The readers

20. The rows are sorted: images by `image_key`, boxes by `image_key` and `box_id`,
    coverage by `image_key` and `class_name`.
21. The shard of an image is the first 32 bits of its `image_key`, modulo `num_shards`.
    This replaces rule 1 of ADR 0011, once. Every consumer gets new shards.
22. Two eval releases are equal when the digest of their sorted rows is equal. The
    sha256 of each file stays its integrity pin. This replaces the equality of files in
    ADR 0017.
23. `gold/current` stays until the gold API, the eval releases and the LightlyStudio
    sync read the groups. Then it goes.
24. This record supersedes ADR 0018 and rules 7 to 11 of ADR 0032.

## Consequences

- A consumer sees one box per object, with the geometry of the most trusted set.
- A change of the trust rebuilds every gold group, and no silver.
- The settings sensor runs every gold group after a change of `config/trust`.
- An LVIS val image that is a COCO train image is val in gold. COCO train loses it.
- Gold grows by the classes that are no target, such as every LVIS category.
- `parent_without_part` finds a head seen from behind. The finding is a hint to check,
  not an error.
- The same bytes in two groups stay two images. `media/near_duplicates` finds them.
