<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0027: Export specs and releases

- Status: accepted
- Date: 2026-12-19

## Context

Gold merges every annotation set on the same pixels, and it knows no target classes. A
training run needs a fixed set of images, a small set of classes, and the meaning of
each missing box. ADR 0021 gives that job to the layer `exports`. ADR 0023 says what a
missing box means. ADR 0025 puts the export specs in the deployment repository.

lightly-train reads COCO JSON. It joins its image directory and `file_name` with
`pathlib`, and checks that the file exists. A `s3://` URI breaks that join.

## Decision

### The spec

1. One YAML file per export holds the spec. `ExportSpec` in `contract/export_specs.py`
   validates it, and rejects an unknown key. With `studio: true`, LightlyStudio shows
   the export as an editable dataset.
2. `classes` maps each target name to synsets. A target takes the `is_a` subtree of each
   of its synsets. A synset is in one target only.
3. The category id of a target is its position in the sorted target names, from 1. The
   canonical content sorts the keys, so the YAML key order cannot set an id.
4. `filters` holds `commercial_use` and `min_box_side_px`. The filters apply to every
   split.
5. `splits` holds `test`, `val` and `train`, each optional. Each split has a coverage
   policy and at least one source.
6. A source names a pixel group, a count or `all`, a selection and the merged gold roles
   that it takes. Without `roles`, a source takes every role. `with_classes` takes an
   image with a box of a target. `random` takes any image that the policy keeps.

### The collapse

7. Each gold class maps to the target of its nearest selected synset, itself included.
8. A class that is a strict `is_a` ancestor of a selected synset is too coarse. Its box
   leaves the export, and the manifest counts it.
9. Every other class is out of scope. Its box leaves the export.
10. The export reruns the matcher of gold on one image, with the same target only. A
    gold box takes part under the set of its winner.
11. A cluster takes the geometry and the box id of its most trusted gold box. Its
    members are the members of every gold box in it.
12. A cluster is contested only when every gold box in it is contested.
13. The export creates no geometry. Every export box is a gold box.

### The coverage of a target

14. A gold claim on a selected synset gives the status of that synset.
15. Without one, an `absent` claim on an `is_a` ancestor makes the synset absent. An
    `exhaustive` or `partial` claim on an ancestor makes it partial.
16. Without either, the claims on descendants inside the target lift to the synset.
    All absent gives absent. Only exhaustive and absent give exhaustive. Else partial.
17. The manifest counts every lifted claim. Open Images claims `human_head.n.01`, and
    the target `head` takes `head.n.01`, so the head coverage is lifted.
18. A target with several synsets is absent when all are absent. It is exhaustive when
    all are exhaustive or absent. It is unknown when no synset has a claim. Else it is
    partial.
19. Gold coverage does not change. Only the export lifts.

### The coverage policies

20. The policy of a split decides each image and fills the LVIS fields
    `neg_category_ids` and `not_exhaustive_category_ids`:

| Status of the target | Box | strict | mask | lenient |
| --- | --- | --- | --- | --- |
| exhaustive | yes | neither | neither | neither |
| exhaustive | no | neg | neg | neg |
| absent | no | neg | neg | neg |
| absent | yes | image left out | not exhaustive | neither |
| partial | yes | image left out | not exhaustive | neither |
| partial | no | image left out | neither | neg |
| unknown | yes | image left out | not exhaustive | neither |
| unknown | no | image left out | neither | neg |

21. `strict` drops the contested boxes before the table. `mask` and `lenient` keep them.
22. With `commercial_use`, an image without commercial use is left out. A box without
    commercial use leaves the image, and its target becomes partial there. In `lenient`,
    that target goes to `not_exhaustive_category_ids` when it has no box left.
23. A box with a side under `min_box_side_px` leaves after the collapse. Its target
    becomes partial there, as for a box without commercial use. In `lenient`, that
    target goes to `not_exhaustive_category_ids` when it has no box left.

### The sampling

24. The rank of an image is `sha256(f"{seed}\0{image_key}")` as a hex string.
25. The splits fill in the order test, val, train. Each source walks the images of its
    group by rank. It skips an image that a split took, a role that it does not take,
    and an image that the policy or the selection leaves out.
26. A source stops at its count. Fewer eligible images fail the run, and the error names
    the split, the group, the count and the eligible images.
27. An image key in two groups goes to the first source that reaches it.
28. A final check on the image keys always runs, and fails on any image in two splits.
29. A public eval image can go to `train`. The export keeps `source_roles`, and the
    manifest counts these images.

### The files

30. Each split is one COCO JSON file with the LVIS fields on each image.
31. `file_name` is the path of the image relative to the lake root, such as
    `bronze/open_images/train/abc.jpg`. `coco_url` holds the full URI, and `info.lake_root`
    holds the root. The export copies no image bytes.
32. A fetch command downloads the images of a release to `images/<file_name>`. Then the
    image directory of lightly-train is that `images/` directory.

### The versions

33. The build id is a digest of the code version, the spec, the trust, the classes and
    the gold builds, as ADR 0015 says.
34. The content fingerprint is the digest of the sorted rows. It leaves out the build id
    and the code version.
35. A release copies the files of one build to `exports/<spec>/releases/rNNNN/`, with a
    manifest that pins each file and a diff against the last release.
36. A release with the fingerprint of the last release is skipped, as ADR 0017 does for
    the eval releases.

## Consequences

- A coarse box, such as an LVIS `organism.n.01`, never teaches a head or a person.
- A lifted head claim says more than Open Images verified. The manifest counts it, so a
  reader sees how many images it holds.
- `lenient` teaches a missing box as background. It suits a large train split only.
- A dropped box never teaches background. `strict` leaves out an image with a small box,
  so a large `min_box_side_px` shrinks the eval splits.
- A new spec, a new seed or a new count changes the build. The same inputs give the
  same files.
- A training machine needs the fetch command, or a mount of the lake at the same
  relative paths.
