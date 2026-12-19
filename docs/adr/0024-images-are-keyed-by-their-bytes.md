<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0024: Images are keyed by their bytes

- Status: accepted
- Date: 2026-12-19

## Context

An image has an id per annotation set: an md5 of the set, the split and the file name.
The merge in gold needs one key for the same pixels across sets.

- LVIS and COCO-WholeBody label the files of COCO.
- TextOCR ships the files of Open Images under the same names, in its own zips.
- The same photo can sit in two publishers under two names.

The vectors sit in `silver/<set>_embeddings` and are keyed by the ids of one set (ADR
0013). LVIS embeds every COCO image a second time. ADR 0021 moves the facts about the
pixels to the group `media`.

## Decision

### The key

1. The key of an image is the sha256 of its file bytes, in lower case hex.
2. Two files with the same bytes are one image, whatever their source or name.

### The image files

3. Each image source is one asset `media/image_files/<source>`. An image source is a
   bronze source that holds image files.
4. A row names the image source, the file name relative to the bronze copy, the size
   and the sha256.
5. A memo per pinned bronze file holds the rows of its files. A run reads only a file
   that the memo lacks.
6. Every run lists the files again. A file whose size differs from the memo fails the
   run. A file of the memo that is gone fails the run.
7. A complete memo holds every file of its pinned file. A new file then fails the run.
   ADR 0022 asks for these checks.

### The images

8. `media/images` holds one row per sha256: the width and the height from the file
   header, the format, the EXIF orientation and the pHash.
9. The width and the height are as stored. The lake does not apply the EXIF
   orientation.
10. A file that Pillow cannot read keeps its sha256 and gets an error. It keeps only
    the facts that Pillow read before the error.
11. The pHash is the DCT of the 32x32 grey image. Its 64 bits compare the 8x8 lowest
    frequencies with their median. numpy computes it, so the lake needs no new
    dependency.

### The vectors

12. A vector is keyed by the sha256, the crop for a crop vector, the model and the
    version.
13. The version holds the preprocessing of the server. The server reports it in the
    parameter `preprocessing` of its model config. A server without it fails the run.
14. The vectors are the assets `media/image_embeddings` and `media/crop_embeddings`.
    Each fails when no Triton server is set.
15. `media/image_embeddings` holds a vector per image of `media/images` without an
    error. `media/crop_embeddings` holds a vector per crop of a silver box.
16. Each asset has one cache per model and version, under `media/<name>/cache/`. The
    cache holds one vector per key, and never shrinks.
17. A run embeds only a key that the cache lacks, and writes the new vectors to closed
    parts. A run that stops keeps them.
18. A vector file is sorted by its key, in row groups of 1024 vectors.
19. A run copies a missing vector from the silver caches, keyed again by the sha256.
    It copies only when the server reports the preprocessing that made them.
20. Before a copy, a run embeds the 256 copies with the lowest keys again. A cosine
    under 0.999 fails the run.

### The near duplicates

21. `media/near_duplicates` pairs two images of two pixel groups whose pHashes differ
    by at most 6 bits.
22. The search is exact, by multi-index hashing. It uses no approximate index.
23. A pHash with fewer than 8 or more than 56 bits set pairs with nothing. Such a hash
    describes an image with almost no structure.
24. The same bytes in two pixel groups pair with themselves.
25. A pair holds the cosine of the two image vectors when both exist, and null
    otherwise.

### The pixel groups

26. A pixel group is the annotation sets on the same pixels: `coco` holds COCO, LVIS
    and COCO-WholeBody, and `open_images` holds Open Images and TextOCR. HierText,
    WIDER FACE and PP4AV are groups of one.
27. The image source of a set decides its pixel group.
28. Gold builds one table set per pixel group, on the sha256.

### Gold

29. A silver width and height that differ from the media facts give the gold finding
    `size_mismatch`. The detail names the EXIF orientation.

## Consequences

- LVIS and COCO-WholeBody embed no image of their own. TextOCR adds no vector for an
  Open Images file.
- A changed byte gives a new key, so a vector never serves other pixels.
- The first run of `media/image_files` reads every image once. Later runs read only
  new files.
- The copy from the silver caches is a memo. It reads outside the lineage, and the
  sample check guards it.
- Until gold reads `media`, the silver embeddings and the gold API stay as they are.
  The change that switches gold to `media` deletes them.
- A server with another preprocessing gives other vectors under another version. The
  CUDA and the ROCm images have their own versions.
- This record supersedes ADR 0013, rules 6 and 7 of ADR 0015, and rule 10 of ADR 0021.
  Rule 8 of ADR 0015 stays: the gold API serves a crop vector only for the crop of
  the gold box.
