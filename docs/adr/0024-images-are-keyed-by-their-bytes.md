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
6. A file whose size differs from the memo fails the run. A file of the memo that is
   gone fails the run. ADR 0022 asks for both checks.

### The images

7. `media/images` holds one row per sha256: the width and the height from the file
   header, the format, the EXIF orientation and the pHash.
8. The width and the height are as stored. The lake does not apply the EXIF
   orientation.
9. A file that Pillow cannot read keeps its sha256 and gets an error instead of the
   facts.
10. The pHash is the DCT of the 32x32 grey image. Its 64 bits compare the 8x8 lowest
    frequencies with their median. numpy computes it, so no new dependency comes.

### The vectors

11. A vector is keyed by the sha256, the crop for a crop vector, the model and the
    version.
12. The version holds the preprocessing of the server. The server reports it in the
    parameter `preprocessing` of its model config.
13. The vectors are the assets `media/image_embeddings` and `media/crop_embeddings`.
    Each has one cache per model and version, under `media/<name>/cache/`.
14. The first run copies the vectors of the silver caches, keyed again by the sha256.
    It copies only when the server reports the preprocessing that made them.
15. A run embeds a sample of the copied keys again, and fails when a vector differs.

### The near duplicates

16. `media/near_duplicates` pairs two images of two pixel groups whose pHashes differ
    by at most 6 bits.
17. The search is exact, by multi-index hashing. No approximate index is used.
18. A pair holds the cosine of the two image vectors when both exist, and null
    otherwise.

### The pixel groups

19. A pixel group is the annotation sets on the same pixels: `coco` holds COCO, LVIS
    and COCO-WholeBody, and `open_images` holds Open Images and TextOCR. HierText,
    WIDER FACE and PP4AV are groups of one.
20. Gold builds one table set per pixel group, on the sha256.

### Gold

21. A silver width and height that differ from the media facts give the gold finding
    `size_mismatch`. The detail names the EXIF orientation.

## Consequences

- LVIS and COCO-WholeBody embed no image of their own. TextOCR adds no vector for an
  Open Images file.
- A changed byte gives a new key, so a vector never serves other pixels.
- The first run of `media/image_files` reads every image once. Later runs read only
  new files.
- Until gold reads `media`, the silver embeddings and the gold API stay as they are.
  The milestone that switches gold deletes them.
- A server with another preprocessing gives other vectors under another version. The
  CUDA and the ROCm images have their own versions.
- This record supersedes ADR 0013, and rules 6 to 8 of ADR 0015.
