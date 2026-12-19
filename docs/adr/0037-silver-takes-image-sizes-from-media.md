<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0037: Silver takes the image sizes from media

- Status: accepted
- Date: 2026-12-19

## Context

Open Images, WIDER FACE and PP4AV publish no image size. Their boxes are normalised to
the image, or need the size for a check. So silver read the header of each image file.

Open Images has about 1.9M files on a spinning disk. Silver read about 120 headers per
second, so a run took about 4 hours.

`media/image_files/<source>` reads every file of the same bronze copy already (ADR 0024).
Its build holds the width and the height of each file, as stored.

## Decision

1. A source whose labels need the size from the file inherits `ImageSizeSource`.
2. `silver/<set>` of such a source depends on `media/image_files/<source>`.
3. Silver reads the media build that Dagster recorded. Its build id enters the silver
   build id, and the silver manifest names it.
4. Silver reads no image file of such a source. Without a media build, the run fails.
5. A file that the media build lacks is missing, and silver leaves it out, as before.
6. A file that Pillow cannot read has no size. Silver leaves it out and counts it.
7. The silver manifest records both counts. A check warns when a count is above 0.

## Consequences

- A silver run of Open Images reads one Parquet file instead of 1.9M headers.
- Materialize `media/image_files/<source>` before `silver/<set>`.
- The gold finding `size_mismatch` of ADR 0024 rule 29 never fires for these sets.
- A source reader keeps the file path for a test or a lake without media.
