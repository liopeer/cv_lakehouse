<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0022: An input from outside the DAG is pinned where it enters

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0008 says that bronze keeps the bytes as the publisher distributes them. In
practice, bronze often links a copy that stays where it is, through `source_dir`. Bronze
then holds a manifest with the path, the sizes and the checksums, not the bytes.

The rule that matters is the pin, not the copy. A pure asset (ADR 0015) needs inputs
that do not change. Other inputs from outside the DAG need the same rule: the WordNet
download, the event files of LightlyStudio, and later the settings of the deployment.
ADR 0021 places them outside bronze.

## Decision

### The pin

1. An input from outside the DAG enters through one asset. The asset lists the files,
   verifies the size and the checksum of each file, and pins them in a manifest.
2. The asset reports the digest of its manifest as its data version.
3. A pinned file never changes. A listing that disagrees with a pin fails the run.
4. The asset downloads the files or links a copy. A linked copy holds every published
   part, or the link fails.
5. A downstream asset reads the files only through the manifest of the build that
   Dagster recorded.
6. These rules apply in every group: bronze, `config` and the curator events.

### Bronze

7. Bronze pins the published files of a publisher. It may hold them or link them.
8. Bronze keeps the content rules of ADR 0008:
   - Pin every file that the publisher publishes. Skip nothing.
   - Do not rewrite, filter, re-encode or rename a file.
   - Keep each file at its published name. Unpack each archive beside itself, and keep
     the archive.
   - Put every decision about the content in silver.

## Consequences

- A linked copy that changes is found at the next verification, not before. The sha256
  of each image, in a later record about `media`, adds a check per image.
- The corrections asset can leave bronze and keep its rules. ADR 0014 keeps its event
  rules until a later record moves the events.
- `config/wordnet` keeps the rules of bronze, as ADR 0020 asked.
- This record supersedes ADR 0008. It restates the rules of ADR 0008 as the rules of a
  pin.
