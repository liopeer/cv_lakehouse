<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# Architecture decision records

An ADR records one decision about the architecture, and the reason for it.

- Write an ADR when a decision changes how packages, layers or deployments fit together.
- Number the records in order. Do not reuse a number.
- Do not edit a record after it is accepted. To change a decision, write a new record
  that supersedes it, and set the status of the old record to `superseded by NNNN`.
- Follow the prose rules of `AGENTS.md`.

0008 to 0010 record rules that existed before the first ADR.

## Template

```markdown
# ADR NNNN: Title

- Status: proposed | accepted | superseded by NNNN
- Date: YYYY-MM-DD

## Context

## Decision

## Consequences
```

## Records

| Number | Title |
| --- | --- |
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions |
| [0002](0002-one-uv-workspace.md) | One uv workspace, and triton outside it |
| [0003](0003-a-core-package-and-one-package-per-domain.md) | A core package, and one package per domain |
| [0004](0004-the-contract-of-a-domain.md) | The contract of a domain lives in `contract/` |
| [0005](0005-one-code-location-per-domain.md) | One Dagster code location per domain |
| [0006](0006-a-lake-root-per-domain.md) | A lake root per domain |
| [0007](0007-browse-in-studio.md) | Browse the lake in studio, not in a local script |
| [0008](0008-bronze-keeps-the-published-bytes.md) | Bronze keeps the bytes as the publisher distributes them |
| [0009](0009-corrections-are-bronze-snapshots.md) | Corrections are bronze snapshots |
| [0010](0010-eval-splits-are-numbered-releases.md) | Eval splits are frozen as numbered releases |
| [0011](0011-gold-serves-stable-shards.md) | The gold API serves stable shards of the images |
| [0012](0012-heavy-io-on-a-local-disk-takes-a-lease.md) | Heavy I/O on a local disk takes a lease |
| [0013](0013-silver-vectors-are-sorted-and-kept.md) | Silver vectors are sorted by their id, and kept across runs |
| [0014](0014-curator-edits-are-bronze-events.md) | Curator edits are bronze events |
| [0015](0015-every-asset-is-a-pure-function.md) | Every asset is a pure function of its inputs |
| [0016](0016-a-run-is-a-kubernetes-job.md) | A run on Kubernetes is a Kubernetes job |
| [0017](0017-an-equal-eval-release-is-skipped.md) | An eval release with the files of the last one is skipped |
| [0018](0018-gold-holds-the-target-classes.md) | Gold holds only the target classes |
| [0019](0019-classes-are-reference-tables.md) | The classes are reference tables |
| [0020](0020-classes-are-wordnet-synsets.md) | The classes are WordNet synsets |
| [0021](0021-the-layers-hold-annotations.md) | The layers hold annotations, and config and media sit beside them |
| [0022](0022-an-outside-input-is-pinned-where-it-enters.md) | An input from outside the DAG is pinned where it enters |
| [0023](0023-coverage-says-what-a-missing-box-means.md) | Coverage says what a missing box means |
| [0024](0024-images-are-keyed-by-their-bytes.md) | Images are keyed by their bytes |
| [0025](0025-settings-live-in-the-deployment-repo.md) | The settings live in the deployment repository |
| [0026](0026-gold-is-the-trust-merge.md) | Gold is the trust merge of the sets on the same pixels |
| [0027](0027-export-specs-and-releases.md) | Export specs collapse gold to target classes, sample disjoint splits, and release COCO JSON |
| [0028](0028-curator-edits-and-reviews-are-an-annotation-set.md) | Curator edits and reviews are an annotation set |
| [0029](0029-an-export-is-edited-through-the-curated-set.md) | An export is edited through the curated set |
| [0030](0030-uplift-needs-embedding-agreement.md) | An uplift needs the agreement of the crop and class embeddings |
| [0031](0031-coverage-rules-and-publisher-claims.md) | Coverage rules name the classes of a set, and silver writes the claims of the publisher as published |
| [0032](0032-silver-writes-synsets.md) | Silver writes synsets, and gold collapses them to the target synsets by is_a until the merge |
| [0033](0033-is-a-and-part-of-form-no-cycle-together.md) | The is_a and part_of edges form no cycle together |
| [0034](0034-gold-merges-the-curated-set.md) | Gold merges the curated set into every group |
| [0035](0035-lightlystudio-shows-silver-read-only.md) | LightlyStudio shows silver read-only through the gold API |
| [0036](0036-gold-orders-its-findings-in-a-work-queue.md) | Gold orders its findings in a work queue |
| [0037](0037-silver-takes-image-sizes-from-media.md) | Silver takes the image sizes from media |
| [0038](0038-lightlystudio-mirrors-each-layer.md) | Each LightlyStudio dataset mirrors its layer, and only an export takes a review |
| [0039](0039-a-gold-image-carries-a-tag-per-finding.md) | A gold image in LightlyStudio carries a tag per finding |
