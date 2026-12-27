<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# cv_lakehouse

[![build](https://github.com/liopeer/cv_lakehouse/actions/workflows/build.yml/badge.svg)](https://github.com/liopeer/cv_lakehouse/actions/workflows/build.yml)
[![release](https://github.com/liopeer/cv_lakehouse/actions/workflows/release.yml/badge.svg)](https://github.com/liopeer/cv_lakehouse/actions/workflows/release.yml)

A medallion lakehouse on Dagster. Computer vision is its first domain, and each domain
is one package with its own code location. See [docs/adr](docs/adr/README.md) for the
decisions behind the layout.

The first pipeline covers PII redaction: detecting human faces and vehicle licence
plates, so that they can be blurred.

## The plan

The plan for the next milestones is an interactive page:
[Lakehouse Merge Roadmap](https://claude.ai/artifact/GWDRokvQsdT6TBSFxBXHwV). It covers
the synsets in silver, the merge in gold, coverage, export specs and the LightlyStudio
loop. The page is private. Ask the owner for access.

ADRs 0021 to 0023 are accepted, and the code follows them one milestone at a time. Until
then, the sections below describe the code as it is. A note marks each section that the
plan changes.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Then run:

```bash
make sync
```

## Development

```bash
make dev     # start the Dagster UI on http://localhost:3000
make check   # format, lint, typecheck, test, validate definitions
make api     # serve gold on http://localhost:8000
make help    # list every target
```

## Releases and images

The app, the Triton server and the LightlyStudio images release independently. For each
one, release-please keeps a release PR open. Merging that PR tags the release and pushes the image. Any other merge
publishes nothing.

| Component | Tag | Image |
| --- | --- | --- |
| app | `vX.Y.Z` | `ghcr.io/liopeer/cv_lakehouse` |
| triton | `triton-vX.Y.Z` | `ghcr.io/liopeer/cv_lakehouse-triton` |
| studio | `studio-vX.Y.Z` | `ghcr.io/liopeer/cv_lakehouse-studio` and `-studio-sync` |

Each image is tagged `X.Y.Z`, `X.Y` and `X`. Pin `X.Y.Z`, because the other two move. The
app image is a Dagster code location on port 4000. The same image serves the
[gold API](#the-gold-api) on port 8000 when it starts with the uvicorn command.

No image holds model weights. The Triton image downloads the checkpoint and builds its
engines on the first start. See [triton/README.md](triton/README.md).

## The medallion model

| Layer | What it is | How it materializes |
| --- | --- | --- |
| bronze | the raw dataset, complete, as published, pinned | download it, or link a complete copy |
| silver | one annotation set, normalised | three Parquet files per split, on WordNet synsets |
| gold | the sets on the same pixels, merged by trust | four Parquet files per pixel group, keyed by the sha256 of each image |
| exports | gold sampled for an export spec, on its target classes | one COCO JSON file per split |

Bronze pins every file that a dataset publishes, in the layout of a manual download. It
downloads the files or links a complete copy, and verifies each file against its size
and checksum. See [Bronze](#bronze) below. Silver keeps
every box on the synset of its category. A consumer picks the classes it wants, so a new
class costs a silver rebuild, not a download. A silver rebuild reads no network.

Gold merges the sets of each pixel group. See [Gold](#gold) below. Silver never reads
another set. See [ADR 0021](docs/adr/0021-the-layers-hold-annotations.md).

The groups `config` and `media` sit beside the layers. `config` holds the classes, the
coverage rules, the trust and the export specs. `media` holds the image hashes and the
vectors. The plan moves the last vectors out of silver. See [Embeddings](#embeddings).

### Why silver is Parquet

labelformat's COCO writer emits `image_id`, `category_id` and `bbox` per annotation, and
its reader drops anything else, so not even COCO's own `area` or `iscrowd` survives a
round trip. That cost us real signal: WIDER FACE grades every face on five axes and flags
the ones its annotators rejected, and Open Images marks a crowd box and a depiction.

Silver now writes one row per image and one row per box, so a box carries its grades, its
flags and the class name its source used. The layer is queryable with no code of ours:

```bash
build=$(jq -r .build_id "$CV_LAKEHOUSE_ROOT/silver/wider_face/_silver.json")
duckdb -c "select class_name, count(*), avg(w * h)
           from read_parquet('$CV_LAKEHOUSE_ROOT/silver/wider_face/builds/$build/boxes/*.parquet')
           group by 1"
```

A run writes a new build under `builds/`, checks every box, and only then replaces
`_silver.json`, which names the build. A run that fails leaves the last good build in
place. Silver keeps the current build and the one before it.

The id of a build digests the code version and the inputs: bronze, the classes and
the image files of [Media](#media) for silver, the silver build for the embeddings, and the silver builds for gold. A run
on the same inputs writes nothing. Each asset reports its build id to Dagster as its
data version, and the asset downstream reads that build by its id. See
[ADR 0015](docs/adr/0015-every-asset-is-a-pure-function.md).

Every dataset writes the same columns and leaves the ones it knows nothing about null, so
a scan across datasets needs no `union_by_name`. An `attr_*` column holds a per box
attribute:

| Dataset | Columns it fills |
| --- | --- |
| wider_face | `attr_blur`, `attr_expression`, `attr_illumination`, `attr_occlusion`, `attr_pose`, `attr_invalid` |
| open_images | `attr_is_group_of`, `attr_is_depiction` |
| pp4av | none |
| coco | `attr_is_group_of` |
| lvis | none |
| coco_wholebody | `attr_is_group_of`, on a person box |
| textocr | `attr_is_illegible` |
| hiertext | `attr_is_illegible`, `attr_is_handwritten`, `attr_is_vertical` |
| objects365 | `attr_is_group_of`, `attr_is_depiction` |

A box is keyed by `box_id`, an md5 of the dataset, the split, the file name and the box's
position in the source, written as a UUID. A box that normalisation drops leaves every
other id as it was, so `box_id` names a box across layers and in LightlyStudio.
`box_index` only numbers the boxes that one image kept.

LightlyStudio cannot display these yet: its `CreateObjectDetection` carries a class name,
a confidence and a box, and its public `Annotation` exposes no metadata. They are there
for a query and for training.

### The curated set

Silver folds no edit of a curator. The edits and the reviews become their own
annotation set, `silver/curated`, which feeds the merge in gold. See
[ADR 0028](docs/adr/0028-curator-edits-and-reviews-are-an-annotation-set.md).

- The columns `origin`, `is_class_corrected` and `is_geometry_corrected` hold `source`,
  false and false. A change of the columns rebuilds every set, so they stay. Gold copies
  `origin` and drops the two flags.

`silver/curated` folds the event files of every `studio/<group>_events` and of
`studio/export_events`. Its tables are keyed by the image key, the sha256 of the image
bytes:

| Table | Row |
| --- | --- |
| `boxes` | a box that a curator edited or drew, under the id `md5(curated/<chain>/<LightlyStudio id>)` |
| `supersessions` | a box of another set that a curated box or a tombstone replaces |
| `coverage` | a synset of a target of an export, on a reviewed image, with the status `exhaustive` |
| `confirmations` | a box that was on a reviewed image |

- The rows of one LightlyStudio database fold in the order of its log, across its gold
  and export datasets.
- The last event of a LightlyStudio box wins. An event that supersedes a curated box
  replaces it, and takes over what it superseded.
- The last review of an image in a chain wins. A review that the curator took back
  gives nothing. A review in a gold dataset, from before ADR 0038, is left out.
- An event with a synset outside `config/classes`, or a box without an area, is left
  out. The check `curated_events_are_valid` counts them, and warns.
- Every gold group reads `silver/curated`, on the image keys of the group. See
  [Gold](#gold).

### Flagged boxes

Silver keeps every box a source publishes, including the ones a flag disqualifies, and
**leaves the judgement to whoever reads the layer**. A crowd box over a dozen faces is a
poor positive, but dropping it at silver labels those faces background and teaches a
detector not to fire there. Kept and flagged, a consumer can use it as an ignore region
instead. The same goes for a depiction and for a WIDER FACE region the annotators
rejected.

So silver's box count is larger than what a training set would use. Normalisation
genuinely throws away only one thing, a box that clipping leaves with no area, and the
run logs it under `dropped_reasons`.

### Embeddings

The plan replaces these assets with the media vectors, see [Media](#media). The gold API
reads the media vectors already.

The asset `silver/<dataset>_embeddings` embeds the current silver build. Every image gets
one MobileCLIP-S0 vector, and so does every box, cropped to its own pixels. The vectors
are 512 float32 and L2 normalised, so a cosine similarity is a dot product.

They are a separate asset because a vector is 2 KB next to a box row of a few dozen
bytes, and most queries over silver want the boxes. Silver then means the same on a
machine with no server. The keys are the keys of the silver files, so a join needs
nothing else. A file is sorted by `image_id` or `box_id`, so a query on a few ids reads a
few row groups. `_embeddings.json` names the current build, and the silver build that
it covers.

A [Triton](triton/README.md) server does the work. It is in `triton/`, it runs the two
encoders as TensorRT engines, and it crops, resizes and normalises on the GPU, so this
repository sends a path and a box and never opens an image. The deployment stack starts
it, and `triton/` builds the image.

```bash
export CV_LAKEHOUSE_TRITON_URL=localhost:8011
```

The embeddings asset fails when the URL is unset or the server does not answer. It
never deletes a vector.

The server resolves the path itself, so the stack mounts `$CV_LAKEHOUSE_ROOT` read only
at the same path inside the container. If bronze links a copy outside the root, add a
mount for that path to the compose file of the stack.

The vectors come from a cache in `cache/<code version>/`. A run embeds only what the
cache lacks, on any silver code. An image keeps its vector, because bronze pins the
pixels. A box keeps its vector while its crop on the pixel grid is the same, so a
relabelled box is not embedded again, and a moved or a drawn box is. A build reads no
earlier build. The run metadata counts the vectors it took from the cache.

The footer of an embedding file names the model and `EMBEDDING_VERSION`. A file of
another model or version is embedded again. A new model behind the same name is not
detected: bump `EMBEDDING_VERSION`. See
[ADR 0013](docs/adr/0013-silver-vectors-are-sorted-and-kept.md).

A run writes new vectors to the cache in closed parts of 65536 vectors. If a run stops,
the next run takes every closed part. The cache never shrinks. Deleting it embeds every
vector again, and changes none. The run log reports the progress of each step once a
minute, with the rate and the time left.

### Media

The group `media` holds the facts about the pixels. The key of an image is the sha256 of
its bytes, so the same file in two sources is one image. See
[ADR 0024](docs/adr/0024-images-are-keyed-by-their-bytes.md).

| Asset | Content |
| --- | --- |
| `media/image_files/<source>` | Every image file of a bronze source, with its size and sha256. |
| `media/images` | One row per sha256: width, height, format, EXIF orientation, pHash. |
| `media/image_embeddings` | One MobileCLIP vector per image, by sha256. |
| `media/crop_embeddings` | One vector per crop of a silver box, by sha256 and crop. |
| `media/near_duplicates` | Pairs of images of two pixel groups with a close pHash. |

`media/image_files/<source>` reads each file once. A memo per pinned bronze file holds
the rows, so a later run reads only a new file. Every run lists the files again. A file
that is gone, or whose size changed, fails the run. A file that Pillow cannot read gets
an error in `media/images`, and no vector.

Open Images, WIDER FACE and PP4AV publish no image size. Their silver takes the width
and the height from `media/image_files/<source>`, and reads no image file. Materialize
the media asset first. The check `images_have_media_sizes` warns on a file without a
size. See [ADR 0037](docs/adr/0037-silver-takes-image-sizes-from-media.md).

The width and the height are as stored. The lake does not apply the EXIF orientation.
The pHash is the DCT of the 32x32 grey image, 64 bits.

The vectors are keyed by the sha256, the crop, the model and the version. The version
holds the preprocessing that the Triton server reports, such as `pillow-torchvision-1`.
That needs Triton 0.5.0 or newer. The first run copies the vectors of the silver caches
when the server reports the preprocessing that made them. It embeds a sample of them
again, and fails when one differs.

A pixel group is the annotation sets on the same pixels: `coco` holds COCO, LVIS and
COCO-WholeBody, and `open_images` holds Open Images and TextOCR. The near duplicates pair
two images of two groups whose pHashes differ by at most 6 bits. The search is exact.
A pair holds the cosine of the two image vectors once `media/image_embeddings` has a
build.

### The classes

Silver writes a WordNet 3.0 synset in `class_name`, such as `person.n.01` or
`man.n.01`. `source_class` keeps the name of the publisher. See
[ADR 0020](docs/adr/0020-classes-are-wordnet-synsets.md) and
[ADR 0032](docs/adr/0032-silver-writes-synsets.md).

The asset `config/classes` builds the class tables from WordNet, the category lists in
bronze and the decision CSV files in `domains/cv/src/lakehouse_cv/config/`:

| File | Content |
| --- | --- |
| `source_class_map.csv` | the synset of each category of a source. LVIS names its own synsets. |
| `custom_classes.csv` | the classes that WordNet lacks, each with one WordNet parent |
| `part_of_edges.csv` | a part inside a parent box, such as a face inside a head |
| `target_classes.csv` | the target classes of the class tables |
| `coverage_rules.csv` | what a missing box means, per set and class. See [Coverage](#coverage). |

A category without a row falls to `other.n.01`. Silver keeps the box, and the check
`classes_are_mapped` warns. A change of `source_class_map.csv` rebuilds the silver of
that set only. A change of `target_classes.csv` rebuilds gold only, when each target
is already a class.

A `part_of` edge names a part box that lies inside a parent box. The edges:

| Part | Parent |
| --- | --- |
| `eye.n.01`, `nose.n.01`, `mouth.n.02` | `face.n.01` |
| `face.n.01`, `ear.n.01` | `head.n.01` |
| `head.n.01`, `hand.n.01` | `person.n.01` |
| `wheel.n.01`, `license_plate.n.01` | `motor_vehicle.n.01` |
| `wheel.n.01` | `bicycle.n.01` |

An edge also holds for the is_a descendants of each end. The hands of COCO-WholeBody,
`left.n.03` and `right.n.05`, are `hand.n.01`. `part_of` never merges two boxes. Gold
checks the parts, with the findings `part_outside_parent` and `parent_without_part`.

The asset `config/classes` fails when an edge names a name that is not a class. It
also fails on a cycle of one relation, and on a cycle over `is_a` and `part_of`
together. See [ADR 0033](docs/adr/0033-is-a-and-part-of-form-no-cycle-together.md).

### Coverage

A coverage claim says what a missing box means. It names a set, an image, a class and a
status:

| Status | Meaning |
| --- | --- |
| `exhaustive` | The set boxes every instance, so a missing box is a negative. |
| `absent` | The publisher checked that the class is not on the image. |
| `partial` | The set boxes only some instances, so a missing box means nothing. |

Without a claim, the class is unknown. See
[ADR 0023](docs/adr/0023-coverage-says-what-a-missing-box-means.md) and
[ADR 0031](docs/adr/0031-coverage-rules-and-publisher-claims.md).

`domains/cv/src/lakehouse_cv/config/coverage_rules.csv` holds the rules of each set, one
row per set and class, with a status and a reason. The class `*` stands for every class
that the set maps a category to. A row that names a class wins over `*`. The asset
`config/coverage_rules` expands `*` on the classes, checks every row, and writes
`config/coverage_rules/builds/<id>/coverage_rules.parquet`. Every set needs a rule.

Silver writes every claim that a publisher makes per image, as synsets, in
`coverage/<split>.parquet`. It does not read the rules, so a change of a rule rebuilds no
silver.

| Set | Publisher field | Claim |
| --- | --- | --- |
| lvis | `neg_category_ids` | absent |
| lvis | `not_exhaustive_category_ids` | partial |
| lvis | a category with a box on the image, and in neither list | exhaustive |
| open_images | a verified image label with confidence 1 | exhaustive |
| open_images | a verified image label with confidence 0 | absent |
| open_images | a group-of box | partial |
| coco, coco_wholebody | a crowd box | partial |

Two categories on one synset give one claim: partial, then exhaustive, then absent. A
claim on a category without a synset drops, and the run metadata counts it. The check
`coverage_is_valid` blocks on a bad claim. The check `absent_classes_have_no_box` warns
on a box of a class that the publisher claims absent.

A reader resolves a claim in this order: the claim of the image, then the rule of the
set, else unknown. Gold joins the claims of its sets per image. See [Gold](#gold).

### Settings

The deployment repository holds the settings that its owner changes, and mounts them as
files. See [ADR 0025](docs/adr/0025-settings-live-in-the-deployment-repo.md).

| File | Asset | Content |
| --- | --- | --- |
| `trust.yaml` | `config/trust` | The rank of each set per class subtree, the IoU thresholds of the merge, and the embedding check of an uplift. |
| `export_specs/<spec>.yaml` | `config/export_specs`, one partition per spec | One export. |

`CV_LAKEHOUSE_SETTINGS_DIR` names the directory of the settings.
`CV_LAKEHOUSE_EXPORT_SPECS_DIR` names the directory of the specs, and defaults to
`<settings_dir>/export_specs`. `make dev` and `make test` use the example in
`dev/settings/`.

Each asset validates its file and writes the canonical content, the sorted JSON of the
model, to `config/<name>/builds/<sha256>/settings.json`. The sha256 is the data version,
so a comment rebuilds nothing. The sensor `settings_sensor` starts stopped. Once turned
on, it runs an asset when the content of its file changes, and adds a partition for each
new spec.

### Class embeddings

The asset `config/class_embeddings` embeds each class as text with the MobileCLIP text
encoder. Each class gets the prompt `a photo of a <display name>`. A WordNet class with a gloss
also gets `a photo of a <display name>, <gloss>`. The asset writes one vector per class
and prompt to `config/class_embeddings/builds/<id>/class_embeddings.parquet`. A new build
fails when the Triton server does not answer. No export reads it. The gold groups read
it to check an uplift.

### The datasets

| Dataset | Role | Licence | Commercial |
| --- | --- | --- | --- |
| open_images | backbone, both classes | CC-BY-4.0 and CC-BY-2.0 | yes |
| wider_face | face recall at small scale | CC-BY-NC-ND-4.0 | no |
| pp4av | road driving evaluation only | CC-BY-NC-ND-4.0 | no |
| coco | persons, at every scale and in crowds | CC-BY-4.0 annotations, a Flickr licence per image | no |
| lvis | licence plates, persons, signs and screens on the COCO images | CC-BY-4.0 annotations, the COCO images | no |
| coco_wholebody | faces and hands of the COCO persons | CC-BY-NC-4.0 annotations, the COCO images | no |
| textocr | every word on Open Images photos | CC-BY-4.0 and CC-BY-2.0 | yes |
| hiertext | dense text on Open Images photos at up to 1600 px | CC-BY-SA-4.0 and CC-BY-2.0 | yes, share-alike |
| objects365 | 365 categories of everyday objects, many per image | academic use only, a Flickr licence per image | no |

[docs/candidate_datasets.md](docs/candidate_datasets.md) lists the datasets to add next.

`SilverManifest.commercial_use` carries each dataset's answer, so a consumer that mixes
them can enforce its own licence rule.

### Gold

The assets `gold/<group>` merge the sets of each pixel group by trust. A consumer
reads gold and no silver. Gold is a pure function of silver, the curated set, the
classes, the coverage rules, the trust and the image files. See
[ADR 0026](docs/adr/0026-gold-is-the-trust-merge.md).

| Group | Sets |
| --- | --- |
| coco | coco, lvis, coco_wholebody |
| open_images | open_images, textocr |
| hiertext | hiertext |
| wider_face | wider_face |
| pp4av | pp4av |
| objects365 | objects365 |

- The key of an image is `image_key`, the sha256 of its file in `media/image_files`.
- An image of one set passes through. An image of two or more sets goes through the
  merge: the boxes of the sets match by IoU, and the most trusted member gives the
  geometry. No box moves, and no box drops because another set lacks it.
- A box keeps its synset. The exports collapse the synsets to their targets.
- `members` lists the silver and curated boxes of a merged box, and `contested` marks a
  box that a more trusted set does not confirm.
- A box takes a finer class of a member only when its crop vector agrees. The finer
  class passes at a cosine of at most `embedding_uplift_margin` below the coarse class.
  A failed candidate writes the finding `uplift_rejected_by_embedding`. See
  [ADR 0030](docs/adr/0030-uplift-needs-embedding-agreement.md).
- The role of an image is the strictest role of its silver copies: test, then val, then
  train. `source_roles` keeps the role of each copy.
- Gold holds no flagged box. A crowd box, a depiction and a region the annotators
  rejected stay in silver.
- `image_path` is relative to the lake root, so gold names a pixel on any machine.
- Gold copies no vector. The gold API serves the vectors of the media assets.

Gold merges `silver/curated` into every group. See
[ADR 0028](docs/adr/0028-curator-edits-and-reviews-are-an-annotation-set.md) and
[ADR 0034](docs/adr/0034-gold-merges-the-curated-set.md).

- A curated box always wins. Its `origin` is `curated`, and its resolution `curated`.
- A box that a curated box supersedes leaves, and keeps a vote on the class. A box that
  a curator deleted leaves with no vote.
- A review joins the coverage as `exhaustive` for each class that its dataset shows. A
  box of that class that the review did not confirm is `contested`.
- A confirmed box gets a member `curated` with its own box id. A confirmation of a box
  that gold lacks gives the finding `review_box_missing`.
- An image with a curated row always goes through the merge, also when one set holds it.
- `_gold.json` names the last event of the group in `last_event`. The sync of
  LightlyStudio keeps a box with a later edit.

| File | Rows |
| --- | --- |
| `images.parquet` | one per image: its role, its silver copies in `source_roles`, its file and licence |
| `boxes.parquet` | one per merged box, with its members and its resolution |
| `coverage.parquet` | one per image and class that a set claims exhaustive, absent or partial |
| `findings.parquet` | one per finding to check, such as a contested box |
| `work_queue.parquet` | one per image with a finding, in the order to review them |

The work queue puts a test image first, then a val image, then a train image. Within a
role, an image with more findings comes first. `priority` is the place in the queue,
from 1. `wanted_classes` names the classes that a curator boxes or checks:

| Check | Wanted class |
| --- | --- |
| `parent_without_part` | the part, such as the face in a head box |
| `part_outside_parent` | the classes of the parent boxes on the image |
| `contested` | the class of the contested box |
| `review_box_missing` | the classes that the curator reviewed on the image |
| any other check | none |

A new build of `silver/curated` rebuilds every gold group, as its build id holds the
events of every group. If `silver/curated` has no build, gold merges no curated row.

```bash
build=$(jq -r .build_id "$CV_LAKEHOUSE_ROOT/gold/coco/_gold.json")
duckdb -c "select resolution, count(*)
           from read_parquet('$CV_LAKEHOUSE_ROOT/gold/coco/builds/$build/boxes.parquet')
           group by all"
```

A build writes `gold/<group>/builds/<id>/`, named by a digest of the code version and
the builds of the inputs, and then replaces `gold/<group>/_gold.json`. A group needs
the silver of its sets, `config/trust`, `config/classes`, `config/coverage_rules` and
`media/image_files/<source>`. It reads `config/class_embeddings` and
`media/crop_embeddings` when they have a build. Without them, every uplift happens
unchecked. The metadata `embedding_check` counts each outcome and gives the quantiles of
the cosine gap. A lake that holds only some
sets names them in the run config:

```yaml
ops:
  gold__coco:
    config:
      datasets: [coco]
```

### Eval releases

Gold changes with every correction, and a benchmark must not. The asset
`gold/eval_release` freezes the val and test rows of every gold group under a number.

- Each run copies the val and test images of each group, with their boxes and their
  coverage, to `gold/releases/<number>/<group>/`, and writes `_release.json` with the
  checksum of every file.
- A release never changes. The check `releases_are_unchanged` verifies every checksum.
- The curators keep working on the gold above it. Their fixes to a val or a test row
  reach the next release, and no earlier one.
- The run skips when the digest of the sorted rows equals the one of the last release.
- One number covers every group, so a benchmark names one release.
- `_release.json` names the build of each group and the silver build of each set.
- A release holds no vector.

A release before the gold groups holds files per dataset and split. The API serves its
manifest, and answers 410 for its rows. Run the asset by hand, when a round of corrections is done.

### Exports

An export samples gold for one spec, and writes a COCO JSON file per split. The spec
lives in the deployment settings. See [ADR 0027](docs/adr/0027-export-specs-and-releases.md).

| Asset | Partition | Output |
| --- | --- | --- |
| `exports/build` | One per spec | `exports/<spec>/builds/<id>/{test,val,train}.json` and `_export.json` |
| `exports/release` | One per spec | `exports/<spec>/releases/rNNNN/`, with `_release.json` and `diff.json` |

- `exports/build` reads `config/export_specs`, `config/classes`, `config/trust` and the
  gold groups of the spec. Equal inputs give the same build id and the same bytes.
- Each image holds the LVIS fields `neg_category_ids` and
  `not_exhaustive_category_ids`.
- `file_name` is the image path relative to the lake root. `coco_url` holds the full
  location, and `info.lake_root` holds the root. An export copies no image.
- Too few eligible images fail the build. The error names the split, the group and
  the count.
- `exports/release` copies the files of the recorded build to the next number. It pins
  each file, and writes a diff against the last release.
- A build with the rows of the last release skips the release.
- The check `export_releases_are_unchanged` verifies every checksum of every release.
- The releases run in the pool `export_release`. Set its limit once, so that two
  releases never take the same number:

```bash
dagster instance concurrency set export_release 1
```

Run both assets by hand, partition by partition.

To train on a release, fetch it to the training machine. The command reads the lake at
`CV_LAKEHOUSE_ROOT`, with `CV_LAKEHOUSE_STORAGE_OPTIONS`:

```bash
make fetch-release SPEC=person_head OUT=/data/person_head RELEASE=1
cv-lakehouse-fetch-release person_head --out /data/person_head --verify --print-config
```

- The command checks each release file against its pin, and copies it to
  `<out>/annotations/`.
- Each image goes to `<out>/images/<file_name>`. An image with the size of the lake
  copy stays.
- `--verify` checks that the sha256 of each image is its image key.
- `--print-config` prints the data block of a lightly-train COCO object detection
  config, with the `train` and `val` splits. Its image directory is `<out>/images`.
- Without a release number, the command takes the latest release.
- `make sync` installs the command. The code location image does not install it, so run
  `python -m lakehouse_cv.export_fetch.fetch_release` there.

### The gold API

A read only HTTP API serves gold, so a consumer needs no access to the lake files.

```bash
make api
curl 'localhost:8000/v1/boxes?group=wider_face&role=val&class_name=face.n.01&release=draft'
```

| Endpoint | Rows |
| --- | --- |
| `/v1/meta` | the manifest of every gold group, the model of the vectors, the silver sets and the studio exports |
| `/v1/releases`, `/v1/releases/{n}` | the eval releases, each with its files |
| `/v1/classes` | the classes of the boxes, with `class_name` and `display_name`. Takes `group` |
| `/v1/images` | one per image |
| `/v1/images/count` | none: `{"count": n}`, the number of images that the filter selects |
| `/v1/boxes` | one per box |
| `/v1/embeddings` | `image_key` and the MobileCLIP vector of the image |
| `/v1/crop_embeddings` | `box_id` and the MobileCLIP vector of the box crop |
| `/v1/work_queue` | one per image with a finding, by `priority`. Needs one `group`. Takes `check`, `shard`, `num_shards`, `limit`, `after` |

| Parameter | Selects |
| --- | --- |
| `group` | rows of these gold groups |
| `source` | images that one of these sets holds, and their boxes |
| `role` | rows of these roles. A box takes the role of its image |
| `release` | which val and test rows: the number of a release, or `draft` |
| `class_name` | boxes of these synsets. Not on `/v1/images` and `/v1/embeddings` |
| `collapse_to` | boxes mapped to the nearest of these synsets up `is_a`. Other boxes are left out |
| `commercial_use` | rows with this licence answer |
| `shard`, `num_shards` | the images of one shard, and their boxes and vectors |
| `limit`, `after` | one page. `limit` is 1000 by default and at most 100000 |

A request that can return val or test rows must name a `release`. A number gives the
frozen rows of that release, and `draft` gives the gold that the curators work on. So a
benchmark never moves to other rows without a change on its side. Train rows are always
those of the current gold, and a request with only `role=train` needs no release. The
vector endpoints serve the draft only.

The shard of an image is the first 32 bits of its `image_key`, modulo `num_shards`. It
never changes, so a consumer that keeps `num_shards` keeps its images. See
[ADR 0011](docs/adr/0011-gold-serves-stable-shards.md) and
[ADR 0026](docs/adr/0026-gold-is-the-trust-merge.md).

The vectors come from `media/image_embeddings` and `media/crop_embeddings`, by the
sha256 of the image and the crop of the box. Before those assets exist, the vector
endpoints serve no rows. A box that moved after its crop was embedded gets no vector.

A parameter that is given more than once matches any of its values. The rows come in
the order of their key: `image_key` for the images, `box_id` for the boxes. A full page
carries `next_after`, and the next request sends it as `after`. A page of vectors can
hold fewer rows than `limit` and still carry it, as a key can lack a vector. Read until
a page has no `next_after`.

`/v1/work_queue` serves the draft of one group. Of the image parameters, it takes only
`shard` and `num_shards`.
`check` selects the images with a finding of one of these checks. Its `next_after` is
the `priority` of the last row.

The answer is JSON. With `Accept: application/vnd.apache.arrow.stream` it is an Arrow
IPC stream in the gold schema, and the cursor is in the `X-Next-After` header.

`/v1/silver/<set>/...` serves the current build of one silver set, for the read-only
views of LightlyStudio. See
[ADR 0035](docs/adr/0035-lightlystudio-shows-silver-read-only.md).

| Endpoint | Rows |
| --- | --- |
| `/v1/silver` | each set with a silver build and a build of its image files |
| `/v1/silver/<set>/images` | one per image, by `image_key`, with its split, role and `image_path` |
| `/v1/silver/<set>/images/count` | none: `{"count": n}` |
| `/v1/silver/<set>/boxes` | one per silver box, with `members` empty |
| `/v1/silver/<set>/classes` | the classes of the boxes of the set |

They take `limit`, `after`, `shard` and `num_shards`. The first request of a build joins
silver with `media/image_files` into a local directory of the API. One set can hold the
same bytes twice, and the view keeps the copy of the strictest role, as gold does.

`/v1/exports/<spec>/...` serves the latest build of an export whose spec has
`studio: true`, for its editable dataset `<spec>_EXPORT` in LightlyStudio. See
[ADR 0029](docs/adr/0029-an-export-is-edited-through-the-curated-set.md).

| Endpoint | Rows |
| --- | --- |
| `/v1/exports` | each studio export, with its build, its last held event and its classes |
| `/v1/exports/<spec>/images` | one per image, by `image_key`, with its export split as `role` |
| `/v1/exports/<spec>/images/count` | none: `{"count": n}` |
| `/v1/exports/<spec>/boxes` | one per export box, with its target as `class_name` and its `members` |
| `/v1/exports/<spec>/classes` | each target, as `label`, with its root synset as `class_name` |

They take `limit`, `after`, `shard` and `num_shards`. The first request of a build turns
its COCO JSON files into tables in a local directory of the API.

The API authenticates nothing. Keep it on a private network.

## Storage

Every path derives from one root. The root is a local directory, or a URL that fsspec
reads: `s3://`, `gs://`, `az://` or `memory://`. Set it with environment variables:

```bash
export CV_LAKEHOUSE_ROOT=/Volumes/data/cv_lakehouse   # defaults to ./data
export CV_LAKEHOUSE_ROOT=s3://lake/cv
export CV_LAKEHOUSE_STORAGE_OPTIONS='{"key": "...", "secret": "...", "endpoint_url": "http://seaweedfs:8333"}'
```

`CV_LAKEHOUSE_STORAGE_OPTIONS` is JSON, and passes to fsspec as the options of the
root. DuckDB reads S3 with its httpfs extension, from the same options. A manifest
stores every location relative to the root, so the lake moves as one tree.

DuckDB uses every core of the machine, also in a container with a CPU limit. Its memory
limit leaves out the memory of Python and Arrow. In a container, set both:

```bash
export CV_LAKEHOUSE_DUCKDB_THREADS=4
export CV_LAKEHOUSE_DUCKDB_MEMORY_LIMIT=2GB
```

Every layer runs on any root. On a local root, the embeddings send Triton image paths, and
the container mounts the lake. On an object store, they send presigned URLs, valid for an
hour, so Triton needs no mount and no credentials. That needs Triton 0.3.0 or newer.

Bronze stages nothing on local disk. On S3 a download is a multipart upload, and a run
that dies resumes after the last part that S3 holds. On another object store a download
that dies starts again. An archive unpacks from the store into the store, member by
member. A linked copy stays where it is, local or remote, and the manifest records its
location: link one with `source_dir`, such as `s3://datasets/coco2017`.

On a local HDD, set a lock file for the disk lease:

```bash
export CV_LAKEHOUSE_DISK_LEASE_PATH=/var/lib/lakehouse/disk.lock
```

Then only one unit of heavy I/O uses the disk at a time: one unpack, one checksum, or
one silver split. A run that waits logs the work that holds the disk. Leave it unset
for S3 or an SSD. Two domains on one disk set the same path. See ADR 0012.

Set `LAKEHOUSE_TEST_S3_ENDPOINT` to run the S3 tests against a real S3, such as
SeaweedFS, instead of moto.

```
$CV_LAKEHOUSE_ROOT/
  config/wordnet/              WordNet 3.0, pinned as bronze pins a dataset
  config/classes/
    _classes.json                    the current build
    builds/<id>/<table>.parquet      the classes, their edges and the map of each source
  config/coverage_rules/
    _coverage_rules.json             the current build, and the build of the classes
    builds/<id>/coverage_rules.parquet   one row per set and class, with `*` expanded
  config/class_embeddings/
    _class_embeddings.json           the current build, and the build of the classes
    builds/<id>/class_embeddings.parquet  one text vector per class and prompt
  config/trust/
    _settings.json                   the current build
    builds/<sha256>/settings.json    the canonical content of the settings file
  config/export_specs/<spec>/        the same, for one export spec
  bronze/<dataset>/            a manual download, or only the manifest of a linked copy
    _bronze.json                 every published file, with its URL and checksum
  studio/<group>_events/         the edits and reviews of the curators of one gold group
    _events.json                 every event file, with its checksum and schema version
    events/<chain>/<id>/events.parquet   one immutable event file
  studio/export_events/          the edits and reviews of the curators of every export dataset
    _export_events.json          the latest manifest: every event file of each dataset
    versions/<data version>.json the manifest of each data version
    <spec>_EXPORT/events/<chain>/<id>/events.parquet   one immutable event file
  silver/<dataset>/
    _silver.json                     the current build
    builds/<id>/images/<split>.parquet   one row per image
    builds/<id>/boxes/<split>.parquet    one row per box, XYWH pixels, exact floats
    builds/<id>/coverage/<split>.parquet one row per claim of the publisher, per image and synset
  silver/curated/
    _curated.json                    the current build, and the last event of each group
    builds/<id>/boxes.parquet        one row per box that a curator edited or drew
    builds/<id>/supersessions.parquet    one row per box of another set that a curated box replaces
    builds/<id>/coverage.parquet     one row per class that a curator reviewed on an image
    builds/<id>/confirmations.parquet    one row per box on a reviewed image
  silver/<dataset>_embeddings/
    _embeddings.json                 the current build, and the silver build it covers
    builds/<id>/embeddings/<split>.parquet       one vector per image, by image_id
    builds/<id>/crop_embeddings/<split>.parquet  one vector per box crop, by box_id
    cache/<code version>/            one vector per key, for every build
  media/image_files/<source>/
    _media.json                      the current build
    builds/<id>/image_files.parquet  one row per file, by file name
    builds/<id>/images.parquet       one row per sha256
    cache/<version>/<pinned file>/   the memo of the files of one pinned file
  media/images/builds/<id>/images.parquet          one row per sha256 of every source
  media/<image|crop>_embeddings/builds/<id>/vectors.parquet   sorted by sha256
  media/near_duplicates/builds/<id>/near_duplicates.parquet  one row per pair
  gold/<group>/
    _gold.json                       the current build, and its inputs
    builds/<id>/images.parquet       one row per image, by image_key
    builds/<id>/boxes.parquet        one row per merged box
    builds/<id>/coverage.parquet     one row per image and claimed class
    builds/<id>/findings.parquet     one row per finding of the merge
    builds/<id>/work_queue.parquet   one row per image with a finding, by priority
  gold/releases/<number>/<group>/    the frozen val and test rows of one release
  exports/<spec>/
    _export.json                     the current build
    builds/<id>/<split>.json         one COCO JSON file per split
    releases/rNNNN/                  one numbered release, with `_release.json` and `diff.json`
```

Only bronze holds pixels. Silver holds annotations, so it costs almost no disk.

## Curating gold in LightlyStudio

[studio/](studio/README.md) holds a LightlyStudio server on Postgres, and a sync that
writes gold and the silver sets into it through the gold API on every run. Its start
page lists every dataset. An edit in a gold dataset stays until gold holds it.

| Dataset | Shows | Edits |
| --- | --- | --- |
| `gold.<group>` | every gold box of a group, under its synset | reach gold through `silver/curated` |
| `<set>_READONLY` | every box of one silver set, on the classes of the set | the next sync erases them |

Each dataset mirrors its layer. A gold group is one dataset, whatever its size.
`studio/<group>_events` fetches the events of `gold.<group>`. The events of the
datasets from before the groups are not fetched. See
[ADR 0028](docs/adr/0028-curator-edits-and-reviews-are-an-annotation-set.md),
[ADR 0034](docs/adr/0034-gold-merges-the-curated-set.md),
[ADR 0035](docs/adr/0035-lightlystudio-shows-silver-read-only.md) and
[ADR 0038](docs/adr/0038-lightlystudio-mirrors-each-layer.md).

A curator edits a box in a gold dataset:

- An edited box replaces the members of its gold box. A drawn box replaces nothing. A
  deleted box removes its members from gold.
- A gold dataset has no review tag. A review belongs to an export dataset.
- A label that is no synset is lost. A gold dataset shows synsets only.

The loop, each step by hand:

1. A curator relabels, moves, deletes or draws boxes.
2. Materialize `studio/<group>_events`. It fetches an event file of the edits.
3. Materialize `silver/curated` and the gold groups.
4. The next sync writes gold. A box with an edit after `last_event` stays as the curator
   left it.

An export whose spec has `studio: true` is the editable dataset `<spec>_EXPORT`, with
the targets as labels. See
[ADR 0029](docs/adr/0029-an-export-is-edited-through-the-curated-set.md).

1. A curator edits or reviews the export dataset. An edit takes the root synset of its
   label, the first synset of the target, and supersedes the silver boxes in the box.
   The tag `lakehouse/reviewed` on an image says that the image holds every box of the
   targets. `silver/curated` then claims every synset of every target `exhaustive`
   there, and confirms every gold box in the export boxes. Removing the tag takes the
   review back.
2. Materialize `studio/export_events`. It fetches the event files of every export
   dataset that the export of `studio/` lists.
3. Materialize `silver/curated`, the gold groups and `exports/build[<spec>]`.
4. The next sync writes the new export build. An image that the build lacks leaves,
   unless it has an edit after `last_event` of the export.

## Bronze

Bronze pins each dataset complete and raw. It downloads the files, or links a complete
copy. Many use cases read it, so it decides nothing about the content. See
[ADR 0022](docs/adr/0022-an-outside-input-is-pinned-where-it-enters.md).

- Every file that the publisher publishes is there: a split without labels, an
  evaluation kit, a dataset card, an annotation that no reader uses yet.
- Every file keeps its bytes and its published name. A file only gets its final name
  after its size and checksum match the pinned ones, so a final name means a verified
  file. A partial download resumes.
- Every archive stays, and is unpacked beside itself into a folder of its name, as a
  desktop unarchiver does. An archive that already wraps its content in that folder is
  not doubled. The unpacked files keep the dates the archive stores. A zip made on a
  Mac carries a `__MACOSX` folder of Finder metadata, which is not unpacked. The kept
  archive still holds it.

The result is what a person gets who downloads every file by hand and unpacks it. So a
copy that already exists links in place of a download:

| Dataset | Source of the files | Layout |
| --- | --- | --- |
| wider_face | the official page, which links to Hugging Face for the images | `WIDER_{train,val,test}/`, `wider_face_split/`, `eval_tools/`, `Submission_example/` |
| pp4av | its Hugging Face repository, at a pinned commit | `README.md`, `pp4av.py`, `data/{images,annotations,soiling_annotations}/` |
| open_images | every link on the V7 download page, and the CVDF image tars | `train_0/` to `train_f/`, `validation/`, `test/`, `challenge2018/`, and the CSVs |
| coco | every 2017 link on the download page | `{train,val,test,unlabeled}2017/`, and a folder for each annotation zip |
| lvis | every v1 link on the download page | a folder for each zip, such as `lvis_v1_train.json/` |
| coco_wholebody | the two Google Drive links of its README | `coco_wholebody_{train,val}_v1.0.json` |
| textocr | every link on its download page | `TextOCR_0.1_{train,val,test}.json`, `train_val_images/`, `test_images/` |
| hiertext | its GitHub repository at a pinned commit, and the three image tgz files | the repository, and `train/`, `validation/`, `test/` |
| objects365 | its download server, which publishes no list of its files | `train/patch0/` to `train/patch50/`, `val/images/{v1,v2}/`, `test/images/{v1,v2}/`, and the label files |

PP4AV publishes two label sets. Its dataset card calls `annotations` the curated one and
`soiling_annotations` the raw one, before filtering. Bronze holds both, and the reader
takes the curated one.

Open Images is about 740 GB: 560 GB of image tars, 130 GB of narrative voice recordings,
and the rest annotations.

COCO is about 49 GB as archives, and twice that unpacked. The `license` field of each
image names one of eight Flickr licences, and most of them forbid commercial use.

LVIS and COCO-WholeBody publish annotations only. Their bronze holds the annotation
files, and their silver reads the images in `bronze/coco`. A file name in their silver
is relative to the bronze of COCO, such as `train2017/000000397133.jpg`, because an LVIS
val image can be in `train2017`. Their silver depends on `bronze/coco`, so a new bronze
of COCO makes a new build.

TextOCR and HierText box the words on Open Images photos. The TextOCR images are byte for
byte the Open Images files. The HierText images are new exports at up to 1600 px, so
their coordinates do not fit the Open Images files. Silver keeps the words of HierText,
and bronze also keeps its lines and paragraphs. A word that no one can read is no flag,
so gold keeps it, because it is still text in the picture.

Objects365 is about 409 GB as archives, and twice that unpacked. Its terms allow academic
use only, and forbid a redistribution of the images. The labels name a train image
`images/v1/patch8/<name>`, but the archive unpacks to `train/patch8/<name>`. Silver uses
the unpacked path. The labels name three train images that no archive holds, and silver
leaves them out. Silver keeps `iscrowd` as `attr_is_group_of` and `isfake` as
`attr_is_depiction`, so gold holds neither box. The flag `isreflected` stays in bronze.
The coverage is `partial`, because no source that we could read says that the labels are
complete.

COCO-WholeBody gives a face box only where `face_valid` is set. A face under about 10 px
has no box, and neither has some larger face.

### Studio events

A curator fixes annotations in LightlyStudio. The LightlyStudio database logs every edit
and every review. The export of [studio/](studio/README.md) publishes them as event
files. The asset `studio/<group>_events` pins the files of one gold group, and
`studio/export_events` the files of every export dataset, as bronze pins a publisher
(ADR 0022). See
[ADR 0028](docs/adr/0028-curator-edits-and-reviews-are-an-annotation-set.md) and
[ADR 0029](docs/adr/0029-an-export-is-edited-through-the-curated-set.md).

```bash
export CV_LAKEHOUSE_STUDIO_EXPORT_URL=http://studio-sync:8002
```

- An event file is one Parquet file that never changes. In schema version 2 it holds
  one row per edited box, as LightlyStudio held it or as a tombstone, and one row per
  reviewed image. A box row names the lake box ids it supersedes. A file of version 1
  holds boxes only, and the lake still reads it.
- The asset verifies the size, the checksum and the schema version of a file, and pins
  them in `_events.json`.
- Each file names the one before it, and the range of the log that it covers. The run
  fails when the chain breaks, or when the export lists fewer files than the asset holds.
- A new LightlyStudio database starts a new chain. The asset keeps the old chain, so a
  lost database loses no edit.
- The data version is a digest of every pinned file.
- The asset has no upstream asset, so the graph stays acyclic.
- When the variable is unset, the asset fetches nothing and still succeeds.

Materialize the asset by hand in the UI. Nothing schedules it.

## Running it

```bash
make dev   # then materialize bronze, silver and gold in the UI
```

To link a dataset that you already have, set `source_dir` in the run config of its
bronze asset. Nothing downloads. The copy must hold every file and every unpacked
archive that the source publishes, or the run fails and names what is missing. The
archives themselves are optional.

```yaml
ops:
  bronze__pp4av:
    config:
      source_dir: /Volumes/data/pp4av
```

## Adding a dataset

1. Write a source in `domains/cv/src/lakehouse_cv/sources/` that inherits `BronzeSource`. It lists every file the
   dataset publishes in `published_files`, with a size and a checksum, reports its
   image root, and returns a `labelformat` reader over the raw labels. It holds no
   download code: bronze downloads, verifies and unpacks the files.
2. Give it a `DatasetSpec` (`contract/dataset_spec.py`). Map each of its categories to a
   synset in `config/source_class_map.csv`, and add a row to `config/coverage_rules.csv`.
3. Register it in `sources/source_registry.py`. Its bronze and silver assets then
   appear on their own.
4. If the source holds images, add it to `PIXEL_GROUP_BY_IMAGE_SOURCE` in
   `contract/pixel_groups.py`. Its asset `media/image_files/<source>` then appears.

If the dataset publishes annotations only, over the images of another source, inherit
`AnnotationOnlySource` instead. Set `image_source_name` to the source whose bronze holds
the images, and name each image relative to that bronze. Silver then reads both.

If the dataset publishes something per box that labelformat cannot carry, also inherit
`BoxAttributeSource`, implement `read_raw_images`, and add the `attr_*` columns to
`contract/silver_tables.ATTRIBUTE_COLUMNS`. A source without it is adapted from its labelformat
reader and simply writes no attributes.

## Layout

```
pyproject.toml       the uv workspace and the dg workspace, and the development tools
uv.lock              one lock for every member
packages/lakehouse_core/src/lakehouse_core/
  published_files.py   download, verify and unpack the files a publisher distributes
  published_source.py  the protocol between a source of a domain and bronze
  bronze_asset.py      the bronze asset of any source: download or link, then verify
  bronze_manifest.py   what bronze writes beside a dataset
  lake_store.py        the root as a UPath, and DuckDB and pyarrow on it
  lake_files.py        move, copy and remove, also on an object store
  parquet_files.py     read and write Parquet at any path of the lake
  lake_paths.py        the directory of each layer and group under a root
  lake_settings.py     the settings every domain shares
  lake_resource.py     the Dagster resource with the lake root
  manifest_files.py    write and read a manifest
  table_spec.py        the name, layer, schema and key of a table
  fingerprints.py      the digest behind the code versions
domains/cv/src/lakehouse_cv/
  config/            the decision CSV files of the classes and the coverage rules
  contract/          what each layer holds: schemas, tables, manifests, classes, ids
  sources/           one module per dataset, the registry, and the studio events export
  transforms/        normalise, embed, write silver, build gold
  gold_api/          the HTTP API over gold and the silver views
  export_fetch/      the command that fetches an export release
  defs/              the Dagster assets and checks
  settings.py        pydantic-settings, prefix CV_LAKEHOUSE_
dev/settings/        the example of the deployment settings, for the tests and make dev
domains/cv/Dockerfile  the image of the CV code location
docs/adr/            the architecture decision records
tests/               the import rules between the packages
triton/              the MobileCLIP server, vendored, with its own lock
studio/              the LightlyStudio images: the server, and the sync from gold
```

Dagster discovers everything in `defs/` automatically. Every other module is plain
Python, so the tests need no Dagster and no network.

## Tooling

uv for dependencies, ruff for lint and format, pyrefly for types, pytest for tests.
See [AGENTS.md](AGENTS.md) for the conventions.
