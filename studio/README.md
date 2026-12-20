<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# studio

[LightlyStudio](https://github.com/lightly-ai/lightly-studio) (Apache-2.0) as a shared
service on Postgres, kept in step with the gold layer of the lakehouse.

Two images come from one Dockerfile:

| Image | What it runs |
| --- | --- |
| `ghcr.io/liopeer/cv_lakehouse-studio` | the LightlyStudio server and GUI, on port 8001 |
| `ghcr.io/liopeer/cv_lakehouse-studio-sync` | the sync from gold, and the export of the curator edits, on port 8002 |

| File | What it is |
| --- | --- |
| `Dockerfile` | Upstream at `LIGHTLY_STUDIO_REF`, `patches/` applied, GUI built, CPU torch. |
| `patches/` | Our changes to upstream, applied with `git apply` in name order. |
| `src/cv_lakehouse_studio/` | The server entrypoint, the sync and the export. |

## The patch

`0001-dataset-overview-page.patch` changes the start page. Upstream redirects `/` to the
newest dataset, and fails when there is none. The patched page lists every dataset with
its sample count, from the `GET /api/collections/overview` route that upstream already
has. The logo in the header leads back to the list.

## The sync

The sync reads the [gold API](../README.md#the-gold-api) and writes Postgres. It shares
no code with `cv_lakehouse`.

- Each gold group is one LightlyStudio dataset, `gold.<group>`, such as `gold.coco`,
  whatever its size. See [Large datasets](#large-datasets) and
  [ADR 0038](../docs/adr/0038-lightlystudio-mirrors-each-layer.md).
- The labels are every class of the group in `/v1/classes?group=<group>`. A box keeps
  its synset as its label. A group without a class gets no box.
- An image carries the tag `role/<role>`.
- An image carries the tag `finding/<check>` of each check of the image in
  `/v1/work_queue`. A tag that the queue no longer names leaves. A gold build without a
  queue, or a gold API before the shards of the queue, keeps the tags. See
  [ADR 0039](../docs/adr/0039-a-gold-image-carries-a-tag-per-finding.md).
- The boxes are in the annotation collection `lakehouse`.
- The id of a sample is a digest of the group and the key in gold: the `image_key` of
  an image, the `box_id` of a box. `lakehouse_sync.loaded_group_box` maps a box sample
  back to its gold box, and `lakehouse_sync.loaded_image` an image to its `image_key`.
- `lakehouse_sync.box_member` holds the distinct member box ids of each box sample of a
  gold dataset. The export writes them in `supersedes`. A box with an edit after gold
  keeps the members that the curator saw.
- A gold dataset has no tag `lakehouse/reviewed`. The sync deletes the tag of a gold
  dataset from an older sync, with its links.
- The MobileCLIP vectors of the media assets load too, so LightlyStudio embeds nothing.
- The val and test rows are the draft of gold, not a frozen release, so a curator can
  fix them. The fix reaches the next release.
- The datasets of the silver sets from before the groups stay, and the sync no longer
  writes them.

Each silver set that the gold API serves is also the read-only dataset
`<set>_READONLY`. See
[ADR 0035](../docs/adr/0035-lightlystudio-shows-silver-read-only.md).

- It shows every box of the set, under the classes of the set, and no vector.
- The id of a sample is a digest of `READONLY/<set>/<key>`, so it never meets a sample
  of gold.
- Every run writes it in full, and erases every edit of a curator. The export serves no
  event of it.
- `CV_LAKEHOUSE_STUDIO_READ_ONLY_SETS` limits the sets. Open Images alone has about 2M
  images.

Each export whose spec has `studio: true` is also the editable dataset `<spec>_EXPORT`.
It shows the latest export build that the gold API serves. See
[ADR 0029](../docs/adr/0029-an-export-is-edited-through-the-curated-set.md).

- The labels are the targets of the spec, such as `head`. `lakehouse_sync.dataset_label`
  maps each label to its root synset, the first synset of the target.
  `lakehouse_sync.view_classes` holds every synset of every target, which a review
  states.
- It has the tag `lakehouse/reviewed`, in `lakehouse_sync.review_tag`. The sync creates
  it and never links it.
- An image carries the tag `role/<split>` of its export split.
- The id of a sample is a digest of `export/<spec>/<key>`, so it never meets a sample of
  gold.
- `lakehouse_sync.box_member` holds the silver members of each export box, and
  `lakehouse_sync.loaded_export_box` the gold boxes in it.
- An image that the latest build lacks is deleted, unless the log holds an entry of it
  after `last_event` of the export in `/v1/meta`.
- It gets no vector. The dataset of a spec that loses `studio: true` stays as it is.

Every run writes every image and every box of gold, and keeps no record of what it
wrote. It updates a row in place by its id, so a run of the same gold changes nothing.
It writes a dataset in batches of `CV_LAKEHOUSE_STUDIO_IMAGES_PER_BATCH` images, one
transaction each. A batch is a shard of the gold API, so it holds every box of its
images. A failed batch keeps the batches before it, and the next run starts again.

The lake owns the annotations. A box that gold does not hold is deleted. The lake also
owns the tags `role/` and `finding/`. Any other tag that a curator adds or removes stays
in LightlyStudio. The lake reads only the tag `lakehouse/reviewed` of an export dataset,
through the export.

A curator's edit wins until gold holds it:

- Triggers log every write of a curator to a box, in `lakehouse_sync.edit_log`. The
  sync marks its own writes with the setting `lakehouse.origin`, and the triggers skip
  them.
- The sync leaves a box with a log entry after the last one that gold holds: it
  neither updates nor deletes it, and gold does not bring back a box that a curator
  deleted. `last_event` of each group in `/v1/meta` names the last edit that gold holds.
- A trigger checks the same rule on every write of the sync, so an edit that lands
  while the sync runs also stays.
- Gold of another database holds no edit of this one.

A box that a curator moves loses its vector, as the vector shows the old crop. The sync
reads the vectors of a batch only when a sample lacks one, and then writes every one. A
sample that a read left without a vector waits for the next gold build or another model.

The LightlyStudio server owns the schema, and migrates it on start. The sync writes only
while the database is at the migration that its own LightlyStudio build expects. Deploy
both images from one release.

## Large datasets

A gold group is one LightlyStudio dataset, whatever its size. Gold of Open Images holds
1.9M images and 15.3M boxes, and the sync writes it in about 40 batches. The plan is in
`lakehouse_sync.studio_group_dataset`.

A sync before ADR 0038 split a gold group over the cap into shards, such as
`gold.open_images.2-of-4`. A stored plan of shards that hold no image gives way to one
dataset. A stored plan of shards that hold images stays, so no image moves. Delete those
datasets and their plan rows to load the group as one dataset.

A read-only dataset over `CV_LAKEHOUSE_STUDIO_MAX_IMAGES_PER_DATASET` is one
LightlyStudio dataset per shard of the gold API, such as `open_images_READONLY.2-of-4`,
with its plan in `lakehouse_sync.studio_read_only_dataset`. An export dataset too, such
as `person_head_EXPORT.1-of-2`, with its plan in `lakehouse_sync.studio_export_dataset`.
The sync counts the images when it first sees a set or an export, and never plans it
again, so an image never moves to another LightlyStudio dataset.

## The export

The sync image also serves the edits and the reviews of the curators, for the
lakehouse assets `studio/<group>_events` and `studio/export_events`. See
[ADR 0028](../docs/adr/0028-curator-edits-and-reviews-are-an-annotation-set.md) and
[ADR 0029](../docs/adr/0029-an-export-is-edited-through-the-curated-set.md).

| Endpoint | Answer |
| --- | --- |
| `GET /v1/datasets` | the gold datasets and the export datasets that the sync planned, without their shards |
| `GET /v1/datasets/{dataset}/events` | the chain of this database, and every event file with its size and SHA-256 |
| `GET /v1/datasets/{dataset}/events/{id}/events.parquet` | one event file |

- Only a gold dataset, `gold.<group>`, and an export dataset, `<spec>_EXPORT`, have
  events. A read-only dataset, a shard name and a dataset from before the groups answer
  404.
- A label of an export takes the root synset of its target, from
  `lakehouse_sync.dataset_label`. A review of an export image holds every synset of
  every target, and the id of every gold box in each export box on the image.
- An event file holds the log entries after the last file, in event schema 2: each box
  as LightlyStudio holds it now, or a tombstone, and each reviewed image. A box edited
  twice is one row. The listing names the schema version of each file.
- A box event holds the label, its synset when the label is one, the image key, and in
  `supersedes` the member box ids of its gold box. A drawn box supersedes nothing.
- A curator reviews an image of an export dataset with the tag `lakehouse/reviewed`.
  A trigger logs each link and unlink. A review event holds the classes of the dataset,
  the gold box ids on
  the image in `box_ids`, and the LightlyStudio ids of the drawn boxes in
  `drawn_box_ids`. A box of the sync that a curator edited gives its LightlyStudio id
  in `box_ids`. An unlinked image takes the review back with `is_deleted`.
- A listing first publishes the new log entries, and stores a file when there are any.
  A stored file never changes.
- Each file names the one before it, and the range of the log that it covers. The
  listing locks the log, so a file never skips an entry that commits late.
- The boxes are whole pixels, as LightlyStudio stores them. The lake compares an event
  with the source box rounded to whole pixels, so a box that was only relabelled keeps
  its exact coordinates.

The files are in Postgres, in `lakehouse_sync.event_file`. A new database starts a new
chain under a new id, and the lake keeps the files of the old one. Back up Postgres all
the same: an edit that the lake did not fetch yet is lost with the database.

## Settings

| Variable | Read by | Meaning |
| --- | --- | --- |
| `LIGHTLY_STUDIO_DATABASE_URL` | both | `postgresql://user:password@host:5432/database` |
| `CV_LAKEHOUSE_STUDIO_GOLD_API_URL` | sync | the gold API, such as `http://lakehouse:8000` |
| `CV_LAKEHOUSE_STUDIO_IMAGE_BASE` | sync | where the lake root is for the server |
| `CV_LAKEHOUSE_STUDIO_SYNC_INTERVAL_SECONDS` | sync | the pause between two runs. 3600 by default |
| `CV_LAKEHOUSE_STUDIO_MAX_IMAGES_PER_DATASET` | sync | the cap of a read-only dataset and of an export dataset. 500000 by default |
| `CV_LAKEHOUSE_STUDIO_IMAGES_PER_BATCH` | sync | the images that the sync writes in one transaction. 50000 by default |
| `CV_LAKEHOUSE_STUDIO_EXPORT_PORT` | sync | the port of the export. 8002 by default |
| `CV_LAKEHOUSE_STUDIO_REQUEST_TIMEOUT_SECONDS` | sync | the longest wait for one answer of the gold API. 300 by default |
| `CV_LAKEHOUSE_STUDIO_ROWS_PER_PAGE` | sync | the rows of one request for images and boxes. 50000 by default |
| `CV_LAKEHOUSE_STUDIO_EMBEDDING_ROWS_PER_PAGE` | sync | the rows of one request for embeddings. 5000 by default |
| `CV_LAKEHOUSE_STUDIO_STATEMENT_TIMEOUT_SECONDS` | sync | the longest that one SQL statement of a sync runs. 1800 by default |
| `CV_LAKEHOUSE_STUDIO_READ_ONLY_SETS` | sync | the silver sets to show read-only, as a JSON list such as `["wider_face"]`. Unset shows every set, `[]` none |

Gold names a pixel relative to the lake root. The sync puts `IMAGE_BASE` in front, and
LightlyStudio reads the result through fsspec. A pixel of a copy that bronze links from
outside the lake has an absolute path or a URL in gold, and the sync keeps it.

- A directory: mount the lake read only at that path in the server container. Also mount
  every linked copy outside of it.
- `s3://bucket/prefix`, `gs://...` or `az://...`: give the server read access through the
  environment, such as `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
  `AWS_ENDPOINT_URL`. With a custom endpoint, such as SeaweedFS, s3fs addresses the
  bucket in the path, so no bucket subdomain is needed. The image installs the fsspec
  backends of S3, GCS and Azure.

A sync run with a new `IMAGE_BASE` moves every path.

## Deploying

- Postgres needs pgvector. Upstream tests against `pgvector/pgvector:0.8.1-pg18-bookworm`.
- The server creates the database and runs `CREATE EXTENSION vector`, so its user needs
  the rights for that.
- Run one server replica with one worker. The app holds one database session per process.
- Nothing authenticates. Every route is open, dataset deletion included. Keep the server
  and the export on a private network, and terminate TLS in front of port 8001.
- Point `CV_LAKEHOUSE_STUDIO_EXPORT_URL` of the lakehouse at port 8002 of the sync.
- The GUI uses relative URLs, so serve it at the root of its host name.
- Analytics are off.

## Development

```bash
make test    # needs Docker, for a Postgres with pgvector
make image   # build both images
```

## A new upstream version

1. Clone the new tag, run `git apply patches/*.patch`, and fix what does not apply.
2. Regenerate the patch with `git add -N . && git diff`.
3. Set `LIGHTLY_STUDIO_REF` in the Dockerfile and the `lightly-studio` pin in
   `pyproject.toml` to the new version. Run `make lock` at the root of the repository.
4. Run `make test`. The tests write the tables of the new version.
