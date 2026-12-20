<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0028: Curator edits and reviews are an annotation set

- Status: accepted. Rule 30, and rules 14 and 23 for gold datasets, are superseded by 0038.
- Date: 2026-12-19

## Context

ADR 0014 folds the edits of the curators into the silver of each set. ADR 0021 then
says that silver reads one set and never merges, and that gold merges the sets on the
same pixels.

- LightlyStudio shows gold. A gold box can merge the boxes of several sets, so an edit
  of it is an edit of several silver sets.
- Silver of COCO cannot fold an edit of a box that LVIS also holds without reading LVIS.
- A curator also says that an image is complete for the classes that the curator saw.
  That is a coverage claim (ADR 0023), and no silver set of a publisher holds it.
- The event files name an image by its set, its split and its file name. Gold keys an
  image by its bytes (ADR 0024).
- ADR 0022 pins the event files where they enter, but leaves them in bronze until a
  later record moves them.

## Decision

### The set

1. The edits and the reviews of the curators are one annotation set, `curated`. The
   asset `silver/curated` builds it from the event files of every gold group.
2. Silver of a publisher folds no event. Each of its boxes has the origin `source`.
3. Gold merges `curated` into every pixel group, on the image key. `curated` is more
   trusted than every other set.

### The events

4. LightlyStudio holds one dataset per pixel group of gold. The export publishes the
   event files of each dataset, as ADR 0014 rules 1 to 6 say.
5. The asset `studio/<group>_events` pins the files of one group by the rules of ADR
   0022. Its files are under `<root>/studio/<group>_events/`.
6. The group `studio` is a group of the lake, as `config` and `media` are. `Layer` in
   core gains `STUDIO`, and `LakePaths` gains `studio_dir(name)`.
7. The data version of `studio/<group>_events` is a digest of the sorted chain and file
   ids of every pinned file. A group without a file has the data version `none`.
8. An event file names its schema version in the footer key
   `cv_lakehouse.event_schema`. A file without the key is version 1.
9. The lake reads every version, and upgrades each row to the latest version.
10. A row of version 2 holds the kind `box` or `review`, the LightlyStudio dataset, the
    image key, the LightlyStudio id of the box or the image, and the log sequence.
11. A box event holds the box as the curator left it, its label and the synset of the
    label. `supersedes` lists the lake box ids of the gold box that the curator edited.
    The sync of LightlyStudio writes them. A drawn box supersedes nothing.
12. A tombstone supersedes the same ids, and holds no box.
13. A review event holds the classes that the curator saw, the lake box ids on the
    image, and the ids of the boxes that a curator drew there. A review with
    `is_deleted` takes the review back.
14. The tag `lakehouse/reviewed` marks a review in LightlyStudio. The sync creates the
    tag, and ignores every other tag of a curator. A trigger logs each link and unlink
    of the tag.
15. A version 1 row is a box event that supersedes the box of its own id. Its image key
    comes from `media/image_files`. A row whose file the lake does not hold is left out
    and counted.
16. A label that matches `<lemma>.<pos>.<nn>` is its own synset. Another label resolves
    by the list of old labels in ADR 0032 rule 5. Any other label has no synset.

### The fold

17. `silver/curated` reads the groups in the order of their names, the files of a group
    in the order of the manifest, and the rows of a file in the order of the log.
18. The id of a curated box is the md5 of `curated/<chain>/<LightlyStudio id>`, written
    as a UUID. A new database starts a new chain, so two chains never share an id.
19. The last event of a LightlyStudio box wins. It supersedes every id that an earlier
    event of the same box superseded.
20. An event that supersedes a live curated box, or a box that a live curated box
    supersedes, replaces that curated box. It takes over what that box superseded.
21. A box event whose synset is not in `config/classes` is left out and counted. A box
    without an area is left out and counted.
22. The last review of an image in a chain wins. A review that the curator took back
    gives nothing.
23. A review gives the claim `exhaustive` of `curated` for each class that the curator
    saw, and confirms each box id on the image. A LightlyStudio id of a live curated box
    confirms that curated box.
24. `silver/curated` writes four tables, each keyed by the image key: the boxes, the
    supersessions, the coverage claims and the confirmations.
25. The manifest of `silver/curated` names the last event of each group. Gold copies it
    for the dataset of the group, and the sync reads it as ADR 0014 rule 12 says.

### Gold

26. Gold drops a box that a curated box or a tombstone supersedes. The dropped box keeps
    a vote on the class.
27. A confirmed box gets the member `curated` in its cluster. A confirmation of a box
    that gold does not hold gives a finding.
28. A curated class that is an `is_a` ancestor of the class of a superseded box takes
    the finer class. A curator who moves a `man.n.01` box shown as `person.n.01` keeps
    `man.n.01`.

### The views of LightlyStudio

29. The dataset of a gold group (rule 4) is editable, under the name of the group.
30. A gold dataset shows the classes of `config/studio`. A gold box shows the nearest
    `is_a` ancestor of its class among them. A box without such an ancestor is left out.
31. The gold API serves the member box ids of each gold box. The sync stores them, and
    the export writes them in `supersedes`.
32. LightlyStudio also shows each silver set as the read-only dataset `<set>_READONLY`.
    The settings can limit this to a list of sets.
33. The sync writes a read-only dataset in full on every run. Rule 12 of ADR 0014 does
    not apply, so the run erases each edit.
34. The export skips the events of a read-only dataset, and serves no event file for it.
35. LightlyStudio keys every box by one id across its datasets. The sync writes the box
    of a read-only dataset under the md5 of `READONLY/<box id>`, as a UUID.

## Consequences

- The silver of a publisher no longer depends on the event files. Its build id changes
  once for a set whose corrections held an event file.
- The assets `bronze/<set>_corrections` go away. A version 1 file of a set that is not
  a group, such as LVIS, is not fetched.
- Until gold reads `silver/curated`, no edit reaches gold.
- The id of a curated box differs from the id that LightlyStudio gave the box. The sync
  replaces the box with the gold box of the curated id. A later edit of that box
  supersedes the curated id.
- An edit made after a review does not change the review.
- A label that is no synset is lost.
- This record supersedes ADR 0014. Rules 1 to 6 and 10 to 16 of ADR 0014 stay, with
  `curated` in the place of silver and `studio/<group>_events` in the place of bronze.
  Rules 7 to 9 go away.
- Rule 15 of ADR 0014 stays for every tag except `lakehouse/reviewed`.
- Rule 16 replaces the last sentence of ADR 0032 rule 5. A label outside its list no
  longer falls to `other.n.01`.
