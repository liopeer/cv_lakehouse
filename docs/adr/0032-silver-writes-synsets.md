<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0032: Silver writes synsets, and gold collapses them to the target synsets by is_a until the merge

- Status: accepted. Rules 7 to 11 are superseded by 0026.
- Date: 2026-12-19

## Context

ADR 0020 keys the classes by WordNet synsets in `config/classes`. Silver still writes
the six classes of `CanonicalClass`, and each source maps its categories in code. Gold
holds the boxes of `TARGET_CLASS_NAMES` (ADR 0018).

The merge of ADR 0021 needs silver on synsets. The merge is a later milestone. Until
then, gold, the gold API, the eval releases and the LightlyStudio sync keep working.

The LightlyStudio sync joins a box to its label by the label name. It drops a box whose
label is not in the list of `/v1/classes`.

## Decision

### Silver

1. Silver writes the synset of each box in `class_name`, such as `man.n.01`. The column
   `class_id` goes away. `source_class` keeps the name of the publisher.
2. Silver reads the class of each category from `source_class_map` of a build of
   `config/classes`. A category without a row falls to `other.n.01`, and the run counts
   it. A check `classes_are_mapped` warns on such a box.
3. The build id of silver digests the part of the classes that the set reads: its rows
   of `source_class_map`, every class name and every `is_a` edge. A new target that
   is already a class rebuilds no silver.
4. `CanonicalClass`, `category_map`, `default_class` and `TARGET_CLASS_NAMES` go away.

### The labels of the curators

5. A curator label resolves to a synset. A label that is no synset falls back to the
   labels before this record: `face`, `license_plate`, `head`, `person`, `text` as
   `word.n.01`, and `other`. Any other label falls to `other.n.01`.
6. A label that names the class of the box, or an `is_a` ancestor of it, changes
   nothing. Gold shows a `man.n.01` box as `person.n.01`, so an edit of the geometry
   keeps the finer class.

### Gold until the merge

7. Gold maps each silver synset to its nearest target class by `is_a`, the synset itself
   included. A tie takes the lowest name. A box without a target above it is not in
   gold.
8. Gold writes the target synset in `class_name`. The sync of LightlyStudio then finds
   every label in `/v1/classes`.
9. `target_classes.csv` names the targets. Two targets are never `is_a` related.
10. The build id of gold digests the build of the classes. `_gold.json` names that
    build and the target classes.
11. `/v1/classes` serves the target classes of the current gold, with `class_name` and
    `display_name`. Before gold exists, it serves an empty list.
12. The gold API reads the release files by column name. A release before this record
    still holds `class_id` and the old class names, and the API serves it.
13. This record supersedes the rule on `TARGET_CLASS_NAMES` in ADR 0018. The other rules
    of ADR 0018 stay. The merge of a later record replaces rules 7 to 9.

## Consequences

- A change of `source_class_map.csv` rebuilds the silver of one set.
- A change of `target_classes.csv` rebuilds gold. It rebuilds no silver when each target
  is already a class. A target that adds a class rebuilds every silver set.
- Gold grows: every hyponym of a target, such as a woman or a boy, is a box of
  `person.n.01`.
- The labels in LightlyStudio become synsets. The old labels stay in the database
  without a box.
- An eval release after this record holds synsets. A benchmark compares only releases
  on the same classes.
