<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0023: Coverage says what a missing box means

- Status: accepted. The words on the claims that differ in rule 5 are superseded by 0031.
- Date: 2026-12-19

## Context

A detector trains on every image as a negative for each class that the image has no box
of. Each annotation set labels only some classes. COCO labels persons and no heads. A
model that trains on COCO then learns every head as background.

Some publishers say which classes they label in full:

- COCO labels its 80 categories on every image, apart from crowd regions.
- LVIS lists per image the categories that are absent, in `neg_category_ids`, and the
  categories that are not labelled in full, in `not_exhaustive_category_ids`. Every
  other category is unknown.
- Open Images lists per image the labels that annotators verified as present or absent.
- WIDER FACE, PP4AV, TextOCR and HierText label their own classes in full.

Silver drops this information. ADR 0019 rule 4 left it to a later record.

## Decision

### The claim

1. A coverage claim names a set, an image, a class and a status: `exhaustive`,
   `absent` or `partial`. Without a claim, the class is unknown on the image.
2. Coverage stays separate from trust. Trust says how good a box is. Coverage says what
   a missing box means.

### The rules of a set

3. `config/coverage_rules.csv` holds one row per set and class subtree, with a status
   and a reason. The file lives in this repository, as it describes the sources.
4. A coarse class, such as `motor_vehicle.n.01`, gets a row only by a manual decision.
   The lake never derives it from the children of the class.

### The exceptions per image

5. `silver/<set>` writes the claims of the publisher per image, as synsets, in a table
   `coverage`. It writes only the claims that differ from the rule of the set.
6. A claim resolves in this order: the exception of the image, then the rule of the
   set, else unknown.

### The class tree

7. A claim on a class covers its `is_a` descendants only at that class. A set that
   covers `person.n.01` covers a man as a person, not as `man.n.01`.
8. A claim never moves up `is_a`. A claim on `car.n.01` and on `truck.n.01` does not
   cover `motor_vehicle.n.01`.

## Consequences

- Silver writes the claims, and gold and the exports do not read them yet. Later records
  use them for the merge, the export policies and the reviews of curators.
- 80 classes on 118k COCO images is one row in the rules, not 9.5M rows in silver.
- The scope of COCO-WholeBody needs a check before it gets a row.
- This record supersedes rule 4 of ADR 0019.
