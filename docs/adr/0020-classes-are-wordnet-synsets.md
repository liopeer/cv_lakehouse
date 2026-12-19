<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0020: The classes are WordNet synsets

- Status: accepted. The layer names of rules 8 and 9 are superseded by 0021.
- Date: 2026-12-06

## Context

ADR 0019 holds six classes in CSV files. The sources publish far more: 80 classes in
COCO, 1203 in LVIS and 600 in Open Images. Every other category falls to `other`. The
lake keeps the information in the richest form, and a use case such as an export picks
its classes.

The sources name one thing in different ways. COCO says `car`, LVIS says
`car_(automobile)`, and Open Images says `/m/0k4j`. A merge of two sets on one image
needs one class for the three.

LVIS names each category with a WordNet 3.0 synset, such as `car.n.01`.

## Decision

### The class key

1. A class is a WordNet 3.0 synset, keyed by its nltk name, such as `person.n.01`.
2. A class that WordNet lacks is a custom class in the same form, such as LVIS's
   `stop_sign.n.01`. A custom class names one WordNet parent.
3. `classes` holds every class that a source maps to, and every WordNet ancestor of
   it. It holds `display_name`, `description` and `origin`, `wordnet` or `custom`.
   The column `class_id` of ADR 0019 goes away.

### The relations

4. `is_a` comes from the WordNet hypernyms, and from the parent of a custom class.
5. `part_of` comes from a decision file.
6. `grouped_in` comes from the box hierarchy of Open Images. It groups by use. A knife
   is grouped in Weapon and in Kitchen utensil.
7. The Open Images hierarchy does not enter `is_a`. It disagrees with WordNet on 266 of
   670 pairs, and it holds errors such as a teddy bear under Bear.

### The inputs

8. The asset `reference/wordnet` downloads Princeton WordNet 3.0. It follows the rules
   of bronze in the layer `reference`.
9. `reference/classes` reads WordNet, the LVIS categories in bronze, and the Open
   Images hierarchy in bronze.
10. The CSV files in git hold only decisions:
    - `source_class_map.csv`: the class of each category of a source that names no
      synset, with `mapped_by` set to `lvis_name`, `wordnet_name` or `manual`.
    - `custom_classes.csv`: the custom classes and their parents.
    - `part_of_edges.csv` and `target_classes.csv`.
11. The LVIS categories map to their own synsets, with `mapped_by` set to `source`.
12. This record supersedes rules 1, 3, 5, 7 and 10 of ADR 0019, and adds
    `grouped_in` to rule 2. The other rules of ADR 0019 stay.

### An excerpt

An arrow points from the child to the parent. A solid arrow is `is_a`, a dashed arrow
is `part_of`, and a dotted arrow with a label is `grouped_in`. Each chain skips steps
of WordNet.

```mermaid
flowchart BT
    man["man.n.01"] --> adult["adult.n.01"] --> person["person.n.01"]
    person --> entity["entity.n.01"]
    face["face.n.01"] -. part_of .-> head["head.n.01"]
    head -. part_of .-> person
    face --> body_part["body_part.n.01"] --> entity
    plate["license_plate.n.01"] --> artifact["artifact.n.01"] --> entity
    knife["knife.n.01"] --> tool["tool.n.01"] --> artifact
    knife -. grouped_in .-> weapon["weapon.n.01"]
    knife -. grouped_in .-> utensil["kitchen_utensil.n.01"]
    car["car.n.01"] --> vehicle["wheeled_vehicle.n.01"] --> artifact
    car -. grouped_in .-> land["land_vehicle.n.01 (custom)"]
```

## Consequences

- The vocabulary holds about 2300 classes, with every ancestor up to `entity.n.01`.
- A query for a coarse class follows `is_a`. A query for a group follows `grouped_in`.
- A new source maps its categories to synsets. A source that names synsets needs no
  decision.
- A wrong sense is a one-line change in `source_class_map.csv`, and a review sees it.
- The LVIS synonyms are not trusted alone. LVIS lists `man` as a synonym of person, so
  Open Images `Man` maps to `man.n.01` by a decision.
- COCO and LVIS share images, so they keep LVIS's synset where both name a thing.
  COCO's `cow` is `beef.n.01`, as in LVIS.
- Silver still writes the classes of `CanonicalClass`. A later step moves silver onto
  these tables.
