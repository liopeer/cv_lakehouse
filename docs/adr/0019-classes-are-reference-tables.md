<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0019: The classes are reference tables

- Status: accepted. Rules 1, 3, 5, 7 and 10 are superseded by 0020. Rule 4 is superseded by 0023. The layer names of rules 7 and 9 are superseded by 0021.
- Date: 2026-12-06

## Context

`CanonicalClass` in `contract/class_registry.py` holds six classes. Each source maps
its own categories onto them in `category_map`, in code. Every other category falls to
`other`.

- The vocabulary is too small, and it is flat. It holds no relation between classes,
  such as a man that is a person, or a head that is a part of a person.
- The classes are data, but they live in code. A reader outside Python sees them only
  through the gold API.

## Decision

The classes are reference tables. A new layer `reference` holds them.

### The tables

1. `classes`: one row per class. The key is `class_name`. The columns are
   `description` and `is_target`.
2. `class_edges`: one row per relation, with `child`, `parent` and `relation`. A
   relation is `is_a` or `part_of`.
   - `is_a` names the same box at a coarser class. A `man` box is a `person` box.
   - `part_of` names a different box that lies inside the parent box. A `face` box
     lies inside a `head` box.
   - The edges of each relation form no cycle.
3. `source_class_map`: one row per category of a source, with `dataset`,
   `source_class` and `class_name`. A category without a row falls to `other`.
4. No table says which classes a source labels in full. A missing box is not a
   negative. A later record adds such a table when training or eval needs it.

The first CSV files give this graph. An arrow points from the child to the parent. A
solid arrow is `is_a`, and a dashed arrow is `part_of`. The first files hold no `is_a`
edge.

```mermaid
flowchart BT
    face -. part_of .-> head
    head -. part_of .-> person
    license_plate
    text
    other
```

### The files

5. The tables are CSV files in git, under `domains/cv/src/lakehouse_cv/reference/`.
   The image of the code location then holds them. A change goes through a pull
   request.
6. `contract/` holds the schema and the `TableSpec` of each table. The rows leave
   `contract/`.
7. The asset `reference/classes` reads the CSV files and checks them. It writes them
   as Parquet to `reference/classes/builds/<id>/`. The id is a digest of the code
   version and the CSV files.
8. The asset reports that id as its data version. Silver and gold declare it as an
   input, so their build ids include it, as ADR 0015 rule 4 asks.
9. `Layer` in core gains `REFERENCE`.

### The ids

10. Until a later record decides on the class ids, `classes` keeps a `class_id`
    column with the values of `CanonicalClass`.

## Consequences

- A change to a CSV file changes the reference build, and Dagster marks silver and
  gold stale.
- A new class costs a silver rebuild, not a download, as silver keeps `source_class`.
- `CanonicalClass`, `category_map`, `default_class` and `TARGET_CLASS_NAMES` go away.
- A reader outside Python reads the classes from the lake.
- The classes are not published outside the repository. A later record can publish
  them as a dataset of their own.
- This record moves the rows of the class vocabulary out of `contract/`. The rest of
  ADR 0004 stays.
