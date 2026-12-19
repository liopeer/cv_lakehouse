<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0033: The is_a and part_of edges form no cycle together

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0019 rule 2 gives the meaning of the edges. An `is_a` edge names the same box at a
coarser class. A `part_of` edge names a different box that lies inside the parent box.
Rule 2 also says that the edges of each relation form no cycle.

`config/part_of_edges.csv` names the parts of faces, heads, persons and vehicles. The
sources label these classes at different depths of WordNet. Open Images labels
`human_head.n.01`, and COCO-WholeBody labels its hands as `left.n.03` and `right.n.05`.

A cycle over both relations is possible while each relation has none, such as
`man is_a person` with `person part_of man`.

## Decision

1. A `part_of` edge also holds for the `is_a` descendants of each end. A
   `human_head.n.01` box is a `head.n.01` box, so it lies inside a `person.n.01` box.
2. The `is_a` and `part_of` edges together form no cycle. Such a cycle puts a box
   inside itself.
3. `grouped_in` stays out of rule 2. It groups by use, not by space.
4. Each end of a `part_of` edge is a class. Otherwise `config/classes` fails.
5. A `part_of` edge never merges two boxes.

## Consequences

- One edge covers the classes of every source below its ends. The CSV file stays short.
- `config/classes` fails on a mixed cycle. It reports that cycle only when neither
  relation has a cycle of its own.
- A check of the parts in gold reads the closure of each end over `is_a` descendants.
