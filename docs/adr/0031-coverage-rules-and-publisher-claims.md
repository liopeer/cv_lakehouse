<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0031: Coverage rules name the classes of a set, and silver writes the claims of the publisher as published

- Status: accepted
- Date: 2026-12-19

## Context

ADR 0023 decides the coverage claims, the rules of a set and the exceptions per image.
It leaves these questions open:

- A set such as LVIS maps about 1200 categories. A rule per class is too many rows.
- The rules and the classes come from one folder. A change of a rule must not mark the
  classes stale.
- Silver can write only the claims that differ from the rule. Then silver reads the
  rules, and a change of a rule rebuilds silver.
- ADR 0023 asks for a check of the scope of COCO-WholeBody.

## Decision

### The rules

1. A row of `config/coverage_rules.csv` names a set, a class, a status and a reason.
   The class `*` stands for every class that `source_class_map` maps the set to.
2. A row that names a class wins over the `*` row of its set.
3. Every set has at least one rule. A rule names a known set, a known class, a known
   status and a reason.
4. The asset `config/coverage_rules` expands `*` on one build of `config/classes`,
   checks the rows, and writes `config/coverage_rules/builds/<id>/coverage_rules.parquet`.
   The id is a digest of the code version, the CSV file and the build of the classes.
5. The rules are an asset of their own. A change of a rule leaves the data version of
   `config/classes` as it is.

The first rules:

| Set | Class | Status | Reason |
| --- | --- | --- | --- |
| coco | `*` | exhaustive | COCO labels its 80 categories on every image. |
| coco_wholebody | `person.n.01` | exhaustive | The person boxes are the boxes of COCO. |
| coco_wholebody | `face.n.01` | partial | A face has a box only where `face_valid` is set. |
| coco_wholebody | `left.n.03`, `right.n.05` | partial | A hand has a box only where its flag is set. |
| lvis | `*` | partial | LVIS is federated. Silver writes its claims per image. |
| open_images | `*` | partial | Open Images boxes only verified labels. Silver writes them per image. |
| wider_face, pp4av, textocr, hiertext | `*` | exhaustive | Each set boxes its own classes in full. |

### The claims in silver

6. Silver does not read the rules. It writes every claim that the publisher makes per
   image, also a claim that equals the rule. This supersedes the words "only the claims
   that differ from the rule of the set" in rule 5 of ADR 0023.
7. Silver writes these claims:

   | Set | Publisher field | Claim |
   | --- | --- | --- |
   | lvis | `neg_category_ids` | absent |
   | lvis | `not_exhaustive_category_ids` | partial |
   | lvis | a category with a box on the image, and not in the other lists | exhaustive |
   | open_images | a verified image label with confidence 1 | exhaustive |
   | open_images | a verified image label with confidence 0 | absent |
   | open_images | a group-of box | partial |
   | coco, coco_wholebody | a crowd box | partial |

8. Silver maps each claim to the synset of its category. Two categories on one synset
   give one claim, in this order: partial, then exhaustive, then absent.
9. Silver drops a claim on a category that `source_class_map` does not map, and counts
   it.
10. Silver writes a claim only for an image that it holds.

## Consequences

- A change of a rule rebuilds `config/coverage_rules`, and no silver.
- Silver stays a function of its own set and the classes, as ADR 0021 asks.
- A reader resolves a claim as ADR 0023 rule 6 says: the claim of the image, then the
  rule of the set, else unknown.
- Silver holds more rows than the exceptions alone. LVIS and Open Images hold some
  claims per image, which is small next to the boxes.
- A new set needs a rule before `config/coverage_rules` succeeds.
