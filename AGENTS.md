<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# AGENTS.md

## Project

This is a uv workspace of Dagster projects. It has one lock file, `uv.lock`.

| Directory | Content |
| --- | --- |
| `packages/lakehouse_core/` | The code that knows no domain: bronze, layer paths, manifests, `TableSpec`. |
| `domains/cv/` | The computer vision domain, the package `lakehouse_cv`. One Dagster code location. |
| `studio/` | LightlyStudio and its sync. A member of the workspace, with its own images. |
| `triton/` | The embedding server. It is outside the workspace, and has its own lock. |
| `train/` | The training scripts. It is outside the workspace, and has its own lock. |
| `docs/adr/` | The architecture decision records. |
| `tests/` | The tests that check the whole repository. |

Assets, jobs, schedules and sensors of a domain go in `domains/<name>/src/<package>/defs/`.
Dagster loads that folder automatically. The tests of a package go in its own `tests/`.

## Domains

A domain is one package under `domains/`. It has these parts:

| Part | Content |
| --- | --- |
| `contract/` | What each layer holds: schemas, `TableSpec`s, manifests, vocabularies, ids. |
| `sources/` | One reader per publisher. |
| `transforms/` | The code that fills silver and gold. |
| `defs/` | The Dagster wiring. It decides nothing about the content. |

`lakehouse_cv/config/` holds the decision CSV files of the CV domain: the class map, the
custom classes, the edges, the target classes and the coverage rules.

Follow these import rules. `tests/test_import_direction.py` checks them.

- Core imports no domain.
- A domain imports itself and core. No domain imports another domain.
- `contract/` imports only the standard library, pyarrow, pydantic, upath, core and
  `contract/`.
- Only `defs/` and `definitions.py` import `defs/`.

Move code into core only when a second domain uses it with the same meaning.

## ADRs

Before you change a boundary between packages, layers or deployments, read `docs/adr/`.
If the change makes a new decision, add a record in the same pull request. Do not
edit an accepted record. Supersede it with a new one.

## Plan

The plan for the next milestones is at
https://claude.ai/artifact/GWDRokvQsdT6TBSFxBXHwV. Read it before you start a
milestone. It is private to its owner.

## Layers

ADR 0021 gives each layer one job.

| Layer | Job |
| --- | --- |
| bronze | Pin the raw annotations of a publisher. |
| silver | Normalise one annotation set. Never read another set. |
| gold | Merge every annotation set on the same pixels. |
| exports | Sample gold for an export spec, with its target classes. |

The groups `config`, `media` and `studio` sit beside the layers. `config` holds the
classes, the coverage rules, the trust and the export specs. `media` holds the image
hashes and the vectors. `studio` holds the event files of the curators (ADR 0028).

## Outside inputs

An input from outside the DAG enters through one asset that pins it (ADR 0022). This
applies in every group.

- Pin every file to a size and a checksum, and verify it.
- If a later listing disagrees with a pin, fail the run.
- Never change or delete a pinned file.
- Download the files, or link a complete copy. A linked copy must hold every published
  part, or the link fails.
- Read the files only through the manifest of the build that Dagster recorded.

An asset `studio/<group>_events` lists its files at run time. Its files are the event
files that the LightlyStudio export publishes. Take the size, the checksum and the schema
version of each file from the listing.

## Bronze

Bronze pins a dataset exactly as its publisher distributes it. Many use cases read it,
so bronze decides nothing about the content.

- Pin every file that the publisher publishes. Skip nothing, such as a split without
  labels or an evaluation kit.
- Do not rewrite, filter, re-encode or rename a file.
- Reproduce a manual download: each file at its published name, each archive unpacked
  beside itself.
- Keep every archive after it is unpacked.
- Put every decision about the content in silver.

A source lists its files in `published_files`. It holds no download code.

## Commands

Use the Makefile. Do not call `uv run`, `ruff`, `pyrefly` or `pytest` directly.

| Command | Action |
| --- | --- |
| `make sync` | Install dependencies from the lock file. |
| `make format` | Format the code, and add the licence headers. |
| `make lint` | Report lint problems. |
| `make lint-fix` | Fix lint problems. |
| `make typecheck` | Check the types. |
| `make test` | Run the unit tests. |
| `make defs` | Validate the Dagster definitions. |
| `make check` | Run every check. |
| `make dev` | Start the Dagster UI on port 3000. |
| `make api` | Serve gold over HTTP on port 8000. |
| `make image` | Build the Dagster code location image. |

Run `make check` before you finish a task.

After a change under `studio/` or to `uv.lock`, also run `make -C studio test`. It
needs Docker, for a Postgres with pgvector.

## Commits

Write every commit as a Conventional Commit. release-please reads the commits to pick
the next version and to write the changelog.

- Squash merge every pull request. The PR title becomes the commit, so the title is
  what counts.
- Use one of these types: `feat`, `fix`, `perf`, `refactor`, `docs`, `build`, `ci`,
  `test`, `style`, `chore` or `revert`.
- Start the subject in lower case, and end it without a period.
- For a breaking change, write `!` after the type, or a `BREAKING CHANGE:` footer.

## Releases

The app, `triton/` and `studio/` release independently. A commit under `triton/` goes
into the next `triton` release, and a commit under `studio/` into the next `studio`
release. Any other commit goes into the next app release.

- release-please keeps one release PR open for each of them. Merging it tags the
  release and publishes the image.
- Do not edit a version, a changelog or `.release-please-manifest.json` by hand.

## Licence headers

Every source file starts with the MIT header in `dev/licenseheader_lionelpeer.tmpl`.
`make format` adds it, and `make check` fails on a file without it. An `__init__.py`
stays empty and gets no header.

Leave a blank line between the header and a comment under it. Otherwise `make format`
takes the comment for a part of the header, and deletes it.

## Dependencies

To add a dependency to a member, run `uv add --package <member> <package>`, such as
`uv add --package lakehouse-cv duckdb`. To add a development dependency, run
`uv add --dev <package>` at the root. Both commands update `uv.lock`. Commit `uv.lock`.

Every Makefile target uses `--frozen`. If the lock file is out of date, the targets fail.
Run `make lock` to update it.

## Packages

Every `__init__.py` file stays empty. A module that other code imports lives in a named
file, not in the package root. Import the file, not the package.

## Protocols

A class that satisfies a Protocol inherits it. The type checker then verifies the class
where it is written, not only where it is used.

## Self

A method that returns an instance of its own class annotates the return type `Self`. A
subclass then gets its own type back. A constructor that needs `Self` is a `classmethod`,
not a `staticmethod`, and it builds the instance with `cls`.

## Calls

Pass every argument by keyword. A call that passes one argument passes it positionally.

```python
write_manifest(path=silver_dir / SILVER_MANIFEST, manifest=manifest)
read_image_size(path)
```

A class, a dataclass and a pydantic model are called the same way.

Some callees take no keyword. Pass those arguments positionally:

- A parameter that is positional-only, such as in `min`, `isinstance`, `zip`,
  `dict.get`, `dataclasses.replace` and `np.concatenate`.
- A function that collects `*args`, such as `parser.add_argument` and
  `ThreadPoolExecutor.map`.

Do not write `*args` in a new function. Take one sequence, so a caller can name it.

Where a new function takes three or more parameters, write `*` before them. The
signature then rejects a positional call, as `write_split` and `_embed_split` do.

## Naming

A name describes what the thing is. A function name describes what the function does.

Write a name that makes a docstring unnecessary. If a docstring repeats the name, delete
the docstring.

- Start a function name with a verb. Write `detect_materialized_splits`, not
  `materialized_splits`.
- An accessor and an alternative constructor name the value instead. Write
  `bronze_dir`, and write `Crop.rounded_to_pixels`.
- Qualify a name that fits any object. Write `class_registry`, not `registry`.
- Name a function for its action, not for the property it tests. Write
  `reject_repeated_names`, not `unique`.
- Give one name one meaning in the whole package. Do not reuse a function name for a
  property or a variable.

## Comments and documentation

Write the absolute minimum. Prefer clear code over a comment.

Delete a comment that repeats the code. Write a comment only for a decision that the code
cannot show, such as a workaround or a non-obvious constraint.

Follow SimpleEnglish (https://github.com/AminBlg/SimpleEnglish) for all prose:

- Maximum 20 words per instruction. Maximum 25 words per description.
- Put the condition before the command.
- Use simple tenses and the active voice.
- Do not use should, would, may or might.
- One word has one meaning in the whole document.
- Keep the articles. Keep the word that.
- Do not use a bold lead-in. Do not write a heading of more than two sentences.
- State the fact, not its importance.
- Do not use an em-dash.
