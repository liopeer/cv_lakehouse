<!--
SPDX-License-Identifier: MIT
Copyright (c) 2025–2026 Lionel Peer
-->
# ADR 0025: The settings live in the deployment repository

- Status: accepted. Rules 2 and 4 on `studio.yaml` and `config/studio` are superseded by 0038.
- Date: 2026-12-19

## Context

The merge in gold needs the trust of each annotation set and the IoU thresholds. The
exports need one spec per export. LightlyStudio needs the classes that it shows. The
owner of a deployment changes these values more often than the code.

The class tables and the coverage rules are decisions about the content of the
datasets. They stay in this repository, as ADR 0019 and ADR 0031 decide.

ADR 0022 says that an input from outside the DAG is pinned where it enters. ADR 0015
says that every asset is a pure function of its inputs.

## Decision

1. The deployment repository holds the settings. It mounts them as files into the code
   server and into every run pod, never into the daemon.
2. `CV_LAKEHOUSE_SETTINGS_DIR` names the directory of `trust.yaml` and `studio.yaml`.
3. `CV_LAKEHOUSE_EXPORT_SPECS_DIR` names the directory of the export specs, one
   `<name>.yaml` each. Unset means `<settings_dir>/export_specs`.
4. One asset enters each file: `config/trust`, `config/studio`, and `config/export_specs`
   with one dynamic partition per spec.
5. The asset validates the file with a pydantic model. A key that a mapping repeats
   fails the run.
6. The canonical content is the validated model as sorted JSON, defaults included.
7. The sha256 of the canonical content is the build id and the data version.
8. The asset copies the canonical content to `config/<name>/builds/<sha256>/settings.json`.
   An export spec goes to `config/export_specs/<spec>/builds/<sha256>/`.
9. A downstream asset reads only that copy, by the build id that Dagster recorded. The
   read verifies the content against the id.
10. The sensor `settings_sensor` reads the files every 60 seconds. It requests a run
    when the canonical sha256 differs from the last data version. It adds a partition
    for a new spec, and never deletes one.
11. The sensor starts stopped. The owner turns it on after the first deploy.
12. `dev/settings/` holds the example that the tests and local runs use. It is not a
    default of production.

## Consequences

- A comment, a new key order or new spaces in a file rebuild nothing.
- A new default in the code changes the canonical content, so the settings rebuild.
- A settings change in the deployment repository reaches the lake only through a run of
  the asset. A run that started before it keeps the old build.
- A spec that loses its file keeps its partition and its builds. The sensor logs it.
- A Kubernetes ConfigMap takes up to a minute to reach a mounted file. The sensor sees
  the change at its next tick after that.
