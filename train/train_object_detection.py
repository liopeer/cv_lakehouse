#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Train an object detector on an export release with the defaults of lightly-train."""

import argparse
from pathlib import Path

import lightly_train
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-config",
        type=Path,
        required=True,
        help="The config that `cv-lakehouse-fetch-release --print-config` printed.",
    )
    parser.add_argument("--out", type=Path, required=True, help="The run directory.")
    parser.add_argument("--model", default="ltdetrv2-s-coco")
    arguments = parser.parse_args()
    data = yaml.safe_load(arguments.data_config.read_text())["data"]
    lightly_train.train_object_detection(
        out=arguments.out, model=arguments.model, data=data
    )


if __name__ == "__main__":
    main()
