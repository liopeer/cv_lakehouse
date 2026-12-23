#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Train an object detector on an export release with the defaults of lightly-train."""

import argparse
import json
from collections import Counter
from pathlib import Path

import lightly_train
import yaml

# D-FINE adds two denoising queries per box, and self-attention grows with the square of
# the queries. Above 100 boxes, the gradients of a crowd image turn NaN on dlmachine.
DEFAULT_MAX_BOXES_PER_IMAGE = 100


def write_annotations_without_crowds(
    *, annotations: Path, target: Path, max_boxes_per_image: int
) -> int:
    coco = json.loads(annotations.read_text())
    boxes_per_image = Counter(box["image_id"] for box in coco["annotations"])
    crowds = {
        image_id
        for image_id, num_boxes in boxes_per_image.items()
        if num_boxes > max_boxes_per_image
    }
    coco["images"] = [image for image in coco["images"] if image["id"] not in crowds]
    coco["annotations"] = [
        box for box in coco["annotations"] if box["image_id"] not in crowds
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(coco))
    return len(crowds)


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
    parser.add_argument(
        "--max-boxes-per-image",
        type=int,
        default=DEFAULT_MAX_BOXES_PER_IMAGE,
        help="Leave out each train image with more boxes.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="The default of lightly-train if not set.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        help="The dataloader workers. The default of lightly-train if not set.",
    )
    parser.add_argument(
        "--nan-capture",
        action="store_true",
        help="Halt on the first NaN gradient and save the batch, instead of a skip.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the interrupted run in OUT from its last checkpoint.",
    )
    arguments = parser.parse_args()
    data = yaml.safe_load(arguments.data_config.read_text())["data"]
    # The release stays as fetched. The filtered copy sits beside the run directory,
    # because lightly-train owns the run directory.
    train_annotations = (
        arguments.out.with_name(f"{arguments.out.name}_data") / "train.json"
    )
    num_crowds = write_annotations_without_crowds(
        annotations=Path(data["train"]["annotations"]),
        target=train_annotations,
        max_boxes_per_image=arguments.max_boxes_per_image,
    )
    print(
        f"Left out {num_crowds} train images with more than "
        f"{arguments.max_boxes_per_image} boxes."
    )
    data["train"]["annotations"] = str(train_annotations)
    overrides = {}
    if arguments.batch_size is not None:
        overrides["batch_size"] = arguments.batch_size
    if arguments.num_workers is not None:
        overrides["num_workers"] = arguments.num_workers
    if arguments.nan_capture:
        overrides["debug_args"] = {"nancapture": {"enabled": True}}
    if arguments.resume:
        overrides["resume_interrupted"] = True
    lightly_train.train_object_detection(
        out=arguments.out, model=arguments.model, data=data, **overrides
    )


if __name__ == "__main__":
    main()
