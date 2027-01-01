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
from lightning_fabric.plugins.precision.amp import MixedPrecision

# LT-DETR has 300 queries, so it matches no more boxes than that on an image. Each box
# also adds at least two denoising queries to every image of its batch.
DEFAULT_MAX_BOXES_PER_IMAGE = 300
# A face of 16 px in a 4K image is 5 px wide at 1280x800.
DEFAULT_MIN_BOX_SIDE_PX = 4.0


def parse_image_size(text: str) -> tuple[int, int]:
    width, height = text.split("x")
    return int(height), int(width)


def keep_labels_in_full_precision() -> None:
    # With several GPUs, Fabric casts the labels to bf16. A box under 1/256 of the image
    # width can then get a width of 0, and its IoU becomes NaN. Autocast still casts the
    # images. Remove this once lightly-train keeps the labels in full precision.
    MixedPrecision.convert_input = lambda self, data: data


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


def build_transform_args(
    *,
    image_size: tuple[int, int] | None,
    jitter_sizes: list[tuple[int, int]] | None,
    min_box_side_px: float,
) -> dict[str, object]:
    transform_args: dict[str, object] = {"min_bbox_size_px": min_box_side_px}
    if image_size is not None:
        transform_args["image_size"] = image_size
    if jitter_sizes is not None:
        transform_args["scale_jitter"] = {"sizes": jitter_sizes}
    return transform_args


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
        "--image-size",
        type=parse_image_size,
        metavar="WIDTHxHEIGHT",
        help="The input size. The default of the model if not set.",
    )
    parser.add_argument(
        "--jitter-sizes",
        type=parse_image_size,
        metavar="WIDTHxHEIGHT",
        nargs="+",
        help=(
            "The train sizes, each with the same chance. Repeat a size to favour it. "
            "If not set, lightly-train scales its own list with the image size."
        ),
    )
    parser.add_argument(
        "--min-box-side-px",
        type=float,
        default=DEFAULT_MIN_BOX_SIDE_PX,
        help="Drop each train box with a shorter side after the resize.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="The length of the schedule. The default of lightly-train if not set.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="The total over all GPUs. The default of lightly-train if not set.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        help="The dataloader workers per GPU. The default of lightly-train if not set.",
    )
    parser.add_argument(
        "--nan-capture",
        action="store_true",
        help="Halt on the first NaN gradient and save the batch. It slows the run.",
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
    if arguments.steps is not None:
        overrides["steps"] = arguments.steps
    if arguments.batch_size is not None:
        overrides["batch_size"] = arguments.batch_size
    if arguments.num_workers is not None:
        overrides["num_workers"] = arguments.num_workers
    if arguments.nan_capture:
        overrides["debug_args"] = {"nancapture": {"enabled": True}}
    if arguments.resume:
        overrides["resume_interrupted"] = True
    keep_labels_in_full_precision()
    lightly_train.train_object_detection(
        out=arguments.out,
        model=arguments.model,
        data=data,
        transform_args=build_transform_args(
            image_size=arguments.image_size,
            jitter_sizes=arguments.jitter_sizes,
            min_box_side_px=arguments.min_box_side_px,
        ),
        **overrides,
    )


if __name__ == "__main__":
    main()
