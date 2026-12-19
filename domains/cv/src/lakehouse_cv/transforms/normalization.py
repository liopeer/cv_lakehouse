#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Normalise a source's raw images onto the synsets.

`RawImageNormalizer` maps every box onto the synset of its category and clips it to its
image. `silver_writer.write_split` then serialises what it yields.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping

from labelformat.model.bounding_box import BoundingBox

from lakehouse_cv.contract.box_identity import derive_box_id
from lakehouse_cv.contract.config_tables import FALLBACK_CLASS_NAME
from lakehouse_cv.contract.silver_tables import SilverBox, SilverImage
from lakehouse_cv.sources.base import RawImage

MIN_BOX_SIDE_PIXELS = 1e-6


class RawImageNormalizer:
    """Map a source's raw images onto the synsets.

    It maps the category names, clips every box to its image, and drops a box that
    clipping leaves no area. `class_by_source` maps a lower case category onto its
    synset. A category the map omits is not a drop: it falls to `other.n.01`, and
    `source_class` still carries what the source called it. The file names and the
    image dimensions pass through.

    A flagged box is not a dropped box. Silver keeps whatever a source publishes, with
    the flag alongside it, in the `attr_*` columns, and leaves the judgement to whoever
    reads the layer.

    `dropped_box_reasons` and `unmapped_source_classes` fill while
    `normalize_to_silver_images` runs. Read them after the write.
    """

    def __init__(
        self, *, dataset: str, split: str, class_by_source: Mapping[str, str]
    ) -> None:
        self._dataset = dataset
        self._split = split
        self._class_by_source = class_by_source
        self.dropped_box_reasons = Counter[str]()
        self.unmapped_source_classes = Counter[str]()

    def normalize_to_silver_images(
        self, images: Iterable[RawImage]
    ) -> Iterator[SilverImage]:
        self.dropped_box_reasons.clear()
        self.unmapped_source_classes.clear()
        for image in images:
            yield SilverImage(
                file_name=image.file_name,
                width=image.width,
                height=image.height,
                boxes=tuple(self._iter_silver_boxes(image)),
            )

    def _iter_silver_boxes(self, image: RawImage) -> Iterator[SilverBox]:
        box_index = 0
        for source_box_index, raw in enumerate(image.boxes):
            class_name = self._class_by_source.get(raw.source_class.lower())
            if class_name is None:
                self.unmapped_source_classes[raw.source_class] += 1
                class_name = FALLBACK_CLASS_NAME
            box = clip_to_image(
                box=BoundingBox(
                    xmin=raw.xmin, ymin=raw.ymin, xmax=raw.xmax, ymax=raw.ymax
                ),
                width=image.width,
                height=image.height,
            )
            if box is None:
                self.dropped_box_reasons["degenerate_box"] += 1
                continue
            yield SilverBox(
                box_id=derive_box_id(
                    dataset=self._dataset,
                    split=self._split,
                    file_name=image.file_name,
                    source_box_index=source_box_index,
                ),
                box_index=box_index,
                class_name=class_name,
                source_class=raw.source_class,
                x=box.xmin,
                y=box.ymin,
                w=box.xmax - box.xmin,
                h=box.ymax - box.ymin,
                confidence=raw.confidence,
                attrs=dict(raw.attrs),
            )
            box_index += 1


def clip_to_image(*, box: BoundingBox, width: int, height: int) -> BoundingBox | None:
    """Clip a box to its image. Return None when no area is left."""
    xmin = min(max(box.xmin, 0.0), float(width))
    ymin = min(max(box.ymin, 0.0), float(height))
    xmax = min(max(box.xmax, 0.0), float(width))
    ymax = min(max(box.ymax, 0.0), float(height))
    if xmax - xmin < MIN_BOX_SIDE_PIXELS or ymax - ymin < MIN_BOX_SIDE_PIXELS:
        return None
    return BoundingBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)
