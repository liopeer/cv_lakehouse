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
from lakehouse_cv.contract.coverage_rules import CoverageStatus
from lakehouse_cv.contract.silver_tables import SilverBox, SilverCoverage, SilverImage
from lakehouse_cv.sources.base import RawCoverage, RawImage

# Two categories on one synset give one claim: the first status of this order.
COVERAGE_PRECEDENCE = (
    CoverageStatus.PARTIAL,
    CoverageStatus.EXHAUSTIVE,
    CoverageStatus.ABSENT,
)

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

    A claim of the publisher maps onto the synset of its category. A claim on a
    category that the map omits drops, as `other.n.01` claims nothing.

    `dropped_box_reasons`, `unmapped_source_classes` and `unmapped_coverage_classes`
    fill while `normalize_to_silver_images` runs. Read them after the write.
    """

    def __init__(
        self, *, dataset: str, split: str, class_by_source: Mapping[str, str]
    ) -> None:
        self._dataset = dataset
        self._split = split
        self._class_by_source = class_by_source
        self.dropped_box_reasons = Counter[str]()
        self.unmapped_source_classes = Counter[str]()
        self.unmapped_coverage_classes = Counter[str]()

    def normalize_to_silver_images(
        self, images: Iterable[RawImage]
    ) -> Iterator[SilverImage]:
        self.dropped_box_reasons.clear()
        self.unmapped_source_classes.clear()
        self.unmapped_coverage_classes.clear()
        for image in images:
            yield SilverImage(
                file_name=image.file_name,
                width=image.width,
                height=image.height,
                boxes=tuple(self._iter_silver_boxes(image)),
                coverage=self._map_coverage(image.coverage),
            )

    def _map_coverage(
        self, claims: Iterable[RawCoverage]
    ) -> tuple[SilverCoverage, ...]:
        status_by_class: dict[str, CoverageStatus] = {}
        for claim in claims:
            class_name = self._class_by_source.get(claim.source_class.lower())
            if class_name is None:
                self.unmapped_coverage_classes[claim.source_class] += 1
                continue
            current = status_by_class.get(class_name)
            if current is None or COVERAGE_PRECEDENCE.index(
                claim.status
            ) < COVERAGE_PRECEDENCE.index(current):
                status_by_class[class_name] = claim.status
        return tuple(
            SilverCoverage(class_name=class_name, status=status.value)
            for class_name, status in sorted(status_by_class.items())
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
