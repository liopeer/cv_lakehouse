#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Embed each class as text: one prompt per class and template."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from lakehouse_cv.contract.class_embeddings import CLASS_EMBEDDING_SCHEMA
from lakehouse_cv.contract.config_tables import ClassOrigin
from lakehouse_cv.contract.silver_tables import EMBEDDING_COLUMN
from lakehouse_cv.transforms.embeddings import EMBEDDING_MODEL, TextEmbedder

# Bump it when a change to the prompts or the tokeniser changes a vector.
TEXT_EMBEDDING_VERSION = "1"

DISPLAY_NAME_TEMPLATE = "display_name"
GLOSS_TEMPLATE = "gloss"
PROMPT_TEMPLATES: dict[str, str] = {
    DISPLAY_NAME_TEMPLATE: "a photo of a {display_name}",
    GLOSS_TEMPLATE: "a photo of a {display_name}, {description}",
}


@dataclass(frozen=True)
class ClassPrompt:
    class_name: str
    template: str
    prompt: str


def build_class_prompts(classes: pa.Table) -> list[ClassPrompt]:
    """Write a prompt per class and template, sorted by class and template.

    A custom class gets no gloss prompt: its description names the publisher, not the
    thing.
    """
    prompts: list[ClassPrompt] = []
    for row in sorted(classes.to_pylist(), key=lambda row: row["class_name"]):
        for template, text in PROMPT_TEMPLATES.items():
            if template == GLOSS_TEMPLATE and (
                row["origin"] != ClassOrigin.WORDNET or not row["description"]
            ):
                continue
            prompts.append(
                ClassPrompt(
                    class_name=row["class_name"],
                    template=template,
                    prompt=text.format(
                        display_name=row["display_name"],
                        description=row["description"],
                    ),
                )
            )
    return prompts


def embed_class_prompts(
    *, prompts: Sequence[ClassPrompt], embedder: TextEmbedder
) -> pa.Table:
    vectors = embedder.embed_texts([prompt.prompt for prompt in prompts])
    count, dimension = vectors.shape
    embeddings = pa.ListArray.from_arrays(
        offsets=pa.array(np.arange(count + 1, dtype=np.int32) * dimension),
        values=pa.array(vectors.reshape(-1)),
    )
    return pa.Table.from_pydict(
        mapping={
            "class_name": [prompt.class_name for prompt in prompts],
            "template": [prompt.template for prompt in prompts],
            "prompt": [prompt.prompt for prompt in prompts],
            "embedding_model": [EMBEDDING_MODEL] * count,
            "embedding_version": [TEXT_EMBEDDING_VERSION] * count,
            EMBEDDING_COLUMN: embeddings,
        },
        schema=CLASS_EMBEDDING_SCHEMA,
    )
