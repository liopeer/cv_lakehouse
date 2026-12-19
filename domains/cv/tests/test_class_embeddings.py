#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The class prompts, their vectors, and the asset that writes them."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray
from upath import UPath

from lakehouse_core.parquet_files import read_parquet_table
from lakehouse_cv.contract.class_embeddings import (
    CLASS_EMBEDDING_SCHEMA,
    class_embeddings_file,
)
from lakehouse_cv.contract.config_tables import CLASS_SCHEMA
from lakehouse_cv.contract.manifests import ClassEmbeddingsManifest, build_dir
from lakehouse_cv.defs import class_embeddings as class_embeddings_defs
from lakehouse_cv.defs import config
from lakehouse_cv.defs.resources import CvLakeResource
from lakehouse_cv.transforms import class_embeddings, embeddings
from lakehouse_cv.transforms.class_embeddings import (
    ClassPrompt,
    build_class_prompts,
    embed_class_prompts,
)
from lakehouse_cv.transforms.embeddings import EMBEDDING_DIMENSION, TritonEmbedder
from lakehouse_cv.transforms.layer_builds import read_build_manifest
from tests.fakes import FakeEmbedder, FakeTritonClient
from tests.fixtures import make_wordnet, write_class_decisions
from tests.lake_runs import materialize_bronze_links, materialize_wordnet, run_assets

CLASSES = pa.Table.from_pylist(
    mapping=[
        {
            "class_name": "person.n.01",
            "display_name": "person",
            "description": "a human being",
            "origin": "wordnet",
            "is_target": True,
        },
        {
            "class_name": "cake_stand.n.01",
            "display_name": "cake stand",
            "description": "An Open Images class: Cake stand",
            "origin": "custom",
            "is_target": False,
        },
    ],
    schema=CLASS_SCHEMA,
)


def test_a_wordnet_class_gets_a_gloss_prompt_and_a_custom_class_does_not() -> None:
    assert build_class_prompts(CLASSES) == [
        ClassPrompt(
            class_name="cake_stand.n.01",
            template="display_name",
            prompt="a photo of a cake stand",
        ),
        ClassPrompt(
            class_name="person.n.01",
            template="display_name",
            prompt="a photo of a person",
        ),
        ClassPrompt(
            class_name="person.n.01",
            template="gloss",
            prompt="a photo of a person, a human being",
        ),
    ]


def test_a_wordnet_class_without_a_gloss_gets_no_gloss_prompt() -> None:
    classes = pa.Table.from_pylist(
        mapping=[
            {
                "class_name": "thing.n.99",
                "display_name": "thing",
                "description": "",
                "origin": "wordnet",
                "is_target": False,
            }
        ],
        schema=CLASS_SCHEMA,
    )

    assert build_class_prompts(classes) == [
        ClassPrompt(
            class_name="thing.n.99",
            template="display_name",
            prompt="a photo of a thing",
        )
    ]


def test_the_prompts_go_to_triton_as_text_and_come_back_as_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeTritonClient()
    monkeypatch.setattr(
        target=embeddings.grpcclient,
        name="InferenceServerClient",
        value=lambda url: client,
    )
    prompts = build_class_prompts(CLASSES)

    table = embed_class_prompts(prompts=prompts, embedder=TritonEmbedder("fake:0"))

    (request,) = client.requests
    assert request["TEXT"] == [prompt.prompt.encode() for prompt in prompts]
    assert table.schema == CLASS_EMBEDDING_SCHEMA
    assert table.column("template").to_pylist() == [
        "display_name",
        "display_name",
        "gloss",
    ]
    assert set(table.column("embedding_model").to_pylist()) == {"mobileclip_s0"}
    vectors = np.asarray(table.column("embedding").to_pylist(), dtype=np.float32)
    assert vectors.shape == (3, EMBEDDING_DIMENSION)
    assert vectors[2, 2] == 1.0


def test_no_prompt_gives_an_empty_table() -> None:
    table = embed_class_prompts(prompts=[], embedder=FakeEmbedder())

    assert table.num_rows == 0
    assert table.schema == CLASS_EMBEDDING_SCHEMA


class _UnreachableEmbedder(FakeEmbedder):
    def embed_texts(self, texts: Sequence[str]) -> NDArray[np.float32]:
        raise ConnectionError("Triton does not answer.")


def _with_triton(lake: CvLakeResource) -> CvLakeResource:
    return CvLakeResource(
        root=lake.root,
        download_workers=lake.download_workers,
        request_timeout_seconds=lake.request_timeout_seconds,
        triton_url="fake:0",
    )


def _materialize_classes(
    *,
    lake: CvLakeResource,
    bronze_sources: dict[str, UPath],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        target=config,
        name="CONFIG_CSV_DIR",
        value=write_class_decisions(tmp_path / "decisions"),
    )
    materialize_bronze_links(lake=lake, sources=bronze_sources)
    materialize_wordnet(lake=lake, wordnet_dir=make_wordnet(tmp_path / "wordnet"))
    assert run_assets(lake=lake, assets=[config.config_classes]).success


def test_the_asset_writes_a_vector_per_prompt_and_then_reuses_the_build(
    lake: CvLakeResource,
    bronze_sources: dict[str, UPath],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _materialize_classes(
        lake=lake,
        bronze_sources=bronze_sources,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    embedder = FakeEmbedder()
    monkeypatch.setattr(
        target=class_embeddings_defs,
        name="TritonEmbedder",
        value=lambda url: embedder,
    )
    triton_lake = _with_triton(lake)

    first = run_assets(
        lake=triton_lake, assets=[class_embeddings_defs.config_class_embeddings]
    )
    texts_after_first = len(embedder.texts)
    # Without a Triton URL: a whole build needs no server.
    second = run_assets(
        lake=lake, assets=[class_embeddings_defs.config_class_embeddings]
    )

    [first_event] = first.get_asset_materialization_events()
    [second_event] = second.get_asset_materialization_events()
    assert first_event.materialization.metadata["is_reused"].value is False
    assert second_event.materialization.metadata["is_reused"].value is True
    assert len(embedder.texts) == texts_after_first
    layer_dir = lake.paths.config_dir("class_embeddings")
    manifest = read_build_manifest(
        path=layer_dir / "_class_embeddings.json", model=ClassEmbeddingsManifest
    )
    assert manifest is not None
    table = read_parquet_table(
        class_embeddings_file(
            build_dir(layer_dir=layer_dir, build_id=manifest.build_id)
        )
    )
    assert table.column("prompt").to_pylist() == embedder.texts
    assert "a photo of a person" in embedder.texts
    assert table.num_rows == first_event.materialization.metadata["num_prompts"].value


def test_the_asset_fails_without_a_triton_url(
    lake: CvLakeResource,
    bronze_sources: dict[str, UPath],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _materialize_classes(
        lake=lake,
        bronze_sources=bronze_sources,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )

    result = run_assets(
        lake=lake,
        assets=[class_embeddings_defs.config_class_embeddings],
        raise_on_error=False,
    )

    assert not result.success
    assert not (
        lake.paths.config_dir("class_embeddings") / "_class_embeddings.json"
    ).exists()


def test_the_asset_fails_when_triton_does_not_answer(
    lake: CvLakeResource,
    bronze_sources: dict[str, UPath],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _materialize_classes(
        lake=lake,
        bronze_sources=bronze_sources,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    monkeypatch.setattr(
        target=class_embeddings_defs,
        name="TritonEmbedder",
        value=lambda url: _UnreachableEmbedder(),
    )

    result = run_assets(
        lake=_with_triton(lake),
        assets=[class_embeddings_defs.config_class_embeddings],
        raise_on_error=False,
    )

    assert not result.success
    assert not (
        lake.paths.config_dir("class_embeddings") / "_class_embeddings.json"
    ).exists()


def test_a_template_change_changes_the_code_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = class_embeddings_defs.derive_class_embeddings_code_version()
    monkeypatch.setattr(
        target=class_embeddings_defs,
        name="PROMPT_TEMPLATES",
        value={**class_embeddings.PROMPT_TEMPLATES, "gloss": "{description}"},
    )

    assert class_embeddings_defs.derive_class_embeddings_code_version() != before
