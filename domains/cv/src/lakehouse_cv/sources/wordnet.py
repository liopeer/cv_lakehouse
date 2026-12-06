#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Princeton WordNet 3.0: the nouns, with the synset names that LVIS uses.

LVIS names each category with a WordNet 3.0 synset, such as `car.n.01`. Open English
WordNet has other ids, so WordNet 3.0 resolves the LVIS names without a mapping. The
release is frozen since 2006.

A synset name is the first lemma of the synset, the part of speech, and the sense
number of that lemma in `index.noun`. This is how nltk names a synset.
"""

from __future__ import annotations

from dataclasses import dataclass

from upath import UPath

from lakehouse_core.bronze_manifest import BronzeManifest
from lakehouse_core.published_files import Checksum, ChecksumKind, PublishedFile
from lakehouse_core.published_source import Publication, PublishedSource

ARCHIVE_NAME = "WordNet-3.0.tar.gz"

PUBLISHED_FILES = (
    PublishedFile(
        path=ARCHIVE_NAME,
        url=f"https://wordnetcode.princeton.edu/3.0/{ARCHIVE_NAME}",
        size=11537239,
        checksum=Checksum(
            kind=ChecksumKind.SHA256,
            value="640db279c949a88f61f851dd54ebbb22d003f8b90b85267042ef85a3781d3a52",
        ),
    ),
)

# The pointer symbols of `data.noun` that this reader keeps.
_HYPERNYM_SYMBOLS = ("@", "@i")


@dataclass(frozen=True)
class NounSynset:
    name: str
    lemmas: tuple[str, ...]
    gloss: str
    # The names of the synsets one step up, from hypernyms and instance hypernyms.
    hypernyms: tuple[str, ...]

    @property
    def display_name(self) -> str:
        return self.lemmas[0].replace("_", " ")


class WordNetSource(PublishedSource[BronzeManifest]):
    @property
    def publication(self) -> Publication:
        return Publication(
            name="wordnet",
            homepage="https://wordnet.princeton.edu",
            license="WordNet 3.0 license",
            commercial_use=True,
            description="Princeton WordNet 3.0, the lexical database of English.",
            published_files=PUBLISHED_FILES,
        )

    def describe_bronze_copy(
        self, *, bronze_dir: UPath, base: BronzeManifest
    ) -> BronzeManifest:
        if not (wordnet_dict_dir(bronze_dir) / "data.noun").is_file():
            raise RuntimeError(f"No WordNet nouns in {bronze_dir}")
        return base


def wordnet_dict_dir(wordnet_dir: UPath) -> UPath:
    return wordnet_dir / "WordNet-3.0" / "WordNet-3.0" / "dict"


def read_noun_synsets(dict_dir: UPath) -> dict[str, NounSynset]:
    """Return every noun synset by its name, such as `car.n.01`."""
    sense_offsets: dict[str, list[str]] = {}
    for line in _read_entries(dict_dir / "index.noun"):
        fields = line.split()
        synset_count = int(fields[2])
        sense_offsets[fields[0]] = fields[-synset_count:]
    parsed: dict[str, tuple[tuple[str, ...], str, list[str]]] = {}
    for line in _read_entries(dict_dir / "data.noun"):
        head, _, gloss = line.partition(" | ")
        fields = head.split()
        word_count = int(fields[3], 16)
        lemmas = tuple(fields[4 + 2 * position] for position in range(word_count))
        pointers_at = 4 + 2 * word_count
        pointer_fields = fields[pointers_at + 1 :]
        hypernyms = [
            pointer_fields[at + 1]
            for at in range(0, int(fields[pointers_at]) * 4, 4)
            if pointer_fields[at] in _HYPERNYM_SYMBOLS and pointer_fields[at + 2] == "n"
        ]
        parsed[fields[0]] = (lemmas, gloss.strip(), hypernyms)
    name_by_offset = {
        offset: _name_synset(
            first_lemma=lemmas[0].lower(),
            offset=offset,
            sense_offsets=sense_offsets,
        )
        for offset, (lemmas, _, _) in parsed.items()
    }
    return {
        name_by_offset[offset]: NounSynset(
            name=name_by_offset[offset],
            lemmas=lemmas,
            gloss=gloss,
            hypernyms=tuple(name_by_offset[target] for target in hypernyms),
        )
        for offset, (lemmas, gloss, hypernyms) in parsed.items()
    }


def _name_synset(
    *, first_lemma: str, offset: str, sense_offsets: dict[str, list[str]]
) -> str:
    sense_number = sense_offsets[first_lemma].index(offset) + 1
    return f"{first_lemma}.n.{sense_number:02d}"


def _read_entries(path: UPath) -> list[str]:
    # Each file starts with the licence, on lines that start with two spaces.
    return [line for line in path.read_text().splitlines() if not line.startswith("  ")]
