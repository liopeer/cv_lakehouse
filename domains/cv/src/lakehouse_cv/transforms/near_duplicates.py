#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Find the images of two pixel groups whose pHashes are close. See ADR 0024.

The search is exact, by multi-index hashing. A pHash splits into four blocks of 16 bits.
Two hashes within 6 bits agree on some block in all but at most one bit, since four
blocks that each differ in two bits differ in eight. So each hash probes each of its
blocks, and each one bit change of it, and the matches are checked in full.

Only a hash with an image outside the group `open_images` probes. A pair inside one
group is no finding, so this finds every pair and skips most of Open Images.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import duckdb
import pyarrow as pa
from upath import UPath

from lakehouse_core.lake_store import LakeStore
from lakehouse_cv.contract.media_tables import NEAR_DUPLICATE_SCHEMA
from lakehouse_cv.contract.pixel_groups import PixelGroup
from lakehouse_cv.transforms.image_files import write_query_rows

PHASH_CANDIDATE_DISTANCE = 6
# A hash with fewer or more bits set describes an image with almost no structure, such
# as a blank one. It matches too many images to mean anything.
PHASH_MIN_BITS = 8
PHASH_MAX_BITS = 56
BLOCK_BITS = 16
NUM_BLOCKS = 4


@dataclass(frozen=True)
class NearDuplicateCount:
    num_pairs: int
    num_same_bytes: int
    num_low_information_hashes: int


def write_near_duplicates(
    *,
    store: LakeStore,
    image_files: Sequence[UPath],
    images: UPath,
    image_vectors: UPath | None,
    group_by_image_source: Mapping[str, PixelGroup],
    target: UPath,
) -> NearDuplicateCount:
    """Write one row per pair of close images of two groups, sorted by the pair."""
    with store.duckdb() as connection:
        _load_groups(
            connection=connection,
            image_files=image_files,
            group_by_image_source=group_by_image_source,
        )
        connection.execute(
            query="""
            create temp table hashes as
            select phash, list(sha256 order by sha256) as sha256s
            from read_parquet($images) where phash is not null
            group by phash
            """,
            parameters={"images": str(images)},
        )
        num_low_information = _count(
            connection=connection,
            query=f"""
            select count(*) from hashes
            where bit_count(phash) < {PHASH_MIN_BITS}
                or bit_count(phash) > {PHASH_MAX_BITS}
            """,
        )
        connection.execute(
            f"""
            delete from hashes
            where bit_count(phash) < {PHASH_MIN_BITS}
                or bit_count(phash) > {PHASH_MAX_BITS}
            """
        )
        _select_close_hashes(connection=connection)
        _select_pairs(connection=connection)
        if image_vectors is None:
            connection.execute(
                "create temp table vectors (sha256 varchar, embedding float[])"
            )
        else:
            connection.execute(
                query="""
                create temp table vectors as
                select v.sha256, v.embedding
                from read_parquet($vectors) v
                semi join (
                    select sha256_a as sha256 from pairs
                    union select sha256_b from pairs
                ) p using (sha256)
                """,
                parameters={"vectors": str(image_vectors)},
            )
        num_pairs = write_query_rows(
            connection=connection,
            query="""
            select p.sha256_a, p.sha256_b, ga.groups as groups_a, gb.groups as groups_b,
                p.hamming,
                list_cosine_similarity(va.embedding, vb.embedding) as cosine
            from pairs p
            join groups ga on ga.sha256 = p.sha256_a
            join groups gb on gb.sha256 = p.sha256_b
            left join vectors va on va.sha256 = p.sha256_a
            left join vectors vb on vb.sha256 = p.sha256_b
            order by p.sha256_a, p.sha256_b
            """,
            parameters={},
            schema=NEAR_DUPLICATE_SCHEMA,
            path=target,
        )
        num_same_bytes = _count(
            connection=connection,
            query="select count(*) from pairs where sha256_a = sha256_b",
        )
    return NearDuplicateCount(
        num_pairs=num_pairs,
        num_same_bytes=num_same_bytes,
        num_low_information_hashes=num_low_information,
    )


def _load_groups(
    *,
    connection: duckdb.DuckDBPyConnection,
    image_files: Sequence[UPath],
    group_by_image_source: Mapping[str, PixelGroup],
) -> None:
    """Fill `groups`: the sorted pixel groups of every sha256."""
    connection.register(
        "image_source_groups",
        pa.table(
            {
                "image_source": list(group_by_image_source),
                "pixel_group": [str(group) for group in group_by_image_source.values()],
            }
        ),
    )
    connection.execute(
        query="""
        create temp table groups as
        select f.sha256, list_sort(list_distinct(list(g.pixel_group))) as groups
        from read_parquet($files) f join image_source_groups g using (image_source)
        group by f.sha256
        """,
        parameters={"files": [str(path) for path in image_files]},
    )


def _select_close_hashes(*, connection: duckdb.DuckDBPyConnection) -> None:
    """Fill `close_hashes` with every pair of distinct hashes within the distance."""
    blocks = ", ".join(str(index) for index in range(NUM_BLOCKS))
    flips = ", ".join(str(bit) for bit in range(-1, BLOCK_BITS))
    mask = 2**BLOCK_BITS - 1
    connection.execute(
        f"""
        create temp table blocks as
        select h.phash, b.block_index,
            ((h.phash >> ({BLOCK_BITS} * b.block_index)) & {mask})::integer as value
        from hashes h cross join unnest([{blocks}]) b(block_index)
        """
    )
    connection.execute(
        f"""
        create temp table probing as
        select distinct h.phash
        from (select phash, unnest(sha256s) as sha256 from hashes) h
        join groups g using (sha256)
        where g.groups <> ['{PixelGroup.OPEN_IMAGES}']
        """
    )
    # A flip of -1 is the block as it is.
    connection.execute(
        f"""
        create temp table probes as
        select distinct k.phash, k.block_index,
            case when f.bit < 0 then k.value else xor(k.value, 1 << f.bit) end as value
        from blocks k
        semi join probing p using (phash)
        cross join unnest([{flips}]) f(bit)
        """
    )
    connection.execute(
        f"""
        create temp table close_hashes as
        select distinct least(p.phash, k.phash) as phash_a,
            greatest(p.phash, k.phash) as phash_b,
            bit_count(xor(p.phash, k.phash))::tinyint as hamming
        from probes p join blocks k using (block_index, value)
        where p.phash <> k.phash
            and bit_count(xor(p.phash, k.phash)) <= {PHASH_CANDIDATE_DISTANCE}
        """
    )


def _select_pairs(*, connection: duckdb.DuckDBPyConnection) -> None:
    """Fill `pairs`: two images of two groups, the smaller sha256 first.

    A pair of one hash holds two images with the same hash. The same bytes in two
    groups pair with themselves, whatever their hash.
    """
    connection.execute(
        """
        create temp table hash_pairs as
        select phash_a, phash_b, hamming from close_hashes
        union all
        select phash, phash, 0::tinyint from hashes
        semi join probing using (phash)
        where len(sha256s) > 1
        """
    )
    connection.execute(
        """
        create temp table pairs as
        with expanded as (
            select least(a.sha256, b.sha256) as sha256_a,
                greatest(a.sha256, b.sha256) as sha256_b,
                p.hamming
            from hash_pairs p
            join hashes ha on ha.phash = p.phash_a
            join hashes hb on hb.phash = p.phash_b
            cross join unnest(ha.sha256s) a(sha256)
            cross join unnest(hb.sha256s) b(sha256)
            where a.sha256 <> b.sha256
            union all
            select sha256, sha256, 0::tinyint from groups where len(groups) > 1
        )
        select distinct e.sha256_a, e.sha256_b, e.hamming
        from expanded e
        join groups ga on ga.sha256 = e.sha256_a
        join groups gb on gb.sha256 = e.sha256_b
        where len(list_distinct(list_concat(ga.groups, gb.groups))) > 1
        """
    )


def _count(*, connection: duckdb.DuckDBPyConnection, query: str) -> int:
    row = connection.execute(query).fetchone()
    return 0 if row is None else int(row[0])
