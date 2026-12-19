#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#

"""Order the images of a gold group that have a finding, for the curators.

The queue puts a test image before a val image, and a val image before a train image.
Within a role, an image with more findings comes first.
"""

from __future__ import annotations

import duckdb

from lakehouse_cv.contract.split_roles import SplitRole

# The rank of a role in the queue. A lower rank comes first.
_QUEUE_RANK_BY_ROLE = {SplitRole.TEST: 0, SplitRole.VAL: 1, SplitRole.TRAIN: 2}


def build_work_queue(
    *, connection: duckdb.DuckDBPyConnection, images: str, findings: str
) -> duckdb.DuckDBPyRelation:
    """Select one row per image with a finding, in the columns of the work queue.

    `images` and `findings` name relations of the connection. `images` has the columns
    image_key, role and image_path. `findings` has the columns check, image_key, box_id
    and wanted_classes, a list of classes or null.
    """
    role_rank = " ".join(
        f"when '{role.value}' then {rank}" for role, rank in _QUEUE_RANK_BY_ROLE.items()
    )
    return connection.sql(f"""
        with per_image as (
            select
                image_key,
                list_sort(list_distinct(list("check"))) as checks,
                count(*) as finding_count,
                list_sort(list_distinct(list(box_id))) as box_ids,
                list_sort(
                    list_distinct(flatten(list(coalesce(wanted_classes, []))))
                ) as wanted_classes
            from {findings}
            group by image_key
        )
        select
            i.image_key,
            i.role,
            i.image_path,
            f.checks,
            f.finding_count,
            f.box_ids,
            f.wanted_classes,
            row_number() over (
                order by
                    case i.role {role_rank} else {len(_QUEUE_RANK_BY_ROLE)} end,
                    f.finding_count desc,
                    i.image_key
            ) as priority
        from per_image f
        join {images} i using (image_key)
        """)
