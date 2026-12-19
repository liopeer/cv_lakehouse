#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""The export of `studio/` writes the event schema that the lake reads.

The two packages share no code, so this test holds the contract.
"""

from cv_lakehouse_studio.edit_events import (
    EVENT_SCHEMA,
    EVENT_SCHEMA_VERSION,
    EVENT_SCHEMA_VERSION_KEY,
)
from lakehouse_cv.contract.studio_events import (
    EVENT_SCHEMA_V2,
    LATEST_EVENT_SCHEMA_VERSION,
)
from lakehouse_cv.contract.studio_events import (
    EVENT_SCHEMA_VERSION_KEY as LAKE_VERSION_KEY,
)


def test_the_export_writes_the_latest_schema_of_the_lake() -> None:
    assert EVENT_SCHEMA.equals(EVENT_SCHEMA_V2, check_metadata=True)
    assert EVENT_SCHEMA_VERSION == LATEST_EVENT_SCHEMA_VERSION
    assert EVENT_SCHEMA_VERSION_KEY == LAKE_VERSION_KEY
