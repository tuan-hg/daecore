"""Current event payloads cannot carry an unparseable lifecycle mode."""
from __future__ import annotations

import pytest

from daecore.memory.schema import MemoryEvent, MemoryEventType


@pytest.mark.parametrize('metadata', [{}, {'tier_mode': 'garbage'}])
def test_tier_change_requires_a_current_mode(metadata) -> None:
    with pytest.raises(ValueError):
        MemoryEvent(
            record_id='mem_x',
            event_type=MemoryEventType.TIER_MODE_CHANGED,
            metadata=metadata,
        )


def test_created_event_allows_no_mode_but_refuses_an_unknown_one() -> None:
    MemoryEvent(record_id='mem_x', event_type=MemoryEventType.CREATED)

    with pytest.raises(ValueError):
        MemoryEvent(
            record_id='mem_x',
            event_type=MemoryEventType.CREATED,
            metadata={'tier_mode': 'pinned_forever'},
        )
