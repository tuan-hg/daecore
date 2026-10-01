"""Global counts preserve lifecycle semantics without loading all event payloads."""
import json
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.lifecycle import TierMode
from daecore.server.application import resource_memory_stats
from daecore.server.lifecycle import get_context
from tests._helpers.records import commit_test_records, make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_paged_statistics_match_the_previous_full_record_view(tmp_path, monkeypatch):
    at = datetime(2026, 9, 13, tzinfo=UTC)
    backend = SqlcipherBackend(tmp_path / 'records', b's' * 32)
    records = []
    for index in range(270):
        changes = {
            0: {'tier_mode': TierMode.PINNED_LONG},
            1: {'dormant_at': at - timedelta(days=1)},
            2: {'auto_long_until': at + timedelta(days=1)},
            3: {'invalid_at': at - timedelta(days=1)},
            4: {'origin': Origin.IMPORTED},
        }[index % 5]
        records.append(make_record(f'observation {index}', created_at=at - timedelta(days=10),
                                   updated_at=at - timedelta(days=2), **changes))
    try:
        commit_test_records(backend, records)
        before = list(backend.read_records().values())
        event_count = len(backend.list_events())
        attention = Counter(record.attention_state(at).value for record in before if record.attention_state(at) is not None)
        tiers = Counter(record.effective_tier(at).value for record in before if record.effective_tier(at) is not None)

        @contextmanager
        def inspect():
            yield SimpleNamespace(backend=backend, memory_dir=backend.memory_dir)

        monkeypatch.setattr(get_context(), 'inspection_store', inspect)
        monkeypatch.setattr('daecore.time_utils.utc_now', lambda: at)
        monkeypatch.setattr(SqlcipherBackend, 'read_records', lambda _self: pytest.fail('unbounded record read'))
        monkeypatch.setattr(SqlcipherBackend, 'list_events', lambda _self: pytest.fail('event payload decoding'))
        result = json.loads(resource_memory_stats())
        assert result['error'] is None
        assert result['records'] == len(before)
        assert result['current_records'] == sum(record.is_current for record in before)
        assert result['active_records'] == sum(record.is_current and record.attention_state(at) is not None
                                                and record.attention_state(at).value == 'active' for record in before)
        assert result['events'] == event_count
        assert result['attention'] == attention
        assert result['tiers'] == tiers
    finally:
        backend.close()
