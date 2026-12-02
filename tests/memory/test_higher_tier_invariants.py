"""Higher-tier contract tests for the memory module.

Defect classes covered:
  1. CONTENT  — the content ceiling is global and only strings are content.
  2. SCHEMA VERSION  — MEMORY_SCHEMA_VERSION is the sole accepted token on
     Record and Event readers and writers.
"""
from __future__ import annotations

import pytest

from tests._helpers.evidence_ids import mem_ref

# Every test runs under the registered production capability for the surfaces
# it drives; direct database and protocol writes refuse without an admitted
# operation.
pytestmark = pytest.mark.usefixtures('forget_executor_authority')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_record_dict(*, record_id: str | None = None) -> dict:
    """Build the minimum valid current record dict for round-trip tests."""
    from daecore.memory.records.contracts import memory_id
    from daecore.memory.records.schema import MEMORY_SCHEMA_VERSION
    content = 'test content for round-trip'
    return {
        'schema_version': MEMORY_SCHEMA_VERSION,
        'id': record_id or memory_id(content),
        'incarnation_id': '1' * 64,
        'content': content,
        'created_at': '2026-01-01T00:00:00Z',
        'updated_at': '2026-01-01T00:00:00Z',
        'origin': 'authored',
        'origin_subtype': 'agent',
        'evidence': {},
        'superseded_by': None,
        'succession': None,
        'metadata': {},
        'content_type': 'observation',
        'invalid_at': None,
        'closed_by': None,
    }


# ---------------------------------------------------------------------------
# Defect class 1: CONTENT
# ---------------------------------------------------------------------------

@pytest.mark.contract
class MemoryContentContractTests:
    """The content ceiling and type hold for every memory."""

    def test_content_byte_limit_is_global(self) -> None:
        from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES
        assert MAX_MEMORY_CONTENT_BYTES == 200 * 1024

    def test_non_string_content_is_refused_not_stringified(self) -> None:
        from daecore.memory.records.schema import validate_memory_content

        with pytest.raises(TypeError):
            validate_memory_content({'content': 'not a string'})


# ---------------------------------------------------------------------------
# Defect class 2: SCHEMA VERSION — stamped on all three serializable types
# ---------------------------------------------------------------------------

@pytest.mark.contract
class SchemaVersionStampingTests:
    """MEMORY_SCHEMA_VERSION is stamped onto Record and Event dicts."""

    def test_record_to_dict_stamps_schema_version(self) -> None:
        from daecore.memory.records.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryRecord,
        )
        rec = MemoryRecord(
            id=mem_ref('aabbccddeeff00112233'),
            content='test',
        )
        d = rec.to_dict()
        assert d['schema_version'] == MEMORY_SCHEMA_VERSION

    def test_event_to_dict_stamps_schema_version(self) -> None:
        from daecore.memory.records.contracts import MemoryEventType
        from daecore.memory.records.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryEvent,
        )
        event = MemoryEvent(
            record_id=mem_ref('aabbccddeeff00112233'),
            event_type=MemoryEventType.CREATED,
        )
        d = event.to_dict()
        assert d['schema_version'] == MEMORY_SCHEMA_VERSION

    def test_record_from_dict_round_trips_schema_version(self) -> None:
        from daecore.memory.records.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryRecord,
        )
        d = _minimal_record_dict()
        rec = MemoryRecord.from_dict(d)
        assert rec.schema_version == MEMORY_SCHEMA_VERSION

    def test_event_from_dict_round_trips_schema_version(self) -> None:
        from daecore.memory.records.contracts import (
            MemoryEventType,
            memory_event_id,
        )
        from daecore.memory.records.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryEvent,
        )
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION,
            'event_id': memory_event_id(),
            'record_id': mem_ref('aabbccddeeff00112233'),
            'event_type': MemoryEventType.CREATED.value,
            'created_at': '2026-01-01T00:00:00Z',
        }
        event = MemoryEvent.from_dict(d)
        assert event.schema_version == MEMORY_SCHEMA_VERSION

    def test_record_from_dict_rejects_future_schema_version(self) -> None:
        from daecore.memory.records.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryRecord,
        )
        d = _minimal_record_dict()
        d['schema_version'] = MEMORY_SCHEMA_VERSION + 1
        with pytest.raises(ValueError):
            MemoryRecord.from_dict(d)

    def test_all_readers_require_exact_integer_schema_token(self, subtests) -> None:
        from daecore.memory.records.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryEvent,
            MemoryRecord,
        )

        payloads = (
            (MemoryRecord.from_dict, _minimal_record_dict()),
            (
                MemoryEvent.from_dict,
                {
                    'schema_version': MEMORY_SCHEMA_VERSION,
                    'record_id': mem_ref('aabbccddeeff00112233'),
                    'event_type': 'created',
                },
            ),
        )
        invalid_tokens = (
            None,
            True,
            str(MEMORY_SCHEMA_VERSION),
            MEMORY_SCHEMA_VERSION - 1,
            MEMORY_SCHEMA_VERSION + 1,
        )
        for reader, baseline in payloads:
            missing = dict(baseline)
            missing.pop('schema_version')
            with subtests.test(reader=reader.__qualname__, token='missing'):
                with pytest.raises(ValueError):
                    reader(missing)
            for token in invalid_tokens:
                payload = dict(baseline)
                payload['schema_version'] = token
                with subtests.test(reader=reader.__qualname__, token=token):
                    with pytest.raises(ValueError):
                        reader(payload)

    def test_all_writers_refuse_noncurrent_schema_tokens(self, subtests) -> None:
        from daecore.memory.records.contracts import MemoryEventType
        from daecore.memory.records.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryEvent,
            MemoryRecord,
        )

        constructors = (
            lambda token: MemoryRecord(
                id=mem_ref('aabbccddeeff00112233'),
                content='test',
                schema_version=token,
            ),
            lambda token: MemoryEvent(
                record_id=mem_ref('aabbccddeeff00112233'),
                event_type=MemoryEventType.CREATED,
                schema_version=token,
            ),
        )
        for constructor in constructors:
            for token in (True, str(MEMORY_SCHEMA_VERSION), MEMORY_SCHEMA_VERSION - 1):
                with subtests.test(constructor=constructor, token=token):
                    with pytest.raises(ValueError):
                        constructor(token)
