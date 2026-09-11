"""`health` carries typed readiness facts beside its human text.

Install used to decide whether an installation was usable by running regular
expressions over this tool's prose. These tests pin the replacement: one
observation produces both surfaces, the machine block validates strictly, and
the tool's declared string output schema is untouched.
"""
from __future__ import annotations

import pytest

from daecore.health_readiness import (
    HEALTH_READINESS_META_KEY,
    HEALTH_READINESS_SCHEMA,
    HealthReadiness,
    parse_health_readiness,
)


def _valid(**overrides) -> dict:
    payload = {
        'schema': HEALTH_READINESS_SCHEMA,
        'memory': 'ready',
        'index': 'ready',
        'chunk_count': 12,
    }
    payload.update(overrides)
    return payload


class TestParsing:
    def test_a_valid_block_round_trips(self):
        readiness = parse_health_readiness(_valid())
        assert readiness == HealthReadiness('ready', 'ready', 12)
        assert readiness.as_metadata() == _valid()

    def test_memory_is_usable_only_when_ready(self):
        assert parse_health_readiness(_valid(memory='ready')).memory_usable
        for posture in ('locked', 'unavailable'):
            assert not parse_health_readiness(
                _valid(memory=posture, index='unavailable', chunk_count=0)
            ).memory_usable

    def test_a_ready_index_with_no_chunks_is_not_a_populated_corpus(self):
        assert not parse_health_readiness(_valid(chunk_count=0)).index_populated
        assert parse_health_readiness(_valid(chunk_count=1)).index_populated

    def test_a_building_index_may_report_progress_but_is_never_populated(self):
        """A first build writes real chunks while still serving empty.

        Refusing the count here would force the producer to zero it, making
        the metadata disagree with the text beside it.
        """
        building = parse_health_readiness(_valid(index='building', chunk_count=42))
        assert building.chunk_count == 42
        assert not building.index_populated

    @pytest.mark.parametrize(
        ('payload', 'fragment'),
        [
            (None, 'no daecore/health-readiness metadata'),
            ('not-an-object', 'expected an object'),
            (_valid(extra='content'), 'unexpected key'),
            ({'schema': 1, 'memory': 'ready'}, 'missing key'),
            (_valid(schema=2), 'declares schema 2'),
            (_valid(schema=True), 'schema must be integer 1'),
            (_valid(schema=None), 'schema must be integer 1'),
            (_valid(memory='fine'), 'unknown memory posture'),
            (_valid(index='nearly'), 'unknown index posture'),
            (_valid(chunk_count='12'), 'non-integer chunk_count'),
            (_valid(chunk_count=-1), 'negative chunk_count'),
            (_valid(index='missing', chunk_count=3), 'cannot both be true'),
        ],
        ids=[
            'absent', 'not-a-dict', 'extra-key', 'missing-key',
            'future-schema', 'bool-schema', 'no-schema',
            'bad-memory', 'bad-index', 'string-count', 'negative-count',
            'internally-inconsistent',
        ],
    )
    def test_a_malformed_block_fails_with_an_actionable_detail(
        self, payload, fragment,
    ):
        with pytest.raises(ValueError) as excinfo:
            parse_health_readiness(payload)
        assert fragment in str(excinfo.value)

    def test_a_boolean_chunk_count_is_rejected(self):
        """`bool` is an `int` subclass, so `True` would otherwise read as 1."""
        with pytest.raises(ValueError, match='non-integer chunk_count'):
            parse_health_readiness(_valid(chunk_count=True))

    def test_a_locked_memory_plane_cannot_claim_an_index(self):
        with pytest.raises(ValueError, match='requires index posture'):
            parse_health_readiness(_valid(memory='locked'))

    def test_the_producer_refuses_an_internally_inconsistent_block(self):
        with pytest.raises(ValueError, match='requires index posture'):
            HealthReadiness('locked', 'ready', 12)


class TestProducer:
    """The tool's two surfaces come from one observation of one snapshot."""

    def _health(self, monkeypatch, *, posture='ready', text='  memory_path: x'):
        import daecore.server as server
        from daecore.server._utils import MemoryHealth

        calls = []

        def _observe(_config):
            calls.append(1)
            return MemoryHealth(text=text, posture=posture)

        monkeypatch.setattr(server, '_memory_health_block', _observe)
        return server.health(), calls

    def test_the_memory_plane_is_observed_exactly_once_per_call(self, monkeypatch):
        """Two probes could race and disagree; there must be only one."""
        _result, calls = self._health(monkeypatch)
        assert len(calls) == 1

    def test_the_text_and_the_metadata_report_the_same_memory_state(
        self, monkeypatch,
    ):
        result, _calls = self._health(
            monkeypatch, posture='unavailable', text='  memory:       unavailable (X)',
        )
        text = '\n'.join(item.text for item in result.content)
        assert 'unavailable' in text
        assert result.meta[HEALTH_READINESS_META_KEY]['memory'] == 'unavailable'

    def test_the_typed_packet_reports_the_same_readiness_as_the_metadata(self, monkeypatch):
        """`structuredContent` is the HealthPacket, validated by the SDK against
        the tool's declared output model, and its readiness block says exactly
        what the install-facing metadata says. The text is not duplicated into it.
        """
        from daecore.health_readiness import HEALTH_READINESS_META_KEY, parse_health_readiness

        result, _calls = self._health(monkeypatch)
        packet = result.structured_content
        readiness = parse_health_readiness(result.meta[HEALTH_READINESS_META_KEY])
        assert packet['tool'] == 'health' and packet['ok'] is True and result.is_error is False
        assert packet['readiness'] == {'memory': readiness.memory, 'index': readiness.index,
                                       'chunk_count': readiness.chunk_count}
        assert 'result' not in packet

    def test_the_readiness_block_is_content_free(self, monkeypatch):
        """Three facts, no paths and no record text."""
        result, _calls = self._health(
            monkeypatch, text='  memory_path:   C:/secret/place',
        )
        block = result.meta[HEALTH_READINESS_META_KEY]
        assert set(block) == {'schema', 'memory', 'index', 'chunk_count'}
        assert 'secret' not in repr(block)

    def test_a_locked_store_reports_locked_memory_and_unavailable_index(
        self, monkeypatch,
    ):
        """A locked store cannot speak for its index either way."""
        import daecore.server as server
        from daecore.security import lock_state

        monkeypatch.setattr(
            lock_state, 'snapshot',
            lambda: lock_state.LockSnapshot(locked=True, reason='no master key'),
        )
        result = server.health()
        block = result.meta[HEALTH_READINESS_META_KEY]
        assert block['memory'] == 'locked'
        assert block['index'] == 'unavailable'
        assert block['chunk_count'] == 0
        assert parse_health_readiness(block).memory_usable is False
