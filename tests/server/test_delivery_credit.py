"""Receipt-backed delivery is the sole automatic lifecycle-credit path.

Everything about that path fails silently. A stale metadata key, an admission
gate that always refuses, a revalidation that never matches — each makes
`acknowledge` return a normal-looking outcome while no record is ever
credited. So these tests do not stop at the transport: they follow one
delivery through issuance, acknowledgement, and settlement, and then assert
the derived lifecycle actually moved.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.memory.lifecycle import LIFECYCLE_CREDIT_RANK_MAX
from daecore.memory.schema import MemoryEventType
from daecore.memory.store import MemoryStore
from daecore.server import delivery
from tests._helpers.evidence_ids import corp_ref, mem_ref

RECEIPT_KEY = b'r' * 32
EPOCH = 7


@pytest.fixture(autouse=True)
def _enabled_installation(tmp_path, monkeypatch):
    """Point the kill-switch probe at a clean home for the whole module.

    `acknowledge` runs under the ordinary background-mutation gate, which
    re-reads the durable sentinel. Without this the result depends on whether
    the machine running the tests happens to have Daecore disabled — a green
    suite would then prove nothing about the gate.
    """
    home = tmp_path / 'home'
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    from daecore.sentinel.lifecycle import sentinel_state

    assert sentinel_state(scope='user') == 'enabled'
    delivery.configure_receipt_key(RECEIPT_KEY)
    delivery.reset_outstanding()
    # `_EPOCH_STATE` is a module global that a drain mutates. Without this
    # reset a test that drains leaks its cached epoch into every later test in
    # the process, so ordering decides the result.
    delivery.reset_epoch_cache()
    yield
    delivery.reset_outstanding()
    delivery.reset_epoch_cache()
    delivery.reset_receipt_key()


@pytest.fixture
def store(tmp_path):
    store = MemoryStore(
        SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / 'memory')
    )
    try:
        yield store
    finally:
        store.close()


def _bundle(record, *, rank: int = 1, query: str = 'why is the gate closed'):
    """A minimal delivered packet placing ``record`` at ``rank``."""
    filler = [
        {
            'memory_id': corp_ref(f'filler-{index}'),
            'kind': 'source_projection',
            'score_kind': 'corpus_fused',
        }
        for index in range(rank - 1)
    ]
    return {
        'query': query,
        'items': [
            *filler,
            {
                'memory_id': record.id,
                'kind': 'owned_memory',
                'revision_identity': record.correction_revision_identity,
                'score_kind': 'hybrid_fused',
            },
        ],
    }


def _index_path(store) -> Path:
    from daecore import storage

    path = Path(store.memory_dir) / 'delivery-test-index.db'
    if not path.exists():
        conn = storage.open_db(path)
        try:
            storage.init_schema(conn, embed_dim=storage.EMBED_DIM)
        finally:
            conn.close()
    return path


def _acknowledge(token: str, *, store, **kwargs):
    return delivery.acknowledge(
        token,
        store=store,
        index_path=_index_path(store),
        **kwargs,
    )


def _deliver_and_acknowledge(store, record, *, rank: int = 1, now=None):
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=_bundle(record, rank=rank),
        body=body,
        episode='episode-1',
        requester='test',
        epoch=EPOCH,
        now=now,
    )
    assert issued is not None, 'issuance is a precondition, not the assertion'
    return _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH,
        now=now,
    )


def _basis(store, record_id: str) -> str | None:
    fresh = store.get(record_id)
    return fresh.dormancy_basis_event_type


def test_an_acknowledged_top_rank_delivery_actually_credits_the_record(store):
    record = store.remember('a durable observation about the gate').record
    assert _basis(store, record.id) == MemoryEventType.CREATED.value
    before = store.get(record.id).dormant_at

    result = _deliver_and_acknowledge(store, record)

    assert result['outcome'] == 'committed'
    assert result['credited'] == [record.id]
    # The claim that matters is not the outcome string: the derived dormancy
    # anchor must have moved onto the delivery. A stale metadata key or an
    # always-refusing admission gate leaves this at `created` while every
    # other assertion above still passes.
    assert _basis(store, record.id) == MemoryEventType.DELIVERED.value
    assert store.get(record.id).dormant_at > before


def test_a_delivery_past_the_credit_cut_is_evidence_without_credit(store):
    record = store.remember('a lower-ranked observation').record
    before = store.get(record.id).dormant_at

    result = _deliver_and_acknowledge(
        store, record, rank=LIFECYCLE_CREDIT_RANK_MAX + 1,
    )

    assert result['outcome'] == 'committed'
    assert result['credited'] == []
    assert _basis(store, record.id) == MemoryEventType.CREATED.value
    assert store.get(record.id).dormant_at == before


def test_late_ack_does_not_recreate_a_withdrawn_source_occurrence(store):
    corpus_id = corp_ref('withdrawn-before-ack')
    body = 'a source-only packet already delivered to the host'
    issued = delivery.issue_receipt(
        bundle={
            'query': 'where did the withdrawn source go',
            'items': [{
                'memory_id': corpus_id,
                'kind': 'source_projection',
                'score_kind': 'corpus_fused',
            }],
        },
        body=body,
        episode='episode-withdrawal-race',
        epoch=EPOCH,
    )
    assert issued is not None
    digest = delivery.response_digest(body)

    first = _acknowledge(
        issued['token'],
        response_digest_claim=digest,
        store=store,
        epoch=EPOCH,
    )
    second = _acknowledge(
        issued['token'],
        response_digest_claim=digest,
        store=store,
        epoch=EPOCH,
    )

    occurrence_id = 'occ_' + first['receipt_id'].removeprefix('rcpt_')
    assert first['outcome'] == 'committed'
    assert second['outcome'] == 'duplicate'
    assert store.delivered_query(occurrence_id) is None


def test_late_ack_keeps_live_memory_but_omits_withdrawn_source(store):
    record = store.remember('a live memory delivered beside withdrawn source').record
    corpus_id = corp_ref('withdrawn-beside-live-memory')
    body = 'a mixed packet already delivered to the host'
    issued = delivery.issue_receipt(
        bundle={
            'query': 'what remains after source withdrawal',
            'items': [
                {
                    'memory_id': corpus_id,
                    'kind': 'source_projection',
                    'score_kind': 'corpus_fused',
                },
                {
                    'memory_id': record.id,
                    'kind': 'owned_memory',
                    'revision_identity': record.correction_revision_identity,
                    'score_kind': 'hybrid_fused',
                },
            ],
        },
        body=body,
        episode='episode-mixed-withdrawal-race',
        epoch=EPOCH,
    )
    assert issued is not None

    result = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH,
    )

    occurrence_id = 'occ_' + result['receipt_id'].removeprefix('rcpt_')
    occurrence = store.delivered_query(occurrence_id)
    assert result['outcome'] == 'committed'
    assert result['credited'] == [record.id]
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [record.id]
    assert occurrence['links'][0]['final_rank'] == 2


def test_replaying_one_receipt_credits_once(store):
    record = store.remember('an observation acknowledged twice').record
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=_bundle(record),
        body=body,
        episode='episode-1',
        epoch=EPOCH,
    )
    assert issued is not None
    digest = delivery.response_digest(body)

    first = _acknowledge(
        issued['token'], response_digest_claim=digest, store=store, epoch=EPOCH,
    )
    after_first = store.get(record.id).dormant_at
    second = _acknowledge(
        issued['token'], response_digest_claim=digest, store=store, epoch=EPOCH,
    )

    assert first['outcome'] == 'committed'
    assert second['outcome'] == 'duplicate'
    assert store.get(record.id).dormant_at == after_first


def test_a_wrong_response_digest_earns_nothing(store):
    record = store.remember('an observation nobody received').record
    issued = delivery.issue_receipt(
        bundle=_bundle(record),
        body='the rendered packet body',
        episode='episode-1',
        epoch=EPOCH,
    )
    assert issued is not None

    result = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest('a different body'),
        store=store,
        epoch=EPOCH,
    )

    assert result['outcome'] == 'invalid'
    assert _basis(store, record.id) == MemoryEventType.CREATED.value


def test_a_stale_epoch_earns_nothing(store):
    record = store.remember('an observation from the previous epoch').record
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=_bundle(record), body=body, episode='episode-1', epoch=EPOCH,
    )
    assert issued is not None

    result = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH + 1,
    )

    assert result['outcome'] == 'expired'
    assert _basis(store, record.id) == MemoryEventType.CREATED.value


def test_settlement_is_refused_while_the_installation_is_disabled(
    store, tmp_path, monkeypatch,
):
    # The acknowledgement writes the canonical store, so it takes the ordinary
    # background-mutation gate. Refusal is reported as retryable and the
    # receipt is left outstanding — credit is deferred, never granted against
    # a store that is being torn down.
    from daecore.sentinel.lifecycle import sentinel_path

    record = store.remember('an observation during shutdown').record
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=_bundle(record), body=body, episode='episode-1', epoch=EPOCH,
    )
    assert issued is not None

    sentinel = sentinel_path('user')
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text('disabled', encoding='utf-8')

    result = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH,
    )

    assert result['outcome'] == 'retryable_unavailable'
    assert result['credited'] == []
    assert _basis(store, record.id) == MemoryEventType.CREATED.value

    # Retryable means retryable: with the sentinel cleared the same token
    # still settles, so a maintenance window costs latency, not credit.
    sentinel.unlink()
    retried = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH,
    )
    assert retried['outcome'] == 'committed'
    assert _basis(store, record.id) == MemoryEventType.DELIVERED.value


def test_the_credit_rank_key_is_the_one_the_derivation_reads():
    """Writer and reader must name the same metadata key.

    They live in different modules, and a disagreement does not raise: it
    makes every delivery non-qualifying, so credit silently stops existing.
    """
    from daecore.memory.lifecycle import (
        DELIVERY_RANK_METADATA_KEY,
        _is_credit_delivery,
    )
    from daecore.memory.schema import MemoryEvent

    qualifying = MemoryEvent(
        record_id=mem_ref('x'),
        event_type=MemoryEventType.DELIVERED,
        created_at=datetime(2026, 8, 1, tzinfo=UTC),
        reason='receipt-backed delivery',
        metadata={DELIVERY_RANK_METADATA_KEY: 1, 'receipt_id': 'rcpt_x'},
    )
    assert _is_credit_delivery(qualifying)

    misnamed = MemoryEvent(
        record_id=mem_ref('x'),
        event_type=MemoryEventType.DELIVERED,
        created_at=datetime(2026, 8, 1, tzinfo=UTC),
        reason='receipt-backed delivery',
        metadata={'final_rank': 1, 'receipt_id': 'rcpt_x'},
    )
    assert not _is_credit_delivery(misnamed)


@pytest.mark.usefixtures('canonical_store_authority')
def test_settlement_rejects_a_boolean_rank_before_recording_credit(store):
    """The store boundary must agree with the derivation's strict rank check."""
    from daecore.time_utils import format_time

    record = store.remember('an observation with a forged boolean rank').record
    at = record.created_at + timedelta(seconds=1)

    with pytest.raises(ValueError, match='contiguous positive integer ranks'):
        store.settle_delivery(
            receipt_id='rcpt_boolean_rank',
            occurrence={
                'occurrence_id': 'occ_boolean_rank',
                'created_at': format_time(at),
                'query': 'forged rank',
            },
            links=[{
                'memory_id': record.id,
                'revision_identity': record.correction_revision_identity,
                'kind': 'owned_memory',
                'final_rank': True,
                'score_kind': 'hybrid_fused',
            }],
            now=at,
        )

    assert _basis(store, record.id) == MemoryEventType.CREATED.value
    assert store.delivered_queries_for(record.id) == []


def test_the_drain_advances_the_epoch_under_the_maintenance_fence(
    store, monkeypatch,
):
    # The drain runs from inside the quiesce handler, after admission closes.
    # If it took the same gate the acknowledgement does, it would be refused
    # on the fence it exists to run under, the epoch would never advance, and
    # a pre-maintenance token would stay creditable against the post-
    # maintenance store.
    from daecore.operations.registry import (
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
        OPERATION_REGISTRY,
    )

    descriptor = OPERATION_REGISTRY[
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['delivery-receipt-drain']
    ]
    assert descriptor.safe_during_maintenance is True

    start = delivery.current_epoch(store)
    assert start is not None
    assert delivery.drain_and_advance_epoch(store) == start + 1


def test_the_drain_never_waits_for_an_ack_the_blocked_transport_cannot_deliver(
    store, monkeypatch,
):
    record = store.remember('an outstanding delivery at the maintenance fence').record
    issued = delivery.issue_receipt(
        bundle=_bundle(record),
        body='body',
        episode='episode-1',
        epoch=EPOCH,
    )
    assert issued is not None
    assert delivery.outstanding_count() == 1

    monkeypatch.setattr(
        delivery.time,
        'sleep',
        lambda _seconds: pytest.fail('the quiesced transport cannot deliver an ack'),
    )
    start = delivery.current_epoch(store)

    assert delivery.drain_and_advance_epoch(store) == start + 1
    assert delivery.outstanding_count() == 0


def test_quiesce_advances_the_epoch_even_when_the_process_lost_its_outstanding_set(
    store, monkeypatch,
):
    """A restart loses the volatile set, but a relay may still hold a token."""
    from daecore.server import transport

    advanced = []
    monkeypatch.setattr(delivery, 'outstanding_count', lambda: 0)
    monkeypatch.setattr(
        delivery,
        'drain_and_advance_epoch',
        lambda target: advanced.append(target) or EPOCH + 1,
    )
    monkeypatch.setattr(
        transport,
        '_server_mod',
        lambda: SimpleNamespace(_get_memory_store=lambda: store),
    )

    transport._drain_delivery_receipts(5.0)

    assert advanced == [store]


def test_missing_revision_identity_is_retained_evidence_without_credit(store):
    record = store.remember('a result whose exact delivered revision is unknown').record
    bundle = _bundle(record)
    bundle['items'][0]['revision_identity'] = None
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=bundle,
        body=body,
        episode='episode-1',
        epoch=EPOCH,
    )
    assert issued is not None

    result = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH,
    )

    assert result['outcome'] == 'committed'
    assert result['credited'] == []
    assert _basis(store, record.id) == MemoryEventType.CREATED.value


def test_delivery_credit_uses_the_delivery_instant_not_the_later_ack_instant(store):
    record = store.remember('a result delivered just before midnight').record
    issued_at = (record.created_at + timedelta(days=1)).replace(
        hour=23,
        minute=59,
        second=59,
        microsecond=0,
    )
    acknowledged_at = issued_at + timedelta(seconds=2)
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=_bundle(record),
        body=body,
        episode='episode-1',
        epoch=EPOCH,
        now=issued_at,
    )
    assert issued is not None

    result = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH,
        now=acknowledged_at,
    )

    assert result['credited'] == [record.id]
    event = next(
        row for row in store.subject_events_for_record(record.id)
        if row.event_type is MemoryEventType.DELIVERED
    )
    assert event.created_at == issued_at
    assert store.get(record.id).updated_at == acknowledged_at


def test_receipt_ttl_and_skew_bound_a_late_acknowledgement(store):
    record = store.remember('an observation acknowledged far too late').record
    body = 'the rendered packet body'
    issued_at = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)
    issued = delivery.issue_receipt(
        bundle=_bundle(record),
        body=body,
        episode='episode-1',
        epoch=EPOCH,
        now=issued_at,
    )
    assert issued is not None

    result = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest(body),
        store=store,
        epoch=EPOCH,
        now=issued_at + timedelta(seconds=delivery.RECEIPT_TTL_SECONDS + 3600),
    )

    assert result['outcome'] == 'expired'
    assert _basis(store, record.id) == MemoryEventType.CREATED.value


def test_the_store_path_is_never_a_plaintext_fallback(store, tmp_path):
    assert isinstance(Path(tmp_path), Path)
    record = store.remember('an observation with a stored body').record
    _deliver_and_acknowledge(store, record)
    blob = (tmp_path / 'memory').rglob('*')
    for path in blob:
        if path.is_file():
            assert b'an observation with a stored body' not in path.read_bytes()
