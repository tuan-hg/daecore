"""Receipt-backed delivery is the sole automatic lifecycle-credit path.

Everything about that path fails silently. A stale metadata key, an admission
gate that always refuses, a revalidation that never matches — each makes
`acknowledge` return a normal-looking outcome while no record is ever
credited. So these tests do not stop at the transport: they follow one
delivery through issuance, acknowledgement, and settlement, and then assert
the derived lifecycle actually moved.
"""
from __future__ import annotations

from contextlib import contextmanager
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
    # the process, so ordering decides the result. The same goes for the
    # issuance switch and settlement window a planned drain flips.
    delivery.reset_epoch_cache()
    delivery.reset_settlement_state()
    yield
    delivery.reset_outstanding()
    delivery.reset_epoch_cache()
    delivery.reset_settlement_state()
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


def _settlement_rows(home_dir: Path) -> list[dict]:
    import json

    path = home_dir / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


class _FakeClock:
    """Injected clock and sleep so the settlement window is proven bounded
    without spending its real seconds."""

    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_a_planned_drain_with_nothing_outstanding_advances_at_once(store, tmp_path):
    clock = _FakeClock()
    start = delivery.current_epoch(store)

    report = delivery.settle_and_advance(
        store, 30.0, path='maintenance', clock=clock.monotonic, sleep=clock.sleep,
    )

    assert report == {
        'drain': 'maintenance', 'outstanding_before': 0, 'forfeited': 0,
        'waited_ms': 0.0, 'epoch': start + 1,
    }
    assert clock.slept == []
    assert delivery.issuance_closed() is True
    assert delivery.settlement_window_open() is False
    rows = [row for row in _settlement_rows(tmp_path / 'home') if row['kind'] == 'delivery_receipt_forfeit']
    assert [(row['level'], row['forfeited'], row['drain']) for row in rows] == [('info', 0, 'maintenance')]


def test_a_planned_drain_waits_a_bounded_window_then_forfeits_visibly(store, tmp_path):
    record = store.remember('an outstanding delivery at the maintenance fence').record
    # Minted under the store's real epoch, so the late acknowledgement below
    # is refused by the advance alone and not by an epoch that never matched.
    start = delivery.current_epoch(store)
    issued = delivery.issue_receipt(
        bundle=_bundle(record), body='body', episode='episode-1', epoch=start,
    )
    assert issued is not None and delivery.outstanding_count() == 1
    clock = _FakeClock()

    # The caller offers the whole drain budget; the window is capped.
    report = delivery.settle_and_advance(
        store, 30.0, path='replace', clock=clock.monotonic, sleep=clock.sleep,
    )

    assert report['epoch'] == start + 1
    assert report['outstanding_before'] == 1
    assert report['forfeited'] == 1
    assert report['drain'] == 'replace'
    assert (
        delivery.RECEIPT_SETTLEMENT_WINDOW_SECONDS * 1000
        <= report['waited_ms']
        < (delivery.RECEIPT_SETTLEMENT_WINDOW_SECONDS + 1.0) * 1000
    )
    assert delivery.outstanding_count() == 0
    assert delivery.settlement_window_open() is False
    rows = [row for row in _settlement_rows(tmp_path / 'home') if row['kind'] == 'delivery_receipt_forfeit']
    assert [(row['level'], row['outstanding_before'], row['forfeited']) for row in rows] == [
        ('warn', 1, 1),
    ]
    # The forfeited token is terminal no-credit under the advanced epoch.
    late = _acknowledge(
        issued['token'],
        response_digest_claim=delivery.response_digest('body'),
        store=store,
        epoch=delivery.current_epoch(store),
    )
    assert late['outcome'] == delivery.OUTCOME_EXPIRED


def test_outside_any_window_a_refusing_background_gate_defers_the_acknowledgement(
    store, monkeypatch,
):
    """A refusal from the ordinary gate (the durable maintenance intent
    already exists) defers rather than fails: the token stays outstanding for
    the settlement window that follows. The window itself is proven against
    a real intent in the quiesce-route suite."""
    from daecore.daemon.maintenance import quiescence

    @contextmanager
    def refusing_gate(_name):
        yield False

    monkeypatch.setattr(quiescence, 'background_mutation_unit', refusing_gate)
    record = store.remember('delivered just before the fence').record
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=_bundle(record), body=body, episode='episode-1', epoch=EPOCH,
    )
    assert issued is not None

    deferred = _acknowledge(
        issued['token'], response_digest_claim=delivery.response_digest(body),
        store=store, epoch=EPOCH,
    )

    assert deferred['outcome'] == delivery.OUTCOME_UNAVAILABLE
    assert delivery.outstanding_count() == 1
    assert _basis(store, record.id) == MemoryEventType.CREATED.value


def test_the_issuance_switch_stops_minting_until_reopened(store):
    record = store.remember('a delivery after issuance closed').record
    delivery.close_issuance()

    assert delivery.issue_receipt(
        bundle=_bundle(record), body='body', episode='episode-1', epoch=EPOCH,
    ) is None
    assert delivery.outstanding_count() == 0

    delivery.reopen_issuance()
    assert delivery.issue_receipt(
        bundle=_bundle(record), body='body', episode='episode-1', epoch=EPOCH,
    ) is not None


def test_recall_records_a_closed_issuance_as_policy_not_refusal(store, monkeypatch):
    from daecore.server import attribution
    from daecore.server.tools import recall as recall_tool

    recorded: list[dict] = []
    monkeypatch.setattr(attribution, 'relay_episode', lambda _ctx: 'episode-1')
    import daecore.server as server

    monkeypatch.setattr(server, '_get_memory_store', lambda: store)
    monkeypatch.setattr(
        recall_tool, '_record_receipt_disposition',
        lambda **fields: recorded.append(fields),
    )
    record = store.remember('served without a receipt').record
    delivery.close_issuance()

    result = recall_tool._attach_delivery_receipt(
        'body', tool='recall', bundle=_bundle(record), ctx=object(),
        requester='test', retrieval_identity=None, eligible=True,
    )

    assert result == 'body'
    assert recorded == [{
        'tool': 'recall', 'disposition': 'issuance_closed',
        'delivered_rows': 1, 'requester': 'test',
    }]


def test_quiesce_advances_the_epoch_even_when_the_process_lost_its_outstanding_set(
    store, monkeypatch,
):
    """A restart loses the volatile set, but a relay may still hold a token."""
    from daecore.server import transport

    advanced = []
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

    report = transport._drain_delivery_receipts(5.0, path='maintenance')

    assert advanced == [store]
    assert report is not None and report['epoch'] == EPOCH + 1
    assert delivery.issuance_closed() is True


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


def _issue_for_window(store, text: str):
    record = store.remember(text).record
    body = 'the rendered packet body'
    issued = delivery.issue_receipt(
        bundle=_bundle(record), body=body, episode='episode-1', epoch=EPOCH,
    )
    assert issued is not None
    return record, body, issued


def test_a_committed_settle_leaves_the_outstanding_set_before_its_admission_closes(
    store, monkeypatch,
):
    """The window samples the outstanding set the moment its in-flight count
    drops, so a token released after the admission exit would be reported as
    forfeited although it committed — and that spurious forfeit would also
    hide the Doctor stall finding."""
    _record, body, issued = _issue_for_window(store, 'settled inside the window')
    seen: list[int] = []
    real_scope = delivery._settlement_scope

    @contextmanager
    def observing_scope(name):
        with real_scope(name):
            try:
                yield
            finally:
                seen.append(delivery.outstanding_count())

    monkeypatch.setattr(delivery, '_settlement_scope', observing_scope)
    monkeypatch.setattr(delivery, 'current_epoch', lambda _store: EPOCH)
    delivery.close_issuance()
    delivery._SETTLEMENT.open_window()
    try:
        result = _acknowledge(
            issued['token'], response_digest_claim=delivery.response_digest(body),
            store=store, epoch=EPOCH,
        )
    finally:
        delivery._SETTLEMENT.close_window()

    assert result['outcome'] == 'committed'
    assert seen == [0]
    assert delivery._SETTLEMENT.in_flight() == 0


def test_a_window_admitted_settle_is_enrolled_in_quiescence_accounting(store, monkeypatch):
    """The quiesce that follows the window waits on this unit; without it a
    settle slower than the grace would still be writing the canonical store
    when quiescence was proven and the process terminated."""
    from daecore.daemon.maintenance.quiescence import get_quiescence_controller

    _record, body, issued = _issue_for_window(store, 'enrolled while settling')
    units: list[tuple] = []

    def observing_settle(**_kwargs):
        units.append(tuple(get_quiescence_controller().snapshot().active_units))
        return {'outcome': 'committed', 'credited': []}

    monkeypatch.setattr(delivery, '_settle_against_current_corpus', observing_settle)
    monkeypatch.setattr(delivery, 'current_epoch', lambda _store: EPOCH)
    delivery.close_issuance()
    delivery._SETTLEMENT.open_window()
    try:
        result = _acknowledge(
            issued['token'], response_digest_claim=delivery.response_digest(body),
            store=store, epoch=EPOCH,
        )
    finally:
        delivery._SETTLEMENT.close_window()

    assert result['outcome'] == 'committed'
    assert units == [(('delivery-receipt-ack', 1),)]
    assert get_quiescence_controller().snapshot().active_units == ()


def test_a_window_admitted_settle_honours_the_kill_switch(store, monkeypatch):
    import daecore.sentinel.lifecycle as lifecycle

    _record, body, issued = _issue_for_window(store, 'refused by the kill switch')
    monkeypatch.setattr(lifecycle, 'sentinel_state', lambda **_kwargs: 'disabled')
    monkeypatch.setattr(delivery, 'current_epoch', lambda _store: EPOCH)
    delivery.close_issuance()
    delivery._SETTLEMENT.open_window()
    try:
        result = _acknowledge(
            issued['token'], response_digest_claim=delivery.response_digest(body),
            store=store, epoch=EPOCH,
        )
    finally:
        delivery._SETTLEMENT.close_window()

    assert result['outcome'] == delivery.OUTCOME_UNAVAILABLE
    assert delivery.outstanding_count() == 1


def test_the_epoch_advance_holds_the_store_mutation_lock(store, monkeypatch):
    """A settle admitted at the deadline may still be inside its transaction
    on the shared connection; the advance must queue behind that commit."""
    depths: list[int] = []

    def advance_under_lock():
        depths.append(store._lock_depth)
        return 41

    monkeypatch.setattr(store.backend, 'advance_delivery_receipt_epoch', advance_under_lock)

    assert delivery.drain_and_advance_epoch(store) == 41
    assert depths == [1]


def test_a_cancelled_window_advances_nothing_and_keeps_tokens_settleable(store, tmp_path):
    """A reopen request pre-empts the window like the drain and quiescence
    waits around it; the maintenance is not happening, so nothing is forfeited."""
    import threading

    record = store.remember('outstanding through a cancelled quiesce').record
    body = 'the rendered packet body'
    start = delivery.current_epoch(store)
    # Minted under the store's real epoch: the point is that the same token
    # still settles against the same, un-advanced epoch after the cancel.
    issued = delivery.issue_receipt(
        bundle=_bundle(record), body=body, episode='episode-1', epoch=start,
    )
    assert issued is not None
    cancel = threading.Event()
    clock = _FakeClock()

    def cancel_on_first_poll(seconds: float) -> None:
        clock.sleep(seconds)
        cancel.set()

    report = delivery.settle_and_advance(
        store, 30.0, path='maintenance', cancel_event=cancel,
        clock=clock.monotonic, sleep=cancel_on_first_poll,
    )

    assert report['cancelled'] is True
    assert report['epoch'] is None
    assert report['forfeited'] == 0
    assert report['outstanding_before'] == 1
    assert delivery.current_epoch(store) == start
    assert delivery.outstanding_count() == 1
    assert delivery.settlement_window_open() is False
    assert [
        row for row in _settlement_rows(tmp_path / 'home')
        if row['kind'] == 'delivery_receipt_forfeit'
    ] == []
    # The reopen that follows restores issuance, and the token still settles.
    delivery.reopen_issuance()
    late = _acknowledge(
        issued['token'], response_digest_claim=delivery.response_digest(body),
        store=store, epoch=delivery.current_epoch(store),
    )
    assert late['outcome'] == 'committed'


@pytest.mark.parametrize(
    ('budget', 'expected_wait'),
    [
        # Grace after a full window, inside a budget with room for it.
        (30.0, delivery.RECEIPT_SETTLEMENT_WINDOW_SECONDS + delivery._SETTLEMENT_GRACE_SECONDS),
        # The grace is clamped to what the caller offered.
        (5.2, 5.2),
    ],
)
def test_the_settlement_grace_stays_inside_the_callers_budget(store, budget, expected_wait):
    _issue_for_window(store, 'outstanding for the whole window')
    clock = _FakeClock()
    held: list = []

    def hold_an_admission_open(seconds: float) -> None:
        clock.sleep(seconds)
        if not held and delivery.settlement_window_open():
            admission = delivery._SETTLEMENT.admitted()
            assert admission.__enter__() is True
            held.append(admission)

    try:
        report = delivery.settle_and_advance(
            store, budget, path='replace', clock=clock.monotonic,
            sleep=hold_an_admission_open,
        )
    finally:
        for admission in held:
            admission.__exit__(None, None, None)

    assert held, 'the window never admitted the held settle'
    assert expected_wait * 1000 <= report['waited_ms'] < (expected_wait + 0.1) * 1000


def test_the_launcher_replacement_wait_covers_the_daemons_whole_drain_budget():
    """Every replacement caller treats a timeout as permission to terminate
    the daemon. The daemon answers only after accepted calls drained and the
    settlement policy ran, both inside its force-close budget, so the wait
    must outlast that budget; otherwise a slow drain is killed before the
    epoch advances."""
    from daecore.daemon.drain import DEFAULT_FORCE_CLOSE_TIMEOUT_SEC
    from daecore.scripts import mcp_launcher

    assert delivery.RECEIPT_SETTLEMENT_BUDGET_SECONDS == (
        delivery.RECEIPT_SETTLEMENT_WINDOW_SECONDS + delivery._SETTLEMENT_GRACE_SECONDS
    )
    assert delivery.RECEIPT_SETTLEMENT_BUDGET_SECONDS < DEFAULT_FORCE_CLOSE_TIMEOUT_SEC
    assert mcp_launcher._REPLACE_REQUEST_TIMEOUT_SEC > DEFAULT_FORCE_CLOSE_TIMEOUT_SEC
