"""Regression coverage for re-stamp identity, no-op, and progress semantics."""
from __future__ import annotations

import json
import types
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest

from daecore.inference.classifier import FacetStamps
from daecore.memory.facet_restamp import (
    FacetRestamp,
    restamp_from_stamps,
    restamp_records,
)
from daecore.memory.records.schema import MemoryEventType
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.operation_authority import offline_store_operation

NOW = datetime(2026, 8, 22, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _authority():
    with offline_store_operation('daecore.cli.memory.reclassify.apply'):
        yield


@contextmanager
def _store(root):
    store = MemoryStore(types.SimpleNamespace(repo_root=root))
    try:
        yield store
    finally:
        store.close()


def _stamps() -> FacetStamps:
    return FacetStamps(
        content_types=('mechanism',),
        posteriors={
            'trap': 0.04,
            'decision': 0.08,
            'constraint': 0.03,
            'mechanism': 0.92,
            'procedure': 0.05,
        },
        classifier_version='classifier-v2',
        tau_version='thresholds-v2',
    )


class _Classifier:
    def __init__(self, *, reports_progress: bool = True) -> None:
        self.reports_progress = reports_progress

    def classify_batch(self, contents, on_progress=None):
        if self.reports_progress and on_progress is not None:
            on_progress(1, 1)
        return [_stamps() for _content in contents]


def _restamped_events(store, record_id: str) -> list:
    return [
        event for event in store.list_events()
        if event.record_id == record_id
        and event.event_type is MemoryEventType.RESTAMPED
    ]


def test_tampered_content_is_quarantined_before_restamp(tmp_path):
    with _store(tmp_path) as store:
        record = store.remember('The original text.', now=NOW).record
        change = restamp_from_stamps(record, _stamps())
        conn = store.backend._connection()
        row = conn.execute(
            'SELECT payload FROM records WHERE id = ?', (record.id,),
        ).fetchone()
        payload = json.loads(row['payload'])
        payload['content'] = 'Different text written after classification.'
        conn.execute(
            'UPDATE records SET payload = ? WHERE id = ?',
            (json.dumps(payload, sort_keys=True), record.id),
        )
        conn.commit()

        with pytest.raises(ValueError, match='became unavailable during re-stamp'):
            store.apply_facet_restamps([change], now=NOW + timedelta(minutes=1))

        assert store.get(record.id) is None
        hold = conn.execute(
            'SELECT reason_code FROM record_holds WHERE record_id = ?',
            (record.id,),
        ).fetchone()
        assert hold is not None and hold['reason_code'] == 'record_identity_mismatch'
        assert _restamped_events(store, record.id) == []


def test_repeating_identical_restamp_is_a_durable_noop(tmp_path):
    with _store(tmp_path) as store:
        record = store.remember('A stable classifier input.', now=NOW).record
        assert restamp_records(store, [record], classifier=_Classifier()) == 1
        first = store.get(record.id)
        assert first is not None
        first_updated_at = first.updated_at
        first_events = _restamped_events(store, record.id)

        assert restamp_records(store, [first], classifier=_Classifier()) == 0

        second = store.get(record.id)
        assert second is not None
        assert second.updated_at == first_updated_at
        assert _restamped_events(store, record.id) == first_events


@pytest.mark.parametrize('reports_progress', [False, True])
def test_progress_reaches_complete_only_after_the_store_commit(
    tmp_path, monkeypatch, reports_progress,
):
    seen: list[int] = []
    with _store(tmp_path) as store:
        records = [
            store.remember(f'Progress record {index}.', now=NOW).record
            for index in range(3)
        ]
        original = store.apply_facet_restamps

        def _commit(changes, *, now):
            assert not seen or max(seen) < len(records)
            return original(changes, now=now)

        monkeypatch.setattr(store, 'apply_facet_restamps', _commit)
        restamp_records(
            store,
            records,
            classifier=_Classifier(reports_progress=reports_progress),
            on_progress=seen.append,
        )

    assert seen[-1] == len(records)


def test_a_facet_restamp_requires_complete_identity() -> None:
    fields = {
        'record_id': mem_ref('x'),
        'classified_content_sha256': '0' * 64,
        'content_types': ('mechanism',),
        'posteriors': {'mechanism': 0.9},
        'classifier_version': 'clf-v9',
        'tau_version': 'tau-v9',
    }
    with pytest.raises(ValueError, match='invalid content digest'):
        FacetRestamp(**{**fields, 'classified_content_sha256': 'not-a-digest'})
    with pytest.raises(ValueError, match='classifier and threshold identities'):
        FacetRestamp(**{**fields, 'classifier_version': ''})
    with pytest.raises(ValueError, match='no content types'):
        FacetRestamp(**{**fields, 'content_types': ()})


def test_a_facet_restamp_freezes_its_posterior_evidence() -> None:
    posteriors = {'mechanism': 0.9}
    change = FacetRestamp(
        record_id=mem_ref('x'), classified_content_sha256='0' * 64,
        content_types=('mechanism',), posteriors=posteriors,
        classifier_version='clf-v9', tau_version='tau-v9',
    )
    posteriors['mechanism'] = 0.1
    assert change.posteriors['mechanism'] == 0.9
    with pytest.raises(TypeError):
        change.posteriors['mechanism'] = 0.2
