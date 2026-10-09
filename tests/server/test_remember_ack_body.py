"""The remember acknowledgement reports classification state without false advice."""
from __future__ import annotations

import json

import pytest

from daecore.memory.records.remember import (
    ClassificationState,
    RememberDisposition,
    RememberWriteResult,
)
from tests._helpers.evidence_ids import shown
from tests._helpers.records import commit_test_records, make_record
from tests.server import test_mutation_retries

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
harness = test_mutation_retries.harness


def _stored(*, complete: bool):
    return make_record(
        'a durable decision',
        origin_subtype='claude-code',
        workspace_id='ws-daecore',
        content_types=['decision'],
        facet_posteriors={'decision': 0.91} if complete else None,
        classifier_version='classifier-current' if complete else None,
        tau_version='tau-current' if complete else None,
    )


def _body(harness, monkeypatch, *, complete: bool, state: ClassificationState) -> str:
    manager, store = harness
    record = _stored(complete=complete)
    commit_test_records(store.backend, [record])
    outcome = RememberWriteResult(record, RememberDisposition.CREATED, state)
    monkeypatch.setattr(store, 'remember', lambda *_a, **_kw: outcome)
    result = manager.get_tool('remember').fn(content='a durable decision', model='provider/test-model')
    assert not result.is_error
    return result.content[0].text


def test_a_pending_stage_needs_no_notice_and_no_repair_advice(harness, monkeypatch) -> None:
    body = _body(harness, monkeypatch, complete=False, state=ClassificationState.PENDING)

    assert 'notices' not in json.loads(body)
    assert 'classification' not in body and 'reclassify' not in body


def test_an_unavailable_classification_reports_the_recovery_obligation(harness, monkeypatch) -> None:
    body = _body(harness, monkeypatch, complete=False, state=ClassificationState.UNAVAILABLE)

    assert 'classification_unavailable' in body
    assert 'daecore memory reclassify' in body


def test_a_complete_stamp_adds_no_classification_line(harness, monkeypatch) -> None:
    # A complete stamp is the normal case and needs no per-write commentary.
    body = _body(harness, monkeypatch, complete=True, state=ClassificationState.COMPLETE)

    assert 'classification' not in body


def test_the_acknowledgement_omits_lifecycle_timers_and_internal_durability(harness, monkeypatch) -> None:
    packet = json.loads(_body(harness, monkeypatch, complete=True, state=ClassificationState.COMPLETE))
    assert 'lifecycle' not in packet and 'classification' not in packet
    assert 'durability' not in packet
    assert packet['id'] == shown(_stored(complete=True).id) and packet['outcome'] == 'created'
