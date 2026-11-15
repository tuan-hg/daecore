"""The remember acknowledgement carries no classification state and no repair advice."""
from __future__ import annotations

import json

import pytest

from daecore.memory.records.remember import RememberDisposition, RememberWriteResult
from daecore.server.lifecycle import get_context
from tests._helpers.evidence_ids import shown
from tests._helpers.records import commit_test_records, make_record
from tests.server import test_mutation_retries

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
harness = test_mutation_retries.harness


def _stored():
    return make_record('a durable decision', origin_subtype='claude-code', workspace_id='ws-daecore')


def _body(harness, monkeypatch) -> str:
    manager, store = harness
    record = _stored()
    commit_test_records(store.database, [record])
    outcome = RememberWriteResult(record, RememberDisposition.CREATED, store.observe(record.id).memory_revision)
    monkeypatch.setattr(store, 'remember', lambda *_a, **_kw: outcome)
    # No memory is related to it.
    monkeypatch.setattr(get_context(), 'probe_similar_memory', lambda _content, *, limit: [])
    result = manager.get_tool('remember').fn(content='a durable decision', model='provider/test-model')
    assert not result.is_error
    return result.content[0].text


def test_the_acknowledgement_names_no_classification_and_no_repair(harness, monkeypatch) -> None:
    # Labeling happens later, beside the write; the write has nothing to report about it.
    body = _body(harness, monkeypatch)

    assert 'notices' not in json.loads(body)
    assert 'classification' not in body and 'reclassify' not in body


def test_the_acknowledgement_omits_lifecycle_timers_and_internal_durability(harness, monkeypatch) -> None:
    packet = json.loads(_body(harness, monkeypatch))
    assert 'lifecycle' not in packet and 'classification' not in packet
    assert 'durability' not in packet
    assert packet['id'] == shown(_stored().id) and packet['outcome'] == 'created'
