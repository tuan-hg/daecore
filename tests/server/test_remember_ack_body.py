"""The remember acknowledgement reports classification state without false advice."""
from __future__ import annotations

import time

from daecore.memory.remember import RememberDisposition, RememberWriteResult
from daecore.server.tools.memory import _remember_result
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.records import make_record


def _stored(*, complete: bool):
    return make_record(
        'a durable decision',
        id=mem_ref('abc'),
        origin_subtype='claude-code',
        workspace_id='ws-daecore',
        content_types=['decision'],
        facet_posteriors={'decision': 0.91} if complete else None,
        classifier_version='classifier-current' if complete else None,
        tau_version='tau-current' if complete else None,
    )


def _body(*, complete: bool) -> str:
    return _remember_result(
        RememberWriteResult(
            _stored(complete=complete),
            RememberDisposition.CREATED,
        ),
    ).serialize(time.perf_counter()).content[0].text


def test_an_incomplete_stamp_reports_the_transactional_recovery_obligation() -> None:
    body = _body(complete=False)

    assert 'classification_unavailable' in body
    assert 'daecore memory reclassify' in body


def test_a_complete_stamp_adds_no_classification_line() -> None:
    # A complete stamp is the normal case and needs no per-write commentary.
    body = _body(complete=True)

    assert 'classification' not in body


def test_the_acknowledgement_omits_lifecycle_timers_and_internal_durability() -> None:
    import json

    packet = json.loads(_body(complete=True))
    assert 'lifecycle' not in packet and 'classification' not in packet
    assert 'durability' not in packet
    assert packet['reference'] == mem_ref('abc') and packet['outcome'] == 'created'
