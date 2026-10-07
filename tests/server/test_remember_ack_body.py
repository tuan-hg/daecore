"""The remember acknowledgement reports classification state without false advice."""
from __future__ import annotations

import json
import time

from daecore.memory.records.remember import (
    ClassificationState,
    RememberDisposition,
    RememberWriteResult,
)
from daecore.server.tools.memory import _remember_result
from tests._helpers.evidence_ids import mem_ref, shown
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


def _body(*, complete: bool, state: ClassificationState) -> str:
    return _remember_result(
        RememberWriteResult(
            _stored(complete=complete),
            RememberDisposition.CREATED,
            state,
        ),
    ).serialize(time.perf_counter()).content[0].text


def test_a_pending_stage_needs_no_notice_and_no_repair_advice() -> None:
    body = _body(complete=False, state=ClassificationState.PENDING)

    assert 'notices' not in json.loads(body)
    assert 'classification' not in body and 'reclassify' not in body


def test_an_unavailable_classification_reports_the_recovery_obligation() -> None:
    body = _body(complete=False, state=ClassificationState.UNAVAILABLE)

    assert 'classification_unavailable' in body
    assert 'daecore memory reclassify' in body


def test_a_complete_stamp_adds_no_classification_line() -> None:
    # A complete stamp is the normal case and needs no per-write commentary.
    body = _body(complete=True, state=ClassificationState.COMPLETE)

    assert 'classification' not in body


def test_the_acknowledgement_omits_lifecycle_timers_and_internal_durability() -> None:
    import json

    packet = json.loads(_body(complete=True, state=ClassificationState.COMPLETE))
    assert 'lifecycle' not in packet and 'classification' not in packet
    assert 'durability' not in packet
    assert packet['id'] == shown(mem_ref('abc')) and packet['outcome'] == 'created'
