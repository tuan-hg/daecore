"""The remember acknowledgement reports classification only when it is actionable."""
from __future__ import annotations

from daecore.server.tools.memory import _format_remember_success_body
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.records import make_record


def _stored(*, complete: bool):
    return make_record(
        'a durable decision',
        id=mem_ref('abc'),
        content_types=['decision'],
        facet_posteriors={'decision': 0.91} if complete else None,
        classifier_version='classifier-current' if complete else None,
        tau_version='tau-current' if complete else None,
    )


def _body(*, complete: bool) -> str:
    return _format_remember_success_body(
        mem_ref('abc'),
        _stored(complete=complete),
        workspace_label='daecore',
        agent_runtime='claude-code',
        durable_outbox=True,
    )


def test_an_incomplete_stamp_names_the_repair_verb() -> None:
    body = _body(complete=False)

    assert 'restamp pending' in body
    assert 'memory reclassify' in body


def test_a_complete_stamp_adds_no_classification_line() -> None:
    # A complete stamp is the normal case and needs no per-write commentary.
    body = _body(complete=True)

    assert 'classification' not in body


def test_the_acknowledgement_states_the_derived_lifecycle_and_its_deadline() -> None:
    # A write's tier and attention are DERIVED, so the acknowledgement names
    # the deadline that produced them — otherwise the caller has to guess
    # when the record leaves the active working set.
    body = _body(complete=True)

    assert 'lifecycle: tier: short (auto) | attention: active | dormant after: ' in body
