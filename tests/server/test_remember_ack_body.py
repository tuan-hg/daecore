"""The remember acknowledgement reports classification only when it is actionable."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.server.tools.memory import _format_remember_success_body


def _stored(*, complete: bool):
    return SimpleNamespace(
        attention=SimpleNamespace(value='candidate'),
        content_types=['decision'],
        facet_posteriors={'decision': 0.91} if complete else None,
        classifier_version='classifier-current' if complete else None,
        tau_version='tau-current' if complete else None,
        metadata={},
    )


def _body(*, complete: bool) -> str:
    return _format_remember_success_body(
        'mem_abc',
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
