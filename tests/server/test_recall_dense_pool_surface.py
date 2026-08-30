"""A truncated dense pool must reach the agent, not only stderr and the CLI.

`searcher.dense_degradation` records that a dense pool was served shallower
than the depth a query asked for, so rows a structural filter would have
admitted past that depth could not surface. It reached a stderr line and
`daecore search`; every MCP recall answered as if the pool had been complete.

This is a COMPLETENESS caveat and is surfaced as its own entry rather than as
the corpus channel's `degradation_reason`:

  * the delivered rows are valid and correctly ranked -- unlike
    `corpus_embedder_unavailable`, which says the dense lane did not run;
  * `degradation_reason` gates the result cache, and a corpus permanently past
    the exact-scan bound would otherwise disable caching for every query;
  * the taxonomy carries ONE reason per channel with a precedence order, and a
    ceiling that does not invalidate an answer must not displace an outage.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.retrieval.searcher import DENSE_POOL_TRUNCATED, DenseDegradation
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.search.degradation import optional_observation
from daecore.server.search.recall import (
    RecallCorpusResults,
)
from daecore.server.tools import recall as recall_tools
from tests._helpers.evidence_ids import corp_ref


def _degradation() -> DenseDegradation:
    return DenseDegradation(
        code=DENSE_POOL_TRUNCATED,
        reason='exact scan declined: 90000 vectors exceeds '
               'DAECORE_DENSE_EXACT_MAX_ROWS=50000',
        requested=90000,
        served=4096,
        corpus=90000,
    )


def _corpus_item() -> dict:
    return {
        'id': corp_ref('dense-pool'),
        'chunk_id': corp_ref('dense-pool'),
        'title': 'Rollback runbook',
        'source_path': 'docs/runbook.md',
        'text': 'Roll the deployment back before the index rebuild.',
        'score': 0.4,
        'origin': 'declared',
        'standing': 'canonical',
        'corpus_state': 'live',
    }


def _install_searcher(monkeypatch, degradation):
    monkeypatch.setattr(
        server, '_get_searcher',
        lambda: SimpleNamespace(dense_degradation=degradation),
    )


@pytest.fixture
def recall_boundary(monkeypatch):
    """The recall tool with every seam stubbed except the searcher."""
    seen: dict = {'channel_status': None}
    empty_memory = {
        'items': [], 'filtered_total': 0, 'filtered_reasons': {}, 'dropped': [],
    }

    monkeypatch.setattr(server, '_extract_agent_attribution', lambda _c: (None, None))
    monkeypatch.setattr(server, '_extract_request_cwd', lambda _c: None)
    monkeypatch.setattr(
        server, '_resolve_scoping',
        lambda *_a, **_kw: (CorpusWorkspaceSelection.merged(), None, None),
    )
    monkeypatch.setattr(server, '_get_config', lambda: SimpleNamespace())
    monkeypatch.setattr(server, '_configured_source_entries', lambda *_a, **_kw: [])
    monkeypatch.setattr(server, '_get_memory_store', lambda: object())
    monkeypatch.setattr(server, '_profile_recall', lambda *_a: None)
    monkeypatch.setattr(server, '_embed', lambda _q: [0.1])
    monkeypatch.setattr(
        'daecore.observability.event_log.append_mcp_event', lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        server, '_search_recall_channels',
        lambda _query, _embedding, **_kw: (
            RecallCorpusResults(
                [_corpus_item()],
                dense_degradation=optional_observation(
                    server._get_searcher(),
                    'dense_degradation',
                ),
            ),
            None,
            {},
        ),
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_a, **_kw: dict(empty_memory),
    )

    def _append_recall(**kwargs):
        seen['channel_status'] = kwargs.get('channel_status')
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall', _append_recall,
    )

    return recall_tools.recall.__wrapped__, seen


# --- recall ----------------------------------------------------------------

def test_truncated_pool_reaches_channel_status(recall_boundary, monkeypatch):
    tool, seen = recall_boundary
    _install_searcher(monkeypatch, _degradation())

    tool('deployment rollback', ctx=None)

    corpus = seen['channel_status']['corpus']
    assert corpus[DENSE_POOL_TRUNCATED] == {
        'code': DENSE_POOL_TRUNCATED,
        'requested': 90000,
        'served': 4096,
        'corpus': 90000,
    }


def test_truncated_pool_is_named_in_the_body(recall_boundary, monkeypatch):
    tool, _seen = recall_boundary
    _install_searcher(monkeypatch, _degradation())

    body = tool('deployment rollback', ctx=None)

    assert DENSE_POOL_TRUNCATED in body
    assert '90000' in body and '4096' in body
    assert 'validity' in body, 'the caveat must say the shown rows are still good'


def test_no_truncation_leaves_the_key_absent(recall_boundary, monkeypatch):
    tool, seen = recall_boundary
    _install_searcher(monkeypatch, None)

    body = tool('deployment rollback', ctx=None)

    assert DENSE_POOL_TRUNCATED not in seen['channel_status']['corpus']
    assert DENSE_POOL_TRUNCATED not in body


def test_truncation_does_not_set_the_degraded_flag(recall_boundary, monkeypatch):
    """Completeness, not validity: the channel itself served correctly."""
    tool, seen = recall_boundary
    _install_searcher(monkeypatch, _degradation())

    tool('deployment rollback', ctx=None)

    corpus = seen['channel_status']['corpus']
    assert corpus['degraded'] is False
    assert 'degradation_reason' not in corpus


def test_an_embedder_outage_still_owns_the_degradation_reason(
    recall_boundary, monkeypatch,
):
    """Both can be true at once; they occupy different fields."""
    tool, seen = recall_boundary
    _install_searcher(monkeypatch, _degradation())

    def _raise(_query):
        raise RuntimeError('embedder bundle is missing or incomplete')
    monkeypatch.setattr(server, '_embed', _raise)

    tool('deployment rollback', ctx=None)

    corpus = seen['channel_status']['corpus']
    assert corpus['degradation_reason'] == 'corpus_embedder_unavailable'
    assert corpus[DENSE_POOL_TRUNCATED]['served'] == 4096


def test_an_unreadable_degradation_observation_never_breaks_a_recall(
    recall_boundary,
    monkeypatch,
):
    """A caveat that can take a recall down is worse than a missing caveat."""
    tool, seen = recall_boundary

    class _BrokenObservation:
        @property
        def dense_degradation(self):
            raise RuntimeError('observation unavailable')

    monkeypatch.setattr(server, '_get_searcher', _BrokenObservation)

    body = tool('deployment rollback', ctx=None)

    assert 'Roll the deployment back' in body
    assert DENSE_POOL_TRUNCATED not in seen['channel_status']['corpus']


def test_a_searcher_without_the_attribute_is_tolerated(recall_boundary, monkeypatch):
    tool, seen = recall_boundary
    monkeypatch.setattr(server, '_get_searcher', lambda: object())

    tool('deployment rollback', ctx=None)

    assert DENSE_POOL_TRUNCATED not in seen['channel_status']['corpus']


# --- recall_timeline -------------------------------------------------------

@pytest.fixture
def timeline_boundary(monkeypatch):
    seen: dict = {'channel_status': None}

    monkeypatch.setattr(server, '_extract_agent_attribution', lambda _c: (None, None))
    monkeypatch.setattr(server, '_extract_request_cwd', lambda _c: None)
    monkeypatch.setattr(
        server, '_resolve_scoping',
        lambda *_a, **_kw: (CorpusWorkspaceSelection.merged(), None, None),
    )
    monkeypatch.setattr(server, '_get_config', lambda: SimpleNamespace())
    monkeypatch.setattr(server, '_profile_recall', lambda *_a: None)
    monkeypatch.setattr(server, '_format_retrieval_summary', lambda **_kw: 'summary')
    monkeypatch.setattr(server, '_format_retrieval_metrics', lambda **_kw: {})
    monkeypatch.setattr(server, '_wrap_with_banner', lambda _t, body, *_a, **_kw: body)
    monkeypatch.setattr(server, '_embed', lambda _q: [0.1])
    monkeypatch.setattr(
        server, '_search_timeline_merged', lambda *_a, **_kw: [_corpus_item()],
    )
    monkeypatch.setattr(
        'daecore.observability.event_log.append_mcp_event', lambda *_a, **_kw: None,
    )

    def _append_recall(**kwargs):
        seen['channel_status'] = kwargs.get('channel_status')
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall', _append_recall,
    )

    return recall_tools._make_timeline_recall_tool().__wrapped__, seen


def test_timeline_surfaces_a_truncated_pool(timeline_boundary, monkeypatch):
    tool, seen = timeline_boundary
    _install_searcher(monkeypatch, _degradation())

    body = tool('rollback', ctx=None)

    assert seen['channel_status']['corpus'][DENSE_POOL_TRUNCATED]['served'] == 4096
    assert DENSE_POOL_TRUNCATED in body
    assert seen['channel_status']['corpus']['degraded'] is False


def test_timeline_without_truncation_omits_the_key(timeline_boundary, monkeypatch):
    tool, seen = timeline_boundary
    _install_searcher(monkeypatch, None)

    body = tool('rollback', ctx=None)

    assert DENSE_POOL_TRUNCATED not in seen['channel_status']['corpus']
    assert DENSE_POOL_TRUNCATED not in body
