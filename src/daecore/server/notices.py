"""Shared agent-facing meanings for tool notice codes."""

_MESSAGES = {
    'authoring_model_conflict': (
        'The host model report differs from the supplied model. The write records the host-reported '
        'model and preserves both values in its event history.'
    ),
    'authoring_model_evidence_unavailable': (
        'Host model evidence could not be matched to this call. The supplied model declaration was retained.'
    ),
    'authoring_model_unknown': (
        'Authoring model is unknown. Check current-request or active-session metadata and supply '
        'the exact model ID when available; otherwise keep null.'
    ),
    'classification_pending': 'Saved durably; classification completes in the background and inspect shows the result.',
    'projection_wakeup_deferred': 'Saved durably; search publication will resume on the next background retry.',
    'similar_memory_probe_unavailable': 'Saved without the similarity check; an existing memory may express the same claim.',
    'corpus_index_unavailable': 'No verified retrieval index could be read; coverage from the affected channels is unavailable.',
    'corpus_embedder_unavailable': 'The query embedder was unavailable, so eligible channels used lexical relevance only.',
    'memory_embedder_unavailable': 'The query embedder was unavailable, so eligible channels used lexical relevance only.',
    'memory_store_unavailable': 'Memory could not be searched. An empty result does not establish that no matching memory exists.',
    'memory_record_unreadable': 'An unreadable memory was excluded. Coverage is incomplete; run daecore doctor --deep.',
    'memory_activity_stale': 'Memory activity changed during the read. Coverage is incomplete; retry for current activity.',
    'memory_channel_degraded': 'The memory channel served with reduced coverage.',
    'source_index_building': 'The source index is being built; source coverage is incomplete.',
    'calibration_rejected': 'Relevance calibration was rejected; returning best-available evidence.',
    'files_mentioned_uncited': (
        'Saved; it names indexed files but cites none. Cite what it relies on (citations, or update_citations) '
        'so a later change to those files reaches it.'
    ),
    'links_incomplete': (
        'Citation statuses and written links were not counted in the time the other counts left; '
        'every other count is exact.'
    ),
    'links_unavailable': (
        'The source index could not be read, so citation statuses and written links were not counted; '
        'every other count is exact.'
    ),
    'link_support_unavailable': (
        'Cited support could not be read, so no returned memory carries a support flag; this says nothing '
        'about whether its support changed.'
    ),
}


# Why a historical recall served current evidence instead. A busy store or
# evidence that moved during the read can succeed on a retry; a state too
# large to rebuild or unreadable history cannot, so those never suggest one.
_HISTORICAL_FALLBACK_MESSAGES = {
    'busy': 'The earlier state could not be read because storage was busy; these are current results. '
            'Retrying may serve the earlier state.',
    'changed': 'Evidence changed while the earlier state was read; these are current results. '
               'Retrying may serve the earlier state.',
    'too_large': 'The earlier state is too large to rebuild in one response; these are current results.',
    'unavailable': 'The earlier state could not be read; these are current results.',
}


def tool_notice(code: str, *, reason=None, count=None, display_name=None, limit=None) -> dict:
    if code == 'historical_fallback':
        message = _HISTORICAL_FALLBACK_MESSAGES[reason]
    elif code == 'corpus_workspace_unresolved':
        from daecore.workspace.scope import unresolved_notice

        message = unresolved_notice(reason, display_name)
    elif code == 'recall_limit_reached':
        from daecore.retrieval.prefix_selection import MAX_SELECTED

        tail = (f'{count} additional ranked candidate(s) met the relevance threshold and were omitted. '
                if count else 'More relevant context may exist outside this result set. ')
        message = (f'Recall reached its {MAX_SELECTED if limit is None else limit}-result limit. {tail}'
                   'If you need more coverage, narrow or rephrase the query.')
    else:
        from daecore.inference.execution import accelerator_message

        message = accelerator_message(code) or _MESSAGES.get(
            code, f'The operation reported {code}; check health for details.')
    result = {'code': code, 'message': message}
    if reason is not None:
        result['reason'] = reason
    if count is not None:
        result['count'] = count
    return result


def tool_notices(codes) -> list[dict]:
    """Preserve each notice once; an unknown notice never breaks a saved write."""
    return [tool_notice(code) for code in dict.fromkeys(str(code) for code in codes)]
