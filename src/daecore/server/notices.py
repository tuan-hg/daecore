"""Shared agent-facing meanings for tool notice codes."""

from daecore.memory.evidence_inspection import OWNED_ONLY_NOTE, SOURCE_CONTEXT_UNAVAILABLE

_MESSAGES = {
    'authoring_model_conflict': (
        'The host model report differs from the supplied model. The write records the host-reported '
        'model and preserves both values in its event history.'
    ),
    'authoring_model_evidence_unavailable': (
        'Host model evidence could not be matched to this call. The supplied model declaration was retained.'
    ),
    'authoring_model_unknown': 'Model unknown; pass its name as your instructions give it, such as "Claude Opus 5.5".',
    'projection_wakeup_deferred': 'Saved durably; search publication will resume on the next background retry.',
    'notes_left_unavailable': (
        'The correction is saved; the notes its retired memories keep could not be read. Inspect each retired '
        'memory for notes worth carrying.'
    ),
    'link_upkeep_unavailable': (
        'The write succeeded; its current link summary could not be read. Inspect links when available.'
    ),
    'related_memories_unavailable': (
        'Saved. The memories closest to it were not looked up in time, so none is listed; an existing memory '
        'may state the same claim: recall its opening words to compare.'
    ),
    'search_suggestion_unavailable': (
        'The exact-search suggestion could not be built; browse the question\'s distinctive words instead.'
    ),
    'corpus_index_unavailable': 'No verified retrieval index could be read; coverage from the affected channels is unavailable.',
    'corpus_embedder_unavailable': 'The query embedder was unavailable, so eligible channels used lexical relevance only.',
    'memory_embedder_unavailable': 'The query embedder was unavailable, so eligible channels used lexical relevance only.',
    'memory_store_unavailable': 'Memory could not be searched. An empty result does not establish that no matching memory exists.',
    'memory_record_unreadable': 'An unreadable memory was excluded. Coverage is incomplete; run daecore doctor.',
    'memory_activity_stale': 'Memory activity changed during the read. Coverage is incomplete; retry for current activity.',
    'memory_channel_degraded': 'The memory channel served with reduced coverage.',
    'source_index_building': 'The source index is being built; source coverage is incomplete.',
    'calibration_rejected': 'Relevance calibration was rejected; returning best-available evidence.',
    'files_mentioned_uncited': (
        'Saved; it names the indexed `files` listed here but cites none. Cite what it relies on (citations, or '
        'update_citations), quoting the words it rests on (a records file is cited whole), so a later change to '
        'them reaches it.'
    ),
    'links_incomplete': (
        'Citation statuses and written links were not counted in the time the other counts left; '
        'every other count is exact.'
    ),
    'links_unavailable': (
        'The source index could not be read, so citation statuses and written links were not counted; '
        'every other count is exact.'
    ),
    'reports_omitted': 'Optional reports were omitted to fit the reply. Request those reports separately.',
    'reports_empty': ('Reports with no records of the kinds they measure were left out; their absence is not a '
                      'count of zero.'),
    'citation_queue_unavailable': 'Citations to recheck could not be read; that queue is unknown here, not empty.',
    'recall_returns_unavailable': 'Recall return counts could not be read; they are unknown here, not zero.',
    'code_reference_queue_unavailable': (
        'Memories whose code references went missing could not be read; that queue is unknown here, not empty.'
    ),
    'missing_code_references': (
        'Marked memories mention code names Daecore found in your projects after the memory was written; no '
        'check has found them since the date shown. That does not make the memory wrong: a historical note can '
        'still be right. Verify advice that depends on those names; inspect lists them.'
    ),
    'code_references_incomplete': (
        'No code name check has published its results yet, so no code name can be found missing; memories '
        'flagged for missing code names are unknown here, not absent.'
    ),
    'files_unchecked': ('Some memories\' file names have no published check of their current text yet. They '
                        'remain unresolved until the next check.'),
    'delivered_queries_unavailable': 'Delivery history could not be read; it is unknown here, not empty.',
    'labels_unavailable': 'Classifier labels could not be read; each role is unknown here, not absent.',
    'source_context_unavailable': SOURCE_CONTEXT_UNAVAILABLE,
    'sections_not_applicable': OWNED_ONLY_NOTE,
    'later_records_excluded': (
        'Dates read when text was saved, so anything saved after recorded_to is left out, including '
        'replacements of older memories and later write-ups. Drop recorded_to to include them.'
    ),
    'link_support_unavailable': (
        'Some citation checks could not finish. Independently known support warnings remain visible; '
        'a missing warning does not establish that support is current.'
    ),
    'ranked_results_exhausted': (
        'No ranked result is left to show. More that match may exist: for every match of its words, browse them.'
    ),
}


def _enabled_workspace_names() -> tuple[str, ...] | None:
    """The public names a request can pass in `workspaces`; None when the registry cannot be read."""
    from daecore.server.scoping import enabled_workspace_names, load_registry_or_none

    try:
        registry = load_registry_or_none()
    except Exception:  # noqa: BLE001 - a notice never fails its reply over the names it could add
        return None
    return None if registry is None else enabled_workspace_names(registry)


def tool_notice(code: str, *, reason=None, count=None, display_name=None, limit=None,
                at_least: bool = False, continued: bool = False, provider: str = 'GPU') -> dict:
    """One notice. For a reached recall limit, ``at_least`` says every candidate ranked qualified, so
    the count is a floor, and ``continued`` that the reply's cursor reads the results it counts. A model
    failure is worded for the ``provider`` that reported it."""
    if code == 'corpus_workspace_unresolved':
        from daecore.workspace.scope import unresolved_notice

        message = unresolved_notice(reason, display_name, _enabled_workspace_names())
    elif code == 'worktree_checkout':
        message = (f"Using the registered checkout for {display_name!r}. "
                   "Its index excludes changes made only in this worktree.")
    elif code == 'files_unchecked' and count is not None:
        message = (f'{count} visible memory record(s) name files not yet checked in the selected workspaces. '
                   'Whether they match is unknown; retry after the next completed file scan.')
    elif code == 'recall_limit_reached':
        from daecore.retrieval.prefix_selection import MAX_SELECTED

        more = f"{'At least ' if at_least else ''}{count} additional ranked candidate(s) met the relevance threshold"
        tail = ('More relevant context may exist outside this result set. ' if not count else
                f'{more}: pass `cursor` with the same arguments to read them. ' if continued else
                f'{more} and were omitted. ')
        message = (f'Recall reached its {MAX_SELECTED if limit is None else limit}-result limit. {tail}'
                   'For every match of its words, browse them; to narrow, add a date range or kinds.')
    elif code == 'ranked_results_left_out':
        message = (f'{count} ranked result(s) are no longer current or readable and were left out.')
    elif code == 'ranking_partial':
        # A device's speed, so the same call ranks the same way again: no retry is offered.
        message = (f"Reranked the top {count} of {limit} candidates: this device could not rerank them all within "
                   "the call's time limit, so a relevant match beyond them may be missing.")
    else:
        from daecore.inference.failures import accelerator_message

        message = accelerator_message(code, provider) or _MESSAGES.get(
            code, f'The operation reported {code}; check health for details.')
    result = {'code': code, 'message': message}
    if reason is not None:
        result['reason'] = reason
    if count is not None:
        result['count'] = count
    return result


def workspace_notices(selection) -> list[dict]:
    """Explain a default that supplied a different checkout or no documents."""
    if selection is None:
        return []
    if selection.checkout_name is not None:
        return [tool_notice('worktree_checkout', display_name=selection.checkout_name)]
    if selection.state == 'unresolved':
        from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE

        return [tool_notice(CORPUS_UNRESOLVED_CODE, reason=selection.reason, display_name=selection.display_name)]
    return []


def tool_notices(codes) -> list[dict]:
    """Preserve each notice once; an unknown notice never breaks a saved write."""
    return [tool_notice(code) for code in dict.fromkeys(str(code) for code in codes)]
