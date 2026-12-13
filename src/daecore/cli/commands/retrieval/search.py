"""The search command and faithful evidence rendering."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

from daecore import exit_codes, term
from daecore.cli import data
from daecore.evidence_dates import date_label
from daecore.memory.name_support import NAME_DETAILS_TIME_PATHS
from daecore.memory.read_facts import READ_FACT_TIME_PATHS

# ``search --json`` shows the daemon's retrieval response with local times.
# The times an inspection shows locally, a passage's dates included; a date known only to the day names no
# offset and stays as written.
INSPECTION_TIMES = (
    *NAME_DETAILS_TIME_PATHS,
    *(('read_facts', *path) for path in READ_FACT_TIME_PATHS),
    ('lineage', 'events', '[]', 'at'),
    ('record', 'created_at'), ('record', 'first_recorded_at'), ('record', 'updated_at'),
    ('record', 'recorded_at'), ('occurrence', 'recorded_at'), ('document', 'recorded_at'),
    ('body_dates', '*', 'recorded_at'),
    ('context', 'siblings', '[]', 'recorded_at'),
    ('record', 'invalid_at'), ('record', 'citations', '[]', 'at'),
    ('record', 'continuity', 'first_seen_at'), ('record', 'continuity', 'last_seen_at'),
    ('annotations', 'active', '[]', 'at'), ('annotations', 'active', '[]', 'citations', '[]', 'at'),
    ('annotations', 'stale', '[]', 'at'), ('annotations', 'stale', '[]', 'citations', '[]', 'at'),
    ('events', 'rows', '[]', 'created_at'),
    ('events', 'rows', '[]', 'metadata', 'added', '[]', 'at'),
    ('events', 'rows', '[]', 'metadata', 'citations', '[]', 'at'),
    ('delivered_queries', 'rows', '[]', 'created_at'),
    ('recall_returns', 'last_returned_by_recall'),
    ('occurrence', 'created_at'), ('occurrence', 'updated_at'),
    ('occurrence', 'corpus_date'),
    # Stored metadata: the times Daecore wrote into it.
    ('record', 'metadata', 'authors', '[]', 'at'), ('record', 'metadata', '_daecore_imported_at'),
    ('record', 'metadata', '_daecore_source_written_at'),
    ('record', 'metadata', 'continuity_provenance', 'first_seen_at'),
    ('record', 'metadata', 'continuity_provenance', 'last_seen_at'),
)
_ITEM_TIMES = (
    *READ_FACT_TIME_PATHS,
    ('created_at',), ('recorded_at',), ('annotations', '[]', 'at'),
)


def _shown_inspection(inspection: dict, local=None) -> dict:
    """An inspection as the command line shows it in ``local``, the machine's calendar by default: a copy
    with its times in local time, and its continuity sentence rebuilt from the sightings it names."""
    from daecore.memory.records.continuity_provenance import describe_continuity_provenance
    from daecore.time_utils import calendar, shown_times

    local = local or calendar()
    shown = shown_times(inspection, INSPECTION_TIMES, local)
    continuity = (inspection.get('record') or {}).get('continuity')
    if isinstance(continuity, dict) and continuity.get('summary'):
        shown['record']['continuity']['summary'] = describe_continuity_provenance(
            continuity, converted=bool(continuity.get('converted')), show=local.show)
    return shown


def _shown_payload(payload: dict) -> dict:
    """A retrieval response as ``search --json`` emits it."""
    from daecore.time_utils import calendar, shown_times

    local = calendar()
    shown = shown_times(payload, tuple((field, '[]', *path) for field in ('items', 'pending')
                                      for path in _ITEM_TIMES), local)
    if isinstance(payload.get('inspection'), dict):
        shown['inspection'] = _shown_inspection(payload['inspection'], local)
    shown.pop('schema_version')  # The daemon wire stamp is not the CLI contract.
    return shown


def _usage(message: str, *, machine_mode: bool, mode: str) -> int:
    if machine_mode:
        from daecore.retrieval.contracts import RetrievalResponse

        data.emit_json(_shown_payload(RetrievalResponse.failure(
            None,
            mode=mode,
            error=message,
            code='invalid_request',
        ).to_payload()))
        return exit_codes.USAGE
    from daecore.term.verb_help import render_usage_error

    render_usage_error('daecore search', message)
    return exit_codes.USAGE


def _request_from_args(args):
    from daecore.retrieval.contracts import RetrievalRequest

    reference = getattr(args, 'inspect', None)
    query = getattr(args, 'query', None)
    if reference and query:
        raise ValueError('provide a query or --inspect REF, not both')
    if not reference and not query:
        raise ValueError('provide a query or --inspect REF')
    cwd = str(Path.cwd().resolve())
    if reference:
        forbidden = [
            name
            for name, value in (
                ('--focus', getattr(args, 'focus', None)),
                ('--workspace', getattr(args, 'workspace', None)),
                ('--all', getattr(args, 'all_workspaces', False)),
                ('--type', getattr(args, 'result_type', None)),
                ('--verbose', getattr(args, 'verbose', False)),
            )
            if value is not None and value is not False
        ]
        if forbidden:
            raise ValueError(
                '--inspect does not accept ' + ', '.join(forbidden)
            )
        return RetrievalRequest.inspect(
            reference,
            include_bodies=bool(getattr(args, 'include_bodies', False)),
            cursor=getattr(args, 'cursor', None),
            cwd=cwd,
        )
    if getattr(args, 'include_bodies', False) or getattr(args, 'cursor', None):
        raise ValueError('--include-bodies and --cursor require --inspect')
    return RetrievalRequest.search(
        query,
        workspaces=('all' if getattr(args, 'all_workspaces', False)
                    else getattr(args, 'workspace', None) or 'current'),
        focus=getattr(args, 'focus', None) or 'general',
        id_prefix=_TYPE_PREFIXES.get(getattr(args, 'result_type', None)),
        cwd=cwd,
    )


# `--type` keeps its words; the request names kinds by id prefix.
_TYPE_PREFIXES = {'memory': ('mem_', 'imp_'), 'corpus': ('corp_',)}


def section_label(section_path: str) -> str:
    """Where a passage sits in its file, as a search card shows it: the titles of the headings above it, as the
    file writes them."""
    return ' > '.join(part.strip() for part in section_path.split(' > ') if part.strip())


_KINDS = {'owned_memory': 'saved memory', 'imported_memory': 'agent memory', 'corpus': 'file passage'}
_PREFIX_KINDS = {'mem_': 'saved memory', 'imp_': 'agent memory', 'corp_': 'file passages'}


class _Row(NamedTuple):
    """One notice as a person reads it: what happened and why, the fix where stored data needs a repair,
    and whether the fault also cost the results their usefulness estimates."""

    text: str
    fix: str | None = None
    unestimated: bool = False
    informational: bool = False


# What each search notice means for a person. The agent wording names channels, tools and fusion order; a
# person reads what was searched and why. A notice whose code has no row is told as incomplete results.
_EMBEDDER = _Row('Matched by keywords only: the embedding model was unavailable', unestimated=True)
_MODEL_FAILED = _Row('A model failed during this search: results may be less relevant', unestimated=True)
_RERANK_FAILED = 'Reranking failed: matches are in search order'
_NO_ESTIMATES = 'Usefulness estimates unavailable: showing the best available matches'
_NOTICE_ROWS = {
    'corpus_embedder_unavailable': _EMBEDDER,
    'source_index_building': _Row('Some files are still being indexed. Results cover the files ready so far.'),
    'memory_embedder_unavailable': _EMBEDDER,
    'corpus_index_unavailable': _Row('Files were not searched: the file index could not be read',
                                     'daecore doctor', unestimated=True),
    # A rejected calibration only removes the estimates.
    'calibration_rejected': _Row(_NO_ESTIMATES, unestimated=True),
    # This device's speed, not a failure: the same search ranks the same way again.
    'ranking_partial': _Row('Reranked only the top candidates: this device could not rerank them all in time'),
    'rerank_time_limited': _Row('Reranking did not fit in the time a search allows on this device: matches are '
                                'in search order', unestimated=True),
}
# A memory channel that served less names its cause in the notice's reason.
_UNREAD_MEMORY = _Row('Memories were not searched: they could not be read', 'daecore doctor')
_MEMORY_ROWS = {
    'memory_embedder_unavailable': _EMBEDDER,
    'memory_store_unavailable': _UNREAD_MEMORY,
    'memory_context_unavailable': _UNREAD_MEMORY,
    'memory_index_unavailable': _Row('Some memories may be missing: the memory index could not be read',
                                     'daecore doctor', unestimated=True),
    'memory_record_unreadable': _Row('An unreadable memory was left out', 'daecore doctor'),
}
_MEMORY_DEFAULT = _Row('Some memories may be missing from the results')
_UNKNOWN = _Row('Results may be incomplete')

_PIPELINES = {'hybrid_rerank': 'keywords and meaning, then reranked', 'hybrid_fusion': 'keywords and meaning',
              'lexical_fallback': 'keywords only'}
_RERANKER_STATES = {'served': 'used', 'partial': 'used on the top candidates', 'degraded': 'failed',
                    'time_limited': 'not finished: too slow for the time limit', 'operator_off': 'turned off',
                    'unavailable': 'unavailable', 'not_run_no_candidates': 'not run: nothing to rerank'}


def _model_failure(code: str) -> bool:
    """A model that failed during the search: the reranker, or an accelerator failure of either model."""
    return code.startswith(('gpu_', 'rerank'))


def _notice_row(notice: dict) -> _Row | None:
    """The row one notice reads as, or None for a code no row covers."""
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE, notice_cause

    code = str(notice.get('code'))
    if code == CORPUS_UNRESOLVED_CODE:
        return _Row('Searched memory only: ' + notice_cause(str(notice.get('message') or '')))
    if code == 'worktree_checkout':
        return _Row(notice['message'], informational=True)
    if code == 'recall_limit_reached':
        # The agent notice routes to the browse tool, which search does not offer.
        omitted = notice.get('count')
        return _Row((f"{term.count(omitted, 'more matching result')} not shown" if omitted
                     else 'More matching results may exist') + '; narrow or rephrase the query to see them')
    if code == 'memory_channel_degraded':
        return _MEMORY_ROWS.get(str(notice.get('reason')), _MEMORY_DEFAULT)
    if code in _NOTICE_ROWS:
        return _NOTICE_ROWS[code]
    return _MODEL_FAILED if _model_failure(code) else None


def _notice_rows(response) -> dict[_Row, list[str]]:
    """Each notice as one person-facing row with the codes it tells, each row told once."""
    rows: dict[_Row, list[str]] = {}
    for notice in response.notices:
        code = str(notice.get('code'))
        if code == 'memory_channel_degraded':
            code = f"{code} ({notice.get('reason')})"
        rows.setdefault(_notice_row(notice) or _UNKNOWN, []).append(code)
    return {row: list(dict.fromkeys(codes)) for row, codes in rows.items()}


def _ranking_row(status: str | None, reranker_state: str | None, *, explained: bool) -> tuple[str, str] | None:
    """How the results are ordered, when that is not the calibrated order: a row only where no notice
    already gives the cause. Without results there is no order to tell."""
    if status is None:
        return None
    if status == 'low_confidence_best_available':
        return 'warn', 'Low confidence: showing the best available matches'
    if status == 'reranker_not_configured':
        # The operator's choice, not a fault.
        return 'info', 'Reranking is turned off: matches are in search order'
    if reranker_state == 'degraded':
        return 'warn', _RERANK_FAILED
    if status in ('confident', 'no_candidates') or explained:
        return None
    return 'warn', _NO_ESTIMATES


def _render_card(head: str, label: str, detail: str, item: dict, dot: str) -> None:
    term.block('', stream=sys.stdout)
    # Keep operands on one emitted line; terminals may soft-wrap them.
    term.block('  ' + head + f' {label}', stream=sys.stdout, styled=True)
    term.paragraph(term.style(detail, 'dim'), indent=4, stream=sys.stdout, styled=True)
    term.paragraph(date_label(item, term.format_when), indent=4, stream=sys.stdout)
    location = item.get('source_path')
    section = section_label(item.get('section_path') or '')
    if location:
        term.block('    ' + str(location) + (f' {dot} {section}' if section else ''), stream=sys.stdout)
    term.excerpt(item.get('excerpt') or '', max_lines=6, complete=not item.get('truncated'),
                 inspect=f'daecore search --inspect {label}', stream=sys.stdout)


def _render_search(response, *, verbose: bool) -> None:
    from daecore.evidence_identity import abbreviate_many

    items, pending = list(response.items), list(response.pending)
    status = (response.selection or {}).get('status')
    reranker_state = (response.ranking or {}).get('reranker_state')
    dot = term.glyph('·', sys.stdout)
    labels = abbreviate_many([str(entry['reference']) for entry in (*items, *pending)])
    for item, label in zip(items, labels[:len(items)], strict=True):
        probability = item.get('usefulness_probability')
        estimate = (f'estimated usefulness {probability:.0%}' if probability is not None
                    else 'usefulness estimate unavailable')
        _render_card(term.style(f"{int(item['rank'])}.", 'bold'), label,
                     f"{_KINDS[item['kind']]} {dot} {estimate}", item, dot)
    for entry, label in zip(pending, labels[len(items):], strict=True):
        # Saved moments ago: shown apart from the ranked results and their count.
        kind = _PREFIX_KINDS['imp_' if str(entry['reference']).startswith('imp_') else 'mem_']
        _render_card(dot, label, f'{kind} {dot} awaiting indexing, not ranked', entry, dot)
    notices = _notice_rows(response)
    ranking = _ranking_row(status if items else None, reranker_state,
                           explained=any(row.unestimated for row in notices))
    # A failed reranker is the ranking row's to tell, when that row is shown: its model notices join it.
    ranked = notices.pop(_MODEL_FAILED, []) if ranking and ranking[1] == _RERANK_FAILED else []
    if (items or pending) and (ranking or notices):
        term.block('', stream=sys.stdout)
    # -v names the codes each row tells; an unknown notice has only its code to tell.
    if ranking:
        term.step(ranking[0], ranking[1], detail=', '.join(ranked) if verbose and ranked else None,
                  stream=sys.stdout)
    for row, codes in notices.items():
        term.step('info' if row.informational else 'warn', row.text,
                  detail=', '.join(codes) if verbose or row is _UNKNOWN else None, fix=row.fix,
                  stream=sys.stderr)
    if verbose:
        request = response.request
        prefixes = request.get('id_prefix') or tuple(_PREFIX_KINDS)
        ranking_info = response.ranking or {}
        pipeline, state = ranking_info.get('pipeline'), ranking_info.get('reranker_state')
        ranking = _PIPELINES.get(pipeline, str(pipeline or 'unknown'))
        if pipeline == 'lexical_fallback' and state in {'served', 'partial'}:
            ranking = 'keywords, then reranked'
        term.panel(
            'Search details',
            [
                ('workspaces', ', '.join(request['workspaces']) if isinstance(request.get('workspaces'), list)
                 else str(request.get('workspaces'))),
                ('kinds', ', '.join(_PREFIX_KINDS.get(prefix, prefix) for prefix in prefixes)),
                ('ranking', ranking),
                ('reranker', _RERANKER_STATES.get(state, str(state or 'unknown'))),
                ('index generation', str(ranking_info.get('generation') or 'none')),
                ('ranking identity', str(ranking_info.get('identity') or 'unknown')),
            ],
            stream=sys.stdout,
        )
    summary = f"{len(items):,} result{'' if len(items) == 1 else 's'}" if items else 'No matches'
    if pending:
        summary += f' {dot} {len(pending):,} awaiting indexing'
    attention = bool(any(not row.informational for row in notices) or pending
                     or (ranking and ranking[0] == 'warn'))
    term.summary(summary, ok=None if attention else True, stream=sys.stdout)


def _render_inspection(response) -> None:
    from daecore.cli.commands.retrieval.inspection import (
        render_inspection_markdown,
    )

    data.emit(render_inspection_markdown(_shown_inspection(response.inspection or {})), end='')


# Refusals of the request as written: its query, reference or cursor.
_REFUSED_REQUESTS = frozenset({'invalid_request', 'invalid_reference', 'invalid_continuation'})


def cmd_search(args):
    machine_mode = bool(getattr(args, 'json', False))
    try:
        request = _request_from_args(args)
    except ValueError as exc:
        return _usage(
            str(exc),
            machine_mode=machine_mode,
            mode='inspect' if getattr(args, 'inspect', None) else 'search',
        )
    from daecore.daemon.retrieval_client import (
        DaemonRetrievalError,
        execute_daemon_retrieval,
    )

    noun = 'Inspection' if request.mode == 'inspect' else 'Search'
    try:
        if machine_mode:
            response = execute_daemon_retrieval(request)
        else:
            # One loader row, which says so while Daecore has to start first.
            label = 'Inspecting' if request.mode == 'inspect' else 'Searching'
            with term.waiting(label) as flow:
                response = execute_daemon_retrieval(
                    request,
                    starting=lambda: flow.stage('apply', 'Starting Daecore'),
                    ready=lambda: flow.stage('apply', label),
                )
    except DaemonRetrievalError as exc:
        if machine_mode:
            from daecore.retrieval.contracts import RetrievalResponse

            data.emit_json(_shown_payload(RetrievalResponse.failure(
                request,
                mode=request.mode,
                error=str(exc),
                code=exc.code,
                retryable=exc.retryable,
            ).to_payload()))
        else:
            # A daemon address set in the environment is refused with its own remedy.
            term.step('fail', f'{noun} failed' if exc.code == 'deadline_exceeded' else f'{noun} unavailable',
                      detail=str(exc), fix=None if exc.code == 'explicit_daemon_url_unsupported' else
                      'daecore doctor', stream=sys.stderr)
        return exit_codes.FAILED
    refused = not response.ok and response.code in _REFUSED_REQUESTS
    if machine_mode:
        data.emit_json(_shown_payload(response.to_payload()))
    elif refused:
        from daecore.term.verb_help import render_usage_error

        # Daecore refused the request as written, as a refusal before it was sent would be.
        render_usage_error('daecore search', response.error)
    elif not response.ok:
        term.step('fail', f'{noun} failed', detail=response.error, stream=sys.stderr)
    elif response.mode == 'inspect':
        _render_inspection(response)
    else:
        _render_search(response, verbose=bool(getattr(args, 'verbose', False)))
    if not response.ok:
        return exit_codes.USAGE if refused else exit_codes.FAILED
    return exit_codes.OK
