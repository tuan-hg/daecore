"""The search command and faithful evidence rendering."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import data
from daecore.evidence_dates import date_label
from daecore.memory.name_support import NAME_DETAILS_TIME_PATHS, NAME_SUPPORT_TIME_PATHS
from daecore.memory.read_facts import CORRECTION_TIME_PATHS
from daecore.memory.records.contracts import EVENT_HEADER_TIME_PATHS

# ``search --json`` shows the daemon's retrieval response with local times.
# The times an inspection shows locally, a passage's dates included; a date known only to the day names no
# offset and stays as written.
INSPECTION_TIMES = (
    *NAME_DETAILS_TIME_PATHS,
    *(('read_facts', *path) for path in NAME_SUPPORT_TIME_PATHS),
    *(('read_facts', *path) for path in CORRECTION_TIME_PATHS),
    ('lineage', 'events', '[]', 'at'),
    ('record', 'created_at'), ('record', 'first_recorded_at'), ('record', 'updated_at'),
    ('record', 'recorded_at'), ('occurrence', 'recorded_at'), ('document', 'recorded_at'),
    ('body_dates', '*', 'recorded_at'), ('context', 'parent', 'recorded_at'),
    ('context', 'siblings', '[]', 'recorded_at'),
    ('record', 'invalid_at'), ('record', 'citations', '[]', 'at'),
    ('record', 'continuity', 'first_seen_at'), ('record', 'continuity', 'last_seen_at'),
    ('annotations', 'active', '[]', 'at'), ('annotations', 'active', '[]', 'citations', '[]', 'at'),
    ('annotations', 'stale', '[]', 'at'), ('annotations', 'stale', '[]', 'citations', '[]', 'at'),
    *(('events', 'rows', '[]', *path) for path in EVENT_HEADER_TIME_PATHS),
    ('events', 'rows', '[]', 'metadata', 'added', '[]', 'at'),
    ('events', 'rows', '[]', 'metadata', 'citations', '[]', 'at'),
    ('delivered_queries', 'rows', '[]', 'created_at'),
    ('lifecycle', 'dormant_at'), ('lifecycle', 'auto_long_until'), ('lifecycle', 'basis_event_at'),
    ('lifecycle', 'last_credited_at'),
    ('occurrence', 'created_at'), ('occurrence', 'updated_at'),
    ('occurrence', 'date'), ('occurrence', 'corpus_date'),
    # Stored metadata: the times Daecore wrote into it, and the date its parser read from the source.
    ('record', 'metadata', '_sac_correction', 'at'), ('record', 'metadata', '_sac_first_recorded', '*'),
    ('record', 'metadata', 'authors', '[]', 'at'), ('record', 'metadata', '_daecore_imported_at'),
    ('record', 'metadata', '_daecore_source_written_at'), ('record', 'metadata', '_daecore_parser_date'),
    ('record', 'metadata', 'continuity_provenance', 'first_seen_at'),
    ('record', 'metadata', 'continuity_provenance', 'last_seen_at'),
)
_ITEM_TIMES = (
    *NAME_SUPPORT_TIME_PATHS,
    *CORRECTION_TIME_PATHS,
    ('created_at',), ('recorded_at',), ('annotations', '[]', 'at'), ('lifecycle', 'dormant_at'),
    ('lifecycle', 'auto_long_until'), ('lifecycle', 'basis_event_at'), ('lifecycle', 'last_credited_at'),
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


# The counters the indexer appends when it splits a section, and the words a card uses for them.
_SPLIT_COUNTER = re.compile(r'\s*\((part|passage|segment|token geometry) (\d+)/(\d+)\)$')
# A split section that had no heading of its own: ``part 2/3``.
_BARE_PART = re.compile(r'(part) (\d+)/(\d+)')
_SPLIT_WORDS = {'part': 'part', 'passage': 'passage', 'segment': 'segment', 'token geometry': 'piece'}
_HEADING_MARKS = re.compile(r'^#{1,6}\s+')
# The indexer's name for a passage outside any heading.
_NO_HEADING = 'chunk'


def section_label(section_path: str, *, verbose: bool, dot: str) -> str:
    """Where a passage sits in its file, as a search card shows it: the headings without
    their Markdown marks, and the indexer's split counters only with ``-v``."""
    counters: list[str] = []
    text = section_path.strip()
    while match := _SPLIT_COUNTER.search(text):
        counters.insert(0, f'{_SPLIT_WORDS[match[1]]} {match[2]} of {match[3]}')
        text = text[:match.start()].rstrip()
    if bare := _BARE_PART.fullmatch(text):
        counters.insert(0, f'part {bare[2]} of {bare[3]}')
        text = ''
    if text == _NO_HEADING:
        text = ''
    headings = ' > '.join(_HEADING_MARKS.sub('', part.strip()) for part in text.split(' > ')) if text else ''
    if verbose and counters:
        return f'{headings} {dot} {", ".join(counters)}' if headings else ', '.join(counters)
    return headings


def _render_search(response, *, verbose: bool) -> None:
    from daecore.evidence_identity import abbreviate_many
    from daecore.workspace.scope import CORPUS_UNRESOLVED_CODE, notice_cause

    items = list(response.items)
    status = (response.selection or {}).get('status')
    dot = term.glyph('·', sys.stdout)
    if not items:
        term.report([('info', 'No ranked matches' if response.pending else 'No relevant evidence found', '')], stream=sys.stdout)
    else:
        labels = abbreviate_many([str(item['reference']) for item in items])
        for item, label in zip(items, labels, strict=True):
            kind = {'owned_memory': 'saved memory', 'imported_memory': 'agent memory',
                    'corpus': 'file passage'}[item['kind']]
            probability = item.get('usefulness_probability')
            estimate = (f'estimated usefulness {probability:.0%}' if probability is not None
                        else 'usefulness estimate unavailable')
            term.block('', stream=sys.stdout)
            # Keep operands on one emitted line; terminals may soft-wrap them.
            term.block('  ' + term.style(f"{int(item['rank'])}.", 'bold') + f' {label}', stream=sys.stdout, styled=True)
            term.paragraph(term.style(f'{kind} {dot} {estimate}', 'dim'), indent=4, stream=sys.stdout, styled=True)
            term.paragraph(date_label(item, term.format_when), indent=4, stream=sys.stdout)
            location = item.get('source_path')
            section = section_label(item.get('section_path') or '', verbose=verbose, dot=dot)
            if location:
                term.block(
                    '    ' + str(location) + (f' {dot} {section}' if section else ''),
                    stream=sys.stdout,
                )
            term.excerpt(item.get('excerpt') or '', max_lines=6, complete=not item.get('truncated'),
                         inspect=f'daecore search --inspect {label}', stream=sys.stdout)
    for pending in response.pending:
        term.block('', stream=sys.stdout)
        term.paragraph('Memory awaiting indexing (unranked)', indent=2, stream=sys.stdout)
        term.block(f"    {pending['reference']}", stream=sys.stdout)
        term.paragraph(date_label(pending, term.format_when), indent=4, stream=sys.stdout)
        term.excerpt(pending['excerpt'], max_lines=6,
                     inspect=f"daecore search --inspect {pending['reference']}", stream=sys.stdout)
    if status == 'low_confidence_best_available':
        term.report([('warn', 'Low confidence: showing the best available matches', '')], stream=sys.stdout)
    elif items and status == 'reranker_not_configured':
        # The installation's normal posture, not a fault.
        term.report([('info', 'No reranker on this installation: matches are in search order', '')],
                    stream=sys.stdout)
    elif items and status != 'confident':
        term.report([('warn', 'Confidence unavailable: showing the best available matches', '')], stream=sys.stdout)
    for notice in response.notices:
        message = str(notice.get('message') or notice.get('reason') or 'Search is operating with limited information')
        if notice.get('code') == CORPUS_UNRESOLVED_CODE:
            # The agent notice names its channels; a person reads the cause and the remedy.
            message = 'Searched memory only: ' + notice_cause(message)
        elif notice.get('code') == 'recall_limit_reached':
            # The agent notice routes to the browse tool, which search does not offer.
            omitted = notice.get('count')
            message = (f"{term.count(omitted, 'more matching result')} not shown" if omitted
                       else 'More matching results may exist') + '; narrow or rephrase the query to see them.'
        term.report([('warn', message, str(notice.get('code')) if verbose else '')], stream=sys.stderr)
    if verbose:
        request = response.request
        ranking = response.ranking or {}
        term.panel(
            'Served request',
            [
                ('workspace', str(request.get('workspaces'))),
                ('id_prefix', ', '.join(request.get('id_prefix') or ('mem_', 'imp_', 'corp_'))),
                ('pipeline', str(ranking.get('pipeline') or 'unknown')),
                ('reranker', str(ranking.get('reranker_state') or 'unknown')),
                ('generation', str(ranking.get('generation') or 'none')),
                ('ranking identity', str(ranking.get('identity') or 'unknown')),
            ],
            stream=sys.stdout,
        )
    summary = f"{len(items):,} result{'' if len(items) == 1 else 's'}"
    if response.pending:
        summary += f' {dot} {len(response.pending):,} awaiting indexing'
    attention = bool(response.notices or response.pending or (items and status != 'confident'))
    term.summary(summary, ok=None if attention else True, stream=sys.stdout)


def _render_inspection(response) -> None:
    from daecore.cli.commands.retrieval.inspection import (
        render_inspection_markdown,
    )

    data.emit(render_inspection_markdown(_shown_inspection(response.inspection or {})), end='')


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
            term.step('fail', 'Search failed' if exc.code == 'deadline_exceeded' else 'Search unavailable',
                      detail=str(exc), stream=sys.stderr)
            term.fix_hint('daecore doctor', stream=sys.stderr)
        return exit_codes.FAILED
    if machine_mode:
        data.emit_json(_shown_payload(response.to_payload()))
    elif not response.ok:
        term.step(
            'fail',
            'Search failed',
            detail=response.error,
            stream=sys.stderr,
        )
    elif response.mode == 'inspect':
        _render_inspection(response)
    else:
        _render_search(response, verbose=bool(getattr(args, 'verbose', False)))
    if not response.ok:
        return (
            exit_codes.USAGE
            if response.code in {'invalid_request', 'invalid_reference', 'invalid_continuation'}
            else exit_codes.FAILED
        )
    return exit_codes.OK
