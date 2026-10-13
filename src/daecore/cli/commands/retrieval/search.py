"""The search command and faithful evidence rendering."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import data


def _usage(message: str, *, machine_mode: bool, mode: str) -> int:
    if machine_mode:
        from daecore.retrieval.contracts import RetrievalResponse

        data.emit_json(RetrievalResponse.failure(
            None,
            mode=mode,
            error=message,
            code='invalid_request',
        ).to_payload())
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
        result_type=getattr(args, 'result_type', None),
        cwd=cwd,
    )


def _render_search(response, *, verbose: bool) -> None:
    from daecore.evidence_identity import abbreviate_many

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
            term.block('  ' + term.style(f"{int(item['rank'])}.", 'cyan', 'bold') + f' {label}', stream=sys.stdout, styled=True)
            term.paragraph(term.style(f'{kind} {dot} {estimate}', 'dim'), indent=4, stream=sys.stdout, styled=True)
            location = item.get('source_path')
            section = item.get('section_path')
            if location:
                term.block(
                    '    ' + str(location) + (f' {dot} {section}' if section else ''),
                    stream=sys.stdout,
                )
            term.paragraph(
                item.get('excerpt') or '', indent=4, preserve_whitespace=True,
                stream=sys.stdout,
            )
            if item.get('truncated'):
                term.paragraph(
                    f"Excerpt from {item['original_length']:,} characters. Read the full passage:", indent=4,
                    stream=sys.stdout,
                )
                term.block(f'    daecore search --inspect {label}', stream=sys.stdout)
    for pending in response.pending:
        term.block('', stream=sys.stdout)
        term.paragraph('Memory awaiting indexing (unranked)', indent=2, stream=sys.stdout)
        term.block(f"    {pending['reference']}", stream=sys.stdout)
        term.paragraph(pending['excerpt'], indent=4, preserve_whitespace=True, stream=sys.stdout)
    if status == 'low_confidence_best_available':
        term.report([('warn', 'low confidence: showing the best available matches', '')], stream=sys.stdout)
    elif items and status != 'confident':
        term.report([('warn', 'confidence unavailable: showing best-available matches', '')], stream=sys.stdout)
    for notice in response.notices:
        term.report([
            ('warn', str(notice.get('message') or notice.get('reason') or 'Search is operating with limited information'),
             str(notice.get('code')) if verbose else '')],
            stream=sys.stderr,
        )
    if verbose:
        request = response.request
        ranking = response.ranking or {}
        term.panel(
            'served request',
            [
                ('workspace', str(request.get('workspaces'))),
                ('type', str(request.get('result_type') or 'memory + corpus')),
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

    data.emit(render_inspection_markdown(response.inspection or {}), end='')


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
        response = execute_daemon_retrieval(request)
    except DaemonRetrievalError as exc:
        if machine_mode:
            from daecore.retrieval.contracts import RetrievalResponse

            data.emit_json(RetrievalResponse.failure(
                request,
                mode=request.mode,
                error=str(exc),
                code=exc.code,
                retryable=exc.retryable,
            ).to_payload())
        else:
            term.step('fail', 'search unavailable', detail=str(exc), stream=sys.stderr)
            term.fix_hint('daecore doctor', stream=sys.stderr)
        return exit_codes.FAILED
    if machine_mode:
        data.emit_json(response.to_payload())
    elif not response.ok:
        term.step(
            'fail',
            'search failed',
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
