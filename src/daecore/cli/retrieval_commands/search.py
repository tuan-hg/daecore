"""The search command and faithful evidence rendering."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes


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
    term.step('fail', 'invalid search usage', detail=message, stream=sys.stderr)
    term.fix_hint('daecore search --help', stream=sys.stderr)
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
    if status == 'low_confidence_best_available':
        term.step('warn', 'low confidence: showing the best available matches', stream=sys.stdout)
    elif items and status != 'confident':
        term.step('warn', 'confidence unavailable: showing up to five matches', stream=sys.stdout)
    if not items:
        term.step('info', 'no relevant evidence found', stream=sys.stdout)
    else:
        labels = abbreviate_many([str(item['reference']) for item in items])
        for item, label in zip(items, labels, strict=True):
            kind = str(item.get('kind') or 'evidence').replace('_', ' ')
            probability = item.get('usefulness_probability')
            if probability is not None:
                kind += f' · usefulness probability {probability:.2f}'
            term.step(
                'info',
                f"{int(item['rank'])}. {label}",
                detail=kind,
                stream=sys.stdout,
            )
            location = item.get('source_path')
            section = item.get('section_path')
            if location:
                term.block(
                    '    ' + str(location)
                    + (f' · {section}' if section else ''),
                    stream=sys.stdout,
                )
            cue = item.get('continuity_cue')
            if cue:
                term.block(f'    {cue}', stream=sys.stdout)
            term.block(
                '    ' + (item.get('excerpt') or ''),
                stream=sys.stdout,
            )
            if item.get('truncated'):
                term.block(
                    f"    Shortened at a word boundary from {item['original_length']} characters. "
                    f"Read the full passage with daecore search --inspect {item['reference']}",
                    stream=sys.stdout,
                )
    for pending in response.pending:
        term.step('info', 'pending projection · unranked memory', stream=sys.stdout)
        term.block(f"    {pending['reference']}\n    {pending['excerpt']}", stream=sys.stdout)
    for notice in response.notices:
        term.step(
            'warn',
            str(notice.get('code') or 'search degraded').replace('_', ' '),
            detail=str(notice.get('message') or notice.get('reason') or ''),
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
    term.summary(f'{len(items)} result(s)', stream=sys.stdout)


def _render_inspection(response) -> None:
    from daecore.cli.retrieval_commands.inspection import (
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
            str(response.code or 'search failed').replace('_', ' '),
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
