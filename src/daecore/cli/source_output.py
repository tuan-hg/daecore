"""Output that sources, sync and status share: source names and content-free watcher evidence."""
from __future__ import annotations

import sys
from typing import Any

from daecore import term


def source_app(row) -> str:
    """The agent app whose memory a source holds."""
    from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS

    return next((provider.display_name for provider in NATIVE_MEMORY_PROVIDERS
                 if provider.family == row['family']), row['family'])


def source_name(row, dot) -> str:
    """What a person calls a source; its id stays in JSON and in the commands that act on it."""
    if row['kind'] != 'native':
        return row['display_attribution']
    app = source_app(row)
    return app if row['display_attribution'] == app else f"{app} {dot} {row['display_attribution']}"


def render_watcher(watcher, *, pending_unknown, stream=None):
    stream = stream or sys.stdout
    _emit_status_pending(watcher, pending_unknown=pending_unknown, stream=stream)
    _emit_status_corpus_unresolved(watcher, stream=stream)
    _emit_status_skipped(watcher, stream=stream)


def _emit_status_pending(
    watcher: dict[str, Any] | None,
    *,
    pending_unknown: bool,
    stream,
) -> None:
    """Render bounded queue evidence without pretending it is per-source."""

    for family, label in (
        ('corpus', 'Workspace file updates'),
        ('native_memory', 'Agent memory updates'),
    ):
        evidence = watcher.get(family) if isinstance(watcher, dict) else None
        if not isinstance(evidence, dict) or evidence.get('state') != 'active':
            continue
        counters = {
            field: value
            for field in (
                'queue_depth', 'inflight', 'dirty_scopes', 'blocked_scopes',
            )
            if type(value := evidence.get(field)) is int and value > 0
        }
        if not counters:
            continue
        counter_labels = {
            'queue_depth': 'queued',
            'inflight': 'in flight',
            'blocked_scopes': 'blocked',
        }
        detail = f' {term.glyph("·", stream)} '.join(
            f'{term.count(value, "full rescan")} owed' if field == 'dirty_scopes'
            else f'{value:,} {counter_labels[field]}'
            for field, value in counters.items()
        )
        marker = 'warn' if counters.get('blocked_scopes', 0) else 'info'
        term.step(marker, label, detail=detail, stream=stream)
    if pending_unknown:
        term.step(
            'info',
            'Pending work',
            detail='unknown until an admitted watcher is running',
            stream=stream,
        )


def _emit_status_corpus_unresolved(watcher: dict[str, Any] | None, *, stream) -> None:
    """Name workspace admission in progress and files the running daemon gave up on."""
    corpus = watcher.get('corpus') if isinstance(watcher, dict) else None
    if not isinstance(corpus, dict):
        return
    readmitting = corpus.get('readmission_pending_count')
    if type(readmitting) is int and readmitting > 0:
        term.step(
            'info', 'Workspace admission',
            detail=(
                f'{term.count(readmitting, "workspace")} being admitted again under the '
                'current policy; new edits apply when it finishes'
            ),
            stream=stream,
        )
    shown = corpus.get('given_up_paths') if isinstance(corpus.get('given_up_paths'), list) else []
    for path in shown:
        term.step(
            'warn', 'Corpus file not updated',
            detail=f'{path} (failed repeatedly; its next change retries it)', stream=stream,
        )
    total = corpus.get('given_up_count')
    if type(total) is int and total > len(shown):
        term.step(
            'warn', 'Corpus files not updated',
            detail=f'{total - len(shown)} more not shown', stream=stream,
        )
    if corpus.get('given_up_record_unreadable') is True:
        term.step(
            'warn', 'Given-up corpus files unknown',
            detail='their record could not be read; Daecore keeps retrying it', stream=stream,
        )


def _emit_status_skipped(watcher: dict[str, Any] | None, *, stream) -> None:
    """Name the native-memory items the running daemon found too large to mirror."""
    native = watcher.get('native_memory') if isinstance(watcher, dict) else None
    if not isinstance(native, dict):
        return
    shown = native.get('skipped') if isinstance(native.get('skipped'), list) else []
    for item in shown:
        term.step('warn', 'Native memory item skipped', detail=str(item), stream=stream)
    total = native.get('skipped_count')
    if type(total) is int and total > len(shown):
        term.step(
            'warn', 'Native memory items skipped',
            detail=f'{total - len(shown)} more not shown', stream=stream,
        )
