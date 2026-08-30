"""Thin CLI adapters for the typed report snapshots."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import exit_codes, machine
from daecore.reports import (
    MEMORY_REPORT_SCHEMA_VERSION,
    SOURCES_REPORT_SCHEMA_VERSION,
    STATS_REPORT_SCHEMA_VERSION,
    TELEMETRY_REPORT_SCHEMA_VERSION,
    ReportError,
    build_memory_snapshot,
    build_sources_snapshot,
    build_stats_snapshot,
    build_telemetry_snapshot,
)


def _report_failure(
    title: str,
    exc: Exception,
    *,
    machine_mode: bool,
    schema_version: int,
) -> int:
    code = exc.code if isinstance(exc, ReportError) else 'report_failed'
    if machine_mode:
        machine.emit_error(str(exc), schema_version=schema_version, code=code)
    else:
        term.step('fail', title, detail=str(exc), stream=sys.stderr)
    return exit_codes.FAILED


def _workspace_selection(args, *, allow_all: bool) -> tuple[object, tuple, str]:
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import current_process_scope, resolve_selector

    registry = load_registry()
    if allow_all and bool(getattr(args, 'all', False)):
        return registry, tuple(registry.workspaces), 'all'
    token = getattr(args, 'workspace', None)
    if token:
        return registry, (resolve_selector(registry, token),), 'workspace'
    scope = current_process_scope()
    if not scope.resolved:
        raise ReportError(
            scope.explain(),
            code='workspace_unresolved',
        )
    return registry, (resolve_selector(registry, scope.workspace_id),), 'workspace'


def _workspace_labels(registry) -> dict[str, str]:
    from daecore.workspace.scope import display_label

    return {
        entry.workspace_id: display_label(entry, registry)
        for entry in registry.workspaces
    }


def cmd_stats(args) -> int:
    """Report corpus-generation truth for one workspace or all workspaces."""
    machine_mode = bool(getattr(args, 'json', False))
    try:
        from daecore.cli.common import _load_config

        config = _load_config(args)
        registry, entries, scope = _workspace_selection(args, allow_all=True)
        payload = build_stats_snapshot(
            config.index_path,
            workspace_ids=tuple(entry.workspace_id for entry in entries),
            workspace_labels=_workspace_labels(registry),
            scope=scope,
        )
    except Exception as exc:  # noqa: BLE001 - one closed report envelope
        return _report_failure(
            'corpus stats unavailable',
            exc,
            machine_mode=machine_mode,
            schema_version=STATS_REPORT_SCHEMA_VERSION,
        )
    if machine_mode:
        machine.emit_success(payload, schema_version=STATS_REPORT_SCHEMA_VERSION)
        return exit_codes.OK

    generation = payload['generation']
    term.header(
        'Corpus generation',
        f"generation {generation['id']}" if generation['id'] is not None else None,
        stream=sys.stdout,
    )
    term.panel(
        'totals',
        [(label.replace('_', ' '), f'{value:,}') for label, value in payload['totals'].items()],
        stream=sys.stdout,
    )
    for workspace in payload['workspaces']:
        term.panel(
            str(workspace['workspace']),
            [
                ('chunks', f"{workspace['chunks']:,}"),
                ('sources', f"{workspace['sources']:,}"),
                ('live chunks', f"{workspace['live_chunks']:,}"),
                ('sealed chunks', f"{workspace['sealed_chunks']:,}"),
            ],
            stream=sys.stdout,
        )
    term.summary('corpus stats ready', stream=sys.stdout)
    return exit_codes.OK


def cmd_sources(args) -> int:
    """Report one workspace's stored source admission decisions."""
    machine_mode = bool(getattr(args, 'json', False))
    try:
        from daecore.cli.common import _load_config
        from daecore.workspace.scope import display_label

        config = _load_config(args)
        registry, entries, _scope = _workspace_selection(args, allow_all=False)
        entry = entries[0]
        payload = build_sources_snapshot(
            config.index_path,
            workspace_id=entry.workspace_id,
            workspace_label=display_label(entry, registry),
            source_path=getattr(args, 'path', None),
            include_all=bool(getattr(args, 'all', False)),
        )
    except Exception as exc:  # noqa: BLE001 - one closed report envelope
        return _report_failure(
            'source report unavailable',
            exc,
            machine_mode=machine_mode,
            schema_version=SOURCES_REPORT_SCHEMA_VERSION,
        )
    if machine_mode:
        machine.emit_success(payload, schema_version=SOURCES_REPORT_SCHEMA_VERSION)
        return exit_codes.OK

    term.header(
        'Source decisions',
        str(payload['workspace']),
        stream=sys.stdout,
    )
    for summary in payload['summaries']:
        term.panel(
            'admission',
            [
                ('candidates', str(summary['admission_candidates'])),
                ('admitted files', str(summary['admitted_files'])),
                ('rejected files', str(summary['rejected_files'])),
                ('flagged files', str(summary['flagged_files'])),
                ('parser files', str(summary['parser_files'])),
                ('zero-chunk files', str(summary['zero_chunk_files'])),
                ('emitted chunks', str(summary['emitted_chunks'])),
            ],
            stream=sys.stdout,
        )
    for entry in payload['entries']:
        detail = (
            f"{entry.get('stage') or entry.get('parser_disposition') or '-'}: "
            f"{entry['reason']}"
        )
        term.step(
            'warn' if payload['entry_scope'] == 'attention' else 'info',
            f"{entry['entry_kind']} {entry['source_path']}",
            detail=detail,
            stream=sys.stdout,
        )
    if payload['entries_truncated']:
        term.step(
            'info',
            'more source decisions available',
            detail=f"showing {payload['entry_limit']}; use --all or --path",
            stream=sys.stdout,
        )
    term.summary('source decisions verified', stream=sys.stdout)
    return exit_codes.OK


def cmd_memory(args) -> int:
    """Report content-free durable-memory and projection arithmetic."""
    machine_mode = bool(getattr(args, 'json', False))
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        StoreNotProvisionedError,
    )
    from daecore.storage.fs_safety import StoreFsUnsafeError

    try:
        from daecore.cli.common import _load_config

        config = _load_config(args)
        store = None
        try:
            store = MemoryStore(config, create=False, recovery_ro=True)
        except StoreNotProvisionedError:
            store = None
        try:
            payload = build_memory_snapshot(
                store,
                index_path=config.index_path,
                store_path=(
                    getattr(store.backend, 'store_path', None)
                    if store is not None else None
                ),
            )
        finally:
            if store is not None:
                store.close()
    except (EcsRequiredButUnavailableError, StoreFsUnsafeError):
        raise
    except Exception as exc:  # noqa: BLE001 - one closed report envelope
        return _report_failure(
            'memory report unavailable',
            exc,
            machine_mode=machine_mode,
            schema_version=MEMORY_REPORT_SCHEMA_VERSION,
        )
    if machine_mode:
        machine.emit_success(payload, schema_version=MEMORY_REPORT_SCHEMA_VERSION)
        return exit_codes.OK

    term.header('Memory', 'content-free inventory', stream=sys.stdout)
    for section in (
        'owned',
        'imported',
        'corpus',
        'projection',
        'history',
        'relationships',
        'safety',
    ):
        term.panel(
            section,
            [
                (key.replace('_', ' '), 'unavailable' if value is None else f'{value:,}')
                for key, value in payload[section].items()
            ],
            stream=sys.stdout,
        )
    activity = payload['activity']
    term.panel(
        'activity',
        [
            ('window', f"{activity['window_days']} days"),
            ('calls', f"{activity['calls']:,}"),
            (
                'memory rows delivered',
                f"{activity['generated_memory']['delivered_rows']:,}",
            ),
            ('corpus rows delivered', f"{activity['corpus']['delivered_rows']:,}"),
        ],
        stream=sys.stdout,
    )
    storage = payload['storage']
    term.panel(
        'storage',
        [
            ('file', str(storage.get('name') or 'unavailable')),
            ('bytes', str(storage.get('bytes') if storage.get('bytes') is not None else 'unavailable')),
        ],
        stream=sys.stdout,
    )
    term.summary('memory report ready', stream=sys.stdout)
    return exit_codes.OK


def cmd_telemetry(args) -> int:
    """Report bounded retrieval telemetry without clearing or rotating it."""
    machine_mode = bool(getattr(args, 'json', False))
    try:
        days = None if bool(getattr(args, 'all', False)) else int(args.days)
        payload = build_telemetry_snapshot(days=days)
    except Exception as exc:  # noqa: BLE001 - one closed report envelope
        return _report_failure(
            'telemetry report unavailable',
            exc,
            machine_mode=machine_mode,
            schema_version=TELEMETRY_REPORT_SCHEMA_VERSION,
        )
    if machine_mode:
        machine.emit_success(payload, schema_version=TELEMETRY_REPORT_SCHEMA_VERSION)
    else:
        from daecore.observability.routing_report import render_routing_report

        label = 'all logged' if payload['window']['all'] else f"last {payload['window']['days']} days"
        term.header('Retrieval telemetry', label, stream=sys.stdout)
        activity = payload['activity']
        term.panel(
            'delivery',
            [
                ('matching calls', f"{payload['matching_calls']:,}"),
                ('memory rows', f"{activity['generated_memory']['delivered_rows']:,}"),
                ('corpus rows', f"{activity['corpus']['delivered_rows']:,}"),
                ('invalid rows', f"{activity['invalid_rows']:,}"),
            ],
            stream=sys.stdout,
        )
        term.block(
            render_routing_report(payload['routing'], window_label=label),
            stream=sys.stdout,
        )
        term.summary('telemetry report ready', stream=sys.stdout)
    return exit_codes.OK


__all__ = ['cmd_memory', 'cmd_sources', 'cmd_stats', 'cmd_telemetry']
