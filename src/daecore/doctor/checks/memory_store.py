"""Memory-store statistics and doctor checks."""

from __future__ import annotations

import json
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding, _store_presence

# === Memory store helpers + checks ===


def _jsonl_summary(path: Path, count_fields: tuple[str, ...] = ()) -> dict:
    summary = {
        'path': str(path),
        'exists': path.exists(),
        'valid_lines': 0,
        'invalid_lines': 0,
        'read_error': None,
        'field_counts': {field: {} for field in count_fields},
    }
    if not path.exists():
        return summary

    try:
        with path.open('r', encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    summary['invalid_lines'] += 1
                    continue
                if not isinstance(obj, dict):
                    summary['invalid_lines'] += 1
                    continue
                summary['valid_lines'] += 1
                for field in count_fields:
                    value = str(obj.get(field) or 'unknown')
                    counts = summary['field_counts'][field]
                    counts[value] = counts.get(value, 0) + 1
    except OSError as exc:
        summary['read_error'] = f'{type(exc).__name__}: {exc}'
    return summary


def _memory_stats(config) -> dict:
    stats = {
        'status': 'OK',
        'path': None,
        'exists': False,
        'records': 0,
        'active_records': 0,
        'events': 0,
        'edges': 0,
        'states': {},
        'tiers': {},
        'files': {},
        'issues': [],
    }
    # Probe before constructing: MemoryStore lazily provisions the encrypted
    # store (and seals key material) when none exists, and a health check must
    # never leave a zero-state home having written state. No store on disk is
    # a valid, healthy pre-first-memory condition — but a probe ERROR is not:
    # a permissions/filesystem failure on a real store must surface as a
    # problem, never masquerade as a healthy zero-state home.
    presence, presence_err = _store_presence(config)
    if presence == 'error':
        stats['status'] = 'FAIL'
        stats['issues'].append(
            f'store presence could not be determined ({presence_err}); '
            'check permissions on the Daecore home'
        )
        return stats
    if presence == 'absent':
        return stats

    try:
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        # The presence guard above is home-scoped, but MemoryStore routes
        # PROJECT-scoped (DAECORE_PROJECT_ID). A home that has SOME
        # provisioned project can still route to a DIFFERENT, unprovisioned
        # one; create=False raises here rather than provisioning that ghost
        # project just to answer a health check. Read it exactly like the
        # home-wide absent case.
        return stats
    except Exception as exc:  # noqa: BLE001 — doctor should report, not crash.
        stats['status'] = 'FAIL'
        stats['issues'].append(f'memory store unavailable: {type(exc).__name__}: {exc}')
        return stats

    stats['path'] = str(store.memory_dir)
    stats['exists'] = store.memory_dir.exists()

    if getattr(store, 'backend_kind', None) == 'sqlcipher':
        return _sqlcipher_memory_stats(store, stats)

    files = {
        'records': _jsonl_summary(store.records_path, ('state', 'tier')),
        'events': _jsonl_summary(store.events_path),
        'edges': _jsonl_summary(store.edges_path),
    }
    stats['files'] = files
    stats['records'] = files['records']['valid_lines']
    stats['events'] = files['events']['valid_lines']
    stats['edges'] = files['edges']['valid_lines']
    stats['states'] = dict(sorted(files['records']['field_counts']['state'].items()))
    stats['tiers'] = dict(sorted(files['records']['field_counts']['tier'].items()))
    stats['active_records'] = stats['states'].get('active', 0)

    for label, file_stats in files.items():
        read_error = file_stats.get('read_error')
        if read_error:
            stats['issues'].append(f'{label}.jsonl read failed: {read_error}')
        invalid = file_stats.get('invalid_lines', 0)
        if invalid:
            stats['issues'].append(f'{label}.jsonl has {invalid} invalid JSONL line(s)')

    if any('read failed' in issue for issue in stats['issues']):
        stats['status'] = 'FAIL'
    elif stats['issues']:
        stats['status'] = 'WARN'
    return stats


def _counter_field(values, attr: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in values:
        value = getattr(item, attr, None)
        key = str(getattr(value, 'value', value) or 'unknown')
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _virtual_table_summary(path: Path | None, rows: int) -> dict:
    return {
        'path': str(path) if path is not None else None,
        'exists': bool(path and path.exists()),
        'valid_lines': rows,
        'invalid_lines': 0,
        'read_error': None,
        'field_counts': {},
    }


def _sqlcipher_memory_stats(store, stats: dict) -> dict:
    """Populate doctor memory stats from SQLCipher rows instead of JSONL stubs."""
    try:
        records = store.list_records(include_inactive=True)
        events = store.list_events()
        edges = store.list_edges()
    except Exception as exc:  # noqa: BLE001 — doctor should report, not crash.
        stats['status'] = 'FAIL'
        stats['issues'].append(
            f'sqlcipher memory store read failed: {type(exc).__name__}: {exc}',
        )
        return stats

    backend = store.backend
    store_path = getattr(backend, 'store_path', None)
    stats['backend'] = 'sqlcipher'
    stats['store_file'] = str(store_path) if store_path is not None else None
    stats['files'] = {
        'store': _virtual_table_summary(store_path, 1 if store_path and store_path.exists() else 0),
        'records': _virtual_table_summary(store_path, len(records)),
        'events': _virtual_table_summary(store_path, len(events)),
        'edges': _virtual_table_summary(store_path, len(edges)),
    }
    stats['records'] = len(records)
    stats['events'] = len(events)
    stats['edges'] = len(edges)
    stats['states'] = _counter_field(records, 'state')
    stats['tiers'] = _counter_field(records, 'tier')
    stats['active_records'] = stats['states'].get('active', 0)
    return stats


def _format_count_map(counts: dict) -> str:
    if not counts:
        return 'none'
    return ', '.join(f'{key}={value}' for key, value in sorted(counts.items()))


def _check_memory_store_from_stats(stats: dict) -> DoctorFinding:
    if (stats.get('path') is None and not stats.get('issues')
            and stats.get('status') == 'OK'):
        # The pre-first-memory state: nothing on disk yet, nothing wrong.
        return DoctorFinding(
            'memory-store', 'OK',
            'no store yet — the first `daecore remember` creates it',
        )
    path = stats.get('path') or 'unavailable'
    msg = (
        f"{path} ({stats['records']} records, {stats['active_records']} active; "
        f"{stats['events']} events; {stats['edges']} edges; "
        f"states: {_format_count_map(stats['states'])}; "
        f"tiers: {_format_count_map(stats['tiers'])})"
    )
    issues = stats.get('issues') or []
    if issues:
        msg += '; ' + '; '.join(str(issue) for issue in issues)
    return DoctorFinding('memory-store', str(stats['status']), msg)


def _check_memory_store(config) -> DoctorFinding:
    return _check_memory_store_from_stats(_memory_stats(config))
