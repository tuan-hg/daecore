"""Memory-store statistics and doctor checks."""

from __future__ import annotations

from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding, _store_presence

# === Memory store helpers + checks ===


def _memory_stats(config) -> dict:
    stats = {
        'status': 'OK',
        'path': None,
        'exists': False,
        'records': 0,
        'active_records': 0,
        'events': 0,
        'edges': 0,
        'attention': {},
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
        # A project-scoped audit store can satisfy the broad encrypted-artifact
        # probe while the installation-global memory store is still absent.
        # The read-only constructor must not provision it for a health check.
        return stats
    except Exception as exc:  # noqa: BLE001 — doctor should report, not crash.
        stats['status'] = 'FAIL'
        stats['issues'].append(f'memory store unavailable: {type(exc).__name__}: {exc}')
        return stats

    stats['path'] = str(store.memory_dir)
    stats['exists'] = store.memory_dir.exists()

    return _populate_memory_stats(store, stats)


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


def _populate_memory_stats(store, stats: dict) -> dict:
    """Populate doctor memory stats from the canonical encrypted store."""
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
    stats['attention'] = _counter_field(records, 'attention')
    stats['tiers'] = _counter_field(records, 'tier')
    # Recall-eligible attentions; dormant records are retained but not served.
    stats['active_records'] = sum(
        1
        for record in records
        if record.is_current
        and str(getattr(record.attention, 'value', record.attention))
        in {'candidate', 'established'}
    )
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
    # Headline counts only; the per-attention/per-tier breakdown is a stats
    # dump that belongs under --verbose and in --json, not on every row.
    msg = (
        f"{path} ({stats['records']} records, {stats['active_records']} active; "
        f"{stats['events']} events)"
    )
    detail = (
        f"edges: {stats['edges']}; "
        f"attention: {_format_count_map(stats['attention'])}; "
        f"tiers: {_format_count_map(stats['tiers'])}"
    )
    issues = stats.get('issues') or []
    if issues:
        msg += '; ' + '; '.join(str(issue) for issue in issues)
    return DoctorFinding('memory-store', str(stats['status']), msg, detail=detail)


def _check_memory_store(config) -> DoctorFinding:
    return _check_memory_store_from_stats(_memory_stats(config))
