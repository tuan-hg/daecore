"""Portable generated-memory archive helpers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.memory.schema import MemoryRecord
from daecore.memory.store import MemoryStore
from daecore.paths import home

APP_WAL_NAME = 'write_queue.wal.jsonl'
APP_WAL_TOMBSTONE_NAME = 'write_queue.wal.tombstone'


@dataclass(frozen=True)
class PortableExportResult:
    archive: Path
    records_exported: int


@dataclass(frozen=True)
class PortableImportResult:
    archive: Path
    records_imported: int
    replaced_existing: bool
    scanner_flagged: int = 0
    scanner_unavailable: int = 0


class PortableImportError(ValueError):
    """Raised when a portable generated-memory archive cannot be imported."""


def _path_variants(path: Path) -> set[str]:
    variants = {str(path), path.as_posix()}
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        resolved = path.expanduser()
    variants.update({str(resolved), resolved.as_posix()})
    return {variant for variant in variants if variant not in {'', '.', '/'}}


def _replacement_tokens(config) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []

    def add(path_value: object, token: str) -> None:
        if path_value is None:
            return
        for variant in _path_variants(Path(path_value)):
            tokens.append((variant, token))

    add(getattr(config, 'repo_root', None), '${REPO_ROOT}')
    add(getattr(config, 'memory_root', None), '${DAECORE_MEMORY_HOME}')
    add(home(), '${DAECORE_HOME}')
    # Longest first so a memory_root nested under DAECORE_HOME becomes the
    # more precise token instead of the generic home token.
    return sorted(set(tokens), key=lambda item: len(item[0]), reverse=True)


def _restore_tokens(config) -> list[tuple[str, str]]:
    return [
        ('${DAECORE_MEMORY_HOME}', str(Path(config.memory_root))),
        ('${REPO_ROOT}', str(Path(config.repo_root))),
        ('${DAECORE_HOME}', str(home())),
    ]


def _daecore_home(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return home()


def _app_wal_paths(config, *, memory_dir: Path | str | None = None) -> tuple[Path, Path]:
    """Resolve the application write-queue WAL + tombstone paths.

    The daemon derives its queue root from the ACTIVE store's ``memory_dir``
    parent (server/lifecycle.py), NOT from config.memory_root — the two agree
    for a plaintext store (``<home>/memory`` → ``<home>``) but diverge under
    encrypted routing (``<home>/projects/<id>`` → ``<home>/projects``) and for
    repo-rooted stores (``<repo>/.daecore/memory`` → ``<repo>/.daecore``).
    Callers holding a store MUST pass its ``memory_dir`` so the pending-WAL
    guard and the clear target the queue the daemon actually appends to; the
    config-only form is the home-level fallback for callers with no store.
    """
    if memory_dir is not None:
        root = Path(memory_dir).parent
    else:
        root = _daecore_home(config)
    return root / APP_WAL_NAME, root / APP_WAL_TOMBSTONE_NAME


def _read_tombstoned_ids(path: Path) -> set[str]:
    try:
        return {
            line.strip()
            for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        }
    except FileNotFoundError:
        return set()


def _has_pending_app_wal(config, *, memory_dir: Path | str | None = None) -> bool:
    wal_path, tombstone_path = _app_wal_paths(config, memory_dir=memory_dir)
    tombstoned = _read_tombstoned_ids(tombstone_path)
    try:
        raw = wal_path.read_bytes()
    except FileNotFoundError:
        return False
    for raw_line in raw.splitlines():
        line = raw_line.decode('utf-8', errors='replace').strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        record_id = payload.get('id')
        if record_id and record_id not in tombstoned:
            return True
    return False


def _clear_app_wal(config, *, memory_dir: Path | str | None = None) -> None:
    for path in _app_wal_paths(config, memory_dir=memory_dir):
        path.unlink(missing_ok=True)


def _daemon_holds_lifecycle_lock(config) -> bool:
    """Whether a live daemon currently owns the lifecycle lock for THIS home.

    ``read_lock_owner`` does a non-blocking OS lock probe, so stale lock-file
    content from a dead daemon reads as "no owner" — only a genuinely live
    process refuses the import. Only the config-derived home is probed: a
    daemon serving a DIFFERENT home appends a different WAL and mutates a
    different store, so it cannot race this import — probing the env home
    would falsely refuse every secondary-home import while the operator's
    main daemon runs. A probe failure reads as "no lock": the guard narrows
    a race window, it must never brick an import on a host where the probe
    itself cannot run.
    """
    try:
        from daecore.daemon.lock import read_lock_owner
        return read_lock_owner(_daecore_home(config) / 'daemon.lock') is not None
    except Exception:  # noqa: BLE001 -- probe unavailable/unreadable: not proof of a live owner
        return False


def _normalize_value(value: Any, tokens: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        normalized = value
        for needle, token in tokens:
            normalized = normalized.replace(needle, token)
        return normalized
    if isinstance(value, list):
        return [_normalize_value(item, tokens) for item in value]
    if isinstance(value, dict):
        return {
            key: _normalize_value(item, tokens)
            for key, item in value.items()
        }
    return value


def _restore_value(value: Any, tokens: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        restored = value
        for token, replacement in tokens:
            restored = restored.replace(token, replacement)
        return restored
    if isinstance(value, list):
        return [_restore_value(item, tokens) for item in value]
    if isinstance(value, dict):
        return {
            key: _restore_value(item, tokens)
            for key, item in value.items()
        }
    return value


def export_portable_archive(config, archive: str | Path) -> PortableExportResult:
    """Write generated-memory records as portable JSONL.

    The portable archive intentionally contains records only: no events, graph
    edges, SQLite index, pidfiles, daemon state, or model-cache paths.
    """
    archive_path = Path(archive)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(config)
    tokens = _replacement_tokens(config)
    records = store.list_records(include_inactive=True)
    with archive_path.open('w', encoding='utf-8', newline='\n') as fh:
        for record in sorted(records, key=lambda item: (item.created_at, item.id)):
            payload = _normalize_value(record.to_dict(), tokens)
            fh.write(json.dumps(payload, sort_keys=True) + '\n')
    return PortableExportResult(
        archive=archive_path,
        records_exported=len(records),
    )


def _read_portable_records(config, archive_path: Path) -> list[MemoryRecord]:
    if not archive_path.exists():
        raise PortableImportError(f'portable archive not found: {archive_path}')
    tokens = _restore_tokens(config)
    records: list[MemoryRecord] = []
    seen_ids: set[str] = set()
    for lineno, line in enumerate(archive_path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PortableImportError(
                f'portable archive line {lineno} is not valid JSON: {exc}'
            ) from exc
        if not isinstance(payload, dict):
            raise PortableImportError(
                f'portable archive line {lineno} must be a memory record object'
            )
        restored = _restore_value(payload, tokens)
        # A row predating workspace attribution still imports. Ids were always
        # derived from normalized content ALONE — the retired free-text
        # `scope` never contributed — so such a row is already content-keyed
        # and cannot collide with a content-keyed twin; it IS that twin, and
        # `from_dict` ignores the dead field. The record imports unattributed.
        try:
            record = MemoryRecord.from_dict(restored)
        except (KeyError, TypeError, ValueError) as exc:
            raise PortableImportError(
                f'portable archive line {lineno} is not a supported memory record: {exc}'
            ) from exc
        if record.id in seen_ids:
            raise PortableImportError(
                f'portable archive contains duplicate memory id {record.id!r}'
            )
        seen_ids.add(record.id)
        records.append(record)
    return records


def _scan_and_stamp_records(
    records: list[MemoryRecord],
    *,
    allow_unscanned: bool = False,
) -> tuple[int, int]:
    """Scan every deserialized record and stamp durable scanner metadata.

    Membrane mediation: a portable archive can carry records authored on
    another machine, so each record is routed through the same
    content-safety boundary as a native import before it ever reaches the
    store, instead of being trusted and written verbatim. A record already
    carrying ``metadata['scanner_flagged'] is True`` stays flagged even when
    the fresh scan finds nothing — the flag is a ratchet, never cleared by a
    rescan.

    Cross-machine imports fail CLOSED on an unavailable scanner: recall
    excludes only positively flagged records, so an unscanned archive body
    would otherwise flow straight into agent context on any installation
    whose optional scanner module is missing or broken. When any record
    cannot be scanned this raises :class:`PortableImportError` unless the
    operator explicitly passed ``allow_unscanned`` — the override stamps
    ``scanner_unavailable`` (doctor-visible) and admits the records, which
    was the previous unconditional behavior. Local native imports (the
    host's own memory files, same trust domain) keep their fail-open scan.

    Callers MUST run this before any byte is written: the scan mutates the
    in-memory record list only, so both the abort and the stamp leave the
    store untouched.

    Returns ``(flagged_count, scanner_unavailable_count)``. Scanning itself
    is delegated to
    :func:`daecore.memory.native_import._scan_imported_content` — a
    function-local import keeps the two importers' scan mechanics defined in
    exactly one place instead of two copies that could drift.
    """
    from daecore.memory.native_import import _scan_imported_content

    flagged_count = 0
    unavailable_count = 0
    for record in records:
        scan = _scan_imported_content(record.content)
        metadata = dict(record.metadata or {})
        previously_flagged = metadata.get('scanner_flagged') is True
        flagged = previously_flagged or scan['flagged']
        if flagged:
            metadata['scanner_flagged'] = True
            matched_patterns = scan['matched_patterns'] or metadata.get('scanner_matched_patterns') or []
            if matched_patterns:
                metadata['scanner_matched_patterns'] = list(matched_patterns)
            flagged_count += 1
        if scan['scanner_unavailable']:
            metadata['scanner_unavailable'] = True
            unavailable_count += 1
        record.metadata = metadata
    if unavailable_count and not allow_unscanned:
        _refuse_unscanned(unavailable_count)
    return flagged_count, unavailable_count


def _refuse_unscanned(unavailable_count: int) -> None:
    """Raise the fail-closed refusal for unscanned cross-machine content.

    One message for both import paths (plaintext JSONL and encrypted
    archive) so the operator contract cannot drift between them.
    """
    raise PortableImportError(
        f'content scanner unavailable: {unavailable_count} archive '
        f'record(s) cannot be scanned, and unscanned cross-machine '
        f'content is not admitted by default. Repair the scanner '
        f'(`daecore doctor`) or re-run with --allow-unscanned to admit '
        f'the records stamped scanner_unavailable.'
    )


def import_portable_archive(
    config,
    archive: str | Path,
    *,
    force: bool = False,
    allow_unscanned: bool = False,
) -> PortableImportResult:
    """Restore generated-memory records from a portable JSONL archive.

    The replacement is committed through the backend's ``commit_rekey`` —
    the same crash-safe multi-table unit the content-rekey migration uses —
    so records, events, and edges land together: one journaled replace set
    on the JSONL backend (a crash leaves a replayable journal that the next
    mutating entry point heals and ``daecore doctor`` surfaces), one
    ``BEGIN IMMEDIATE`` transaction on the encrypted backend (a crash rolls
    back). The prior three independent writes could crash into a mixed
    store: new records beside stale events/edges still naming replaced ids.

    A live daemon refuses the import outright: its WriteQueue appends the
    application WAL without any cross-process coordination with the store
    lock, so a concurrent acknowledged write could be deleted by ``--force``
    or replay old records into the just-imported store. Under ``--force``
    the WAL is cleared BEFORE the commit — pending writes were sanctioned
    for discard by the flag, and a stale WAL surviving a crash-after-commit
    would silently replay replaced records into the new store, which is the
    worse failure.
    """
    archive_path = Path(archive)
    records = _read_portable_records(config, archive_path)
    # Membrane mediation: scan + stamp every record while it is still a
    # plain in-memory list, before the store or its replacement transaction
    # is touched. A parse failure above already raised past this point, so
    # the store is untouched; the scan aborts (scanner unavailable, no
    # override) or stamps in memory only, so no write has begun either way.
    scanner_flagged, scanner_unavailable = _scan_and_stamp_records(
        records, allow_unscanned=allow_unscanned,
    )
    if _daemon_holds_lifecycle_lock(config):
        raise PortableImportError(
            'a running daemon holds the lifecycle lock; its write queue '
            'cannot be coordinated with a store replacement. Stop it '
            '(`daecore stop`) and re-run the import.'
        )
    store = MemoryStore(config)
    with store._locked():
        backend = store._backend
        # Heal a prior crashed replacement/rekey before reading: the JSONL
        # journal replay is idempotent and the encrypted backend's recover is
        # a no-op (its commit is transactional).
        recover = getattr(backend, 'recover_pending_rekey', None)
        if callable(recover):
            recover()
        existing = backend._read_records()
        pending_app_wal = _has_pending_app_wal(
            config, memory_dir=store.memory_dir,
        )
        if (existing or pending_app_wal) and not force:
            raise PortableImportError(
                'memory store or pending write queue is non-empty; '
                'pass --force to replace it'
            )
        if force:
            _clear_app_wal(config, memory_dir=store.memory_dir)
        # Bindings: [] clears the encrypted backend's table (old bindings
        # reference replaced record ids); None on the JSONL backend, which
        # has no bindings table to clear.
        bindings: list | None = (
            [] if callable(getattr(backend, 'read_bindings', None)) else None
        )
        backend.commit_rekey(
            records={record.id: record for record in records},
            events=[],
            edges={},
            bindings=bindings,
        )
    return PortableImportResult(
        archive=archive_path,
        records_imported=len(records),
        replaced_existing=bool(existing),
        scanner_flagged=scanner_flagged,
        scanner_unavailable=scanner_unavailable,
    )
