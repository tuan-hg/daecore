"""One-time whole-at-rest migration for the derived retrieval index."""
from __future__ import annotations

import json
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config, _load_daemon_config
from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore
from daecore.store.legacy import (
    legacy_deadletter_entries,
    legacy_queue_residues,
    pending_legacy_entries,
)


class IndexMigrationError(RuntimeError):
    """The index cutover could not prove a safe, lossless transition."""


@dataclass(frozen=True)
class IndexMigrationInventory:
    index_base: Path
    serving_index: Path
    serving_exists: bool
    serving_plaintext: bool
    index_bytes: int
    free_bytes: int
    pending_wal: int
    deadletters: int
    legacy_residues: tuple[Path, ...]
    stamp_ledger: Path
    stamp_rows: int
    plaintext_snapshots: tuple[Path, ...]
    generation_files: tuple[Path, ...]
    outbox_pending: int


def _home(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is None:
        from daecore.paths import home

        return home()
    return Path(memory_root).parent


def _migration_config(args):
    """Use the daemon's global index unless the operator names a config."""
    if getattr(args, 'config', None):
        return _load_config(args)
    return _load_daemon_config()


def _nearest_existing(path: Path) -> Path:
    current = path.resolve(strict=False)
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def _jsonl_count(path: Path) -> int:
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except FileNotFoundError:
        return 0
    count = 0
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise IndexMigrationError(f'{path}:{lineno}: invalid JSON: {exc}') from exc
        if not isinstance(row, dict):
            raise IndexMigrationError(f'{path}:{lineno}: expected a JSON object')
        count += 1
    return count


def _plaintext_forget_snapshots(home: Path) -> tuple[Path, ...]:
    out: list[Path] = []
    quarantine = home / 'quarantine'
    if not quarantine.is_dir():
        return ()
    for manifest_path in quarantine.glob('pre-forget-*/manifest.json'):
        snapshot = manifest_path.parent
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            out.append(snapshot)
            continue
        backend = str(manifest.get('snapshot_backend') or 'jsonl')
        plaintext_files = list((snapshot / 'memory').glob('*.jsonl'))
        if backend != 'sqlcipher' or plaintext_files:
            out.append(snapshot)
    return tuple(sorted(out))


def _encrypt_plaintext_forget_snapshots(config, store: MemoryStore) -> int:
    """Convert old recovery JSONL in place, then erase only after proof."""
    from daecore.memory.forget import (
        FORGET_SCHEMA_VERSION,
        _atomic_write_text,
        _load_snapshot,
    )

    converted = 0
    for snapshot in _plaintext_forget_snapshots(_home(config)):
        try:
            manifest, records, events, edges = _load_snapshot(config, snapshot)
        except Exception as exc:
            raise IndexMigrationError(
                f'cannot read legacy forget snapshot {snapshot}: {exc}'
            ) from exc
        memory_dir = snapshot / 'memory'
        backend_kind = str(manifest.get('snapshot_backend') or 'jsonl')
        if backend_kind != 'sqlcipher':
            backend = store._snapshot_backend(memory_dir)
            try:
                backend.commit_rekey(
                    records={record.id: record for record in records},
                    events=events,
                    edges={edge.id: edge for edge in edges},
                    bindings=[],
                )
            finally:
                backend.close()

            verifier = store._snapshot_backend(memory_dir, recovery_ro=True)
            try:
                stored_records = verifier.read_records()
                stored_events = verifier.read_events()
                stored_edges = verifier.read_edges()
            finally:
                verifier.close()
            if set(stored_records) != {record.id for record in records}:
                raise IndexMigrationError(
                    f'encrypted forget snapshot record proof failed: {snapshot}'
                )
            if len(stored_events) != len(events) or len(stored_edges) != len(edges):
                raise IndexMigrationError(
                    f'encrypted forget snapshot history proof failed: {snapshot}'
                )

            updated = dict(manifest)
            updated.update({
                'schema_version': FORGET_SCHEMA_VERSION,
                'snapshot_backend': 'sqlcipher',
                'files': {'store': 'memory/store.enc'},
            })
            _atomic_write_text(
                snapshot / 'manifest.json',
                json.dumps(updated, indent=2, sort_keys=True) + '\n',
            )
            converted += 1

        # The manifest now selects the verified encrypted store. Plaintext is
        # deleted last, making every crash point rerunnable without a fallback
        # reader or a window where neither copy can recover.
        for plaintext in memory_dir.glob('*.jsonl'):
            plaintext.unlink()
    return converted


def inventory_index_migration(config) -> IndexMigrationInventory:
    from daecore.storage.index_generations import resolve_index_path
    from daecore.storage.index_key import is_plaintext_sqlite

    home = _home(config)
    base = Path(config.index_path)
    try:
        serving = resolve_index_path(base)
    except Exception as exc:
        raise IndexMigrationError(f'cannot resolve the serving index: {exc}') from exc
    exists = serving.is_file()
    size = serving.stat().st_size if exists else 0
    free = shutil.disk_usage(_nearest_existing(base.parent)).free
    store = MemoryStore(config, create=False)
    if store.backend_kind != 'sqlcipher':
        raise IndexMigrationError(
            'the canonical store is not encrypted; run `daecore store encrypt` first'
        )
    pending = pending_legacy_entries(home)
    deadletters = legacy_deadletter_entries(home)
    stamp = Path(store.memory_dir) / 'stamp_ledger.jsonl'
    generations = tuple(sorted(base.parent.glob(base.name + '.gen-*')))
    pending_projection = getattr(store.backend, 'pending_projection', None)
    outbox_pending = len(pending_projection()) if callable(pending_projection) else 0
    return IndexMigrationInventory(
        index_base=base,
        serving_index=serving,
        serving_exists=exists,
        serving_plaintext=bool(exists and is_plaintext_sqlite(serving)),
        index_bytes=size,
        free_bytes=free,
        pending_wal=len(pending),
        deadletters=len(deadletters),
        legacy_residues=tuple(legacy_queue_residues(home)),
        stamp_ledger=stamp,
        stamp_rows=_jsonl_count(stamp),
        plaintext_snapshots=_plaintext_forget_snapshots(home),
        generation_files=generations,
        outbox_pending=outbox_pending,
    )


def _render_inventory(inv: IndexMigrationInventory) -> None:
    term.step('info', 'index base', detail=str(inv.index_base), stream=sys.stdout)
    term.step(
        'info', 'serving index',
        detail=(
            f'{inv.serving_index} · '
            f'{"plaintext" if inv.serving_plaintext else "ciphertext" if inv.serving_exists else "absent"} '
            f'· {inv.index_bytes} bytes'
        ),
        stream=sys.stdout,
    )
    term.step(
        'info', 'legacy write queue',
        detail=f'pending={inv.pending_wal} deadletters={inv.deadletters} residues={len(inv.legacy_residues)}',
        stream=sys.stdout,
    )
    term.step(
        'info', 'classifier stamp ledger',
        detail=f'rows={inv.stamp_rows} path={inv.stamp_ledger}',
        stream=sys.stdout,
    )
    term.step(
        'info', 'forget snapshots',
        detail=f'plaintext={len(inv.plaintext_snapshots)}',
        stream=sys.stdout,
    )
    term.step(
        'info', 'disk headroom',
        detail=f'free={inv.free_bytes} required={inv.index_bytes * 2}',
        stream=sys.stdout,
    )


def _assert_preconditions(config, inv: IndexMigrationInventory) -> None:
    home = _home(config)
    if not (home / ECS_MARKER_FILENAME).is_file():
        raise IndexMigrationError(
            f'encrypted-store marker missing at {home / ECS_MARKER_FILENAME}; '
            'run `daecore store encrypt` first'
        )
    try:
        import sqlcipher3  # noqa: F401

        from daecore.storage.index_key import resolve_index_key

        resolve_index_key()
    except Exception as exc:
        raise IndexMigrationError(f'encrypted index key is unavailable: {exc}') from exc
    required = inv.index_bytes * 2
    if required and inv.free_bytes < required:
        raise IndexMigrationError(
            f'insufficient disk headroom: free={inv.free_bytes}, required={required}'
        )


def _remember_legacy_row(store: MemoryStore, row: dict[str, Any]) -> str:
    from daecore.memory.schema import MemoryState, MemoryTier

    expected = str(row.get('id') or '').strip()
    if not expected:
        raise IndexMigrationError('legacy WAL row has no record id')
    if store.get(expected) is not None:
        return expected
    tier_raw = row.get('tier')
    try:
        tier = MemoryTier(tier_raw) if tier_raw else None
    except ValueError:
        tier = None
    kwargs: dict[str, Any] = {
        'types': row.get('types') or None,
        'tier': tier,
        'tags': row.get('tags'),
        'confidence': row.get('confidence'),
        'state': MemoryState.CANDIDATE,
        'epistemic_class': row.get('epistemic_class'),
        'memory_kind': row.get('memory_kind'),
        'action_vector': row.get('action_vector'),
        'scanner_flagged': bool(row.get('_daecore_scanner_flagged')),
        'scanner_unavailable': bool(row.get('_daecore_scanner_unavailable')),
    }
    if 'workspace_id' in row:
        kwargs['workspace_id'] = row.get('workspace_id')
    stamped = row.get('_stamped_source')
    if stamped is not None:
        kwargs['_stamped_source'] = stamped
    else:
        kwargs['source'] = row.get('source') or 'agent'
    stored = store.remember(str(row.get('content') or ''), **kwargs)
    if stored.id != expected:
        raise IndexMigrationError(
            f'legacy WAL id proof failed: expected {expected}, canonical write returned {stored.id}'
        )
    return stored.id


def _ingest_legacy_queue(
    config, store: MemoryStore, *, ingest_deadletter: bool,
) -> tuple[int, int]:
    home = _home(config)
    deadletters = legacy_deadletter_entries(home)
    if deadletters and not ingest_deadletter:
        summary = ', '.join(
            str(row.get('record_id') or (row.get('record') or {}).get('id') or '?')
            for _path, row in deadletters
        )
        raise IndexMigrationError(
            f'{len(deadletters)} legacy dead-letter record(s) require an explicit '
            f'--ingest-deadletter decision: {summary}'
        )
    ingested = 0
    for _path, row in pending_legacy_entries(home):
        expected = str(row.get('id') or '')
        was_present = bool(expected and store.get(expected) is not None)
        _remember_legacy_row(store, row)
        ingested += int(not was_present)
    dead_ingested = 0
    if ingest_deadletter:
        for path, envelope in deadletters:
            row = envelope.get('record')
            if not isinstance(row, dict):
                raise IndexMigrationError(f'{path}: dead-letter row has no record object')
            expected = str(row.get('id') or envelope.get('record_id') or '')
            if expected and 'id' not in row:
                row = {**row, 'id': expected}
            was_present = bool(expected and store.get(expected) is not None)
            _remember_legacy_row(store, row)
            dead_ingested += int(not was_present)
    unproven = [
        str(row.get('id') or '?')
        for _path, row in pending_legacy_entries(home)
        if store.get(str(row.get('id') or '')) is None
    ]
    if unproven:
        raise IndexMigrationError(
            'legacy WAL ingest proof is incomplete for: ' + ', '.join(unproven)
        )
    return ingested, dead_ingested


def _import_stamp_ledger(config, store: MemoryStore) -> int:
    path = Path(store.memory_dir) / 'stamp_ledger.jsonl'
    if not path.is_file():
        return 0
    existing = {
        json.dumps(row, sort_keys=True, separators=(',', ':'))
        for row in store.backend.read_stamp_ledger()
    }
    added = 0
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise IndexMigrationError(f'{path}:{lineno}: invalid JSON: {exc}') from exc
        if not isinstance(row, dict):
            raise IndexMigrationError(f'{path}:{lineno}: expected a JSON object')
        digest = json.dumps(row, sort_keys=True, separators=(',', ':'))
        if digest not in existing:
            store.backend.append_stamp_ledger(row)
            existing.add(digest)
            added += 1
    persisted = {
        json.dumps(row, sort_keys=True, separators=(',', ':'))
        for row in store.backend.read_stamp_ledger()
    }
    if not existing <= persisted:
        raise IndexMigrationError('classifier stamp-ledger import proof failed')
    return added


def _remove_plaintext_queue_and_ledger(config, store: MemoryStore) -> int:
    paths = legacy_queue_residues(_home(config))
    stamp = Path(store.memory_dir) / 'stamp_ledger.jsonl'
    if stamp.exists():
        paths.append(stamp)
    removed = 0
    for path in paths:
        path.unlink()
        removed += 1
    return removed


def _rebuild_encrypted_index(config, store: MemoryStore) -> dict[str, Any]:
    from daecore.retrieval.indexer import build_global_index
    from daecore.storage.index_key import resolve_index_key
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.workspaces:
        raise IndexMigrationError(
            'no workspace registry is available for the global encrypted rebuild'
        )
    return build_global_index(
        config,
        registry,
        precommit_validator=lambda path: _verify_encrypted_index_path(path, store),
        target_encryption_key=resolve_index_key(),
    )


def _verify_encrypted_index_path(path: Path, store: MemoryStore) -> tuple[Path, int]:
    from daecore import storage
    from daecore.memory.policy import TERMINAL_STATES
    from daecore.storage.encrypted import verify_page_integrity
    from daecore.storage.index_key import is_plaintext_sqlite

    if not path.is_file():
        raise IndexMigrationError(f'encrypted rebuild did not produce an index: {path}')
    if is_plaintext_sqlite(path):
        raise IndexMigrationError(f'candidate index is still plaintext: {path}')
    conn = storage.open_db_readonly(path)
    try:
        row = conn.execute('PRAGMA quick_check').fetchone()
        if not row or str(row[0]) != 'ok':
            raise IndexMigrationError(f'quick_check failed: {row[0] if row else "no result"}')
        if not verify_page_integrity(conn):
            raise IndexMigrationError('cipher_integrity_check failed')
        indexed_rows = [
            (str(row[0]), str(row[1]))
            for row in conn.execute(
                "SELECT memory_id, content FROM chunks WHERE source = 'memory'"
            ).fetchall()
            if row[0]
        ]
        indexed = dict(indexed_rows)
        if len(indexed) != len(indexed_rows):
            raise IndexMigrationError('duplicate memory rows exist in the candidate index')
        expected = {
            record.id: record.content
            for record in store.list_records(include_inactive=True)
            if record.state not in TERMINAL_STATES
            and not (record.metadata or {}).get('scanner_flagged')
        }
        if indexed != expected:
            raise IndexMigrationError(
                'semantic projection mismatch: '
                f'missing={sorted(expected.keys() - indexed.keys())} '
                f'extra={sorted(indexed.keys() - expected.keys())} '
                f'content_mismatch={sorted(key for key in expected.keys() & indexed.keys() if expected[key] != indexed[key])}'
            )
        conn.execute('SELECT rowid FROM chunks_fts LIMIT 1').fetchone()
        conn.execute('SELECT rowid FROM vec_chunks LIMIT 1').fetchone()
    finally:
        conn.close()
    from daecore.storage.index_key import plain_sqlite_can_read

    if plain_sqlite_can_read(path):
        raise IndexMigrationError('plain sqlite3 unexpectedly opened the encrypted index')
    return path, len(indexed)


def _verify_encrypted_index(config, store: MemoryStore) -> tuple[Path, int]:
    from daecore.storage.index_generations import resolve_index_path

    return _verify_encrypted_index_path(
        resolve_index_path(config.index_path),
        store,
    )


def _purge_plaintext_index_artifacts(config) -> int:
    from daecore.storage.index_generations import prune_generations, resolve_index_path
    from daecore.storage.index_key import (
        orphaned_plaintext_index_sidecars,
        superseded_plaintext_index_artifacts,
    )

    base = Path(config.index_path)
    current = resolve_index_path(base).resolve(strict=False)
    prune_generations(base, keep=2)
    removed = 0
    for candidate in superseded_plaintext_index_artifacts(base, active=current):
        # Sidecars first: a crash between the two unlinks must never leave an
        # orphan plaintext WAL/SHM whose parent database is already gone.
        for residue in (
            Path(str(candidate) + '-wal'),
            Path(str(candidate) + '-shm'),
            candidate,
        ):
            try:
                residue.unlink()
                removed += 1
            except FileNotFoundError:
                pass
    for sidecar in orphaned_plaintext_index_sidecars(base, active=current):
        try:
            sidecar.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    return removed


def _post_migration_gaps(config, store: MemoryStore) -> list[str]:
    from daecore.storage.index_generations import resolve_index_path
    from daecore.storage.index_key import (
        index_activation_marker,
        is_plaintext_sqlite,
        orphaned_plaintext_index_sidecars,
        superseded_plaintext_index_artifacts,
    )

    gaps: list[str] = []
    if legacy_queue_residues(_home(config)):
        gaps.append('retired write-queue residues remain')
    if (Path(store.memory_dir) / 'stamp_ledger.jsonl').exists():
        gaps.append('plaintext stamp ledger remains')
    active = resolve_index_path(config.index_path)
    if not active.is_file() or is_plaintext_sqlite(active):
        gaps.append('serving index is not verified ciphertext')
    if not index_activation_marker(config.index_path).is_file():
        gaps.append('encrypted-index activation marker is missing')
    plaintext_index_residues = superseded_plaintext_index_artifacts(
        Path(config.index_path), active=active,
    )
    if plaintext_index_residues:
        gaps.append(
            f'{len(plaintext_index_residues)} superseded plaintext index artifact(s) remain'
        )
    orphan_sidecars = orphaned_plaintext_index_sidecars(
        Path(config.index_path), active=active,
    )
    if orphan_sidecars:
        gaps.append(
            f'{len(orphan_sidecars)} orphan plaintext index sidecar(s) remain'
        )
    pending = getattr(store.backend, 'pending_projection', None)
    if callable(pending) and pending():
        gaps.append('projection outbox is not drained after full rebuild')
    snapshots = _plaintext_forget_snapshots(_home(config))
    if snapshots:
        gaps.append(f'{len(snapshots)} legacy plaintext forget snapshot(s) remain')
    return gaps


def cmd_encrypt_index(args) -> int:
    """Preview or apply the encrypted-generation cutover."""
    config = _migration_config(args)
    try:
        if not args.no_dry_run:
            inv = inventory_index_migration(config)
            _assert_preconditions(config, inv)
            term.header('daecore store encrypt-index', 'dry-run')
            _render_inventory(inv)
            term.fix_hint('daecore store encrypt-index --no-dry-run', stream=sys.stdout)
            term.summary('index encryption preview ready · no changes applied', stream=sys.stdout)
            return exit_codes.OK

        return _apply_index_encryption(args, config)
    except Exception as exc:  # noqa: BLE001 -- CLI boundary renders all failures
        term.step(
            'fail',
            'index encryption migration refused',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore status', stream=sys.stderr)
        return exit_codes.FAILED


def _apply_index_encryption(args, config) -> int:
    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    operation_type = 'daecore.cli.store.encrypt_index.apply'
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            config,
            operation_context=operation,
            operation_journal_kind='encrypted-index-cutover-v1',
            operation_journal_id=journal_id,
        )
        with fence:
            try:
                result, gaps = _apply_index_encryption_owned(args, config, fence)
            except BaseException as exc:
                if fence.manifest.phase in {
                    MaintenancePhase.FENCED,
                    MaintenancePhase.ROLLBACK,
                }:
                    fence.verify_frozen_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': (
                            'preflight-refused'
                            if fence.manifest.phase is MaintenancePhase.FENCED
                            else 'rolled-back'
                        ),
                        'error_type': type(exc).__name__,
                    })
                raise
            # Residual gaps are an advisory verdict on a migration that DID
            # commit: the encrypted index is live and verified, so reopen
            # under the migrated identity and report the open gate as a
            # non-fatal failure code instead of fencing the installation.
            fence.verify_current_and_reopen(evidence={
                'schema_version': 1,
                'operation_type': operation_type,
                'journal_id': journal_id,
                'outcome': (
                    'encrypted-index-active-with-gaps'
                    if gaps
                    else 'encrypted-index-active'
                ),
                'residual_gaps': len(gaps),
                **result,
            })
            if gaps:
                term.step(
                    'fail',
                    'whole-at-rest gate remains open',
                    detail='; '.join(gaps),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            term.summary('whole-at-rest index migration complete', stream=sys.stdout)
            return exit_codes.OK


def _apply_index_encryption_owned(
    args, config, fence,
) -> tuple[dict[str, int], list[str]]:
    inv = inventory_index_migration(config)
    _assert_preconditions(config, inv)
    term.header('daecore store encrypt-index', 'apply')
    _render_inventory(inv)
    if inv.deadletters and not args.ingest_deadletter:
        raise IndexMigrationError(
            f'{inv.deadletters} dead-letter row(s) require --ingest-deadletter'
        )
    store = MemoryStore(config, create=False)
    fence.mark_cutover()
    from daecore.operations.contract import Authority, Effect

    for authority, effect in (
        (Authority.CANONICAL_STORE, Effect.REPLACE),
        (Authority.INDEX_GENERATION, Effect.REPLACE),
        (Authority.KEY_MATERIAL, Effect.MUTATE),
    ):
        fence.operation_context.require(authority, effect)

    ingested, dead_ingested = _ingest_legacy_queue(
        config,
        store,
        ingest_deadletter=args.ingest_deadletter,
    )
    stamps = _import_stamp_ledger(config, store)
    snapshots = _encrypt_plaintext_forget_snapshots(config, store)
    removed_plaintext = _remove_plaintext_queue_and_ledger(config, store)

    from daecore.storage.index_generations import resolve_index_path
    from daecore.storage.index_key import index_activation_marker, is_plaintext_sqlite

    active = resolve_index_path(config.index_path)
    needs_rebuild = (
        not active.is_file()
        or is_plaintext_sqlite(active)
        or not index_activation_marker(config.index_path).is_file()
        or bool(inv.outbox_pending or ingested or dead_ingested)
    )
    build_result = _rebuild_encrypted_index(config, store) if needs_rebuild else {}
    with store._locked():
        verified_path, memory_rows = _verify_encrypted_index(config, store)
        clear = getattr(store.backend, 'clear_projection_outbox', None)
        cleared_outbox = clear() if callable(clear) else 0
    purged = _purge_plaintext_index_artifacts(config)
    gaps = _post_migration_gaps(config, store)
    publication_incomplete = build_result.get('publication_incomplete')
    if publication_incomplete:
        gaps.append(f'index publication incomplete: {publication_incomplete}')
    term.step(
        'ok',
        'legacy durability state absorbed',
        detail=(
            f'wal_ingested={ingested} deadletters_ingested={dead_ingested} '
            f'stamps={stamps} snapshots_encrypted={snapshots} '
            f'plaintext_removed={removed_plaintext}'
        ),
        stream=sys.stdout,
    )
    term.step(
        'ok',
        'encrypted index verified',
        detail=(
            f'{verified_path} · memory_rows={memory_rows} '
            f'outbox_cleared={cleared_outbox} '
            f'plaintext_index_files_purged={purged} '
            f'build_chunks={build_result.get("chunk_count", "unchanged")}'
        ),
        stream=sys.stdout,
    )
    return {
        'memory_rows': memory_rows,
        'outbox_cleared': cleared_outbox,
        'plaintext_index_files_purged': purged,
    }, gaps


__all__ = [
    'IndexMigrationError',
    'IndexMigrationInventory',
    'cmd_encrypt_index',
    'inventory_index_migration',
]
