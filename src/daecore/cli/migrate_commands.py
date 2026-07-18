"""`daecore store encrypt` — plaintext-JSONL → SQLCipher store.enc.

Operator-facing verb that migrates the per-home memory dir from the
historical JSONL layout (records.jsonl, events.jsonl, edges.jsonl,
bindings.jsonl, conversations.jsonl) into the encrypted canonical
store (``store.enc``). Default mode is dry-run; ``--no-dry-run`` is
required to mutate.

Behavior summary:

  1. Resolve master key via :func:`security.sqlcipher_keystore.resolve_key`
     (fails closed if the keystore is unavailable).
  2. Derive a project key via HKDF, salted by the resolved ``memory_dir``
     path (same anchor :func:`daecore.memory.store._load_ecs_marker_and_resolve_key`
     uses, so the auto-route on subsequent constructs reproduces the
     same key without persisting any artifact).
  3. Read every record/event/edge/binding/conversation from the JSONL
     backend.
  4. Write the same payload into a fresh SqlcipherBackend.
  5. Verify: row counts match per table; content hash sha256 over the
     canonical-JSON serialization matches before/after for records.
  6. On verify-pass: ``os.replace`` plaintext files into
     ``<memory_dir>/.migrated_plaintext/``; write ``.migration_metadata.json``
     with timestamp + counts.
  7. Encrypt the cross-project ``<home>/archon.jsonl`` to
     ``<home>/archon.jsonl.enc`` via Fernet (whole-file at flush
     boundary).
  8. Append a ``migration_to_encrypted_succeeded`` event into the new
     encrypted store so the post-migration audit chain captures the
     transition.
  9. Write the per-home marker ``<home>/.daecore_ecs_enabled`` LAST.
     Marker presence is what triggers
     :func:`daecore.memory.store._load_ecs_marker_and_resolve_key` to
     auto-route the 25+ bare ``MemoryStore(config)`` call sites to
     SqlcipherBackend without source modification.

Refuses on unsafe filesystems. ``--force-virtualized-fs`` overrides only
the secondary name-based advisory, never a property-based hard refusal.

``--confirm-cleanup`` is a separate invocation mode: rejects until
the recorded migration is at least 7 days old, then removes the
``.migrated_plaintext/`` directory.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sys
import types
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config

if TYPE_CHECKING:
    from daecore.memory.schema import MemoryEvent

PLAINTEXT_FILENAMES: tuple[str, ...] = (
    'records.jsonl',
    'events.jsonl',
    'edges.jsonl',
    'bindings.jsonl',
    'conversations.jsonl',
)
"""Per-project plaintext JSONL artifacts the verb migrates and preserves."""

MIGRATED_SUBDIR = '.migrated_plaintext'
"""Subdir under ``<memory_dir>/`` where plaintext files land after migrate."""

METADATA_FILENAME = '.migration_metadata.json'
"""Manifest file inside ``.migrated_plaintext/`` recording the timestamp + counts."""

CLEANUP_GRACE_DAYS = 7
"""Minimum age of the migration metadata before ``--confirm-cleanup`` will run.

Plaintext preserved for 7 days so the operator can verify the
encrypted store before destroying the only recoverable plaintext
form.
"""


def _render_failure(label: str, detail: str, *, fix: str) -> None:
    term.step('fail', label, detail=detail, stream=sys.stderr)
    term.fix_hint(fix, stream=sys.stderr)


def _hash_records(records: dict[str, Any]) -> str:
    """Stable sha256 over canonical-JSON serialization of records.

    Independent of dict iteration order — sorts by record id before
    hashing so the digest matches whether the records come from JSONL
    read order or SqlcipherBackend rowid order.
    """
    h = hashlib.sha256()
    for rid in sorted(records.keys()):
        record = records[rid]
        # MemoryRecord -> to_dict() -> canonical JSON
        payload = json.dumps(record.to_dict(), sort_keys=True)
        h.update(payload.encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()


def _resolve_memory_dir(config) -> Path:
    """Resolve the per-project memory directory from a loaded Config."""
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is None:
        raise RuntimeError(
            'config.memory_root is not set; cannot locate plaintext '
            'memory dir for migration.'
        )
    return Path(memory_root)


def _resolve_home(memory_dir: Path) -> Path:
    """Resolve the per-home root (matches forget.py:_daecore_home logic)."""
    return memory_dir.parent


def _detect_virtualized(memory_dir: Path) -> Any:
    """Surface a virtualized-FS finding when one applies."""
    from daecore.setup.fs_probe import detect_virtualized_path
    return detect_virtualized_path(memory_dir)


def _run_active_fs_preflight(
    home: Path,
    *,
    force: bool,
) -> tuple[int | None, Any | None]:
    """Validate active use and return any acknowledgement to persist later."""
    from daecore.storage.fs_safety import probe_path_safety

    verdict = probe_path_safety(home)
    if verdict.status == 'indeterminate' or (
        verdict.status == 'unsafe' and not verdict.overridable
    ):
        _render_failure(
            'daecore store encrypt refused',
            (
                f'rule={verdict.rule}; {verdict.detail}; '
                f'final_path={verdict.final_path}; '
                '--force-virtualized-fs does not override this filesystem rule'
            ),
            fix='daecore store relocate --to <local-path>',
        )
        return exit_codes.USAGE, None

    finding = _detect_virtualized(verdict.final_path)
    if verdict.status == 'safe' and finding is None:
        return None, None
    if finding is None:
        _render_failure(
            'daecore store encrypt refused',
            f'rule={verdict.rule}; {verdict.detail}',
            fix='daecore doctor',
        )
        return exit_codes.USAGE, None
    if not force:
        _render_failure(
            'daecore store encrypt refused',
            f'{finding.detail} {finding.action_hint}',
            fix='daecore store encrypt --force-virtualized-fs',
        )
        return exit_codes.USAGE, None
    return None, finding


def _read_plaintext_payload(memory_dir: Path) -> dict[str, Any]:
    """Read every plaintext artifact from a memory_dir via JsonlBackend.

    Returns a flat dict with one entry per category — records, events,
    edges, bindings, conversations — plus a ``files_present`` mapping
    that records which JSONL files were actually on disk (the verb is
    tolerant of partially-populated homes: a fresh install with only
    records.jsonl is a valid migrate target).
    """
    from daecore.memory.jsonl_backend import JsonlBackend

    config = types.SimpleNamespace(
        memory_root=memory_dir, repo_root=memory_dir.parent,
    )
    backend = JsonlBackend(config)

    bindings_path = memory_dir / 'bindings.jsonl'
    conversations_path = memory_dir / 'conversations.jsonl'

    files_present: dict[str, bool] = {
        name: (memory_dir / name).exists()
        for name in PLAINTEXT_FILENAMES
    }
    records = backend._read_records() if files_present['records.jsonl'] else {}
    events = backend.list_events() if files_present['events.jsonl'] else []
    edges = backend._read_edges() if files_present['edges.jsonl'] else {}

    bindings: list[dict[str, Any]] = []
    if bindings_path.exists():
        for line in bindings_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                bindings.append(json.loads(line))

    conversations: list[dict[str, Any]] = []
    if conversations_path.exists():
        for line in conversations_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                conversations.append(json.loads(line))

    return {
        'records': records,
        'events': events,
        'edges': edges,
        'bindings': bindings,
        'conversations': conversations,
        'files_present': files_present,
    }


def _move_plaintext_to_migrated_subdir(
    memory_dir: Path, *, now: datetime, counts: dict[str, int],
) -> Path:
    """Move plaintext JSONLs into ``<memory_dir>/.migrated_plaintext/``.

    Uses ``os.replace`` so the rename is atomic on the same volume. The
    metadata file timestamps the move so ``--confirm-cleanup`` can
    enforce the 7-day grace period without consulting filesystem
    timestamps (which can drift across systems).
    """
    target = memory_dir / MIGRATED_SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for name in PLAINTEXT_FILENAMES:
        src = memory_dir / name
        if src.exists():
            dst = target / name
            # If a previous failed run left a stale dst behind, os.replace
            # overwrites it — predictable, no manual cleanup needed.
            os.replace(src, dst)
            moved.append(name)
    metadata_path = target / METADATA_FILENAME
    metadata_payload = {
        'migrated_at': now.isoformat(),
        'counts': counts,
        'moved_files': moved,
        'cleanup_grace_days': CLEANUP_GRACE_DAYS,
    }
    metadata_path.write_text(
        json.dumps(metadata_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return target


def _restore_plaintext_after_failure(memory_dir: Path, home: Path) -> list[str]:
    """Undo a partial mutate so the home falls back to JSONL cleanly.

    Called from the migrate verb's outer ``except`` after a fallible step
    (``_encrypt_archon`` or ``_emit_migration_event``) raised post-verify.
    Without this rollback the moved JSONLs would stay under
    ``.migrated_plaintext/``, ``store.enc`` would be unlinked, and the
    marker would be absent — the next ``MemoryStore(config)`` would open
    an empty JSONL backend and the operator would see their memory as
    lost (recoverable only by manual restoration from
    ``.migrated_plaintext/``).

    Restores in this order:
      1. Every entry in ``MIGRATED_SUBDIR`` (except the metadata file)
         moves back to ``memory_dir``.
      2. ``<home>/archon.jsonl`` is restored from
         ``MIGRATED_SUBDIR/archon.jsonl`` if ``_encrypt_archon`` reached
         the move step before raising.
      3. ``<home>/archon.jsonl.enc`` is unlinked if ``_encrypt_archon``
         created it.
      4. ``.migration_metadata.json`` is removed and the
         ``MIGRATED_SUBDIR`` is removed if empty.

    Returns the list of file names that were moved back so the caller
    can surface the rollback scope.
    """
    restored: list[str] = []
    migrated_dir = memory_dir / MIGRATED_SUBDIR
    if migrated_dir.is_dir():
        for entry in migrated_dir.iterdir():
            if entry.name == METADATA_FILENAME:
                continue
            if entry.name == 'archon.jsonl':
                # Archon belongs at home, not memory_dir.
                continue
            target = memory_dir / entry.name
            if target.exists():
                # Conservative: a pre-existing file at the destination
                # means something else wrote during the failed run; do
                # not clobber.
                continue
            os.replace(entry, target)
            restored.append(entry.name)
    archon_in_migrated = home / MIGRATED_SUBDIR / 'archon.jsonl'
    archon_at_home = home / 'archon.jsonl'
    if archon_in_migrated.is_file() and not archon_at_home.exists():
        os.replace(archon_in_migrated, archon_at_home)
        restored.append('archon.jsonl')
    archon_enc = home / 'archon.jsonl.enc'
    if archon_enc.is_file():
        archon_enc.unlink(missing_ok=True)
    # Best-effort metadata removal so a subsequent dry-run sees a clean
    # home. ``.migration_metadata.json`` is removed only after rollback
    # completes without error above so a future operator can
    # inspect the manifest if the rollback itself was partial.
    metadata_path = migrated_dir / METADATA_FILENAME
    if metadata_path.is_file():
        metadata_path.unlink(missing_ok=True)
    try:
        if migrated_dir.is_dir() and not any(migrated_dir.iterdir()):
            migrated_dir.rmdir()
    except OSError:
        # Non-empty for any reason — leave behind for operator inspection.
        pass
    return restored


def _encrypt_archon(home: Path, master_key: bytes) -> bool:
    """Whole-file Fernet encrypt ``archon.jsonl`` → ``archon.jsonl.enc``.

    archon.jsonl is a cross-project append-only audit log, not a
    database. Per-line encryption would balloon record size
    and complicate streaming reads; whole-file Fernet at the flush
    boundary preserves the JSONL append-then-rewrite pattern while
    encrypting the entire file at rest.

    Derives the Fernet key via HKDF (SHA-256, 32-byte output, salt
    ``daecore-archon-fernet-salt-v1``, info
    ``daecore-archon-fernet-key-v1``). The portable_commands
    ``_fernet_decrypt_archon`` peer uses the same derivation, so any
    archive produced here decrypts cleanly on the matching read side.
    The earlier shortcut of ``Fernet(base64(master_key))`` was a
    symmetry break with the read side and is fixed here.

    Returns True when an archon file was encrypted; False when no
    archon file is present (a freshly-installed home).
    """
    archon = home / 'archon.jsonl'
    if not archon.exists():
        return False
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b'daecore-archon-fernet-salt-v1',
        info=b'daecore-archon-fernet-key-v1',
    )
    raw = hkdf.derive(bytes(master_key))
    fernet_key = base64.urlsafe_b64encode(raw)
    f = Fernet(fernet_key)
    plaintext = archon.read_bytes()
    token = f.encrypt(plaintext)
    enc_path = home / 'archon.jsonl.enc'
    # Atomic write: temp + replace so a partial write never leaves a
    # truncated .enc behind.
    tmp = enc_path.with_name(f'.{enc_path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_bytes(token)
        os.replace(tmp, enc_path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    # Move plaintext archon under .migrated_plaintext so the rollback
    # window mirrors the per-project flow.
    migrated_dir = home / MIGRATED_SUBDIR
    migrated_dir.mkdir(parents=True, exist_ok=True)
    os.replace(archon, migrated_dir / 'archon.jsonl')
    return True


def _build_migration_event(
    *, succeeded: bool, project_id: str, detail: str | None = None,
) -> MemoryEvent:
    """Build a MemoryEvent capturing the migrate verb outcome.

    Uses the typed enum members
    :attr:`MemoryEventType.MIGRATION_TO_ENCRYPTED_SUCCEEDED` and
    :attr:`MemoryEventType.MIGRATION_TO_ENCRYPTED_FAILED` so the
    Archon reconciler can match on ``event_type`` without inspecting
    ``metadata``. The ``project_id`` of the migrated project is stamped
    directly into ``metadata['project_id']`` so doctor can derive the
    project without relying on filesystem path inference.

    Synthetic ``record_id='__migration_to_encrypted__'`` is intentional
    — migration events are not tied to a memory record. ``verify-events``
    validates memory events against the MemoryEventType enum and does NOT
    enforce record_id resolution against the records table, so the
    placeholder id is safe.
    """
    from daecore.memory.schema import (
        MemoryEvent,
        MemoryEventType,
        utc_now,
    )

    event_kind = (
        MemoryEventType.MIGRATION_TO_ENCRYPTED_SUCCEEDED
        if succeeded
        else MemoryEventType.MIGRATION_TO_ENCRYPTED_FAILED
    )
    metadata: dict[str, Any] = {
        'project_id': project_id,
    }
    if detail:
        metadata['detail'] = detail
    return MemoryEvent(
        record_id='__migration_to_encrypted__',
        event_type=event_kind,
        created_at=utc_now(),
        reason='daecore store encrypt',
        metadata=metadata,
    )


def _emit_migration_event(
    backend, *, succeeded: bool, project_id: str, detail: str | None = None,
) -> None:
    """Append a migration outcome event to ``backend`` (success path).

    Reserved for the verify-passed branch where ``backend`` is the
    newly-built SqlcipherBackend. The event becomes the first row in
    ``store.enc``'s events table — events.jsonl is empty by construction
    at this point (just emptied by the migrate verb).
    """
    backend._append_event_unlocked(
        _build_migration_event(
            succeeded=succeeded, project_id=project_id, detail=detail,
        ),
    )


def _emit_migration_failure_to_plaintext(
    memory_dir: Path, *, project_id: str, detail: str,
) -> None:
    """Append a ``MIGRATION_TO_ENCRYPTED_FAILED`` event to plaintext.

    On the verify-fail branch the encrypted store gets torn down and
    ``store.enc`` is unlinked, so writing the failure event there would
    be a dead-write. Plaintext ``events.jsonl`` is still intact at
    this point (the move-to-.migrated_plaintext step only runs on
    verify-pass), so this appends into the live JSONL event log. Doctor
    (cluster ε) reads memory events from this file when the home is
    still on the JSONL backend, which is exactly the state a failed
    migration leaves behind.

    Best-effort — any failure here is swallowed because the caller is
    already on the failure path; the primary verification error must not be
    masked.
    """
    try:
        from daecore.memory.jsonl_backend import JsonlBackend

        config = types.SimpleNamespace(
            memory_root=memory_dir, repo_root=memory_dir.parent,
        )
        backend = JsonlBackend(config)
        backend._append_event_unlocked(
            _build_migration_event(
                succeeded=False, project_id=project_id, detail=detail,
            ),
        )
    except Exception:
        # Don't mask the verify-fail error; doctor will surface the
        # absence of a failed-event signal if this branch is hit.
        pass


def _write_marker(home: Path) -> Path:
    """Touch ``<home>/.daecore_ecs_enabled`` — last step of a clean migrate."""
    from daecore.memory.store import ECS_MARKER_FILENAME

    home.mkdir(parents=True, exist_ok=True)
    marker = home / ECS_MARKER_FILENAME
    marker.touch(exist_ok=True)
    return marker


def _confirm_cleanup(
    memory_dir: Path,
    *,
    now: datetime,
    flow=None,
    fence=None,
) -> int:
    """`--confirm-cleanup` mode: gated rmtree of ``.migrated_plaintext/``."""
    migrated_dir = memory_dir / MIGRATED_SUBDIR
    if flow is not None:
        flow.stage(
            'preflight',
            'Validate plaintext cleanup',
            detail=f'{CLEANUP_GRACE_DAYS}-day grace + migration receipt',
        )
    metadata_path = migrated_dir / METADATA_FILENAME
    if not metadata_path.exists():
        _render_failure(
            'plaintext cleanup refused',
            f'no migration metadata found at {metadata_path}; nothing to clean up',
            fix='daecore store encrypt',
        )
        return exit_codes.FAILED
    try:
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        _render_failure(
            'plaintext cleanup refused',
            f'migration metadata is corrupt at {metadata_path}: {exc}',
            fix='daecore doctor',
        )
        return exit_codes.FAILED
    migrated_at_str = metadata.get('migrated_at')
    if migrated_at_str is None:
        _render_failure(
            'plaintext cleanup refused',
            f"migration metadata missing 'migrated_at' field at {metadata_path}",
            fix='daecore doctor',
        )
        return exit_codes.FAILED
    try:
        migrated_at = datetime.fromisoformat(migrated_at_str)
    except ValueError as exc:
        _render_failure(
            'plaintext cleanup refused',
            (
                "migration metadata has unparseable 'migrated_at' "
                f'({migrated_at_str!r}): {exc}'
            ),
            fix='daecore doctor',
        )
        return exit_codes.FAILED
    grace = timedelta(days=CLEANUP_GRACE_DAYS)
    age = now - migrated_at
    if age < grace:
        remaining = grace - age
        _render_failure(
            '--confirm-cleanup refused',
            (
                f'migration is {age.days}d old; grace period is '
                f'{CLEANUP_GRACE_DAYS}d; retry in {remaining.days}d '
                f'{remaining.seconds // 3600}h'
            ),
            fix='daecore store encrypt --confirm-cleanup',
        )
        return exit_codes.FAILED
    if flow is not None:
        flow.stage('apply', 'Remove preserved plaintext', detail=str(migrated_dir))
    if fence is not None:
        fence.mark_cutover()
        from daecore.operations.contract import Authority, Effect

        fence.operation_context.require(
            Authority.RECOVERY_ARTIFACT,
            Effect.DESTROY,
        )
    shutil.rmtree(migrated_dir, ignore_errors=False)
    if flow is not None:
        flow.stage('verify', 'Verify plaintext cleanup', detail='migration receipt retained')
        flow.finish(
            'complete',
            detail=f'removed preserved plaintext after {age.days}-day grace period',
        )
    else:
        term.summary(
            f'removed {migrated_dir} after {age.days}-day grace period',
            stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_migrate_to_encrypted(args) -> int:
    """Render the mutating encryption modes as one connected lifecycle."""
    mutating = bool(
        getattr(args, 'confirm_cleanup', False)
        or getattr(args, 'no_dry_run', False)
    )
    if not mutating:
        return _cmd_migrate_to_encrypted(args)

    title = (
        'daecore store encrypt cleanup'
        if getattr(args, 'confirm_cleanup', False)
        else 'daecore store encrypt'
    )
    with term.lifecycle(title, stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolve encrypted-store operation',
            detail='plaintext cleanup' if getattr(args, 'confirm_cleanup', False) else 'migration',
        )
        try:
            rc = _run_fenced_encryption_operation(args, flow=flow)
        except Exception as exc:  # noqa: BLE001 -- CLI boundary
            _render_failure(
                'encrypted-store operation refused',
                str(exc),
                fix='daecore status',
            )
            rc = exit_codes.FAILED
        if not flow.finished:
            flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='operation did not reach a verified receipt',
            )
        return rc


class _EncryptedStoreRecoveryRequired(RuntimeError):
    """The encrypted-store operation cannot safely reopen automatically."""


def _run_fenced_encryption_operation(args, *, flow) -> int:
    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    cleanup = bool(getattr(args, 'confirm_cleanup', False))
    operation_type = (
        'daecore.cli.store.encrypt.cleanup'
        if cleanup
        else 'daecore.cli.store.encrypt.apply'
    )
    journal_id = uuid.uuid4().hex
    config = _load_config(args)
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            config,
            operation_context=operation,
            operation_journal_kind=(
                'plaintext-cleanup-v1' if cleanup else 'encrypted-store-cutover-v1'
            ),
            operation_journal_id=journal_id,
        )
        with fence:
            try:
                rc = _cmd_migrate_to_encrypted(
                    args,
                    flow=flow,
                    config_override=config,
                    fence=fence,
                )
            except _EncryptedStoreRecoveryRequired:
                raise
            except BaseException as exc:
                if fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'preflight-refused',
                        'error_type': type(exc).__name__,
                    })
                raise

            if rc == exit_codes.OK:
                evidence = {
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': 'cleanup-complete' if cleanup else 'encrypted-store-active',
                }
                if fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(evidence=evidence)
                else:
                    fence.verify_current_and_reopen(evidence=evidence)
            elif fence.manifest.phase in {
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
                    'return_code': rc,
                })
            return rc


def _cmd_migrate_to_encrypted(
    args,
    *,
    flow=None,
    config_override=None,
    fence=None,
) -> int:
    """`daecore store encrypt` entry point — top-level CLI dispatch."""
    config = config_override if config_override is not None else _load_config(args)
    memory_dir = _resolve_memory_dir(config)
    home = _resolve_home(memory_dir)
    now = datetime.now(UTC)
    dry_run = not getattr(args, 'no_dry_run', False)

    # --confirm-cleanup is a separate verb mode; branch before the
    # migrate state machine so both modes cannot run accidentally.
    if getattr(args, 'confirm_cleanup', False):
        return _confirm_cleanup(memory_dir, now=now, flow=flow, fence=fence)

    if flow is not None:
        flow.stage(
            'preflight',
            'Validate active filesystem',
            detail=str(home),
        )
    fs_rc, virtualization_ack = _run_active_fs_preflight(
        home,
        force=bool(getattr(args, 'force_virtualized_fs', False)),
    )
    if fs_rc is not None:
        return fs_rc

    # Read plaintext payload BEFORE deciding dry-run vs mutate, so the
    # operator gets a real per-table count in both modes.
    if flow is not None:
        flow.stage(
            'preflight',
            'Read plaintext migration plan',
            detail=str(memory_dir),
        )
    payload = _read_plaintext_payload(memory_dir)
    counts = {
        'records': len(payload['records']),
        'events': len(payload['events']),
        'edges': len(payload['edges']),
        'bindings': len(payload['bindings']),
        'conversations': len(payload['conversations']),
    }

    # Marker presence = already migrated. Idempotent no-op on a
    # second invocation (per plan: test_migrate_idempotent_after_success).
    from daecore.memory.store import ECS_MARKER_FILENAME
    marker = home / ECS_MARKER_FILENAME
    if marker.exists():
        term.step(
            'skip',
            'marker present; no migration needed',
            detail=f'{marker}; {"dry-run" if dry_run else "idempotent"}',
            stream=sys.stdout,
        )
        if flow is not None:
            flow.finish('complete', detail='encrypted store already current')
        return exit_codes.OK

    if dry_run:
        from daecore.memory.store import GLOBAL_MEMORY_STORE_ID
        preview_store_path = (
            home / 'projects' / GLOBAL_MEMORY_STORE_ID / 'store.enc'
        )
        term.header(
            'daecore store encrypt',
            'dry-run',
            stream=sys.stdout,
        )
        term.step('info', f'memory_dir: {memory_dir}', stream=sys.stdout)
        term.step('info', f'home: {home}', stream=sys.stdout)
        term.step('info', 'memory_scope: installation-global', stream=sys.stdout)
        for kind, n in counts.items():
            term.step('info', f'{kind}: {n}', stream=sys.stdout)
        term.step(
            'info',
            'encrypted store would be written to',
            detail=str(preview_store_path),
            stream=sys.stdout,
        )
        term.step(
            'info',
            'plaintext would be preserved at',
            detail=str(memory_dir / MIGRATED_SUBDIR),
            stream=sys.stdout,
        )
        term.step(
            'info',
            'marker would be written at',
            detail=str(home / ECS_MARKER_FILENAME),
            stream=sys.stdout,
        )
        term.fix_hint('daecore store encrypt --no-dry-run', stream=sys.stdout)
        term.summary(
            'encryption preview ready · no changes applied',
            stream=sys.stdout,
        )
        return exit_codes.OK

    # ------------------------------------------------------------------
    # Mutate path — fail-fast on key resolution, then build encrypted
    # peer, write, verify, commit-by-marker.
    # ------------------------------------------------------------------
    if fence is not None:
        fence.mark_cutover()
        from daecore.operations.contract import Authority, Effect

        fence.operation_context.require(
            Authority.CANONICAL_STORE,
            Effect.REPLACE,
        )
        fence.operation_context.require(
            Authority.KEY_MATERIAL,
            Effect.MUTATE,
        )
    if virtualization_ack is not None:
        from daecore.setup.fs_probe import write_virtualization_ack

        write_virtualization_ack(virtualization_ack)
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.keys import derive_memory_key, encrypted_artifacts_present
        existing_store = encrypted_artifacts_present(home)
        if flow is not None:
            flow.stage(
                'preflight' if existing_store else 'apply',
                'Resolve encryption key' if existing_store else 'Provision encryption key',
                detail=(
                    'read existing key material'
                    if existing_store
                    else 'first encrypted store authorization'
                ),
            )
        verdict = _keystore.resolve_key(
            config=config,
            encryption_required=True,
            create=not existing_store,
            existing_store=existing_store,
        )
    except Exception as exc:
        if fence is not None:
            fence.begin_rollback(reason='encryption key resolution failed')
        _render_failure(
            'keystore unavailable',
            str(exc),
            fix='daecore doctor',
        )
        return exit_codes.USAGE
    if verdict.key is None:
        if fence is not None:
            fence.begin_rollback(reason='encryption key was unavailable')
        _render_failure(
            'keystore returned no key',
            (
                f'verdict.backend={verdict.backend.value} '
                f'warning={verdict.warning!r}'
            ),
            fix='daecore doctor',
        )
        return exit_codes.USAGE
    master_key = verdict.key

    # Generated memory has one installation-global canonical authority. The
    # physical ``projects/default`` id is fixed and never caller-selectable.
    from daecore.memory.store import GLOBAL_MEMORY_STORE_ID
    project_id = GLOBAL_MEMORY_STORE_ID  # historical event metadata field
    memory_key = derive_memory_key(master_key)

    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    memory_store_dir = home / 'projects' / GLOBAL_MEMORY_STORE_ID
    sqlcipher_path = memory_store_dir / 'store.enc'
    # Defensive: a partial run from a previous attempt could leave a
    # half-built store.enc behind. Remove it before opening a fresh
    # connection so the schema bootstrap runs on a clean file.
    if flow is not None:
        flow.stage(
            'apply',
            'Build encrypted peer store',
            detail=f'{sum(counts.values())} row(s) · {sqlcipher_path}',
        )
    if sqlcipher_path.exists():
        sqlcipher_path.unlink()
    enc_backend = SqlcipherBackend(memory_store_dir, memory_key)
    try:
        # Write records, events, edges; bindings + conversations land
        # via the same dispatch when present.
        enc_backend.write_records(payload['records'])
        enc_backend.write_events(payload['events'])
        enc_backend.write_edges(payload['edges'])
        if payload['bindings']:
            enc_backend.write_bindings(payload['bindings'])
        if payload['conversations']:
            enc_backend.write_conversations(payload['conversations'])

        # Verify: row counts + content hash for records.
        if flow is not None:
            flow.stage(
                'verify',
                'Verify encrypted peer',
                detail='row counts + record content hash',
            )
        loaded_records = enc_backend.read_records()
        loaded_events = enc_backend.list_events()
        loaded_edges = enc_backend.read_edges()
        loaded_bindings = enc_backend.read_bindings()
        loaded_conversations = enc_backend.read_conversations()

        verify_problems: list[str] = []
        if len(loaded_records) != counts['records']:
            verify_problems.append(
                f"records: wrote {counts['records']}, read back "
                f"{len(loaded_records)}"
            )
        if len(loaded_events) != counts['events']:
            verify_problems.append(
                f"events: wrote {counts['events']}, read back "
                f"{len(loaded_events)}"
            )
        if len(loaded_edges) != counts['edges']:
            verify_problems.append(
                f"edges: wrote {counts['edges']}, read back "
                f"{len(loaded_edges)}"
            )
        if len(loaded_bindings) != counts['bindings']:
            verify_problems.append(
                f"bindings: wrote {counts['bindings']}, read back "
                f"{len(loaded_bindings)}"
            )
        if len(loaded_conversations) != counts['conversations']:
            verify_problems.append(
                f"conversations: wrote {counts['conversations']}, read back "
                f"{len(loaded_conversations)}"
            )
        src_hash = _hash_records(payload['records'])
        dst_hash = _hash_records(loaded_records)
        if src_hash != dst_hash:
            verify_problems.append(
                f"records content hash mismatch: src={src_hash} dst={dst_hash}"
            )

        if verify_problems:
            joined = '; '.join(verify_problems)
            if fence is not None:
                fence.begin_rollback(
                    reason='encrypted peer verification did not match plaintext'
                )
            # Route the failure event to plaintext events.jsonl BEFORE
            # tearing down the encrypted store — writing into store.enc
            # would be a dead-write because it is unlinked on the next
            # line. The plaintext file is still in place at this point
            # because move-to-.migrated_plaintext only runs on the
            # verify-pass branch. Doctor (cluster ε) reads
            # ``migration_to_encrypted_failed`` events from this log to
            # surface the F-encstore-migration-verify-fail signal.
            _emit_migration_failure_to_plaintext(
                memory_dir, project_id=project_id, detail=joined,
            )
            enc_backend.close()
            sqlcipher_path.unlink(missing_ok=True)
            _render_failure(
                'encrypted migration verification failed',
                f'{joined}; plaintext left intact; encrypted store removed',
                fix='daecore doctor',
            )
            if flow is not None:
                flow.finish(
                    'failed',
                    detail='encrypted peer does not match the staged receipt',
                )
            return exit_codes.FAILED

        # Verify-passed. Move plaintext aside, record metadata,
        # encrypt archon, then write the marker LAST.
        if flow is not None:
            flow.stage(
                'apply',
                'Commit encrypted migration',
                detail='preserve plaintext, encrypt Archon, publish marker',
            )
        _move_plaintext_to_migrated_subdir(
            memory_dir, now=now, counts=counts,
        )
        _encrypt_archon(home, master_key)
        _emit_migration_event(enc_backend, succeeded=True, project_id=project_id)
        # Marker write is the final commit, but it still has to be inside
        # the rollback-protected window. If this fails after plaintext was
        # moved, the marker-absent home would otherwise reopen on empty JSONL.
        _write_marker(home)
    except Exception as exc:
        # Failure window spans every step between the verify-pass branch
        # and the marker write. Plaintext may have already moved out
        # of ``memory_dir`` (records/events/edges/bindings/conversations)
        # and possibly encrypted+moved archon. Rollback restores those
        # files so the next ``MemoryStore(config)`` reopens the home on
        # JSONL with the operator's data intact, instead of staring at
        # an empty memory_dir.
        try:
            enc_backend.close()
        except Exception:
            pass
        sqlcipher_path.unlink(missing_ok=True)
        try:
            if fence is not None:
                fence.begin_rollback(
                    reason=f'{type(exc).__name__}: encrypted cutover did not commit'
                )
            restored = _restore_plaintext_after_failure(memory_dir, home)
        except Exception as rollback_exc:
            # Rollback itself failed. Surface both errors so the operator
            # knows where plaintext currently lives ("`.migrated_plaintext/`").
            raise _EncryptedStoreRecoveryRequired(
                'encrypted migration failed and rollback of moved plaintext '
                f'also failed: {exc}; rollback error: {rollback_exc}; '
                f'recovery data may remain under {memory_dir / MIGRATED_SUBDIR}'
            ) from rollback_exc
        if restored:
            _render_failure(
                'encrypted migration failed; plaintext restored',
                (
                    f'{exc}; Rolled back {len(restored)} plaintext file(s) '
                    f"({', '.join(restored)}); home reopens on JSONL with "
                    'data intact'
                ),
                fix='daecore store encrypt --no-dry-run',
            )
        else:
            _render_failure(
                'encrypted migration failed before commit',
                f'{exc}; no plaintext rollback needed',
                fix='daecore store encrypt --no-dry-run',
            )
        return exit_codes.FAILED
    finally:
        try:
            enc_backend.close()
        except Exception:
            pass

    term.step(
        'ok',
        'encrypted store written',
        detail=(
            f"records={counts['records']}; events={counts['events']}; "
            f"edges={counts['edges']}; bindings={counts['bindings']}; "
            f"conversations={counts['conversations']}; path={sqlcipher_path}"
        ),
        persistent=True,
        stream=sys.stdout,
    )
    term.step(
        'info',
        'plaintext preserved',
        detail=(
            f'{memory_dir / MIGRATED_SUBDIR}; cleanup available after '
            f'{CLEANUP_GRACE_DAYS}d'
        ),
        persistent=True,
        stream=sys.stdout,
    )
    term.fix_hint('daecore store encrypt --confirm-cleanup', stream=sys.stdout)
    if flow is not None:
        flow.stage(
            'verify',
            'Verify migration receipt',
            detail=f'{sum(counts.values())} row(s) · marker published',
        )
        flow.finish(
            'complete',
            detail=f'encrypted store active at {sqlcipher_path}; {sum(counts.values())} row(s) verified',
        )
    else:
        term.summary(
            f'encrypted store active at {sqlcipher_path}; {sum(counts.values())} row(s) verified',
            stream=sys.stdout,
        )
    return exit_codes.OK


class _EncryptedStoreCutoverRecoveryAdapter:
    """Roll back an interrupted plaintext-to-encrypted cutover.

    The migration is commit-by-marker, but the commit window is wider than
    the marker write alone: after verification the plaintext JSONLs move
    into ``.migrated_plaintext/`` BEFORE ``.daecore_ecs_enabled`` is
    published. The in-process rollback covers a raised exception; a hard
    kill inside that window durably leaves the plaintext displaced with the
    marker either absent (moved-but-uncommitted) or present (committed but
    never reopen-verified). Both states roll back the same way: restore
    every displaced plaintext file to its original path and remove the
    marker, which is exactly the sealed frozen identity. Encrypted
    artifacts written by the interrupted run stay in place as inert
    residue; rerunning the migration overwrites them.
    """

    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if (
            request.operation_type != 'daecore.cli.store.encrypt.apply'
            or request.journal_kind != 'encrypted-store-cutover-v1'
        ):
            raise OperationRecoveryError(
                'encrypted-store cutover recovery lineage is invalid'
            )
        try:
            _resolve_home(_resolve_memory_dir(config))
        except Exception as exc:
            raise OperationRecoveryError(
                f'encrypted-store cutover recovery cannot resolve the home: {exc}'
            ) from exc
        # Evidence identifies the recovery LINEAGE only — never the mutable
        # state this rollback repairs. The framework re-inspects before
        # apply and again before finalize and requires identical evidence,
        # so folding in the marker (which `apply` unlinks) would abort every
        # recovery immediately after its rollback succeeded, stranding the
        # manifest in VERIFYING with the daemon still stopped. The frozen
        # identity carries the state binding and is verified separately.
        lineage = json.dumps(
            {
                'schema_version': 1,
                'operation_type': request.operation_type,
                'journal_kind': request.journal_kind,
                'journal_id': request.journal_id,
            },
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=True,
        ).encode('ascii')
        return OperationRecoveryPlan(
            request=request,
            disposition='roll_back',
            resume_phase='rollback',
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=hashlib.sha256(lineage).hexdigest(),
            reason=(
                'the plaintext canon is authoritative; restoring displaced '
                'plaintext and removing the cutover marker recreates it — '
                'rerun `daecore store encrypt --no-dry-run` to redo the '
                'migration'
            ),
        )

    @staticmethod
    def apply(config, plan, *, operation_context) -> None:
        from daecore.memory.store import ECS_MARKER_FILENAME
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'encrypted-store cutover recovery context belongs to another operation'
            )
        try:
            operation_context.require(Authority.CONFIGURATION, Effect.MUTATE)
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            memory_dir = _resolve_memory_dir(config)
            home = _resolve_home(memory_dir)
            from daecore.memory.access_lock import store_access

            with store_access(home, operation='store encrypt recovery'):
                # Restore-if-absent per file: idempotent across retries and
                # safe on a partial move — only files still displaced under
                # `.migrated_plaintext/` come back.
                _restore_plaintext_after_failure(memory_dir, home)
                (home / ECS_MARKER_FILENAME).unlink(missing_ok=True)
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f'encrypted-store cutover rollback could not be applied: {exc}'
            ) from exc

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        # Encrypted artifacts from the interrupted run are left as inert
        # residue on purpose: they may be a pre-existing store this adapter
        # cannot distinguish, and the rerun migration overwrites them.
        return None


ENCRYPTED_STORE_CUTOVER_RECOVERY_ADAPTER = _EncryptedStoreCutoverRecoveryAdapter()


__all__ = [
    'CLEANUP_GRACE_DAYS',
    'METADATA_FILENAME',
    'MIGRATED_SUBDIR',
    'PLAINTEXT_FILENAMES',
    'cmd_migrate_to_encrypted',
]
