"""Portable generated-memory export/import CLI commands.

Two code paths share this entry point:

  * Plaintext path (unchanged) — ``daecore store export --format portable`` when
    encryption-at-rest is disabled. Single ``records.jsonl`` archive
    via :func:`daecore.memory.portable.export_portable_archive`. All
    pre-existing tests continue to drive this branch.
  * Encrypted path — when
    :func:`daecore.security.sqlcipher_keystore.encryption_enabled`
    returns True for the active config. Decrypts the per-project
    ``store.enc`` databases, packs an inspectable tar.gz at the
    requested archive path, with TTY + keychain re-auth +
    confirmation-sentence sovereignty gating.

The encrypted path is operator-explicit-only; the daemon's cached RSS
master key is not used. Each invocation calls :func:`resolve_key`
freshly so the keychain re-authentication is the only sanction for the
decrypt.

``conversations.jsonl`` is included by default in the encrypted archive.
``--exclude-conversations`` is the opt-out flag. The
``sanitization_audit.db.enc`` privacy vault and ``quarantine/``
recovery-snapshot trees are never exported regardless of any flag.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config
from daecore.cli.retrieval_commands import cmd_refresh
from daecore.memory.portable import (
    PortableImportError,
    _scan_and_stamp_records,
    export_portable_archive,
    import_portable_archive,
)
from daecore.operations.rollback_snapshot import (
    RollbackSnapshotFamily,
    rollback_journal_hash,
)
from daecore.paths import home
from daecore.security.sqlcipher_keystore import (
    KeystoreUnavailableError,
    encryption_enabled,
    resolve_key,
)

_IMPORT_ROLLBACK_FAMILY = RollbackSnapshotFamily(
    label='import',
    operation_type='daecore.cli.store.import',
    error=PortableImportError,
)

# Confirmation sentence the operator must type verbatim to authorize the
# decrypt path. Compared after a strip so trailing newlines from
# line-buffered stdin do not trip a false refuse.
EXPORT_CONFIRMATION_SENTENCE = (
    'I understand this archive contains decrypted memory content'
)

# Confirmation sentence the operator must type verbatim to authorize the
# import path. Compared after a strip so trailing newlines from
# line-buffered stdin do not trip a false refuse.
IMPORT_CONFIRMATION_SENTENCE = (
    'I understand this import will overwrite local memory and re-encrypt '
    'foreign content under my master key'
)

ARCHIVE_SCHEMA_VERSION = 1
"""Archive manifest schema version. Bump only on incompatible layout
changes; consumers (import path) refuse unknown versions."""


def _render_failure(label: str, detail: str, *, fix: str) -> None:
    term.step('fail', label, detail=detail, stream=sys.stderr)
    term.fix_hint(fix, stream=sys.stderr)


# ---------------------------------------------------------------------------
# Top-level CLI entry points
# ---------------------------------------------------------------------------


def _ecs_active(daecore_home: Path, config) -> bool:
    """Whether the home is on encrypted canonical storage.

    Single source of truth so ``cmd_export`` / ``cmd_import`` never
    bypass the sovereignty gate when the home is actually encrypted.
    Mirrors :class:`MemoryStore`'s auto-routing predicate:

      * marker file present (``daecore store encrypt`` ran), OR
      * any ``<home>/projects/<id>/store.enc`` exists (encrypted state may
        have landed before the marker; treat as active and fail closed
        through the sovereignty path), OR
      * ``encryption_enabled(config)`` reports explicit opt-in via env
        or config.

    A migrated home with an explicit plaintext/legacy config could
    bypass the encrypted export branch before this check existed; the
    plaintext branch's ``MemoryStore(config)`` would auto-route to
    SQLCipher under the marker and decrypt records into the archive
    without TTY / confirmation / keychain re-auth.
    """
    from daecore.memory.store import ECS_MARKER_FILENAME
    if (daecore_home / ECS_MARKER_FILENAME).is_file():
        return True
    if _has_existing_projects(daecore_home):
        return True
    return encryption_enabled(config=config)


def cmd_export(args) -> int:
    if args.format != 'portable':
        _render_failure(
            'unsupported export format',
            repr(args.format),
            fix='daecore store export --help',
        )
        return exit_codes.FAILED
    config = _load_config(args)
    daecore_home = _daecore_home_dir(config)
    with term.lifecycle('daecore store export', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolve portable export',
            detail=str(Path(args.archive)),
        )
        # Discriminate on home state, not on config flag alone. A migrated
        # home with default config previously took the plaintext branch,
        # which then auto-routed through the marker and dumped decrypted
        # records without the sovereignty gate.
        if _ecs_active(daecore_home, config):
            rc = _cmd_export_encrypted(args, config, flow=flow)
        else:
            flow.stage(
                'apply',
                'Validate and export records',
                detail='portable JSONL archive',
            )
            result = export_portable_archive(config, Path(args.archive))
            flow.stage(
                'verify',
                'Verify export receipt',
                detail=f'{result.records_exported} record(s)',
            )
            flow.finish('complete', detail=f'wrote {result.archive}')
            rc = exit_codes.OK
        if not flow.finished:
            flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='portable export did not reach a verified receipt',
            )
        return rc


def _post_import_refresh(args) -> int:
    """Project just-imported records into the index.

    With a workspace registered, rebuild the global index (corpus + the memory
    projection). With NONE registered yet -- a fresh restore on a machine that
    has not absorbed any repo -- there is nothing to rebuild and
    `refresh --rebuild-global` would reject; the records are safely in the store
    (recall falls back to the lexical scorer) and get dense-projected on the next
    `absorb`/`refresh`, so report success and skip the rebuild rather than
    failing a clean import with imported-but-unprojected records.
    """
    from daecore.workspace.registry import load_registry
    reg = load_registry()
    if reg is None or not reg.workspaces:
        term.step(
            'info', 'no workspace registered yet',
            detail='restored records project on your next `daecore absorb` / '
                   '`daecore refresh` (recall uses the lexical fallback until then)',
            persistent=True,
            stream=sys.stdout,
        )
        return 0
    term.step('info', 'refreshing index', stream=sys.stdout)
    args.rebuild_global = True
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    # Refresh/indexer internals retain direct stderr progress. Keep it outside
    # any active portable-import rail row.
    with operation_scope(
        'daecore.cli.refresh',
        initiator=Initiator.INTERNAL,
    ):
        with term.suspend_live_output(stream=sys.stderr):
            return int(cmd_refresh(args, connected=True))


def cmd_import(args) -> int:
    config = _load_config(args)
    daecore_home = _daecore_home_dir(config)
    with term.lifecycle('daecore store import', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolve portable import',
            detail=str(Path(args.archive)),
        )
        if _ecs_active(daecore_home, config):
            rc = _cmd_import_encrypted(args, config, flow=flow)
        else:
            flow.stage(
                'apply',
                'Validate and import records',
                detail='archive schema + destination policy',
            )
            try:
                result = import_portable_archive(
                    config,
                    Path(args.archive),
                    force=bool(args.force),
                    allow_unscanned=bool(getattr(args, 'allow_unscanned', False)),
                )
            except PortableImportError as exc:
                _render_failure(
                    'portable import failed',
                    str(exc),
                    fix='daecore store import --help',
                )
                flow.finish('failed', detail='no verified portable import receipt')
                return exit_codes.FAILED
            flow.stage(
                'verify',
                'Project imported memory',
                detail=f'{result.records_imported} record(s)',
            )
            if result.scanner_flagged or result.scanner_unavailable:
                term.step(
                    'warn', 'scanner',
                    detail=(
                        f'{result.scanner_flagged} flagged, '
                        f'{result.scanner_unavailable} admitted unscanned'
                    ),
                    stream=sys.stdout,
                )
            refresh_rc = _post_import_refresh(args)
            if refresh_rc != exit_codes.OK:
                flow.finish(
                    'failed',
                    detail=(
                        f'imported from {result.archive}; corpus projection is unavailable'
                    ),
                )
                return refresh_rc
            flow.finish('complete', detail=f'imported from {result.archive}')
            rc = exit_codes.OK
        if not flow.finished:
            flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='portable import did not reach a verified receipt',
            )
        return rc


# ---------------------------------------------------------------------------
# Encrypted export path — sovereignty-gated decrypt-to-tar.gz
# ---------------------------------------------------------------------------


def _cmd_export_encrypted(args, config, *, flow) -> int:
    """Decrypt the global memory store into a portable tar.gz archive.

    Sovereignty gate order (each step refuses on failure):
      1. TTY presence / explicit ``--non-interactive --confirm-decrypt-export``
         pairing.
      2. Fresh ``resolve_key(encryption_required=True)`` call; daemon
         RSS-cached keys must not short-circuit this.
      3. Confirmation-sentence prompt on stdin (skipped only in the
         explicit non-interactive case after step 1 cleared).
      4. Per-project decrypt → JSONL → tar.gz packaging with
         CHECKSUMS.sha256.
    """
    archive_path = Path(args.archive)
    non_interactive = bool(getattr(args, 'non_interactive', False))
    confirm_decrypt = bool(getattr(args, 'confirm_decrypt_export', False))
    exclude_conversations = bool(getattr(args, 'exclude_conversations', False))
    flow.stage(
        'preflight',
        'Validate encrypted export',
        detail='TTY contract + keychain access + archive target',
    )

    if non_interactive ^ confirm_decrypt:
        # Single-flag invocation is rejected: both must be present for
        # CI / non-interactive use to keep the sovereignty gate honest.
        _render_failure(
            'encrypted export refused',
            (
                '--non-interactive and --confirm-decrypt-export must be '
                'supplied together'
            ),
            fix=(
                'daecore store export --non-interactive '
                '--confirm-decrypt-export --help'
            ),
        )
        return exit_codes.FAILED

    # Gate 1: TTY presence. Both streams must be interactive; a piped
    # stdin confirmation is automation and must use the explicit flag pair.
    if not non_interactive and not (_stdout_is_tty() and _stdin_is_tty()):
        _render_failure(
            'encrypted export refused',
            'interactive stdin/stdout TTY required',
            fix=(
                'daecore store export --non-interactive '
                '--confirm-decrypt-export --help'
            ),
        )
        return exit_codes.FAILED

    # Gate 2: fresh resolve_key. The verdict ignores any prior cache
    # (the function is imported at module top and called via the
    # module-level name so tests can monkeypatch it cleanly).
    try:
        verdict = resolve_key(
            config=config,
            encryption_required=True,
            create=False,
            existing_store=True,
        )
    except KeystoreUnavailableError as exc:
        _render_failure(
            'encrypted export key access failed',
            str(exc),
            fix='daecore doctor',
        )
        return exit_codes.FAILED
    if verdict.key is None:
        _render_failure(
            'encrypted export key access failed',
            'keychain re-authentication produced no key',
            fix='daecore doctor',
        )
        return exit_codes.FAILED
    master_key = bytes(verdict.key)

    # Gate 3: confirmation sentence. Skipped only when the
    # non-interactive flag-pair is active (already validated above).
    flow.stage(
        'approval',
        'Authorize decrypted content',
        detail=(
            'explicit unattended confirmation'
            if non_interactive
            else 'typed confirmation required'
        ),
    )
    if not non_interactive:
        if not term.typed_confirm(
            'Authorize decrypted portable export',
            EXPORT_CONFIRMATION_SENTENCE,
            input_fn=_read_confirmation_line,
        ):
            _render_failure(
                'encrypted export refused',
                'confirmation sentence did not match',
                fix='daecore store export --help',
            )
            return exit_codes.FAILED
    flow.approval_granted(
        detail=(
            'unattended confirmation flags recorded'
            if non_interactive
            else 'typed confirmation matched'
        ),
    )

    # Gate cleared — assemble the archive.
    daecore_home = _daecore_home_dir(config)
    flow.stage(
        'apply',
        'Decrypt and pack archive',
        detail='portable encrypted export',
    )
    staging = Path(tempfile.mkdtemp(prefix='daecore-export-stage-'))
    # Per-project SQLCipher decrypt → JSONL → gzip tarball: minutes on a large
    # encrypted home and dominated by compression, an indeterminate blocking op.
    # A live spinner keeps the decrypt+pack from looking like a hang.
    try:
        with term.task('decrypt · pack archive', stream=sys.stdout) as t:
            project_count, record_count = _build_encrypted_archive(
                daecore_home=daecore_home,
                master_key=master_key,
                staging=staging,
                archive_path=archive_path,
                exclude_conversations=exclude_conversations,
            )
            t.stop(detail=f'{record_count} record(s) across {project_count} project(s)')
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    flow.stage(
        'verify',
        'Verify encrypted export receipt',
        detail=f'{record_count} record(s) across {project_count} project(s)',
    )
    flow.finish('complete', detail=f'wrote {archive_path}')
    return exit_codes.OK


def _build_encrypted_archive(
    *,
    daecore_home: Path,
    master_key: bytes,
    staging: Path,
    archive_path: Path,
    exclude_conversations: bool,
) -> tuple[int, int]:
    """Write the staging tree + tar.gz the result. Returns (projects, records).

    The staging tree layout must match the documented archive layout:

        <staging>/
          manifest.json
          archon.jsonl                       # decrypted from .enc if present
          projects/<project_id>/
            records.jsonl
            events.jsonl
            edges.jsonl
            bindings.jsonl
            conversations.jsonl              # unless --exclude-conversations
            project_manifest.json
          CHECKSUMS.sha256                   # sha256 of every file above
    """
    staging.mkdir(parents=True, exist_ok=True)
    projects_dir = staging / 'projects'
    projects_dir.mkdir(parents=True, exist_ok=True)
    total_records = 0
    project_ids: list[str] = []
    # Shared across every project in this export run so the read-only
    # fallback notice (see _announce_recovery_ro) prints at most once even
    # when the home has multiple guard-refused project stores.
    recovery_notice_state: dict = {}
    for project_id, store_path in _enumerate_projects(daecore_home):
        project_records = _write_project_jsonls(
            project_id=project_id,
            store_path=store_path,
            master_key=master_key,
            staging_project_dir=projects_dir / project_id,
            include_conversations=not exclude_conversations,
            recovery_notice_state=recovery_notice_state,
        )
        total_records += project_records
        project_ids.append(project_id)
    _write_archon_log(daecore_home, master_key, staging / 'archon.jsonl')
    _write_archive_manifest(
        staging / 'manifest.json',
        project_ids=project_ids,
        include_conversations=not exclude_conversations,
    )
    _write_checksums_file(staging, staging / 'CHECKSUMS.sha256')
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, 'w:gz') as tar:
        for path in sorted(staging.rglob('*')):
            if path.is_dir():
                continue
            tar.add(path, arcname=path.relative_to(staging).as_posix())
    return len(project_ids), total_records


def _read_project_backend_tables(backend, *, include_conversations: bool):
    """Read every table an export needs from one project's open backend."""
    records = backend.read_records()
    events = backend.list_events()
    edges = backend.read_edges()
    bindings = backend.read_bindings()
    conversations = (
        backend.read_conversations() if include_conversations else []
    )
    return records, events, edges, bindings, conversations


def _announce_recovery_ro(state: dict) -> None:
    """Print the read-only fallback notice at most once per export run."""
    if state.get('printed'):
        return
    state['printed'] = True
    term.step(
        'warn',
        'reading store read-only',
        detail='filesystem flagged unsafe for active use',
        stream=sys.stdout,
    )


def _write_project_jsonls(
    *,
    project_id: str,
    store_path: Path,
    master_key: bytes,
    staging_project_dir: Path,
    include_conversations: bool,
    recovery_notice_state: dict,
) -> int:
    """Decrypt one project's store.enc; emit JSONL files into staging.

    Returns the record count so the caller can build the archive
    manifest summary line. Attempts a normal active-mode open first. When
    the home is flagged unsafe for active use
    (:class:`~daecore.storage.fs_safety.StoreFsUnsafeError`, raised lazily
    on the first read), retries read-only (``mode='recovery-ro'``) so an
    export can still read a guard-refused store — export never writes
    back to the source store, so this retry does not weaken any write-path
    guard.
    """
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.keys import derive_memory_key
    from daecore.storage.fs_safety import StoreFsUnsafeError

    staging_project_dir.mkdir(parents=True, exist_ok=True)
    project_key = derive_memory_key(master_key)
    # Backend constructed with a directory containing the store. The
    # backend's STORE_FILENAME constant (store.enc) is concatenated by
    # the SqlcipherBackend itself, so pass the parent directory.
    backend = SqlcipherBackend(store_path.parent, project_key)
    try:
        try:
            records, events, edges, bindings, conversations = (
                _read_project_backend_tables(
                    backend, include_conversations=include_conversations,
                )
            )
        except StoreFsUnsafeError:
            backend.close()
            _announce_recovery_ro(recovery_notice_state)
            backend = SqlcipherBackend(
                store_path.parent, project_key, mode='recovery-ro',
            )
            records, events, edges, bindings, conversations = (
                _read_project_backend_tables(
                    backend, include_conversations=include_conversations,
                )
            )
    finally:
        backend.close()

    _write_jsonl_records(
        staging_project_dir / 'records.jsonl',
        (r.to_dict() for r in sorted(
            records.values(), key=lambda r: (r.created_at, r.id),
        )),
    )
    _write_jsonl_records(
        staging_project_dir / 'events.jsonl',
        (e.to_dict() for e in events),
    )
    _write_jsonl_records(
        staging_project_dir / 'edges.jsonl',
        (e.to_dict() for e in sorted(
            edges.values(), key=lambda e: (e.created_at, e.id),
        )),
    )
    _write_jsonl_records(
        staging_project_dir / 'bindings.jsonl',
        iter(bindings),
    )
    if include_conversations:
        _write_jsonl_records(
            staging_project_dir / 'conversations.jsonl',
            iter(conversations),
        )
    _write_project_manifest(
        staging_project_dir / 'project_manifest.json',
        project_id=project_id,
        record_count=len(records),
        event_count=len(events),
        edge_count=len(edges),
        binding_count=len(bindings),
        conversation_count=len(conversations),
    )
    return len(records)


def _write_archon_log(
    daecore_home: Path, master_key: bytes, dest_path: Path,
) -> None:
    """Copy archon.jsonl into the archive, decrypting if Fernet-wrapped.

    archon.jsonl.enc is Fernet whole-file-wrapped by the encrypted
    migration path. Support both encrypted and plaintext forms so export
    remains compatible with pre-migration and migrated homes. When both
    exist, the encrypted history is written first and the plaintext tail
    follows; this preserves audit events appended by commands that still
    write ``archon.jsonl`` after migration.

      * ``<home>/archon.jsonl.enc`` — decrypt with Fernet keyed off the
        master via HKDF-derived archon-scoped key (info pinned below).
      * ``<home>/archon.jsonl`` — copy plaintext verbatim.
      * neither present — write an empty file so the archive layout is
        deterministic.
    """
    enc_src = daecore_home / 'archon.jsonl.enc'
    plain_src = daecore_home / 'archon.jsonl'
    chunks: list[bytes] = []
    if enc_src.is_file():
        chunks.append(_fernet_decrypt_archon(enc_src.read_bytes(), master_key))
    if plain_src.is_file():
        chunks.append(plain_src.read_bytes())
    if chunks:
        with dest_path.open('wb') as fh:
            last_wrote_newline = True
            for chunk in chunks:
                if not chunk:
                    continue
                if not last_wrote_newline:
                    fh.write(b'\n')
                fh.write(chunk)
                last_wrote_newline = chunk.endswith(b'\n')
        return
    dest_path.write_bytes(b'')


def _fernet_decrypt_archon(ciphertext: bytes, master_key: bytes) -> bytes:
    """Decrypt the archon log under a deterministic Fernet key."""
    import base64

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
    fernet = Fernet(base64.urlsafe_b64encode(raw))
    return fernet.decrypt(ciphertext)


def _enumerate_projects(daecore_home: Path) -> Iterable[tuple[str, Path]]:
    """Yield the one installation-global encrypted memory store, if present.

    Project-scoped Archon stores can coexist below ``projects/`` but are not
    generated-memory authorities and must not be exported as independent
    memory partitions. The physical id remains ``default`` for the current
    on-disk layout; it is not caller-selectable.

    Private surfaces never appear here:
      * ``<home>/sanitization_audit.db.enc`` (PSSF vault)
      * ``<home>/quarantine/`` (recovery snapshots)

    Both fall outside the projects/ subtree by construction; they are never
    enumerated, and explicit asserts in the tests cover the omission.
    """
    from daecore.memory.store import GLOBAL_MEMORY_STORE_ID

    store_path = daecore_home / 'projects' / GLOBAL_MEMORY_STORE_ID / 'store.enc'
    if store_path.is_file():
        yield GLOBAL_MEMORY_STORE_ID, store_path


def _daecore_home_dir(config) -> Path:
    """Resolve the DAECORE_HOME root for the encrypted store layout.

    Mirrors the helper in ``memory/portable.py`` so the encrypted export
    path tracks the same single source of truth.
    """
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return home()


def _write_jsonl_records(
    dest: Path, items: Iterable[dict[str, Any]],
) -> None:
    """Write one JSON object per line; newline-terminated; UTF-8."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('w', encoding='utf-8', newline='\n') as fh:
        for item in items:
            fh.write(json.dumps(item, sort_keys=True) + '\n')


def _write_archive_manifest(
    dest: Path,
    *,
    project_ids: list[str],
    include_conversations: bool,
) -> None:
    payload = {
        'schema_version': ARCHIVE_SCHEMA_VERSION,
        'created_at': datetime.now(tz=UTC).isoformat(),
        'projects': sorted(project_ids),
        'includes_conversations': include_conversations,
    }
    dest.write_text(json.dumps(payload, sort_keys=True) + '\n', encoding='utf-8')


def _write_project_manifest(
    dest: Path,
    *,
    project_id: str,
    record_count: int,
    event_count: int,
    edge_count: int,
    binding_count: int,
    conversation_count: int,
) -> None:
    payload = {
        'project_id': project_id,
        'record_count': record_count,
        'event_count': event_count,
        'edge_count': edge_count,
        'binding_count': binding_count,
        'conversation_count': conversation_count,
    }
    dest.write_text(json.dumps(payload, sort_keys=True) + '\n', encoding='utf-8')


def _write_checksums_file(staging: Path, dest: Path) -> None:
    """sha256sum-compatible output. Two-space separator; relpath POSIX.

    Deterministic ordering — sort by relative POSIX path so two archive
    builds from identical inputs produce byte-identical CHECKSUMS.sha256.
    The checksums file itself is written last so it is not a checksum
    target (otherwise the checksum writer would chase a self-reference).
    """
    entries: list[str] = []
    for path in sorted(staging.rglob('*')):
        if path.is_dir():
            continue
        if path == dest:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.relative_to(staging).as_posix()
        entries.append(f'{digest}  {rel}')
    dest.write_text('\n'.join(entries) + ('\n' if entries else ''), encoding='utf-8')


def _stdout_is_tty() -> bool:
    """Indirection so tests can mock the TTY check without touching sys.stdout.

    sys.stdout under pytest is a captured pipe (isatty=False), so the
    plaintext path also has to skip this check during tests; the
    encrypted path enforces it for real CLI invocations.
    """
    try:
        return bool(sys.stdout.isatty())
    except (ValueError, AttributeError):
        return False


def _stdin_is_tty() -> bool:
    """Indirection so tests can mock stdin TTY state without touching sys.stdin."""
    try:
        return bool(sys.stdin.isatty())
    except (ValueError, AttributeError):
        return False


def _read_confirmation_line() -> str:
    """Read one line from stdin. Indirection mirrors :func:`_stdout_is_tty`."""
    try:
        return sys.stdin.readline()
    except (EOFError, OSError):
        return ''


# ---------------------------------------------------------------------------
# Encrypted import path — re-encrypt under destination master key
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _EncryptedImportReceipt:
    records_imported: int
    scanner_flagged: int
    scanner_unavailable: int


class _EncryptedImportRecoveryRequired(PortableImportError):
    """The durable import rollback snapshot requires exact recovery."""


def _cmd_import_encrypted(args, config, *, flow) -> int:
    """Import a portable encrypted archive into the destination home.

    Sovereignty gate order (each step refuses on failure):
      1. TTY presence / explicit ``--non-interactive --confirm-decrypt-import``
         pairing.
      2. Archive, destination, and filesystem preflight.
      3. Read-only key access for an existing encrypted destination.
      4. Confirmation-sentence prompt on stdin (skipped only in the
         explicit non-interactive case after prior checks clear).
      5. New destination key creation, when required, only after approval.
      6. Archive extraction, checksum verification, and re-encryption
         under destination master key with rollback on failure.
    """
    archive_path = Path(args.archive)
    force = bool(getattr(args, 'force', False))
    non_interactive = bool(getattr(args, 'non_interactive', False))
    confirm_decrypt = bool(getattr(args, 'confirm_decrypt_import', False))
    flow.stage(
        'preflight',
        'Validate encrypted import',
        detail='archive + destination + filesystem + key policy',
    )

    if non_interactive ^ confirm_decrypt:
        # Single-flag invocation is rejected: both must be present for
        # CI / non-interactive use to keep the sovereignty gate honest.
        _render_failure(
            'encrypted import refused',
            (
                '--non-interactive and --confirm-decrypt-import must be '
                'supplied together'
            ),
            fix=(
                'daecore store import --non-interactive '
                '--confirm-decrypt-import --help'
            ),
        )
        return exit_codes.FAILED

    # Gate 1: TTY presence. Both streams must be interactive; a piped
    # stdin confirmation is automation and must use the explicit flag pair.
    if not non_interactive and not (_stdout_is_tty() and _stdin_is_tty()):
        _render_failure(
            'encrypted import refused',
            'interactive stdin/stdout TTY required',
            fix=(
                'daecore store import --non-interactive '
                '--confirm-decrypt-import --help'
            ),
        )
        return exit_codes.FAILED

    if not archive_path.is_file():
        _render_failure(
            'portable archive not found',
            str(archive_path),
            fix='daecore store import --help',
        )
        return exit_codes.FAILED

    daecore_home = _daecore_home_dir(config)
    if _global_memory_store_exists(daecore_home) and not force:
        _render_failure(
            'encrypted import refused',
            'destination already has global memory data; --force is required',
            fix='daecore store import --force --help',
        )
        return exit_codes.FAILED

    from daecore.setup.fs_probe import read_virtualization_ack
    from daecore.storage.fs_safety import (
        StoreFsUnsafeError,
        ensure_active_store_fs,
    )
    try:
        ensure_active_store_fs(
            daecore_home,
            ack_present=read_virtualization_ack() is not None,
        )
    except StoreFsUnsafeError as exc:
        _render_failure(
            'encrypted import refused',
            str(exc),
            fix='daecore store relocate --to <safe-path>',
        )
        return exit_codes.FAILED

    # Existing encrypted artifacts require a read-only key lookup before
    # approval. A fresh destination cannot prove key creation without
    # mutating the keychain, so that exact action remains part of apply.
    from daecore.security.keys import encrypted_artifacts_present

    existing_store = encrypted_artifacts_present(daecore_home)
    dest_master: bytes | None = None
    if existing_store:
        try:
            verdict = resolve_key(
                config=config,
                encryption_required=True,
                create=False,
                existing_store=True,
            )
        except KeystoreUnavailableError as exc:
            _render_failure(
                'encrypted import key access failed',
                str(exc),
                fix='daecore doctor',
            )
            return exit_codes.FAILED
        if verdict.key is None:
            _render_failure(
                'encrypted import key access failed',
                'keychain returned no key for destination home',
                fix='daecore doctor',
            )
            return exit_codes.FAILED
        dest_master = bytes(verdict.key)

    flow.stage(
        'approval',
        'Authorize overwrite and re-encryption',
        detail=(
            'explicit unattended confirmation'
            if non_interactive
            else 'typed confirmation required'
        ),
    )
    if not non_interactive:
        if not term.typed_confirm(
            'Authorize decrypted portable import',
            IMPORT_CONFIRMATION_SENTENCE,
            input_fn=_read_confirmation_line,
        ):
            _render_failure(
                'encrypted import refused',
                'confirmation sentence did not match',
                fix='daecore store import --help',
            )
            return exit_codes.FAILED
    flow.approval_granted(
        detail=(
            'unattended confirmation flags recorded'
            if non_interactive
            else 'typed confirmation matched'
        ),
    )

    from daecore.daemon.maintenance.fence import (
        MaintenanceFenceError,
        enter_offline_maintenance,
    )
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.errors import (
        OperationAuthorityError,
        OperationRefusedError,
    )
    from daecore.operations.runtime import domain_operation_scope

    operation_type = 'daecore.cli.store.import'
    journal_id = uuid.uuid4().hex
    snapshot_root = _import_rollback_dir_path(daecore_home, journal_id)
    try:
        with domain_operation_scope(operation_type) as operation:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind='portable-encrypted-import-v1',
                operation_journal_id=journal_id,
            )
            with fence:
                try:
                    receipt = _apply_encrypted_import(
                        args=args,
                        config=config,
                        flow=flow,
                        archive_path=archive_path,
                        daecore_home=daecore_home,
                        force=force,
                        dest_master=dest_master,
                        journal_id=journal_id,
                        fence=fence,
                    )
                except _EncryptedImportRecoveryRequired:
                    raise
                except BaseException as exc:
                    if fence.manifest.phase in {
                        MaintenancePhase.FENCED,
                        MaintenancePhase.ROLLBACK,
                    }:
                        # finalize= runs the snapshot cleanup inside the
                        # fenced window (between verification and reopen),
                        # matching store restore: a crash after reopen can
                        # no longer leak the full pre-import rollback copy.
                        fence.verify_frozen_and_reopen(
                            evidence={
                                'schema_version': 1,
                                'operation_type': operation_type,
                                'journal_id': journal_id,
                                'outcome': (
                                    'preflight-refused'
                                    if fence.manifest.phase is MaintenancePhase.FENCED
                                    else 'rolled-back'
                                ),
                                'error_type': type(exc).__name__,
                            },
                            finalize=lambda: _cleanup_import_snapshot_path(
                                snapshot_root
                            ),
                        )
                    raise
                fence.verify_current_and_reopen(
                    evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'imported',
                        'records_imported': receipt.records_imported,
                        'scanner_flagged': receipt.scanner_flagged,
                        'scanner_unavailable': receipt.scanner_unavailable,
                    },
                    finalize=lambda: _cleanup_import_snapshot_path(snapshot_root),
                )
    except _EncryptedImportRecoveryRequired as exc:
        _render_failure(
            'encrypted import recovery required',
            str(exc),
            fix='daecore status',
        )
        return exit_codes.FAILED
    except PortableImportError as exc:
        _render_failure(
            'encrypted import failed; destination restored',
            str(exc),
            fix='daecore store import --help',
        )
        return exit_codes.FAILED
    except (
        MaintenanceFenceError,
        OperationAuthorityError,
        OperationRefusedError,
    ) as exc:
        _render_failure(
            'encrypted import refused',
            str(exc),
            fix='daecore status',
        )
        return exit_codes.FAILED

    flow.stage(
        'verify',
        'Project imported memory',
        detail=f'{receipt.records_imported} record(s)',
    )
    if receipt.scanner_flagged or receipt.scanner_unavailable:
        term.step(
            'warn', 'scanner',
            detail=(
                f'{receipt.scanner_flagged} flagged, '
                f'{receipt.scanner_unavailable} admitted unscanned'
            ),
            stream=sys.stdout,
        )
    # Projection is a separate live operation after the canonical-store fence
    # has verified and reopened. It must never extend the destructive window.
    refresh_rc = _post_import_refresh(args)
    if refresh_rc != exit_codes.OK:
        flow.finish(
            'failed',
            detail=f'imported from {archive_path}; corpus projection is unavailable',
        )
        return refresh_rc
    flow.finish('complete', detail=f'imported from {archive_path}')
    return exit_codes.OK


def _apply_encrypted_import(
    *,
    args,
    config,
    flow,
    archive_path: Path,
    daecore_home: Path,
    force: bool,
    dest_master: bytes | None,
    journal_id: str,
    fence,
) -> _EncryptedImportReceipt:
    """Apply an approved import while both installation gates are held.

    The rollback snapshot, the destination replacement, and any automatic
    rollback all run under the installation-wide access lease (see
    ``daecore.memory.access_lock``) so no other process can commit against
    the destination store between the snapshot and the replacement.
    """
    flow.stage(
        'apply',
        'Extract, verify, and re-encrypt',
        detail='transactional destination replacement',
    )

    # Repeat the destination check after acquiring ownership. The pre-approval
    # check cannot authorize replacing a store that appeared while an operator
    # was reading or typing the confirmation.
    if _global_memory_store_exists(daecore_home) and not force:
        raise PortableImportError(
            'destination gained global memory data; --force is required'
        )

    # Pre-flight key access, BEFORE the rollback snapshot and the durable
    # cutover: a locked or unavailable keystore must refuse the import while
    # nothing has been touched, not drive a full cutover-and-rollback cycle.
    # Resolution here is get-only (no authority escalation, never mints); a
    # fresh destination with no key yet defers creation to the cutover
    # window below, where a failure has nothing of value to roll back.
    if dest_master is None:
        from daecore.security.keys import encrypted_artifacts_present

        existing_preflight = encrypted_artifacts_present(daecore_home)
        try:
            verdict = resolve_key(
                config=config,
                encryption_required=True,
                create=False,
                existing_store=existing_preflight,
            )
        except KeystoreUnavailableError as exc:
            raise PortableImportError(
                f'encrypted import key access failed: {exc}'
            ) from exc
        if verdict.key is not None:
            dest_master = bytes(verdict.key)
        elif existing_preflight:
            raise PortableImportError(
                'keychain returned no key for destination home'
            )

    staging = Path(tempfile.mkdtemp(prefix='daecore-import-stage-'))
    snapshot: dict[str, Any] | None = None
    from daecore.memory.access_lock import StoreAccessBusyError, store_access

    try:
        # The lease spans snapshot -> replace -> rollback as one unit. Acquiring
        # it only around the final write would still leave the same window
        # open: a separate process could commit and acknowledge a record after
        # the rollback snapshot is taken and before the store is replaced, and
        # that record then survives in neither the replaced data nor the
        # snapshot meant to recover it. The outer fence has already quiesced
        # the daemon, so the writer this closes over is a standalone process.
        with store_access(daecore_home, operation='store import'):
            snapshot = _snapshot_import_targets(
                daecore_home,
                journal_id=journal_id,
            )
            try:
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
                from daecore.security.keys import encrypted_artifacts_present

                existing_now = encrypted_artifacts_present(daecore_home)
                if dest_master is None:
                    try:
                        verdict = resolve_key(
                            config=config,
                            encryption_required=True,
                            create=not existing_now,
                            existing_store=existing_now,
                        )
                    except KeystoreUnavailableError as exc:
                        raise PortableImportError(
                            f'encrypted import key access failed: {exc}'
                        ) from exc
                    if verdict.key is None:
                        raise PortableImportError(
                            'keychain returned no key for destination home'
                        )
                    dest_master = bytes(verdict.key)
                # Extract, checksum-verify, and re-encrypt every project under
                # the destination key — minutes on a large archive, one
                # indeterminate blocking op, so a live spinner. A raise inside
                # renders the ✗ result line before the rollback handlers below
                # print the ERROR diagnostic.
                with term.task('extract · verify · re-encrypt', stream=sys.stdout) as t:
                    with tarfile.open(archive_path, 'r:gz') as tar:
                        _safe_extract(tar, staging)
                    manifest = _read_archive_manifest(staging)
                    _verify_checksums(staging)
                    record_count, scanner_flagged, scanner_unavailable = _restore_projects(
                        staging=staging,
                        daecore_home=daecore_home,
                        dest_master=dest_master,
                        manifest=manifest,
                        force=force,
                        allow_unscanned=bool(getattr(args, 'allow_unscanned', False)),
                    )
                    # Commit the ECS marker so subsequent bare MemoryStore(config)
                    # calls auto-route to the SQLCipher backend just populated.
                    # Without this the imported store.enc files exist but are
                    # invisible. Keep this inside the rollback-protected import
                    # transaction.
                    from daecore.cli.migrate_commands import _write_marker
                    _write_marker(daecore_home)
                    t.stop(detail=f'{record_count} record(s)')
            except BaseException as exc:
                try:
                    fence.begin_rollback(
                        reason=f'{type(exc).__name__}: import did not commit'
                    )
                    _restore_import_targets(
                        daecore_home,
                        snapshot,
                        journal_id=journal_id,
                    )
                except BaseException as rollback_exc:
                    from daecore.storage.recovery import rollback_preserved_message

                    raise _EncryptedImportRecoveryRequired(
                        rollback_preserved_message(
                            'import', exc, rollback_exc, Path(snapshot['root']),
                        )
                    ) from rollback_exc
                if not isinstance(exc, Exception):
                    raise
                raise PortableImportError(
                    f'encrypted import failed and rolled back: {exc}'
                ) from exc
    except StoreAccessBusyError as exc:
        raise PortableImportError(
            f'encrypted import refused: {exc}'
        ) from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return _EncryptedImportReceipt(
        records_imported=record_count,
        scanner_flagged=scanner_flagged,
        scanner_unavailable=scanner_unavailable,
    )


def _has_existing_projects(daecore_home: Path) -> bool:
    """Detect any encrypted store artifact under the installation home."""
    projects_root = daecore_home / 'projects'
    if not projects_root.is_dir():
        return False
    for project_dir in projects_root.iterdir():
        if (project_dir / 'store.enc').is_file():
            return True
    return False


def _global_memory_store_exists(daecore_home: Path) -> bool:
    """Return whether the fixed installation-global memory store exists."""
    from daecore.memory.store import GLOBAL_MEMORY_STORE_ID

    return (
        daecore_home / 'projects' / GLOBAL_MEMORY_STORE_ID / 'store.enc'
    ).is_file()


def _import_rollback_dir_path(daecore_home: Path, journal_id: str) -> Path:
    return _IMPORT_ROLLBACK_FAMILY.rollback_dir_path(daecore_home, journal_id)


def _snapshot_import_targets(
    daecore_home: Path,
    *,
    journal_id: str,
) -> dict[str, Any]:
    """Publish a durable snapshot of every encrypted-import target."""
    from daecore.memory.store import ECS_MARKER_FILENAME

    snapshot_root = _import_rollback_dir_path(daecore_home, journal_id)
    if snapshot_root.exists():
        raise PortableImportError('import recovery snapshot already exists')
    snapshot_root.mkdir(parents=True)
    projects = daecore_home / 'projects'
    projects_existed = projects.exists()
    if projects.exists():
        shutil.copytree(projects, snapshot_root / 'projects')
    marker = daecore_home / ECS_MARKER_FILENAME
    marker_existed = marker.exists()
    if marker_existed:
        shutil.copy2(marker, snapshot_root / ECS_MARKER_FILENAME)
    manifest: dict[str, Any] = {
        'schema_version': 1,
        'operation_type': 'daecore.cli.store.import',
        'journal_id': journal_id,
        'projects_existed': projects_existed,
        'marker_existed': marker_existed,
    }
    manifest['journal_hash'] = rollback_journal_hash(manifest)
    from daecore._atomic_file import atomic_write_bytes

    payload = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    if not atomic_write_bytes(snapshot_root / 'manifest.json', payload):
        shutil.rmtree(snapshot_root, ignore_errors=True)
        raise PortableImportError('import recovery journal could not be published')
    return {'root': snapshot_root, **manifest}


def _load_import_rollback_manifest(
    snapshot_root: Path,
    *,
    journal_id: str,
) -> dict[str, Any]:
    """Read and strictly validate one journal-bound import rollback manifest."""
    manifest = _IMPORT_ROLLBACK_FAMILY.load_manifest_header(
        snapshot_root,
        journal_id=journal_id,
    )
    if manifest.get('projects_existed') and not (snapshot_root / 'projects').is_dir():
        raise PortableImportError('import recovery project snapshot is missing')
    from daecore.memory.store import ECS_MARKER_FILENAME

    if manifest.get('marker_existed') and not (
        snapshot_root / ECS_MARKER_FILENAME
    ).is_file():
        raise PortableImportError('import recovery marker snapshot is missing')
    return manifest


def _import_snapshot_sha256(snapshot_root: Path) -> str:
    return _IMPORT_ROLLBACK_FAMILY.snapshot_sha256(snapshot_root)


def _restore_import_targets(
    daecore_home: Path,
    snapshot: dict[str, Any],
    *,
    journal_id: str,
) -> None:
    """Restore project stores + ECS marker from an import rollback snapshot."""
    from daecore.memory.store import ECS_MARKER_FILENAME

    snapshot_root = Path(snapshot['root'])
    manifest = _load_import_rollback_manifest(
        snapshot_root,
        journal_id=journal_id,
    )
    projects = daecore_home / 'projects'
    if projects.exists():
        shutil.rmtree(projects)
    snapshot_projects = snapshot_root / 'projects'
    if manifest.get('projects_existed'):
        if not snapshot_projects.is_dir():
            raise PortableImportError('import recovery project snapshot is missing')
        shutil.copytree(snapshot_projects, projects)

    marker = daecore_home / ECS_MARKER_FILENAME
    marker_snapshot = snapshot_root / ECS_MARKER_FILENAME
    if manifest.get('marker_existed'):
        if not marker_snapshot.is_file():
            raise PortableImportError('import recovery marker snapshot is missing')
        marker.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(marker_snapshot, marker)
    else:
        marker.unlink(missing_ok=True)


def _cleanup_import_snapshot_path(snapshot_root: Path) -> None:
    shutil.rmtree(snapshot_root, ignore_errors=True)


class _EncryptedImportRecoveryAdapter:
    """Interpret and apply only the rollback snapshot bound to one import."""

    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if (
            request.operation_type != 'daecore.cli.store.import'
            or request.journal_kind != 'portable-encrypted-import-v1'
        ):
            raise OperationRecoveryError('import recovery lineage is invalid')
        daecore_home = _daecore_home_dir(config)
        try:
            snapshot_root = _import_rollback_dir_path(
                daecore_home, request.journal_id,
            )
            _load_import_rollback_manifest(
                snapshot_root,
                journal_id=request.journal_id,
            )
            artifact_sha256 = _import_snapshot_sha256(snapshot_root)
        except PortableImportError as exc:
            raise OperationRecoveryError(str(exc)) from exc
        return OperationRecoveryPlan(
            request=request,
            disposition='roll_back',
            resume_phase='rollback',
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=artifact_sha256,
            reason='the bound import predecessor snapshot is complete',
        )

    @staticmethod
    def apply(config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'import recovery context belongs to another operation'
            )
        try:
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            daecore_home = _daecore_home_dir(config)
            snapshot_root = _import_rollback_dir_path(
                daecore_home, plan.request.journal_id,
            )
            from daecore.memory.access_lock import store_access

            with store_access(daecore_home, operation='store import recovery'):
                _restore_import_targets(
                    daecore_home,
                    {'root': snapshot_root},
                    journal_id=plan.request.journal_id,
                )
        except (PortableImportError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'import rollback could not be applied: {exc}'
            ) from exc

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'import recovery context belongs to another operation'
            )
        try:
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
            daecore_home = _daecore_home_dir(config)
            shutil.rmtree(
                _import_rollback_dir_path(daecore_home, plan.request.journal_id)
            )
        except (PortableImportError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'import recovery snapshot could not be finalized: {exc}'
            ) from exc


ENCRYPTED_IMPORT_RECOVERY_ADAPTER = _EncryptedImportRecoveryAdapter()


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    """Extract members refusing absolute paths, traversal, AND link types.

    Two layers of defense so a malicious archive cannot escape staging:

    1. Pre-walk every member; reject symlinks, hardlinks, device nodes,
       fifos, and anything that is not a regular file or directory. A
       name-only check is insufficient — a symlink whose name lives
       inside the staging dir can still point at an absolute path
       outside it, and a subsequent member can be extracted *through*
       the link.

    2. Set ``tar.extraction_filter = tarfile.data_filter`` (Python 3.12+)
       so the tar library itself rejects the same surface as defense in
       depth. ``data_filter`` blocks absolute paths, ``..`` traversal,
       links, devices, and setuid/setgid bits.

    Both layers are needed: the pre-walk gives a clear
    :class:`PortableImportError` for tests that mock ``extractall``;
    the filter catches any member type not covered by the
    pre-walk.
    """
    dest_abs = dest.resolve()
    for member in tar.getmembers():
        # Lexical reject before Path.resolve(): tar member names containing
        # literal backslashes are valid on Windows archives but bypass
        # POSIX-style '..' detection until resolution.  '..' path segments
        # are also rejected here for defence-in-depth even though the
        # resolve()-relative_to() check below would catch them on POSIX.
        if '\\' in member.name or '..' in Path(member.name).parts:
            raise PortableImportError(
                f'archive contains path-traversal-suspicious member name '
                f'{member.name!r} (backslash or ".." segment rejected)'
            )
        if (
            member.islnk()
            or member.issym()
            or member.isdev()
            or member.ischr()
            or member.isblk()
            or member.isfifo()
        ):
            raise PortableImportError(
                f'archive contains disallowed member type for '
                f'{member.name!r} (links/devices/fifos rejected)'
            )
        if not (member.isfile() or member.isdir()):
            raise PortableImportError(
                f'archive contains unsupported member type for '
                f'{member.name!r}'
            )
        member_path = (dest / member.name).resolve()
        try:
            member_path.relative_to(dest_abs)
        except ValueError as exc:
            raise PortableImportError(
                f'archive contains traversal-suspicious path '
                f'{member.name!r}'
            ) from exc
    tar.extraction_filter = tarfile.data_filter
    tar.extractall(dest)


def _read_archive_manifest(staging: Path) -> dict[str, Any]:
    manifest_path = staging / 'manifest.json'
    if not manifest_path.is_file():
        raise PortableImportError(
            'archive missing manifest.json — not a portable encrypted '
            'archive'
        )
    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise PortableImportError(
            f'archive manifest.json is not valid JSON: {exc}'
        ) from exc
    if payload.get('schema_version') != ARCHIVE_SCHEMA_VERSION:
        raise PortableImportError(
            f'archive schema version '
            f'{payload.get("schema_version")!r} is not supported by this '
            f'build (expected {ARCHIVE_SCHEMA_VERSION})'
        )
    return payload


def _verify_checksums(staging: Path) -> None:
    """Validate every file under staging against CHECKSUMS.sha256."""
    checksums_path = staging / 'CHECKSUMS.sha256'
    if not checksums_path.is_file():
        raise PortableImportError('archive missing CHECKSUMS.sha256')
    expected: dict[str, str] = {}
    for line in checksums_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            digest, rel = line.split('  ', 1)
        except ValueError as exc:
            raise PortableImportError(
                f'malformed CHECKSUMS.sha256 entry: {line!r}'
            ) from exc
        expected[rel] = digest
    for rel, digest in expected.items():
        path = staging / rel
        if not path.is_file():
            raise PortableImportError(
                f'archive missing file referenced in CHECKSUMS.sha256: '
                f'{rel}'
            )
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise PortableImportError(
                f'CHECKSUMS.sha256 mismatch for {rel}: expected '
                f'{digest}, got {actual}'
            )


def _restore_projects(
    *,
    staging: Path,
    daecore_home: Path,
    dest_master: bytes,
    manifest: dict[str, Any],
    force: bool,
    allow_unscanned: bool = False,
) -> tuple[int, int, int]:
    """Re-encrypt every project's JSONL stream into a destination store.enc.

    The destination's project keys are derived from the destination
    master via the same HKDF the daemon uses at runtime; the source master is
    never reused.

    Two phases, deliberately: EVERY project is read and content-scanned
    before ANY project is written. An archive can carry records authored on
    another machine, so nothing from it reaches an encrypted store unscanned
    — and the fail-closed refusal on an unavailable scanner (see
    :func:`daecore.memory.portable._scan_and_stamp_records`) must fire while
    the destination is still untouched, not after earlier projects were
    already replaced. ``allow_unscanned`` is the explicit operator override:
    records are admitted stamped ``scanner_unavailable`` (doctor-visible).
    The scan mutates the in-memory record objects only, so the caller's
    snapshot/rollback wrapper around the whole import stays intact.

    Returns ``(records, scanner_flagged, scanner_unavailable)``.
    """
    from daecore.memory.portable import _refuse_unscanned
    from daecore.memory.schema import MemoryEdge, MemoryEvent, MemoryRecord
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.memory.store import GLOBAL_MEMORY_STORE_ID
    from daecore.security.keys import derive_memory_key

    total_records = 0
    total_scanner_flagged = 0
    total_scanner_unavailable = 0
    projects_src = staging / 'projects'
    raw_declared_projects = manifest.get('projects')
    if not isinstance(raw_declared_projects, list) or any(
        not isinstance(project_id, str) or not project_id
        for project_id in raw_declared_projects
    ):
        raise PortableImportError(
            'archive manifest projects must be a list of non-empty project ids'
        )
    declared_projects = set(raw_declared_projects)
    if len(declared_projects) != len(raw_declared_projects):
        raise PortableImportError('archive manifest projects contains duplicates')
    if declared_projects - {GLOBAL_MEMORY_STORE_ID}:
        raise PortableImportError(
            'portable archive contains retired project-partitioned memory; '
            'only the installation-global default memory store is accepted'
        )

    # Read and scan every project before changing the destination. No
    # destination byte is touched here, so a manifest mismatch, parse failure, or
    # the fail-closed unscanned refusal all abort with the store pristine.
    bundles: list[tuple[str, dict, list, dict, list, list]] = []
    project_dirs = sorted(projects_src.iterdir()) if projects_src.is_dir() else []
    seen_projects: set[str] = set()
    for project_dir in project_dirs:
        if not project_dir.is_dir():
            continue
        project_id = project_dir.name
        if project_id != GLOBAL_MEMORY_STORE_ID:
            raise PortableImportError(
                'portable archive contains retired project-partitioned memory; '
                'only projects/default is accepted'
            )
        if project_id not in declared_projects:
            raise PortableImportError(
                f'project {project_id!r} present on disk but missing '
                f'from manifest.json projects list'
            )
        seen_projects.add(project_id)
        records_map = {
            r.id: r for r in _iter_jsonl(
                project_dir / 'records.jsonl', MemoryRecord.from_dict,
            )
        }
        events = list(_iter_jsonl(project_dir / 'events.jsonl', MemoryEvent.from_dict))
        edges_map = {
            e.id: e for e in _iter_jsonl(
                project_dir / 'edges.jsonl', MemoryEdge.from_dict,
            )
        }
        bindings = list(_iter_jsonl(project_dir / 'bindings.jsonl', _identity))
        conversations = list(
            _iter_jsonl(project_dir / 'conversations.jsonl', _identity)
        )
        # Stamp with allow_unscanned=True here so the per-call refusal never
        # fires mid-sweep; the aggregate fail-closed verdict for the WHOLE
        # archive is applied once after every project has been scanned.
        project_flagged, project_unavailable = _scan_and_stamp_records(
            list(records_map.values()), allow_unscanned=True,
        )
        total_scanner_flagged += project_flagged
        total_scanner_unavailable += project_unavailable
        bundles.append(
            (project_id, records_map, events, edges_map, bindings, conversations)
        )
    missing_projects = sorted(declared_projects - seen_projects)
    if missing_projects:
        raise PortableImportError(
            'manifest-declared project(s) missing from archive: '
            + ', '.join(missing_projects)
        )
    if total_scanner_unavailable and not allow_unscanned:
        _refuse_unscanned(total_scanner_unavailable)

    # Commit only after every project is scanned or the override is recorded.
    # Each archive currently has one installation-global
    # bundle, and every table family lands in one SQLCipher transaction.
    if not bundles:
        # A valid archive from an empty source home has no projects/ members.
        # It still represents an empty replacement, not a no-op over existing
        # destination data.
        bundles.append((GLOBAL_MEMORY_STORE_ID, {}, [], {}, [], []))
    for _project_id, records_map, events, edges_map, bindings, conversations in bundles:
        dest_dir = daecore_home / 'projects' / GLOBAL_MEMORY_STORE_ID
        memory_key = derive_memory_key(dest_master)
        backend = SqlcipherBackend(dest_dir, memory_key)
        try:
            backend.commit_portable_import(
                records=records_map,
                events=events,
                edges=edges_map,
                bindings=bindings,
                conversations=conversations,
            )
        finally:
            backend.close()
        total_records += len(records_map)
    return total_records, total_scanner_flagged, total_scanner_unavailable


def _iter_jsonl(path: Path, build):
    """Iterate one JSON record per line; missing file → empty iterator."""
    if not path.is_file():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PortableImportError(
                f'invalid JSON in {path.name}: {exc}'
            ) from exc
        yield build(payload)


def _identity(payload):
    return payload


__all__ = [
    'EXPORT_CONFIRMATION_SENTENCE',
    'IMPORT_CONFIRMATION_SENTENCE',
    'cmd_export',
    'cmd_import',
]
