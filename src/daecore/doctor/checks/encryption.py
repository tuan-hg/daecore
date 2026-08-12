"""Encrypted Canonical Storage (ECS) failure-signal doctor checks."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from daecore.doctor.checks._common import (
    DoctorFinding,
)
from daecore.doctor.signals import EncStoreFailure
from daecore.paths import home

# === Encrypted Canonical Storage doctor signals ===
#
# Surface the F-encstore-* failure modes in the doctor report. All six
# checks are read-only — they probe disk + keystore state without
# attempting any recovery (remediation hints live in remediation.py per
# the existing pattern). Tests live under
# tests/doctor/test_encstore_signals.py and exercise each check with
# synthetic failure injection via tempfile.mkdtemp DAECORE_HOME.


def _encrypted_store_presence(config=None) -> tuple[str, str | None]:
    """``('present'|'absent'|'error', detail)`` for a ``store.enc`` under the
    home — pure path probing.

    Resolving the keystore chain on a home with no encrypted store would
    CREATE and seal a master key as a side effect (first-use provisioning);
    a health check must never mint key material, so keystore-probing checks
    gate on this before touching the chain. A probe ``error`` is not
    absence — a permissions failure on a real store needs the operator, so
    the caller skips naming it instead of reading the home as zero-state.

    Scans :func:`daecore.paths.effective_home` rather than bare :func:`home`
    so a store routed via ``config.memory_root`` (``DAECORE_MEMORY_HOME``) is
    not missed just because it lives outside the plain ``DAECORE_HOME`` root.
    """
    try:
        from daecore.paths import effective_home, memory_store_dirs
        found = any(
            (d / 'store.enc').exists()
            for d in memory_store_dirs(effective_home(config))
        )
    except OSError as exc:
        return ('error', f'{type(exc).__name__}: {exc}')
    return ('present', None) if found else ('absent', None)


@dataclass(frozen=True, slots=True)
class _KeystoreSnapshot:
    presence: str
    presence_error: str | None
    tpm_opted_in: bool
    allow_weak: bool
    backend: str | None = None
    key_available: bool = False
    warning: str | None = None
    resolve_error: BaseException | None = None


def _capture_keystore_snapshot(config) -> _KeystoreSnapshot:
    """Resolve store presence and probe the key backend once, without minting."""
    presence, presence_error = _encrypted_store_presence(config)
    tpm_opted_in = (home() / '.tpm_opted_in').exists()
    allow_weak = os.environ.get(
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '',
    ).strip().lower() in {'1', 'true', 'yes', 'on'}
    try:
        from daecore.security import sqlcipher_keystore as keystore

        verdict = keystore.resolve_key(
            config=None, encryption_required=False, create=False,
        )
    except Exception as exc:  # noqa: BLE001 — captured for all three arms
        return _KeystoreSnapshot(
            presence=presence,
            presence_error=presence_error,
            tpm_opted_in=tpm_opted_in,
            allow_weak=allow_weak,
            resolve_error=exc,
        )
    return _KeystoreSnapshot(
        presence=presence,
        presence_error=presence_error,
        tpm_opted_in=tpm_opted_in,
        allow_weak=allow_weak,
        backend=verdict.backend.value,
        key_available=verdict.key is not None,
        warning=verdict.warning,
    )


def _presence_skip(name: str, snapshot: _KeystoreSnapshot) -> DoctorFinding | None:
    if snapshot.presence == 'error':
        return DoctorFinding(
            name, 'SKIP',
            f'store presence could not be determined ({snapshot.presence_error}); '
            'see the memory-store finding',
        )
    if snapshot.presence == 'absent':
        return DoctorFinding(
            name, 'SKIP',
            'no encrypted store yet — the keystore chain is exercised when one exists',
        )
    return None


def _keychain_unreachable_finding(snapshot: _KeystoreSnapshot) -> DoctorFinding:
    """FAIL when the keystore chain cannot deliver a master key.

    Probes :func:`daecore.security.sqlcipher_keystore.resolve_key` with
    ``encryption_required=False`` and ``create=False`` so the chain returns
    its verdict instead of raising :class:`KeystoreUnavailableError` on the
    MACHINE_DERIVED branch (that branch is surfaced separately by
    ``machine-derived-tier-refused``) and never seals/mints a fresh key just
    to answer this diagnostic. An ``UNAVAILABLE`` verdict means no backend in
    the chain returned a key — an existing encrypted home starts only its
    locked diagnostic plane and refuses every content-bearing tool.

    A store-less home still participates in the shared ``create=False`` probe
    so the machine-derived tier can be refused before the first store is
    created. This arm itself then skips because an unavailable key cannot lock
    data that does not exist. The optional ``config`` threads through to the
    presence probe so a store routed via ``config.memory_root`` is not read as
    absent.
    """
    if skipped := _presence_skip('keychain-unreachable-at-startup', snapshot):
        return skipped
    if snapshot.resolve_error is not None:
        exc = snapshot.resolve_error
        # FAIL, not WARN: an unreachable keystore chain means the daemon
        # cannot decrypt content — every content-bearing tool refuses. A
        # doctor run (and install's terminating doctor gate) must exit
        # non-zero on a locked store, not report it as an advisory.
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'FAIL',
            f'keystore probe raised {type(exc).__name__}: {exc}. '
            f'Daemon content access would remain locked. Install or repair '
            f'the OS keychain / TPM backend, then restart the daemon.',
            payload=EncStoreFailure(
                failure_mode='keychain_unreachable_at_startup',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    if snapshot.backend == 'unavailable' or not snapshot.key_available:
        warning = snapshot.warning or 'no backend in the chain returned a key'
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'FAIL',
            f'keystore verdict: UNAVAILABLE ({warning}). Daemon content '
            f'access would remain locked. Install or repair the OS keychain '
            f'/ TPM backend, then restart the daemon.',
            payload=EncStoreFailure(
                failure_mode='keychain_unreachable_at_startup',
                detail=str(warning),
            ),
        )
    return DoctorFinding(
        'keychain-unreachable-at-startup', 'OK',
        f'keystore backend reachable ({snapshot.backend})',
    )


def _check_page_checksum_mismatch() -> DoctorFinding:
    """BREACH-level FAIL when any ``store.enc`` reports cipher integrity errors.

    Enumerates ``<home>/projects/*/store.enc`` and opens each via
    :func:`daecore.storage.encrypted.open_encrypted_db`, then runs
    ``PRAGMA cipher_integrity_check``. Any non-"ok" result is the breach
    signal F-encstore-sqlcipher-page-checksum-mismatch.

    The check requires the keystore to deliver a master key; without it
    the store cannot be opened. In that branch the check returns SKIP so
    the keystore-unreachable check is the operator's primary alert.
    """
    projects_dir = home() / 'projects'
    if not projects_dir.exists():
        return DoctorFinding('page-checksum-mismatch', 'OK', 'no projects directory yet')
    enc_stores = sorted(
        p / 'store.enc'
        for p in projects_dir.iterdir()
        if p.is_dir() and (p / 'store.enc').exists()
    )
    if not enc_stores:
        return DoctorFinding('page-checksum-mismatch', 'OK', 'no encrypted stores yet')
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.keys import derive_project_key
        from daecore.storage.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
            verify_page_integrity,
        )
    except ImportError as exc:
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            f'encrypted-store dependency unavailable: {exc}',
        )
    try:
        # create=False: a read-only health check must never MINT key material.
        # Under the default create=True, a store whose sealed key file went
        # missing (while store.enc survives) would seal a FRESH master here,
        # derive a mismatched project key, fail the open, and misclassify it as
        # a page-checksum BREACH — writing the breach sentinel and refusing the
        # project from a diagnostic. Get-only resolution returns the existing
        # key or None (→ SKIP below), never a new one.
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False, create=False,
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            f'cannot resolve master key for integrity probe: {exc}',
        )
    if verdict.key is None:
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            'master key unavailable — see the keystore finding',
        )
    # If the keystore degraded to MACHINE_DERIVED or UNAVAILABLE, the
    # derived per-project key will not match the key that encrypted the
    # store and ``open_encrypted_db`` will raise. That is a transient
    # keystore signal (for example, Touch ID lockout), not a page-checksum
    # breach. Skip rather than fire a quarantine-worthy FAIL.
    if (
        verdict.backend is _keystore.KeystoreBackend.MACHINE_DERIVED
        or verdict.backend is _keystore.KeystoreBackend.UNAVAILABLE
    ):
        return DoctorFinding(
            'page-checksum-mismatch', 'SKIP',
            'page-checksum probe skipped: keystore returned weaker tier '
            'than required to derive project key',
            payload=EncStoreFailure(
                failure_mode='page_checksum_probe_skipped_keystore_weak',
                detail=f'keystore backend tier: {verdict.backend.value}',
            ),
        )
    master_key = verdict.key

    # Substrings that mark a genuine cryptographic-integrity breach.
    # Anything outside this set on the open path is treated as transient
    # (file locked, file moved, generic sqlite hiccup).
    _BREACH_MARKERS = (
        'hmac',
        'cipher_integrity_check',
        'file is not a database',
        'decryption failed',
        'key verification failed',
    )

    def _classify_exception(exc: BaseException) -> str:
        """Return 'breach' or 'transient' based on exception message text."""
        msg = str(exc).lower()
        for marker in _BREACH_MARKERS:
            if marker in msg:
                return 'breach'
        return 'transient'

    # Route every detected breach through BreachWatcher so the doctor
    # path and the daemon reconciler path agree on a single sentinel
    # writer. Without that routing, an operator running ``daecore
    # doctor`` could see BREACH-level FAIL on page-checksum-mismatch
    # while the recall gate continues to serve the tampered project —
    # the gate reads the sentinel that the doctor never wrote.
    from daecore.archon.breach import BreachWatcher
    watcher = BreachWatcher(home())

    def _persist_page_checksum_breach(store_path: Path) -> None:
        watcher.check_page_checksum(
            None,
            verifier=lambda _conn: False,
            affected_path=str(store_path),
        )

    breach: list[str] = []
    transient: list[str] = []
    for store_path in enc_stores:
        project_id = store_path.parent.name
        # Open + integrity-check distinguishes two open-failure modes:
        #   * breach: cipher-integrity / wrong-key markers in exception text
        #   * transient: file locked / generic sqlite error / unknown
        try:
            project_key = derive_project_key(master_key, project_id)
            conn = open_encrypted_db(
                store_path,
                project_key,
                mode='recovery-ro',
            )
        except EncryptedDbUnavailable as exc:
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (open failed: {type(exc).__name__})',
            )
            continue
        except (ValueError, TypeError) as exc:
            # ValueError/TypeError on the key derivation/format path is
            # a runtime contract bug, not a stored-data breach; classify
            # as transient so a healthy store is not quarantined.
            transient.append(
                f'{project_id} (key shape error: {type(exc).__name__})',
            )
            continue
        except Exception as exc:  # noqa: BLE001 — driver-class is unstable
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (open raised {type(exc).__name__})',
            )
            continue
        try:
            ok = verify_page_integrity(conn)
            if not ok:
                _persist_page_checksum_breach(store_path)
                breach.append(project_id)
        except EncryptedDbUnavailable as exc:
            # The probe itself raised; only count it as breach when the
            # message text matches a real integrity marker — driver-level
            # transient failures should not fire BREACH.
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (integrity probe raised: {exc})',
            )
        except Exception as exc:  # noqa: BLE001 — driver-class is unstable
            kind = _classify_exception(exc)
            if kind == 'breach':
                _persist_page_checksum_breach(store_path)
            (breach if kind == 'breach' else transient).append(
                f'{project_id} (integrity probe raised {type(exc).__name__}: {exc})',
            )
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
    if breach:
        affected_ids = tuple(entry.split(' (', 1)[0] for entry in breach)
        return DoctorFinding(
            'page-checksum-mismatch', 'FAIL',
            f'BREACH: {len(breach)} encrypted store(s) failed page-integrity '
            f'check: {", ".join(breach[:10])}. Stop using the affected '
            'project(s) and restore a known-good backup with '
            '`daecore store restore <backup-dir>` or `daecore store import archive '
            '<archive>`.',
            payload=EncStoreFailure(
                failure_mode='page_checksum_mismatch',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=f'{len(breach)} encrypted store(s) failed page-integrity check',
            ),
        )
    if transient:
        affected_ids = tuple(entry.split(' (', 1)[0] for entry in transient)
        return DoctorFinding(
            'page-checksum-mismatch', 'WARN',
            f'{len(transient)} encrypted store(s) could not be probed '
            f'(transient): {", ".join(transient[:10])}. Re-run doctor once '
            f'the keystore or file lock clears; this is NOT a breach signal.',
            payload=EncStoreFailure(
                failure_mode='page_checksum_probe_failed_transient',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=f'{len(transient)} encrypted store(s) failed transient probe',
            ),
        )
    return DoctorFinding(
        'page-checksum-mismatch', 'OK',
        f'{len(enc_stores)} encrypted store(s) passed page-integrity check',
    )


def _tpm_unavailable_finding(snapshot: _KeystoreSnapshot) -> DoctorFinding:
    """WARN if the operator opted into TPM but the chain no longer resolves it.

    Detection: ``<home>/.tpm_opted_in`` marker exists AND the current
    ``resolve_key`` verdict's backend is not TPM. This catches hardware
    rotation, TPM clearing, and TPM-SDK regressions —
    F-encstore-tpm-unavailable-after-opt-in.

    Never mint key material during a diagnostic: the shared snapshot always
    calls the chain with ``create=False``. A store-less home still needs the
    tier verdict because the same chain governs creation of its first store.
    """
    if not snapshot.tpm_opted_in:
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'SKIP', 'TPM was not opted in',
        )
    if skipped := _presence_skip('tpm-unavailable-after-opt-in', snapshot):
        return skipped
    if snapshot.resolve_error is not None:
        exc = snapshot.resolve_error
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'WARN',
            f'TPM opt-in marker present but keystore probe raised '
            f'{type(exc).__name__}: {exc}. Recover via the key-escrow '
            f'recovery flow.',
            payload=EncStoreFailure(
                failure_mode='tpm_unavailable_after_opt_in',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    if snapshot.backend == 'tpm':
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'OK',
            'TPM backend still resolving',
        )
    return DoctorFinding(
        'tpm-unavailable-after-opt-in', 'WARN',
        f'TPM opt-in marker present but current backend is '
        f'{snapshot.backend}. Hardware change or TPM clear likely. '
        f'Recover via the key-escrow recovery flow.',
        payload=EncStoreFailure(
            failure_mode='tpm_unavailable_after_opt_in',
            detail=f'current backend tier: {snapshot.backend}',
        ),
    )


def _machine_derived_tier_finding(snapshot: _KeystoreSnapshot) -> DoctorFinding:
    """ERROR when only machine-derived is available without an override.

    A MACHINE_DERIVED verdict while ``DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK`` is
    unset is the exact
    branch that ``sqlcipher_keystore.resolve_key`` refuses by raising
    :class:`KeystoreUnavailableError` (F-encstore-machine-derived-tier-
    refused). Surface as FAIL because the daemon will not start. The optional
    ``config`` threads through to the presence probe so a store routed via
    ``config.memory_root`` is not read as absent.
    """
    if snapshot.allow_weak:
        return DoctorFinding(
            'machine-derived-tier-refused', 'OK',
            'machine-derived tier explicitly allowed via _ALLOW_WEAK override',
        )
    if snapshot.backend == 'machine_derived':
        return DoctorFinding(
            'machine-derived-tier-refused', 'FAIL',
            'only the machine-derived fallback key is available. Daemon '
            'refuses to start the content plane. '
            'Install/configure a TPM or OS keychain backend, or set '
            'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1 for local dev only.',
            payload=EncStoreFailure(
                failure_mode='machine_derived_tier_refused',
                detail='current backend tier: MACHINE_DERIVED',
            ),
        )
    if skipped := _presence_skip('machine-derived-tier-refused', snapshot):
        return skipped
    if snapshot.resolve_error is not None:
        exc = snapshot.resolve_error
        return DoctorFinding(
            'machine-derived-tier-refused', 'WARN',
            f'keystore probe raised {type(exc).__name__}: {exc}',
            payload=EncStoreFailure(
                failure_mode='machine_derived_tier_refused',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    return DoctorFinding(
        'machine-derived-tier-refused', 'OK',
        f'strong keystore backend resolving ({snapshot.backend})',
    )


def _content_bearing_state(path: Path) -> str:
    """``'yes'`` when ``path`` exists and is non-empty, ``'no'`` when absent or
    empty, ``'unknown'`` when the filesystem refused the probe (a stat failure
    is not evidence of absence)."""
    try:
        if not path.exists():
            return 'no'
        return 'yes' if path.stat().st_size > 0 else 'no'
    except OSError:
        return 'unknown'


def _serving_index_memory_probe(config) -> tuple[str, str | None]:
    """Tri-state probe: is the serving index encrypted and readable?

    Returns ``('exposed', path)`` for any plaintext serving database,
    ``('clean', None)`` for an absent index or a keyed ciphertext open, and
    ``('unknown', reason)`` when the format/key cannot be proved. Once ECS is
    active the whole derived index is inside the at-rest boundary; a
    corpus-only plaintext index is not a permitted special case.

    Opens read-only via :func:`daecore.storage.open_db_readonly`, which adds
    ``immutable=1`` and refuses an index with uncheckpointed WAL data on top of
    plain ``mode=ro``. A bare ``mode=ro`` connection is not enough: on a
    WAL-mode database it can still create ``-wal``/``-shm`` sidecars beside the
    atomically-published, supposedly-immutable serving-index generation.
    ``open_db_readonly`` closes that gap, so this probe never mutates the
    index; its deliberate uncheckpointed-WAL refusal surfaces as ``'unknown'``
    (the caller warns) rather than a doctor crash or a silent pass.
    """
    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return 'clean', None
    try:
        from daecore.storage.index_generations import resolve_index_path
        resolved = resolve_index_path(Path(index_path))
    except Exception:  # noqa: BLE001 -- generation resolution is best-effort
        resolved = Path(index_path)
    bearing = _content_bearing_state(resolved)
    if bearing == 'no':
        return 'clean', None
    if bearing == 'unknown':
        return 'unknown', f'serving index unreadable: {resolved}'
    from daecore.storage.index_key import is_plaintext_sqlite

    if is_plaintext_sqlite(resolved):
        return 'exposed', str(resolved)
    try:
        from daecore.storage import open_db_readonly
        conn = open_db_readonly(resolved)
    except Exception as exc:  # noqa: BLE001 -- includes the deliberate
        # uncheckpointed-WAL refusal; an unreadable/unsafe-to-open index is
        # "cannot verify", never a doctor crash and never a silent pass.
        return 'unknown', f'serving index could not be opened: {resolved} ({type(exc).__name__})'
    conn.close()
    return 'clean', None


def _plaintext_wal_residues(config) -> list[Path]:
    """The plaintext application-WAL artifacts that can carry record bodies.

    The append-only WAL (``.jsonl``) and the dead-letter queue hold full record
    payloads in plaintext; the tombstone holds only record IDs and is excluded
    from the body-exposure set.

    This is migration inventory, not a compatibility path. It recognizes only
    the two production roots and exact sidecar spelling emitted by the retired
    implementation.
    """
    from daecore.paths import effective_home
    root = effective_home(config)
    return [
        path
        for queue_root in (root, root / 'projects')
        for path in (
            queue_root / 'write_queue.wal.jsonl',
            queue_root / 'write_queue.wal.wal.deadletter',
        )
    ]


def _plaintext_auxiliary_residues(config) -> list[Path]:
    """Retired canonical-store files and recovery JSONL outside SQLCipher."""
    from daecore.paths import (
        effective_home,
        retired_plaintext_memory_residues,
    )

    root = effective_home(config)
    out = retired_plaintext_memory_residues(root)
    quarantine = root / 'quarantine'
    if quarantine.is_dir():
        for snapshot in quarantine.glob('pre-forget-*'):
            out.extend((snapshot / 'memory').glob('*.jsonl'))
    return out


def _plaintext_index_residues(config) -> list[Path]:
    """Non-serving plaintext index generations/backups and their sidecars.

    Sidecars are enumerated independently of their parent database via
    :func:`orphaned_plaintext_index_sidecars` -- a database deleted before its
    ``-wal``/``-shm`` (whether by a crash mid-purge or otherwise) must not
    read as clean just because the database itself is gone.
    """
    from daecore.storage.index_generations import resolve_index_path
    from daecore.storage.index_key import (
        orphaned_plaintext_index_sidecars,
        superseded_plaintext_index_artifacts,
    )

    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return []
    base = Path(getattr(config, '_doctor_index_base', index_path))
    try:
        active = resolve_index_path(base).resolve(strict=False)
    except Exception:  # noqa: BLE001 -- serving probe reports pointer failures
        active = base.resolve(strict=False)
    out: list[Path] = list(superseded_plaintext_index_artifacts(base, active=active))
    out.extend(orphaned_plaintext_index_sidecars(base, active=active))
    return out


def _served_index_schema_current(config) -> bool | None:
    """Whether the serving index matches this runtime; None means unknown."""
    try:
        from daecore import storage
        from daecore.storage.index_generations import resolve_index_path

        index_path = getattr(config, 'index_path', None)
        if index_path is None:
            return None
        conn = storage.open_db_readonly(
            str(resolve_index_path(Path(index_path))),
        )
        try:
            stored = storage.get_meta(conn, 'schema_version')
        finally:
            conn.close()
        if stored is None:
            return None
        return str(stored) == str(storage.SCHEMA_VERSION)
    except Exception:  # noqa: BLE001 -- advice probe; unknown is explicit below
        return None


def _check_projection_outbox_lag(config=None) -> DoctorFinding:
    """Surface durable projection work that is stale or repeatedly failing."""
    presence, detail = _encrypted_store_presence(config)
    if presence != 'present':
        reason = 'no encrypted store on disk' if presence == 'absent' else detail
        return DoctorFinding('projection-outbox-lag', 'SKIP', str(reason))
    try:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(config, create=False)
        reader = getattr(store.backend, 'pending_projection', None)
        pending = list(reader()) if callable(reader) else []
    except Exception as exc:  # noqa: BLE001 -- diagnostics must stay available
        return DoctorFinding(
            'projection-outbox-lag', 'WARN',
            f'projection outbox could not be inspected ({type(exc).__name__}: {exc})',
        )
    if not pending:
        return DoctorFinding(
            'projection-outbox-lag', 'OK', 'canonical projection outbox is empty',
        )
    from daecore.store.outbox import MAX_PROJECTION_ATTEMPTS, summarize_pending

    backlog = summarize_pending(pending)
    if (
        backlog.max_attempts >= MAX_PROJECTION_ATTEMPTS
        or backlog.oldest_seconds >= 300
    ):
        suffix = f'; last_error={backlog.last_error}' if backlog.last_error else ''
        schema_current = _served_index_schema_current(config)
        if schema_current is False:
            recovery = (
                'The serving index is older than this runtime. Run '
                '`daecore refresh --all` to rebuild it.'
            )
            if backlog.failed_at_cap:
                recovery += (
                    ' A rebuild does not reset a record that already used all '
                    'of its retries; after the rebuild, supersede or forget the '
                    'affected record to create fresh work.'
                )
        elif schema_current is None:
            recovery = (
                'Daecore could not verify the serving index version. Run '
                '`daecore refresh --all`, then run Doctor again.'
            )
            if backlog.failed_at_cap:
                recovery += (
                    ' If the record remains capped, resolve its error and '
                    'supersede or forget it; restarting alone does not reset '
                    'the saved retry count.'
                )
        elif backlog.failed_at_cap:
            recovery = (
                'The serving index is already current. Resolve the reported '
                'error, then supersede or forget the affected record to create '
                'fresh work; restarting alone does not reset the saved retry '
                'count.'
            )
        else:
            recovery = (
                'The serving index is current, and the background worker will '
                'retry automatically. If this remains, inspect the reported '
                'error and run `daecore restart` to restart the worker.'
            )
        return DoctorFinding(
            'projection-outbox-lag', 'ACTIVATION',
            f'{backlog.count} projection obligation(s) are not converging; '
            f'oldest={backlog.oldest_seconds:.0f}s '
            f'attempts={backlog.max_attempts}{suffix}. '
            f'{recovery}',
        )
    return DoctorFinding(
        'projection-outbox-lag', 'OK',
        f'{backlog.count} projection obligation(s) remain inside the normal '
        f'drain window (oldest={backlog.oldest_seconds:.0f}s, '
        f'attempts={backlog.max_attempts})',
    )


def _check_plaintext_at_rest(config=None) -> DoctorFinding:
    """Diagnose plaintext residue under the encrypted-only storage policy.

    Every durable copy of canonical/generated memory bodies and the derived
    serving index must be encrypted. This read-only check names retired
    canonical-store files, application-WAL residue, stamp ledgers, forget
    snapshots, and plaintext index artifacts without rendering their content.

    OK requires POSITIVE verification: every probe must affirmatively report
    no exposure. A probe that could not run (unreadable index, refused stat,
    failed WAL-path resolution) downgrades to WARN naming what could not be
    verified — an unverifiable artifact is never counted as clean.
    """
    presence, detail = _encrypted_store_presence(config)
    if presence == 'error':
        return DoctorFinding(
            'plaintext-at-rest', 'WARN',
            f'at-rest policy could not be evaluated because encrypted-store '
            f'presence is unknown ({detail})',
        )
    exposed: list[str] = []
    unverified: list[str] = []
    index_state, index_detail = _serving_index_memory_probe(config)
    if index_state == 'exposed':
        exposed.append(str(index_detail))
    elif index_state == 'unknown':
        unverified.append(str(index_detail))
    try:
        wal_candidates = [
            *_plaintext_wal_residues(config),
            *_plaintext_auxiliary_residues(config),
            *_plaintext_index_residues(config),
        ]
    except Exception as exc:  # noqa: BLE001 -- failed path resolution is
        # "cannot verify artifact locations", never a silent pass.
        wal_candidates = []
        unverified.append(f'plaintext artifact paths unresolved ({type(exc).__name__})')
    for p in wal_candidates:
        bearing = _content_bearing_state(p)
        if bearing == 'yes':
            exposed.append(str(p))
        elif bearing == 'unknown':
            unverified.append(f'unreadable: {p}')
    if exposed:
        return DoctorFinding(
            'plaintext-at-rest', 'ACTIVATION',
            'encrypted-only storage is active but plaintext durable artifacts '
            'remain: ' + ', '.join(exposed) + '. A plaintext serving '
            'index heals with `daecore refresh --all --cold` — new generations '
            'are always encrypted — followed by `daecore restart`. Retired '
            'plaintext residue files (application-WAL, stamp ledgers, forget '
            'snapshots) have no automated path: preserve them until the '
            'encrypted store provably serves their content (verify with reads, '
            'not exit codes), then remove them. (Paths only — record content '
            'is never rendered.)',
        )
    if unverified:
        return DoctorFinding(
            'plaintext-at-rest', 'WARN',
            'at-rest exposure could not be verified: ' + '; '.join(unverified) +
            '. An unverifiable artifact is not counted as clean — repair '
            'read access (or checkpoint the index) and re-run doctor.',
        )
    return DoctorFinding(
        'plaintext-at-rest', 'OK',
        'no plaintext memory-content or derived-index artifacts were found',
    )

def _check_keystore(config) -> DoctorFinding:
    """One verdict for key material: backend reachability, TPM opt-in, tier.

    Three probes share the same ``resolve_key`` surface and previously
    rendered three rows. The worst arm wins; the merged row re-uses the
    worst arm's message AND its structured payload, because
    ``_serialize_finding`` publishes that payload into ``doctor --json`` —
    dropping it would silently strip ``failure_mode`` from the machine
    surface while the human row still read correctly.
    """
    snapshot = _capture_keystore_snapshot(config)
    keychain = _keychain_unreachable_finding(snapshot)
    tpm = _tpm_unavailable_finding(snapshot)
    tier = _machine_derived_tier_finding(snapshot)
    arms = (keychain, tier, tpm)
    from daecore.doctor.checks._common import doctor_status_rank

    worst = max(arms, key=lambda f: doctor_status_rank(f.status))
    if worst.status in ('FAIL', 'ACTIVATION', 'WARN'):
        secondary = [
            finding.message
            for finding in arms
            if finding is not worst
            and finding.status in ('FAIL', 'ACTIVATION', 'WARN')
        ]
        payload = worst.payload
        if isinstance(payload, EncStoreFailure):
            related = tuple(
                finding.payload
                for finding in arms
                if finding is not worst
                and isinstance(finding.payload, EncStoreFailure)
            )
            if related:
                payload = replace(payload, related_failures=related)
        return DoctorFinding(
            'keystore', worst.status, worst.message,
            payload=payload,
            detail='; '.join(dict.fromkeys(secondary)) or worst.detail,
        )
    if worst.status == 'OK':
        healthy = next(f for f in arms if f.status == 'OK')
        # A SKIP arm could not read its evidence, so the OK is narrower than it
        # looks. Separately, that SKIP was a visible row naming what it could
        # not reach; folding it into a bare OK turned "two of three probes
        # answered" into a confident all-clear. Carried as a caveat, the same
        # way the index-generation row carries its unverifiable arms.
        caveats = [f.message for f in arms if f.status == 'SKIP']
        message = healthy.message
        if caveats:
            message += ' (' + '; '.join(caveats) + ')'
        return DoctorFinding('keystore', 'OK', message)
    return DoctorFinding('keystore', 'SKIP', keychain.message)
