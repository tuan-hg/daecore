"""Encrypted Canonical Storage (ECS) failure-signal doctor checks."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.doctor.checks._common import (
    DoctorFinding,
    _parse_event_datetime,
    _store_presence,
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


def _check_keychain_unreachable_at_startup(config=None) -> DoctorFinding:
    """WARN when the keystore chain cannot deliver a master key.

    Probes :func:`daecore.security.sqlcipher_keystore.resolve_key` with
    ``encryption_required=False`` and ``create=False`` so the chain returns
    its verdict instead of raising :class:`KeystoreUnavailableError` on the
    MACHINE_DERIVED branch (that branch is surfaced separately by
    ``machine-derived-tier-refused``) and never seals/mints a fresh key just
    to answer this diagnostic. An ``UNAVAILABLE`` verdict means no backend in
    the chain returned a key — an existing encrypted home starts only its
    locked diagnostic plane and refuses every content-bearing tool.

    Skips (never probes) when no encrypted store exists yet: on first use
    the chain provisions and seals a master key, and doctor must diagnose,
    not provision — the verdict starts mattering once there is a store to
    open. The optional ``config`` threads through to the presence probe so a
    store routed via ``config.memory_root`` is not read as absent.
    """
    enc_presence, enc_err = _encrypted_store_presence(config)
    if enc_presence == 'error':
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'SKIP',
            f'store presence could not be determined ({enc_err}); '
            'see the memory-store finding',
        )
    if enc_presence == 'absent':
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'SKIP',
            'no encrypted store yet — the keystore chain is exercised when one exists',
        )
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False, create=False,
        )
    except Exception as exc:  # noqa: BLE001 — keystore probe never crashes doctor
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'WARN',
            f'keystore probe raised {type(exc).__name__}: {exc}. '
            f'Daemon content access would remain locked. Run '
            f'`daecore doctor` for keystore backend diagnosis.',
            payload=EncStoreFailure(
                failure_mode='keychain_unreachable_at_startup',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    if verdict.backend is _keystore.KeystoreBackend.UNAVAILABLE or verdict.key is None:
        warning = verdict.warning or 'no backend in the chain returned a key'
        return DoctorFinding(
            'keychain-unreachable-at-startup', 'WARN',
            f'keystore verdict: UNAVAILABLE ({warning}). Daemon content '
            f'access would remain locked. Run `daecore '
            f'doctor` for keystore backend diagnosis.',
            payload=EncStoreFailure(
                failure_mode='keychain_unreachable_at_startup',
                detail=str(warning),
            ),
        )
    return DoctorFinding(
        'keychain-unreachable-at-startup', 'OK',
        f'keystore backend reachable ({verdict.backend.value})',
    )


def _check_project_key_decrypt_fail(config=None) -> DoctorFinding:
    """WARN if any ``<home>/projects/*/project_key.enc`` cannot be decrypted.

    Check name ``project-key-decrypt-fail`` matches the catalog entry
    ``F-encstore-project-key-decrypt-fail``. The current
    implementation derives per-project keys via HKDF on the fly (no
    ``project_key.enc`` is persisted in the happy path), so this check is
    a no-op when none are present on disk. The check still has value when
    a future operator workflow opts to persist them, or when a test
    injects a synthetic corrupt file — operators are surfaced the
    affected project ids so they can scope investigation.

    Resolution: prefer ``config.memory_root.parent`` when a config is
    supplied (parity with ``_load_ecs_marker_and_resolve_key`` in
    ``memory/store.py``), else fall back to :func:`home`. The default
    ``config=None`` keeps the no-arg call from the existing test suite
    working unchanged.
    """
    home_root: Path | None = None
    if config is not None:
        memory_root = getattr(config, 'memory_root', None)
        if memory_root is not None:
            home_root = Path(memory_root).parent
    if home_root is None:
        home_root = home()
    projects_dir = home_root / 'projects'
    if not projects_dir.exists():
        return DoctorFinding('project-key-decrypt-fail', 'OK', 'no projects directory yet')
    failing: list[str] = []
    affected_ids: list[str] = []
    found = 0
    for project_dir in sorted(projects_dir.iterdir()):
        if not project_dir.is_dir():
            continue
        key_path = project_dir / 'project_key.enc'
        if not key_path.exists():
            continue
        found += 1
        try:
            blob = key_path.read_bytes()
        except OSError as exc:
            failing.append(f'{project_dir.name} (read error: {exc})')
            affected_ids.append(project_dir.name)
            continue
        if not blob or len(blob) < 32:
            failing.append(project_dir.name)
            affected_ids.append(project_dir.name)
            continue
        # Header-shape probe: a valid Fernet envelope always starts with
        # version byte 0x80 (per cryptography.fernet token format). The
        # actual master key is not available in the doctor context, so a
        # real decrypt is unavailable; a well-formed-header probe is
        # the operator-safe heuristic for "obviously-corrupt random bytes
        # were dropped here". A future doctor pass that has the master
        # key in RSS can escalate this to a real decrypt attempt.
        if not blob.startswith(b'\x80'):
            failing.append(project_dir.name)
            affected_ids.append(project_dir.name)
    if failing:
        return DoctorFinding(
            'project-key-decrypt-fail', 'WARN',
            f'{len(failing)} project_key.enc file(s) failed integrity probe: '
            f'{", ".join(failing[:10])}. Inspect the affected projects; key '
            f'corruption blocks per-project store access.',
            payload=EncStoreFailure(
                failure_mode='project_key_decrypt_fail',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=tuple(affected_ids),
                detail=f'{len(failing)} project_key.enc file(s) failed integrity probe',
            ),
        )
    if found == 0:
        return DoctorFinding('project-key-decrypt-fail', 'OK', 'no persisted project_key.enc files (deterministic derivation)')
    return DoctorFinding('project-key-decrypt-fail', 'OK', f'{found} project_key.enc file(s) probe OK')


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
            'master key unavailable — see keychain-unreachable-at-startup',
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
            '`daecore store restore <backup-dir>` or `daecore store import '
            '<archive>`. F-encstore-sqlcipher-page-checksum-mismatch.',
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


def _check_tpm_unavailable_after_opt_in() -> DoctorFinding:
    """WARN if the operator opted into TPM but the chain no longer resolves it.

    Detection: ``<home>/.tpm_opted_in`` marker exists AND the current
    ``resolve_key`` verdict's backend is not TPM. This catches hardware
    rotation, TPM clearing, and TPM-SDK regressions —
    F-encstore-tpm-unavailable-after-opt-in.

    Never mint key material during a diagnostic: only probe the tier when an
    encrypted store already exists (its key was sealed at creation, so a
    GET-ONLY resolve reads it without minting) — on Windows, resolving the
    chain with the default ``create=True`` would otherwise seal a fresh DPAPI
    key on a store-less home. A store-less home has nothing to protect yet,
    so SKIP; the sibling keystore checks gate on this same probe for the
    same reason.
    """
    marker = home() / '.tpm_opted_in'
    if not marker.exists():
        return DoctorFinding('tpm-unavailable-after-opt-in', 'OK', 'TPM not opted in')
    presence, presence_err = _encrypted_store_presence()
    if presence == 'error':
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'SKIP',
            f'store presence could not be determined ({presence_err}); '
            'see the memory-store finding',
        )
    if presence == 'absent':
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'SKIP',
            'no encrypted store yet — the keystore chain is exercised when one exists',
        )
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False, create=False,
        )
    except Exception as exc:  # noqa: BLE001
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
    if verdict.backend is _keystore.KeystoreBackend.TPM:
        return DoctorFinding(
            'tpm-unavailable-after-opt-in', 'OK',
            'TPM backend still resolving',
        )
    return DoctorFinding(
        'tpm-unavailable-after-opt-in', 'WARN',
        f'TPM opt-in marker present but current backend is '
        f'{verdict.backend.value}. Hardware change or TPM clear likely. '
        f'Recover via the key-escrow recovery flow.',
        payload=EncStoreFailure(
            failure_mode='tpm_unavailable_after_opt_in',
            detail=f'current backend tier: {verdict.backend.value}',
        ),
    )


def _check_machine_derived_tier_refused(config=None) -> DoctorFinding:
    """ERROR when encryption is on, only machine-derived is available, no override.

    ``DAECORE_ENCRYPT_AT_REST=1`` AND the verdict tier is MACHINE_DERIVED
    AND ``DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK`` is NOT set is the exact
    branch that ``sqlcipher_keystore.resolve_key`` refuses by raising
    :class:`KeystoreUnavailableError` (F-encstore-machine-derived-tier-
    refused). Surface as FAIL because the daemon will not start. The optional
    ``config`` threads through to the presence probe so a store routed via
    ``config.memory_root`` is not read as absent.
    """
    import os as _os
    env_truthy = {'1', 'true', 'yes', 'on'}
    encrypt_at_rest = _os.environ.get('DAECORE_ENCRYPT_AT_REST', '').strip().lower()
    if encrypt_at_rest not in env_truthy:
        return DoctorFinding(
            'machine-derived-tier-refused', 'OK',
            'encrypt-at-rest not enabled via env',
        )
    allow_weak = _os.environ.get(
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '',
    ).strip().lower() in env_truthy
    if allow_weak:
        return DoctorFinding(
            'machine-derived-tier-refused', 'OK',
            'machine-derived tier explicitly allowed via _ALLOW_WEAK override',
        )
    # Never mint key material during a diagnostic: only probe the tier when an
    # encrypted store already exists (its key was sealed at creation, so a
    # GET-ONLY resolve reads it without minting). A store-less home has nothing
    # to protect yet — the daemon seals on first encrypted write — so SKIP; the
    # sibling keystore checks gate on this same probe for the same reason.
    presence, _presence_detail = _encrypted_store_presence(config)
    if presence != 'present':
        return DoctorFinding(
            'machine-derived-tier-refused', 'SKIP',
            'no encrypted store on disk — key tier is sealed at first encrypted write',
        )
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        verdict = _keystore.resolve_key(
            config=None, encryption_required=False, create=False,
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorFinding(
            'machine-derived-tier-refused', 'WARN',
            f'keystore probe raised {type(exc).__name__}: {exc}',
            payload=EncStoreFailure(
                failure_mode='machine_derived_tier_refused',
                detail=f'keystore probe raised {type(exc).__name__}: {exc}',
            ),
        )
    if verdict.backend is _keystore.KeystoreBackend.MACHINE_DERIVED:
        return DoctorFinding(
            'machine-derived-tier-refused', 'FAIL',
            'DAECORE_ENCRYPT_AT_REST=1 but only the machine-derived '
            'fallback key is available. Daemon refuses to start. '
            'Install/configure a TPM or OS keychain backend, or set '
            'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1 for local dev only. '
            'F-encstore-machine-derived-tier-refused.',
            payload=EncStoreFailure(
                failure_mode='machine_derived_tier_refused',
                detail='current backend tier: MACHINE_DERIVED',
            ),
        )
    return DoctorFinding(
        'machine-derived-tier-refused', 'OK',
        f'strong keystore backend resolving ({verdict.backend.value})',
    )


def _check_migration_verify_fail() -> DoctorFinding:
    """WARN if any ``migration_to_encrypted_failed`` event landed in the last 7 days.

    The migrate verb writes a ``migration_kind`` metadata tag of
    ``migration_to_encrypted_failed`` into the project's events table on
    verification failure (per migrate_commands._emit_migration_event).
    During the migrate window the same event also lands in
    ``<home>/events.jsonl`` plaintext form (pre-encryption) so doctor can
    surface it without holding the master key. Scan both surfaces.

    Within the last 7 days → WARN; older events are dropped as stale
    history. F-encstore-migration-verify-fail.
    """
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=7)
    candidates: list[Path] = []
    root = home()
    # Scan plaintext event surfaces. The migration-to-doctor contract
    # (tests/cli/test_cli_migrate.py
    # ::test_migrate_verify_fail_writes_failed_event_to_plaintext) pins the
    # primary path as ``<home>/memory/events.jsonl`` (JsonlBackend default);
    # ``<home>/events.jsonl`` and ``<home>/daemon_events.jsonl`` are scanned
    # as defense-in-depth for hosts that have customised event-log locations.
    candidates.append(root / 'memory' / 'events.jsonl')
    candidates.append(root / 'events.jsonl')
    candidates.append(root / 'daemon_events.jsonl')
    projects_dir = root / 'projects'
    if projects_dir.exists():
        for project_dir in projects_dir.iterdir():
            if not project_dir.is_dir():
                continue
            candidates.append(project_dir / 'events.jsonl')
    failures: list[tuple[str, str]] = []  # (project_id, timestamp)
    for path in candidates:
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            metadata = row.get('metadata') if isinstance(row, dict) else None
            if not isinstance(metadata, dict):
                metadata = {}
            # Primary detection: match the typed enum value stamped by the
            # current _build_migration_event signature.
            event_type = row.get('event_type') if isinstance(row, dict) else None
            from daecore.memory.schema import MemoryEventType
            is_failure_event = (
                event_type == MemoryEventType.MIGRATION_TO_ENCRYPTED_FAILED.value
            )
            if not is_failure_event:
                # Backward-compat: older on-disk events written before the
                # typed enum existed carry metadata['migration_kind'] instead.
                # Keep this branch so a legacy events.jsonl does not go silent.
                # Can be removed in a future cleanup pass once all active homes
                # have been migrated or their logs rotated.
                mig_kind = metadata.get('migration_kind') or row.get('migration_kind')
                if mig_kind != 'migration_to_encrypted_failed':
                    continue
            ts = _parse_event_datetime(
                row.get('created_at') or row.get('timestamp'),
            )
            if ts is not None and ts < cutoff:
                continue
            # Primary source: metadata['project_id'] stamped by the new
            # _build_migration_event. Fall back to path.parent.name for
            # legacy events that predate the project_id stamp.
            project_id = metadata.get('project_id')
            if not project_id:
                # Backward-compat fallback — path.parent.name yields
                # the project directory name for per-project event logs, but
                # produces "memory" for the plaintext fallback path
                # <home>/memory/events.jsonl. The primary source above avoids
                # this bug for new events; the fallback is retained for
                # legacy on-disk logs only.
                project_id = (
                    path.parent.name
                    if path.parent != root
                    else (row.get('project_id') or 'unknown')
                )
            failures.append(
                (project_id, row.get('created_at') or row.get('timestamp') or '?'),
            )
    if failures:
        first = failures[:3]
        affected_ids = tuple(p for p, _t in failures)
        return DoctorFinding(
            'migration-verify-fail', 'WARN',
            f'{len(failures)} store-encryption migration failure(s) in the last 7 days: '
            f'{"; ".join(f"{p}@{t}" for p, t in first)}'
            f'{" (+more)" if len(failures) > 3 else ""}. Investigate the '
            f'failure log; F-encstore-migration-verify-fail.',
            payload=EncStoreFailure(
                failure_mode='migration_verify_fail',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=f'{len(failures)} failure(s) in the last 7 days; first timestamp {failures[0][1]}',
            ),
        )
    return DoctorFinding(
        'migration-verify-fail', 'OK',
        'no migration_to_encrypted_failed events in the last 7 days',
    )


def _check_content_rekey_pending(config) -> DoctorFinding:
    """Surface a store that predates the content-only memory id, loud.

    ``memory_id`` is content-ONLY (schema.py): a record's id is a hash of its
    normalized content alone. Every record written BEFORE that change was keyed
    under the legacy ``f'{scope or ""}\\n{content}'`` form, so its on-disk id
    differs from its content-only id -- even for scope=None. The remember path
    is an exact content-only-id lookup with NO legacy/dual-read fallback (the
    operator deliberately removed the write-path probe), so a later exact-repeat
    ``remember`` of the same content MISSES the stranded legacy record and
    INSERTS a second one instead of reinforcing. An operator ``daecore refresh``
    now drains this automatically as its pre-reproject step (debt-gated), so a
    normal refresh cadence self-heals it; ``daecore store rekey --apply`` remains
    the explicit manual path.

    This is a read-only diagnostic -- it never mutates the store. It REUSES the
    migration's own dry-run census (``content_rekey(apply=False)``) so the
    doctor signal matches EXACTLY what ``--apply`` would fix: that census keys
    off the on-disk dict key, returns before any write, and counts every record
    whose stored id differs from its content-only id (``records_rekeyed``) plus
    every multi-record content collision (``merge_groups``). ACTIVATION (loud,
    exit-1) because an unmigrated store silently duplicates on repeat writes and
    is a gated precondition for the deploy. A missing/unresolved store is SKIP
    (nothing to migrate); a read/open error is WARN, never a crash. After the
    operator runs the migration the census returns 0/0 and this reads OK,
    idempotently.
    """
    # Pure path probe BEFORE construction: MemoryStore lazily provisions a
    # missing store (and seals key material), so the exists() branch below
    # could never fire on its own — the constructor had already created what
    # it was about to call absent. Doctor must diagnose, not provision. A
    # probe error skips naming the failure (memory-store owns the FAIL).
    presence, presence_err = _store_presence(config)
    if presence == 'error':
        return DoctorFinding(
            'content-rekey-pending', 'SKIP',
            f'store presence could not be determined ({presence_err}); '
            'see the memory-store finding',
        )
    if presence == 'absent':
        return DoctorFinding(
            'content-rekey-pending', 'SKIP',
            'no memory store on disk -- nothing to content-rekey',
        )
    try:
        from daecore.memory import MemoryStore
        # create=False: a read-only census never provisions or re-keys. The
        # presence gate above already SKIPs an absent store; on a PRESENT store
        # whose key tier shifted, get-only resolution surfaces the existing key
        # or raises (caught below → SKIP), never mints a replacement.
        store = MemoryStore(config, create=False)
    except Exception as exc:  # noqa: BLE001 -- doctor should report, not crash.
        return DoctorFinding(
            'content-rekey-pending', 'SKIP',
            f'memory store unresolved ({type(exc).__name__}); nothing to migrate',
        )
    if not getattr(store, 'memory_dir', None) or not store.memory_dir.exists():
        return DoctorFinding(
            'content-rekey-pending', 'SKIP',
            'no memory store on disk -- nothing to content-rekey',
        )
    try:
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(store, apply=False)
    except Exception as exc:  # noqa: BLE001 -- read error -> WARN, never crash.
        return DoctorFinding(
            'content-rekey-pending', 'WARN',
            f'could not census the memory store for content-rekey '
            f'({type(exc).__name__}: {exc}); re-run after the store is readable',
        )
    pending = result['records_rekeyed'] or result['merge_groups']
    if pending:
        return DoctorFinding(
            'content-rekey-pending', 'ACTIVATION',
            f"memory store not content-rekeyed: {result['records_rekeyed']} record(s) "
            f"on a stale legacy id, {result['merge_groups']} content-collision group(s) "
            "-- exact repeats will DUPLICATE instead of reinforce. Run "
            "`daecore refresh --all` (drains it before the global reproject) or "
            "`daecore store rekey --apply`.",
        )
    return DoctorFinding(
        'content-rekey-pending', 'OK',
        'memory store ids are content-uniform',
    )


def _check_content_rekey_integrity(config) -> DoctorFinding:
    """Detect a store left mid-migration by a crashed content-rekey, loud.

    The pending census (``_check_content_rekey_pending``) keys solely off
    record-id-vs-content-id, so it CANNOT see a partial migration: a crash that
    rewrote the records onto content-only ids but died before the events/edges
    replace leaves every record uniform (census reads zero work, returns the
    early no-op) while the reference tables still point at vanished old ids. That
    stale census would green-light the deploy on a half-migrated store. This
    check is the necessary complement.

    The reliable partial-migration signal is the JSONL backend's leftover
    crash-recovery journal (``.content-rekey.journal``): it is written before the
    multi-file replaces and cleared only after all three complete, so its
    presence means a rekey was interrupted between replaces. A scan for dangling
    record-id FKs is deliberately NOT used: ``execute_due_forgets`` removes a
    record's row + edges but intentionally KEEPS its events (events.jsonl is an
    append-only audit trail), so an event ``record_id`` pointing at a forgotten
    record is a HEALTHY by-design state on every store that has ever forgotten --
    flagging it would fire a destructive "restore backup" alarm on a clean store.
    The encrypted SqlcipherBackend commits the rekey in one atomic transaction
    (a crash rolls back, no partial state, no journal), so it never trips this
    check -- correct.

    Read-only. ACTIVATION (loud, exit-1) when a recovery journal is present: the
    operator re-runs the migration, which replays the journal idempotently. A
    missing/unresolved store is SKIP; a read error is WARN, never a crash. A
    clean store reads OK.
    """
    # Same pre-construction probe as the pending census: never provision a
    # store while checking one; a probe error skips naming the failure.
    presence, presence_err = _store_presence(config)
    if presence == 'error':
        return DoctorFinding(
            'content-rekey-integrity', 'SKIP',
            f'store presence could not be determined ({presence_err}); '
            'see the memory-store finding',
        )
    if presence == 'absent':
        return DoctorFinding(
            'content-rekey-integrity', 'SKIP',
            'no memory store on disk -- nothing to check',
        )
    try:
        from daecore.memory import MemoryStore
        # create=False: read-only integrity check never provisions or re-keys
        # (see the pending census for the full rationale) — get-only resolution
        # surfaces the existing key or raises (caught below → SKIP).
        store = MemoryStore(config, create=False)
    except Exception as exc:  # noqa: BLE001 -- doctor should report, not crash.
        return DoctorFinding(
            'content-rekey-integrity', 'SKIP',
            f'memory store unresolved ({type(exc).__name__}); nothing to check',
        )
    if not getattr(store, 'memory_dir', None) or not store.memory_dir.exists():
        return DoctorFinding(
            'content-rekey-integrity', 'SKIP',
            'no memory store on disk -- nothing to check',
        )
    backend = store._backend
    try:
        journal_path = getattr(backend, 'rekey_journal_path', None)
        journal_present = journal_path is not None and journal_path.exists()
    except Exception as exc:  # noqa: BLE001 -- read error -> WARN, never crash.
        return DoctorFinding(
            'content-rekey-integrity', 'WARN',
            f'could not check the memory store for a recovery journal '
            f'({type(exc).__name__}: {exc}); re-run after the store is readable',
        )

    if journal_present:
        return DoctorFinding(
            'content-rekey-integrity', 'ACTIVATION',
            'a content-rekey crash-recovery journal is present '
            f'({journal_path.name}) -- a migration was interrupted mid-write. '
            'Re-run `daecore store rekey --apply` (it replays the '
            'recovery journal); restore the pre-apply backup only if the replay '
            'fails.',
        )
    return DoctorFinding(
        'content-rekey-integrity', 'OK',
        'no interrupted content-rekey (no recovery journal present)',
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
    from daecore.store.legacy import legacy_queue_artifacts

    root = effective_home(config)
    residues: list[Path] = []
    for artifact in legacy_queue_artifacts(root):
        residues.append(artifact.wal)
        residues.extend(artifact.deadletters)
    return residues


def _plaintext_auxiliary_residues(config) -> list[Path]:
    """Classifier ledgers and recovery JSONL left outside encrypted stores."""
    from daecore.paths import effective_home, memory_store_dirs

    root = effective_home(config)
    out = [directory / 'stamp_ledger.jsonl' for directory in memory_store_dirs(root)]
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
        return DoctorFinding(
            'projection-outbox-lag', 'ACTIVATION',
            f'{backlog.count} projection obligation(s) are not converging; '
            f'oldest={backlog.oldest_seconds:.0f}s '
            f'attempts={backlog.max_attempts}{suffix}. '
            'Run `daecore doctor`, then restart the daemon after repairing the '
            'reported index/key condition.',
        )
    return DoctorFinding(
        'projection-outbox-lag', 'OK',
        f'{backlog.count} projection obligation(s) remain inside the normal '
        f'drain window (oldest={backlog.oldest_seconds:.0f}s, '
        f'attempts={backlog.max_attempts})',
    )


def _at_rest_policy_enabled(config, store_presence: str) -> bool:
    """Whether memory-content at-rest closure applies, without resolving a key."""
    if store_presence == 'present':
        return True
    from daecore.memory.store import ECS_MARKER_FILENAME
    from daecore.paths import effective_home
    from daecore.security.sqlcipher_keystore import encryption_enabled
    from daecore.storage.index_key import index_activation_marker

    if (effective_home(config) / ECS_MARKER_FILENAME).exists():
        return True
    index_path = getattr(config, '_doctor_index_base', None)
    if index_path is None:
        index_path = getattr(config, 'index_path', None)
    if index_path is not None and index_activation_marker(index_path).exists():
        return True
    return encryption_enabled(config=config)


def _check_plaintext_at_rest(config=None) -> DoctorFinding:
    """Diagnose incomplete memory-content at-rest cutover.

    Once encryption is configured or an ECS/index activation marker exists,
    every durable copy of canonical/generated memory bodies and the derived
    serving index must be encrypted. This read-only check names plaintext
    pre-cutover index files, retired application-WAL residue, stamp ledgers,
    and forget snapshots without reading or rendering their content.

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
    try:
        enabled = _at_rest_policy_enabled(config, presence)
    except OSError as exc:
        return DoctorFinding(
            'plaintext-at-rest', 'WARN',
            f'at-rest activation markers could not be read '
            f'({type(exc).__name__}: {exc})',
        )
    if not enabled:
        return DoctorFinding(
            'plaintext-at-rest', 'SKIP',
            'memory-content at-rest encryption is not active for this home',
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
            'memory-content at-rest cutover is active but plaintext durable '
            'artifacts remain: ' + ', '.join(exposed) + '. Stop the daemon and '
            'run `daecore store encrypt-index` to preview the one-time cutover, '
            'then apply it with `--no-dry-run`. Preserve these files until the '
            'migration proves their canonical/encrypted replacements. (Paths only '
            '— record content is never rendered.)',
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
