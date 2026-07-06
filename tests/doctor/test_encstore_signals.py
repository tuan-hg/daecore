"""Doctor coverage for Encrypted Canonical Storage signals.

Each test exercises one of the F-encstore-* doctor checks added in
:mod:`daecore.doctor.checks`. Failure injection runs against a synthetic
``tempfile.mkdtemp(prefix='daecore-ecs-test-')`` DAECORE_HOME so the
operator's live ``~/.daecore`` is never touched.

Checks covered:

  - ``keychain-unreachable-at-startup`` — monkeypatch ``resolve_key`` to
    return an UNAVAILABLE verdict; WARN.
  - ``project-key-decrypt-fail`` — write random bytes to a synthetic
    ``project_key.enc`` file; WARN.
  - ``page-checksum-mismatch`` — open a real encrypted store with the
    SqlcipherBackend, then corrupt a single byte mid-file; FAIL (breach).
  - ``machine-derived-tier-refused`` — set ``DAECORE_ENCRYPT_AT_REST=1``
    and monkeypatch ``resolve_key`` to return MACHINE_DERIVED; FAIL.
  - ``migration-verify-fail`` — write a synthetic
    ``MIGRATION_TO_ENCRYPTED_FAILED`` event into the home events log;
    WARN.
  - The clean-store no-findings baseline asserts that none of the six
    ECS checks emit a WARN/FAIL when the home is healthy and the
    keystore returns a strong verdict.

The TPM-opt-in check rides on the same monkeypatch surface as the
keychain check and is exercised implicitly via the no-findings test
(marker absent → OK).

All check functions return a :class:`~daecore.doctor.signals.DoctorFinding`
dataclass; tests access ``.name``, ``.status``, ``.message`` attributes
(not tuple unpacking).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _make_record_dict(idx: int) -> dict:
    """Build a serialized MemoryRecord dict for SqlcipherBackend write_records."""
    from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
    created = datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    rec = MemoryRecord(
        id=f'mem_encsig_{idx:04d}',
        content=f'encstore signal fixture record {idx}',
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['trap'],
        confidence=0.80,
        scope='encstore-test',
        created_at=created,
        updated_at=created,
        observed_at=created,
        content_type='trap',
        epistemic_class='agent_authored',
        lifecycle_state='active',
        validation_status='unverified',
        action_vector='inform',
        memory_kind='semantic',
        zone='unanchored',
    )
    return rec.to_dict()


class _EncstoreSignalsBase(unittest.TestCase):
    """Shared fixture: tempfile.mkdtemp DAECORE_HOME + keystore monkeypatch.

    Cleanup restores prior DAECORE_HOME / DAECORE_ENCRYPT_AT_REST env so
    a failing test cannot leak state into the next one.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._prev_env: dict[str, str | None] = {
            'DAECORE_HOME': os.environ.get('DAECORE_HOME'),
            'DAECORE_ENCRYPT_AT_REST': os.environ.get('DAECORE_ENCRYPT_AT_REST'),
            'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': os.environ.get(
                'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK',
            ),
        }
        os.environ['DAECORE_HOME'] = str(self._home)
        # Clean out env that would skew the machine-derived check.
        os.environ.pop('DAECORE_ENCRYPT_AT_REST', None)
        os.environ.pop('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', None)

        from daecore.security import sqlcipher_keystore as _keystore
        self._keystore = _keystore
        self._orig_resolve = _keystore.resolve_key

        # Default: monkeypatch to a healthy TPM verdict so each test
        # decides whether to override it. Keeps the no-findings baseline
        # independent of host keychain state.
        self._sentinel_master = b'\xaa' * 32
        self._healthy_verdict = _keystore.KeystoreVerdict(
            backend=_keystore.KeystoreBackend.TPM,
            key=self._sentinel_master,
        )

        def fake_resolve(**kwargs):
            return self._healthy_verdict

        _keystore.resolve_key = fake_resolve

        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        self._keystore.resolve_key = self._orig_resolve
        for k, v in self._prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self._home, ignore_errors=True)

    def _set_verdict(self, verdict) -> None:
        def fake(**kwargs):
            return verdict
        self._keystore.resolve_key = fake


class KeychainUnreachableTests(_EncstoreSignalsBase):
    def test_keychain_unreachable_check_fires(self) -> None:
        """UNAVAILABLE verdict from resolve_key → WARN signal."""
        self._set_verdict(self._keystore.KeystoreVerdict(
            backend=self._keystore.KeystoreBackend.UNAVAILABLE,
            key=None,
            warning='no backend reachable on this host',
        ))
        from daecore.doctor.checks import (
            _check_keychain_unreachable_at_startup,
        )
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_keychain_unreachable_at_startup()
        self.assertEqual(finding.name, 'keychain-unreachable-at-startup')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('UNAVAILABLE', finding.message)
        self.assertIn('daecore doctor', finding.message)
        # Structured failure-mode signal, readable without regex-parsing the
        # English message.
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(finding.payload.failure_mode, 'keychain_unreachable_at_startup')


class ProjectKeyDecryptFailTests(_EncstoreSignalsBase):
    def test_project_key_decrypt_fail_check_fires(self) -> None:
        """Random-byte project_key.enc file → WARN with project_id listed."""
        project_id = 'proj-corrupt-key'
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        # Random bytes that explicitly do not start with the Fernet
        # header byte 0x80 → header probe fails.
        (project_dir / 'project_key.enc').write_bytes(b'\x00' * 64)

        from daecore.doctor.checks import _check_project_key_decrypt_fail
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_project_key_decrypt_fail()
        self.assertEqual(finding.name, 'project-key-decrypt-fail')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn(project_id, finding.message)
        # Structured payload names the affected project id directly.
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(finding.payload.failure_mode, 'project_key_decrypt_fail')
        self.assertEqual(finding.payload.project_id, project_id)
        self.assertEqual(finding.payload.affected_projects, (project_id,))


class PageChecksumMismatchTests(_EncstoreSignalsBase):
    def test_page_checksum_mismatch_check_fires(self) -> None:
        """Real encrypted store + mid-file byte flip → FAIL (breach)."""
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        project_id = 'proj-corrupt-pages'
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        project_key = derive_project_key(self._sentinel_master, project_id)

        # Build a real encrypted store with enough rows that the file
        # is large enough to corrupt mid-page.
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            from daecore.memory.schema import MemoryRecord
            records = {
                f'mem_corrupt_{i:04d}': MemoryRecord.from_dict(
                    _make_record_dict(i),
                )
                for i in range(32)
            }
            backend.write_records(records)
        finally:
            backend.close()

        # Flip a single byte well past the first page header so the
        # cipher_integrity_check picks up the corruption. SQLCipher 4.x
        # default page size is 4096 bytes; this lands in page 2.
        store_path = project_dir / 'store.enc'
        raw = bytearray(store_path.read_bytes())
        self.assertGreater(
            len(raw), 6000,
            'fixture should produce > 6KB encrypted store for mid-page corruption',
        )
        corruption_offset = 4500
        raw[corruption_offset] ^= 0xFF
        store_path.write_bytes(bytes(raw))

        from daecore.doctor.checks import _check_page_checksum_mismatch
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_page_checksum_mismatch()
        self.assertEqual(finding.name, 'page-checksum-mismatch')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('BREACH', finding.message)
        self.assertIn(project_id, finding.message)
        # BREACH-level payload: project_id is named so the reconciler can
        # quarantine the affected store without regex-parsing the message.
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(finding.payload.failure_mode, 'page_checksum_mismatch')
        self.assertIn(project_id, finding.payload.affected_projects)


class PageChecksumWeakKeystoreTests(_EncstoreSignalsBase):
    """Weaker-tier keystore must not trigger BREACH FAIL.

    Without this guard, a transient keystore degradation (Touch-ID
    lockout, TPM disabled) would route through ``MACHINE_DERIVED`` →
    different derived ``project_key`` → ``open_encrypted_db`` raises → the
    check previously reported BREACH on a healthy store. The fix returns
    SKIP with a ``page_checksum_probe_skipped_keystore_weak`` payload so
    automated remediation can tell the two cases apart.
    """

    def test_page_checksum_check_skips_on_machine_derived_keystore(self) -> None:
        """MACHINE_DERIVED verdict → SKIP, not BREACH FAIL.

        Build a healthy encrypted store under the strong-tier sentinel
        key, then flip the verdict to MACHINE_DERIVED and assert the
        check returns SKIP with the new payload.
        """
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.schema import MemoryRecord
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        project_id = 'proj-skip-on-weak-tier'
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        project_key = derive_project_key(self._sentinel_master, project_id)
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            records = {
                f'mem_skip_{i:04d}': MemoryRecord.from_dict(
                    _make_record_dict(i),
                )
                for i in range(4)
            }
            backend.write_records(records)
        finally:
            backend.close()

        # Flip the verdict to a weaker tier; the check must SKIP rather
        # than try (and fail) to open with a re-derived key.
        self._set_verdict(self._keystore.KeystoreVerdict(
            backend=self._keystore.KeystoreBackend.MACHINE_DERIVED,
            key=b'\xbb' * 32,
        ))

        from daecore.doctor.checks import _check_page_checksum_mismatch
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_page_checksum_mismatch()
        self.assertEqual(finding.name, 'page-checksum-mismatch')
        self.assertEqual(finding.status, 'SKIP')
        self.assertIn('keystore returned weaker tier', finding.message)
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(
            finding.payload.failure_mode,
            'page_checksum_probe_skipped_keystore_weak',
        )

    def test_page_checksum_check_distinguishes_transient_from_breach(self) -> None:
        """open_encrypted_db raising 'database is locked' → WARN transient, not FAIL BREACH.

        Production wraps ``sqlcipher3.OperationalError`` into
        :class:`EncryptedDbUnavailable`. The doctor classifies the
        wrapped exception by message text — file-lock-style messages are
        transient, hmac/cipher-integrity messages are breach.
        """
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.schema import MemoryRecord
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        project_id = 'proj-transient-lock'
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        project_key = derive_project_key(self._sentinel_master, project_id)
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            backend.write_records({
                f'mem_lock_{i:04d}': MemoryRecord.from_dict(_make_record_dict(i))
                for i in range(2)
            })
        finally:
            backend.close()

        # Monkeypatch open_encrypted_db at the import site used inside
        # the check. The check does a local import from
        # ``daecore.storage.encrypted``, so patch the module attr.
        from daecore.storage import encrypted as _encrypted_mod

        def raise_locked(path, key):  # noqa: ARG001
            raise _encrypted_mod.EncryptedDbUnavailable(
                'cannot open encrypted database: database is locked',
            )

        orig_open = _encrypted_mod.open_encrypted_db
        _encrypted_mod.open_encrypted_db = raise_locked
        try:
            from daecore.doctor.checks import _check_page_checksum_mismatch
            from daecore.doctor.signals import EncStoreFailure
            finding = _check_page_checksum_mismatch()
        finally:
            _encrypted_mod.open_encrypted_db = orig_open
        self.assertEqual(finding.name, 'page-checksum-mismatch')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('transient', finding.message.lower())
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(
            finding.payload.failure_mode,
            'page_checksum_probe_failed_transient',
        )
        from daecore.archon.breach import BREACH_SENTINEL_FILENAME
        self.assertFalse(
            (self._home / BREACH_SENTINEL_FILENAME).exists(),
            'transient page-checksum probe failures must not trip the breach gate',
        )

    def test_page_checksum_probe_exception_does_not_write_breach_sentinel(self) -> None:
        """verify_page_integrity raising a lock-style error stays transient."""
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.schema import MemoryRecord
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        project_id = 'proj-transient-probe'
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        project_key = derive_project_key(self._sentinel_master, project_id)
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            backend.write_records({
                f'mem_probe_{i:04d}': MemoryRecord.from_dict(_make_record_dict(i))
                for i in range(2)
            })
        finally:
            backend.close()

        from daecore.storage import encrypted as _encrypted_mod

        def raise_locked(_conn):
            raise _encrypted_mod.EncryptedDbUnavailable(
                'cannot run page integrity probe: database is locked',
            )

        orig_verify = _encrypted_mod.verify_page_integrity
        _encrypted_mod.verify_page_integrity = raise_locked
        try:
            from daecore.doctor.checks import _check_page_checksum_mismatch
            finding = _check_page_checksum_mismatch()
        finally:
            _encrypted_mod.verify_page_integrity = orig_verify
        self.assertEqual(finding.name, 'page-checksum-mismatch')
        self.assertEqual(finding.status, 'WARN')
        from daecore.archon.breach import BREACH_SENTINEL_FILENAME
        self.assertFalse(
            (self._home / BREACH_SENTINEL_FILENAME).exists(),
            'transient page-checksum probe exceptions must not trip the breach gate',
        )


class SetupSchemaVersionECSTests(_EncstoreSignalsBase):
    """setup-schema-version must inspect encrypted stores.

    Without ECS-awareness the check would silently SKIP on encrypted-
    default installs (no ``records.jsonl``) and let schema drift on
    ``store.enc`` go undetected.
    """

    def _seed_ecs_store(self, project_id: str) -> Path:
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.schema import MemoryRecord
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        project_key = derive_project_key(self._sentinel_master, project_id)
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            backend.write_records({
                f'mem_schema_{i:04d}': MemoryRecord.from_dict(_make_record_dict(i))
                for i in range(2)
            })
        finally:
            backend.close()
        # Drop the ECS marker so the check routes through the ECS branch.
        from daecore.memory.store import ECS_MARKER_FILENAME
        (self._home / ECS_MARKER_FILENAME).touch()
        return project_dir / 'store.enc'

    def test_setup_schema_version_detects_ecs_drift(self) -> None:
        """A stale encrypted_schema_version → WARN with affected_projects.

        Synthesize a store, then UPDATE the daecore_meta row to a non-
        matching value to simulate a store written by a future runtime
        (or a legacy stamp from a past runtime).
        """
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.storage.encrypted import open_encrypted_db

        project_id = 'proj-schema-drift'
        store_path = self._seed_ecs_store(project_id)

        # Mutate the schema-version stamp directly.
        project_key = derive_project_key(self._sentinel_master, project_id)
        conn = open_encrypted_db(store_path, project_key)
        try:
            conn.execute(
                "UPDATE daecore_meta SET value=? WHERE key='encrypted_schema_version'",
                ('99',),
            )
            conn.commit()
        finally:
            conn.close()

        import types as _types
        config = _types.SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
        )

        from daecore.doctor.checks import _check_setup_schema_version
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_setup_schema_version(config)
        self.assertEqual(finding.name, 'setup-schema-version')
        self.assertEqual(finding.status, 'WARN')
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(
            finding.payload.failure_mode, 'ecs_schema_version_drift',
        )
        self.assertIn(project_id, finding.payload.affected_projects)

    def test_setup_schema_version_passes_on_matching_ecs_store(self) -> None:
        """Fresh store with the runtime-stamped version → OK."""
        self._seed_ecs_store('proj-schema-clean')

        import types as _types
        config = _types.SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
        )

        from daecore.doctor.checks import _check_setup_schema_version
        finding = _check_setup_schema_version(config)
        self.assertEqual(finding.name, 'setup-schema-version')
        self.assertEqual(finding.status, 'OK')
        self.assertIn('encrypted_schema_version', finding.message)


class ProjectKeyDecryptFailConfigTests(_EncstoreSignalsBase):
    """B2.4: ``_check_project_key_decrypt_fail`` honors ``config.memory_root``.

    Existing tests already exercise isolation via DAECORE_HOME. This
    regression test pins that when a caller passes a config object the
    check probes ``config.memory_root.parent`` rather than ``home()``.
    """

    def test_project_key_decrypt_fail_honors_config_memory_root(self) -> None:
        import tempfile
        import types as _types

        # Independent root proving the check did not look at
        # DAECORE_HOME — even when DAECORE_HOME points at a clean dir
        # the check must still report the synthetic corruption planted
        # under the config-provided root.
        other_home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-config-'))
        try:
            project_id = 'proj-config-rooted'
            project_dir = other_home / 'projects' / project_id
            project_dir.mkdir(parents=True, exist_ok=True)
            (project_dir / 'project_key.enc').write_bytes(b'\x00' * 64)

            config = _types.SimpleNamespace(memory_root=other_home / 'memory')

            from daecore.doctor.checks import _check_project_key_decrypt_fail
            from daecore.doctor.signals import EncStoreFailure
            finding = _check_project_key_decrypt_fail(config)
            self.assertEqual(finding.name, 'project-key-decrypt-fail')
            self.assertEqual(finding.status, 'WARN')
            self.assertIn(project_id, finding.message)
            self.assertIsInstance(finding.payload, EncStoreFailure)
            self.assertEqual(finding.payload.project_id, project_id)
        finally:
            shutil.rmtree(other_home, ignore_errors=True)


class MachineDerivedTierRefusedTests(_EncstoreSignalsBase):
    def test_machine_derived_tier_refused_check_fires(self) -> None:
        """ENCRYPT_AT_REST=1 + MACHINE_DERIVED verdict + no override → FAIL."""
        os.environ['DAECORE_ENCRYPT_AT_REST'] = '1'
        self._set_verdict(self._keystore.KeystoreVerdict(
            backend=self._keystore.KeystoreBackend.MACHINE_DERIVED,
            key=self._sentinel_master,
        ))
        from daecore.doctor.checks import _check_machine_derived_tier_refused
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_machine_derived_tier_refused()
        self.assertEqual(finding.name, 'machine-derived-tier-refused')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('machine-derived', finding.message)
        self.assertIn('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', finding.message)
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(finding.payload.failure_mode, 'machine_derived_tier_refused')


class MigrationVerifyFailTests(_EncstoreSignalsBase):
    def test_migration_verify_fail_check_fires(self) -> None:
        """New-shape event: typed event_type + metadata['project_id'] → WARN.

        Verifies doctor matches on event_type enum value and reads real
        project_id from metadata — not from path.parent.name
        (which would yield 'memory' for the plaintext fallback path).
        """
        from daecore.memory.schema import MemoryEventType
        # Land the failure event in the plaintext fallback surface.
        events_log = self._home / 'memory' / 'events.jsonl'
        events_log.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC) - timedelta(hours=4)
        # New-shape event: typed event_type + metadata['project_id'] stamped.
        record = {
            'record_id': '__migration_to_encrypted__',
            'event_type': MemoryEventType.MIGRATION_TO_ENCRYPTED_FAILED.value,
            'created_at': ts.isoformat().replace('+00:00', 'Z'),
            'reason': 'daecore migrate-to-encrypted',
            'metadata': {
                'project_id': 'proj-failed-migrate',
                'detail': 'row count mismatch: wrote 5 read 3',
            },
        }
        events_log.write_text(
            json.dumps(record) + '\n',
            encoding='utf-8',
        )

        from daecore.doctor.checks import _check_migration_verify_fail
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_migration_verify_fail()
        self.assertEqual(finding.name, 'migration-verify-fail')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('migrate-to-encrypted failure', finding.message)
        # Assert the real project_id appears in the message, not 'memory'.
        self.assertIn('proj-failed-migrate', finding.message)
        self.assertNotIn('memory@', finding.message)
        # Structured payload carries the affected project id directly.
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(finding.payload.failure_mode, 'migration_verify_fail')
        self.assertIn('proj-failed-migrate', finding.payload.affected_projects)

    def test_migration_verify_fail_backward_compat_legacy_event(self) -> None:
        """Legacy event with metadata['migration_kind'] still fires WARN.

        Backward-compat branch in _check_migration_verify_fail detects
        events written before the typed enum existed (pre R-3). The
        project_id falls back to path.parent.name for per-project event
        logs; for the plaintext fallback path it falls back to 'unknown'.
        This test pins that a legacy on-disk log does not go silent.
        """
        # Land the legacy event in a per-project events log (not the plaintext
        # fallback), so path.parent.name gives a meaningful project-like name.
        project_id = 'legacy-project'
        project_events_dir = self._home / 'projects' / project_id
        project_events_dir.mkdir(parents=True, exist_ok=True)
        events_log = project_events_dir / 'events.jsonl'
        ts = datetime.now(UTC) - timedelta(hours=2)
        # Legacy shape: event_type is the old 'used' sentinel; migration_kind
        # lives in metadata (legacy format).
        legacy_record = {
            'record_id': '__migration_to_encrypted__',
            'event_type': 'used',  # old legacy sentinel value
            'created_at': ts.isoformat().replace('+00:00', 'Z'),
            'reason': 'daecore migrate-to-encrypted',
            'metadata': {
                'migration_kind': 'migration_to_encrypted_failed',
                'detail': 'legacy test row count mismatch',
            },
        }
        events_log.write_text(
            json.dumps(legacy_record) + '\n',
            encoding='utf-8',
        )

        from daecore.doctor.checks import _check_migration_verify_fail
        finding = _check_migration_verify_fail()
        self.assertEqual(finding.name, 'migration-verify-fail')
        self.assertEqual(finding.status, 'WARN',
            'legacy migration_kind event must still produce WARN')
        self.assertIn('migrate-to-encrypted failure', finding.message)


class NoFindingsOnHealthyStoreTests(_EncstoreSignalsBase):
    """Clean encrypted store + healthy keystore → zero F-encstore-* findings."""

    def test_no_findings_on_healthy_store(self) -> None:
        # Build a real encrypted store under the synthetic home so the
        # page-checksum check has a healthy target to verify.
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.schema import MemoryRecord
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        project_id = 'proj-healthy'
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        project_key = derive_project_key(self._sentinel_master, project_id)
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            records = {
                f'mem_healthy_{i:04d}': MemoryRecord.from_dict(
                    _make_record_dict(i),
                )
                for i in range(4)
            }
            backend.write_records(records)
        finally:
            backend.close()

        from daecore.doctor.checks import (
            _check_keychain_unreachable_at_startup,
            _check_machine_derived_tier_refused,
            _check_migration_verify_fail,
            _check_page_checksum_mismatch,
            _check_project_key_decrypt_fail,
            _check_tpm_unavailable_after_opt_in,
        )

        checks = [
            _check_keychain_unreachable_at_startup(),
            _check_project_key_decrypt_fail(),
            _check_page_checksum_mismatch(),
            _check_tpm_unavailable_after_opt_in(),
            _check_machine_derived_tier_refused(),
            _check_migration_verify_fail(),
        ]
        offenders = [
            f for f in checks
            if f.status not in ('OK', 'SKIP')
        ]
        self.assertEqual(
            offenders, [],
            f'healthy store produced unexpected non-OK findings: {offenders}',
        )


class MemoryStoreStatsEncryptedBackendTests(_EncstoreSignalsBase):
    def test_memory_stats_counts_sqlcipher_backend_rows(self) -> None:
        """doctor memory-store stats must count SQLCipher rows, not JSONL stubs."""
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore

        config = types.SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
        )
        (self._home / ECS_MARKER_FILENAME).touch()

        store = MemoryStore(config)
        try:
            _remember_typed(store, 'doctor encrypted stats fixture', ['trap'])
        finally:
            store.backend.close()

        from daecore.doctor.checks import (
            _check_memory_store_from_stats,
            _memory_stats,
        )

        stats = _memory_stats(config)
        finding = _check_memory_store_from_stats(stats)

        self.assertEqual(finding.name, 'memory-store')
        self.assertEqual(finding.status, 'OK')
        self.assertEqual(stats['records'], 1)
        self.assertEqual(stats['active_records'], 1)
        self.assertGreaterEqual(stats['events'], 1)
        self.assertEqual(stats['states'], {'active': 1})
        self.assertEqual(stats['tiers'], {'long': 1})
        self.assertIn('1 records, 1 active', finding.message)


if __name__ == '__main__':  # pragma: no cover — direct-run convenience
    unittest.main()
