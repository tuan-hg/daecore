"""Doctor coverage for Encrypted Canonical Storage signals.

Each test exercises one of the F-encstore-* doctor checks added in
:mod:`daecore.doctor.checks`. Failure injection runs against a synthetic
``tempfile.mkdtemp(prefix='daecore-ecs-test-')`` DAECORE_HOME so the
operator's live ``~/.daecore`` is never touched.

Checks covered:

  - ``keychain-unreachable-at-startup`` — monkeypatch ``resolve_key`` to
    return an UNAVAILABLE verdict; WARN.
  - ``page-checksum-mismatch`` — open a real encrypted store with the
    SqlcipherBackend, then corrupt a single byte mid-file; FAIL (breach).
  - ``machine-derived-tier-refused`` — monkeypatch ``resolve_key`` to return
    MACHINE_DERIVED without the weak-key override; FAIL.
  - ``migration-verify-fail`` — write a synthetic
    ``MIGRATION_TO_ENCRYPTED_FAILED`` event into the home events log;
    WARN.
  - The clean-store no-findings baseline asserts that none of the six
    ECS checks emit a WARN/FAIL when the home is healthy and the
    keystore returns a strong verdict.
  - ``keychain-unreachable-at-startup`` / ``tpm-unavailable-after-opt-in``
    — a store.enc present but no keystore artifact must probe with
    ``create=False`` and never mint/seal a fresh key as a side effect of
    the read-only diagnostic; a store-less home still gets the same read-only
    tier probe so MACHINE_DERIVED can be refused before first use.
  - ``_encrypted_store_presence`` must honor ``config.memory_root`` so a
    store routed via ``DAECORE_MEMORY_HOME`` outside ``DAECORE_HOME`` is
    still read as present.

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

def _remember_typed(store, content, content_types, **kw):
    """Write a record with exactly ``content_types`` as its facet set."""
    posteriors = {
        facet: (0.95 if facet in content_types else 0.02)
        for facet in _TEST_FACETS
    }
    return store.remember(
        content, content_types=list(content_types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _make_record_dict(idx: int) -> dict:
    """Build a serialized MemoryRecord dict for SqlcipherBackend write_records."""
    from daecore.memory.coordinates import Attention, Origin
    from daecore.memory.schema import MemoryRecord, MemoryTier
    created = datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    rec = MemoryRecord(
        id=f'mem_encsig_{idx:04d}',
        content=f'encstore signal fixture record {idx}',
        tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
        origin=Origin.AUTHORED,
        origin_subtype='test',
        content_types=['trap'],
        facet_posteriors={'trap': 0.80},
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        created_at=created,
        updated_at=created,
        observed_at=created,
        zone='unanchored',
    )
    return rec.to_dict()


def _make_mint_tracking_resolver(home: Path, calls: list, verdict):
    """Fake ``resolve_key`` that mints a sentinel keystore file whenever
    ``create`` is not explicitly ``False`` — models the real DPAPI first-call
    seal (``tpm_windows.resolve_key``: no sealed file yet -> generate + seal
    + write to disk) without touching the host's actual TPM/OS keychain, so
    the test stays deterministic and never mutates real OS credential
    storage. ``calls`` collects every kwargs dict the fake was invoked with,
    so a test can assert exactly what the caller passed.
    """
    def fake(**kwargs):
        calls.append(kwargs)
        if kwargs.get('create', True):
            keystore_dir = home / '.keystore'
            keystore_dir.mkdir(parents=True, exist_ok=True)
            (keystore_dir / 'tpm-windows.sealed').write_bytes(b'\x00' * 16)
        return verdict
    return fake


class _EncstoreSignalsBase(unittest.TestCase):
    """Shared fixture: tempfile.mkdtemp DAECORE_HOME + keystore monkeypatch.

    Cleanup restores prior DAECORE_HOME / weak-key-override state so a failing
    test cannot leak state into the next one.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._prev_env: dict[str, str | None] = {
            'DAECORE_HOME': os.environ.get('DAECORE_HOME'),
            'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': os.environ.get(
                'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK',
            ),
        }
        os.environ['DAECORE_HOME'] = str(self._home)
        # Clean out env that would skew the machine-derived check.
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
        """UNAVAILABLE verdict from resolve_key → FAIL signal.

        FAIL by contract: a locked keystore means every content-bearing tool
        refuses, so doctor (and install's terminating doctor gate) must exit
        non-zero rather than pass the run with an advisory.
        """
        # An encrypted store makes an unavailable key a locking failure. The
        # shared probe is always read-only, including before this store exists.
        store_dir = os.path.join(self._home, 'projects', 'default')
        os.makedirs(store_dir, exist_ok=True)
        with open(os.path.join(store_dir, 'store.enc'), 'wb') as fh:
            fh.write(b'')
        self._set_verdict(self._keystore.KeystoreVerdict(
            backend=self._keystore.KeystoreBackend.UNAVAILABLE,
            key=None,
            warning='no backend reachable on this host',
        ))
        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _keychain_unreachable_finding,
        )
        from daecore.doctor.signals import EncStoreFailure
        finding = _keychain_unreachable_finding(_capture_keystore_snapshot(None))
        self.assertEqual(finding.name, 'keychain-unreachable-at-startup')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('UNAVAILABLE', finding.message)
        # The message must name a real repair, not circularly advise running
        # doctor from inside doctor.
        self.assertIn('Install or repair the OS keychain', finding.message)
        self.assertNotIn('Run `daecore doctor`', finding.message)
        # Structured failure-mode signal, readable without regex-parsing the
        # English message.
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(finding.payload.failure_mode, 'keychain_unreachable_at_startup')

    def test_never_mints_when_store_present_but_keystore_absent(self) -> None:
        """store.enc present, no keystore artifact -> probe must pass
        create=False and must never seal/mint a fresh key as a side effect
        of a read-only diagnostic.

        Regression for the gap where the check called resolve_key with the
        default create=True. The fake mints into <home>/.keystore/ whenever
        `create` is not explicitly False, mirroring tpm_windows.resolve_key's
        real first-call seal path without touching any real OS keychain."""
        store_dir = self._home / 'projects' / 'default'
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / 'store.enc').write_bytes(b'')
        self.assertFalse((self._home / '.keystore').exists())

        calls: list[dict] = []
        self._keystore.resolve_key = _make_mint_tracking_resolver(
            self._home, calls,
            self._keystore.KeystoreVerdict(
                backend=self._keystore.KeystoreBackend.UNAVAILABLE, key=None,
                warning='synthetic: nothing provisioned yet',
            ),
        )

        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _keychain_unreachable_finding,
        )
        finding = _keychain_unreachable_finding(_capture_keystore_snapshot(None))

        self.assertTrue(calls, 'resolve_key must still be probed once a store exists')
        self.assertIs(
            calls[0].get('create'), False,
            'keychain-unreachable-at-startup must probe with create=False (get-only)',
        )
        self.assertFalse(
            (self._home / '.keystore').exists(),
            'a read-only diagnostic must never mint/seal key material as a side effect',
        )
        self.assertIn(finding.status, ('SKIP', 'FAIL'))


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

    def test_never_mints_when_store_present_but_keystore_absent(self) -> None:
        """store.enc present, no keystore artifact -> the default-path
        page-checksum probe must pass create=False and never seal/mint a fresh
        master as a side effect. Regression: under the default create=True, a
        store whose sealed file went missing would seal a WRONG key here, fail
        the open, and be MISCLASSIFIED as a page-checksum BREACH — writing the
        breach sentinel and refusing the project — all from a read-only health
        check. Sibling coverage to the keychain/tpm never-mints tests."""
        store_dir = self._home / 'projects' / 'default'
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / 'store.enc').write_bytes(b'')
        self.assertFalse((self._home / '.keystore').exists())

        calls: list[dict] = []
        self._keystore.resolve_key = _make_mint_tracking_resolver(
            self._home, calls,
            self._keystore.KeystoreVerdict(
                backend=self._keystore.KeystoreBackend.UNAVAILABLE, key=None,
                warning='synthetic: nothing provisioned yet',
            ),
        )

        from daecore.doctor.checks import _check_page_checksum_mismatch
        finding = _check_page_checksum_mismatch()

        self.assertTrue(calls, 'resolve_key must be probed once a store exists')
        self.assertIs(
            calls[0].get('create'), False,
            'page-checksum-mismatch must probe with create=False (get-only)',
        )
        self.assertFalse(
            (self._home / '.keystore').exists(),
            'a read-only diagnostic must never mint/seal key material',
        )
        self.assertEqual(finding.status, 'SKIP')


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
        modes: list[str] = []

        def raise_locked(path, key, *, mode='active'):  # noqa: ARG001
            modes.append(mode)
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
        self.assertEqual(modes, ['recovery-ro'])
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
    """store-schema must inspect encrypted stores.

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
            from daecore.operations.contract import Initiator
            from daecore.operations.registry import INTERNAL_OPERATION_TYPES
            from daecore.operations.runtime import operation_scope

            with operation_scope(
                INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                initiator=Initiator.INTERNAL,
            ):
                backend.write_records({
                    f'mem_schema_{i:04d}': MemoryRecord.from_dict(
                        _make_record_dict(i),
                    )
                    for i in range(2)
                })
        finally:
            backend.close()
        return project_dir / 'store.enc'

    def test_store_schema_detects_ecs_drift(self) -> None:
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

        from daecore.doctor.checks import _check_store_schema
        from daecore.doctor.signals import EncStoreFailure
        finding = _check_store_schema(config)
        self.assertEqual(finding.name, 'store-schema')
        self.assertEqual(finding.status, 'WARN')
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(
            finding.payload.failure_mode, 'ecs_schema_version_drift',
        )
        self.assertIn(project_id, finding.payload.affected_projects)

    def test_store_schema_passes_on_matching_ecs_store(self) -> None:
        """Fresh store with the runtime-stamped version → OK."""
        self._seed_ecs_store('proj-schema-clean')

        import types as _types
        config = _types.SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
        )

        from daecore.storage import encrypted as _encrypted_mod
        modes: list[str] = []
        original_open = _encrypted_mod.open_encrypted_db

        def tracking_open(path, key, *, mode='active'):
            modes.append(mode)
            return original_open(path, key, mode=mode)

        _encrypted_mod.open_encrypted_db = tracking_open
        try:
            from daecore.doctor.checks import _check_store_schema
            finding = _check_store_schema(config)
        finally:
            _encrypted_mod.open_encrypted_db = original_open
        self.assertEqual(finding.name, 'store-schema')
        self.assertEqual(finding.status, 'OK')
        self.assertIn('encrypted_schema_version', finding.message)
        self.assertEqual(modes, ['recovery-ro'])

    def test_store_schema_key_probe_is_get_only(self) -> None:
        """A diagnostic schema probe must never provision key material."""
        self._seed_ecs_store('proj-schema-get-only')
        calls: list[dict] = []
        self._keystore.resolve_key = _make_mint_tracking_resolver(
            self._home,
            calls,
            self._healthy_verdict,
        )

        import types as _types

        from daecore.doctor.checks import _check_store_schema

        finding = _check_store_schema(_types.SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
        ))

        self.assertEqual(finding.status, 'OK')
        self.assertTrue(calls)
        self.assertIs(calls[0].get('create'), False)

    def test_store_schema_reports_guard_refusal_without_crashing(self) -> None:
        self._seed_ecs_store('proj-schema-unsafe')

        import types as _types
        config = _types.SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
        )

        from daecore.storage import encrypted as _encrypted_mod
        from daecore.storage.fs_safety import StoreFsUnsafeError

        original_open = _encrypted_mod.open_encrypted_db

        def refuse(_path, _key, *, mode='active'):
            raise StoreFsUnsafeError(f'mode={mode}; rule=cloud-tag')

        _encrypted_mod.open_encrypted_db = refuse
        try:
            from daecore.doctor.checks import _check_store_schema
            finding = _check_store_schema(config)
        finally:
            _encrypted_mod.open_encrypted_db = original_open

        self.assertEqual(finding.name, 'store-schema')
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('StoreFsUnsafeError', finding.message)


class MachineDerivedTierRefusedTests(_EncstoreSignalsBase):
    def test_machine_derived_tier_refused_check_fires(self) -> None:
        """MACHINE_DERIVED verdict without the weak-key override → FAIL.

        This case seeds an encrypted store to also exercise the established
        store path; the store-less refusal is pinned separately below."""
        proj = self._home / 'projects' / 'default'
        proj.mkdir(parents=True, exist_ok=True)
        (proj / 'store.enc').touch()
        self._set_verdict(self._keystore.KeystoreVerdict(
            backend=self._keystore.KeystoreBackend.MACHINE_DERIVED,
            key=self._sentinel_master,
        ))
        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _machine_derived_tier_finding,
        )
        from daecore.doctor.signals import EncStoreFailure
        finding = _machine_derived_tier_finding(_capture_keystore_snapshot(None))
        self.assertEqual(finding.name, 'machine-derived-tier-refused')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('machine-derived', finding.message)
        self.assertIn('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', finding.message)
        self.assertIsInstance(finding.payload, EncStoreFailure)
        self.assertEqual(finding.payload.failure_mode, 'machine_derived_tier_refused')

    def test_check_answers_on_store_less_home_never_minting(self) -> None:
        """A store-less home skips after a read-only strong-tier probe."""
        # No store.enc seeded; a strong-tier verdict is already provisioned.
        self._set_verdict(self._keystore.KeystoreVerdict(
            backend=self._keystore.KeystoreBackend.TPM,
            key=self._sentinel_master,
        ))
        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _machine_derived_tier_finding,
        )
        finding = _machine_derived_tier_finding(_capture_keystore_snapshot(None))
        self.assertEqual(finding.status, 'SKIP')
        # And no key material was sealed under the home as a side effect.
        self.assertFalse((self._home / '.keystore').exists())

    def test_store_less_machine_derived_tier_still_fails_without_minting(self) -> None:
        """The weak-tier refusal applies before the first encrypted store exists."""
        calls: list[dict] = []
        self._keystore.resolve_key = _make_mint_tracking_resolver(
            self._home,
            calls,
            self._keystore.KeystoreVerdict(
                backend=self._keystore.KeystoreBackend.MACHINE_DERIVED,
                key=self._sentinel_master,
            ),
        )

        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _machine_derived_tier_finding,
        )

        finding = _machine_derived_tier_finding(_capture_keystore_snapshot(None))

        self.assertEqual(finding.status, 'FAIL')
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0].get('create'), False)
        self.assertFalse((self._home / '.keystore').exists())




class EncryptedStorePresenceHonorsConfigTests(_EncstoreSignalsBase):
    """``_encrypted_store_presence`` must honor ``config.memory_root``.

    Without this, a store routed via ``DAECORE_MEMORY_HOME`` (config.memory_root
    pointing outside DAECORE_HOME) is invisible to the presence probe, and the
    keychain/machine-derived checks wrongly SKIP a store that is actually there.
    """

    def test_presence_honors_memory_root_outside_daecore_home(self) -> None:
        import tempfile
        import types as _types

        # A store routed OUTSIDE the plain DAECORE_HOME via config.memory_root.
        # No DAECORE_MEMORY_HOME env is set here: the point is that an explicit
        # config.memory_root alone routes the probe, independent of the env.
        other_root = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-memroot-'))
        try:
            project_dir = other_root / 'projects' / 'proj-elsewhere'
            project_dir.mkdir(parents=True, exist_ok=True)
            (project_dir / 'store.enc').write_bytes(b'')

            config = _types.SimpleNamespace(memory_root=other_root / 'memory')

            from daecore.doctor.checks.encryption import _encrypted_store_presence
            # A home()-only probe (config=None, no env override) must NOT see the
            # store -- proves the fixture is genuinely elsewhere.
            self.assertEqual(_encrypted_store_presence()[0], 'absent')
            self.assertEqual(
                _encrypted_store_presence(config), ('present', None),
                'presence probe must honor config.memory_root instead of '
                'always reading home()',
            )
        finally:
            shutil.rmtree(other_root, ignore_errors=True)

    def test_keychain_check_does_not_skip_when_store_routed_elsewhere(self) -> None:
        """End-to-end: the caller must thread config through to the presence
        probe -- the exact regression the ARG_CONFIG registry flip fixes."""
        import tempfile
        import types as _types

        other_root = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-memroot-'))
        try:
            project_dir = other_root / 'projects' / 'proj-elsewhere'
            project_dir.mkdir(parents=True, exist_ok=True)
            (project_dir / 'store.enc').write_bytes(b'')
            config = _types.SimpleNamespace(memory_root=other_root / 'memory')

            from daecore.doctor.checks.encryption import (
                _capture_keystore_snapshot,
                _keychain_unreachable_finding,
            )
            finding = _keychain_unreachable_finding(
                _capture_keystore_snapshot(config),
            )
            self.assertNotEqual(
                finding.status, 'SKIP',
                'a store routed via config.memory_root must not read as '
                'absent just because DAECORE_HOME points elsewhere',
            )
        finally:
            shutil.rmtree(other_root, ignore_errors=True)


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

        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _check_page_checksum_mismatch,
            _keychain_unreachable_finding,
            _machine_derived_tier_finding,
            _tpm_unavailable_finding,
        )

        snapshot = _capture_keystore_snapshot(None)
        checks = [
            _keychain_unreachable_finding(snapshot),
            _check_page_checksum_mismatch(),
            _tpm_unavailable_finding(snapshot),
            _machine_derived_tier_finding(snapshot),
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
        from daecore.memory.store import MemoryStore

        config = types.SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
        )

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
        self.assertEqual(stats['attention'], {'candidate': 1})
        self.assertEqual(stats['tiers'], {'long': 1})
        self.assertIn('1 records, 1 active', finding.message)

    def test_active_count_excludes_retired_revisions(self) -> None:
        from types import SimpleNamespace

        from daecore.doctor.checks.memory_store import _populate_memory_stats

        current = SimpleNamespace(
            attention='established', tier='long', is_current=True,
        )
        retired = SimpleNamespace(
            attention='established', tier='long', is_current=False,
        )
        backend = SimpleNamespace(store_path=self._home / 'store.enc')
        store = SimpleNamespace(
            backend=backend,
            list_records=lambda **_kwargs: [current, retired],
            list_events=lambda: [],
            list_edges=lambda: [],
        )
        stats = {
            'status': 'OK', 'issues': [], 'files': {}, 'records': 0,
            'events': 0, 'edges': 0, 'attention': {}, 'tiers': {},
            'active_records': 0,
        }

        populated = _populate_memory_stats(store, stats)

        self.assertEqual(populated['records'], 2)
        self.assertEqual(populated['active_records'], 1)


class PlaintextWalResiduesDeadletterPathTests(unittest.TestCase):
    """The one-time inventory recognizes the one production sidecar name."""

    def test_residue_check_targets_the_real_write_queue_dlq_path(self) -> None:
        home = Path(tempfile.mkdtemp(prefix='daecore-dlq-test-'))
        self.addCleanup(shutil.rmtree, home, True)

        wal_path = home / 'write_queue.wal.jsonl'
        real_dlq_path = wal_path.with_suffix('.wal.deadletter')
        self.assertEqual(
            real_dlq_path.name, 'write_queue.wal.wal.deadletter',
            'fixture sanity check: pin the known with_suffix() behavior',
        )

        config = types.SimpleNamespace(memory_root=home / 'memory')
        from daecore.doctor.checks.encryption import _plaintext_wal_residues
        residues = _plaintext_wal_residues(config)

        self.assertIn(
            real_dlq_path, residues,
            '_plaintext_wal_residues must target the exact retired artifact',
        )

    def test_check_plaintext_at_rest_catches_a_real_deadletter_file(self) -> None:
        """End-to-end: a dead-letter file at WriteQueue's real path must
        surface as ACTIVATION -- the exact case the mismatched hardcoded
        filename used to miss silently."""
        home = Path(tempfile.mkdtemp(prefix='daecore-dlq-test2-'))
        self.addCleanup(shutil.rmtree, home, True)

        wal_path = home / 'write_queue.wal.jsonl'
        real_dlq_path = wal_path.with_suffix('.wal.deadletter')
        real_dlq_path.write_text(
            json.dumps({'record_id': 'r1', 'record': {'content': 'secret body'}}) + '\n',
            encoding='utf-8',
        )

        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc
        config = types.SimpleNamespace(memory_root=home / 'memory')
        with patch.object(enc, '_encrypted_store_presence', return_value=('present', None)), \
             patch.object(enc, '_serving_index_memory_probe', return_value=('clean', None)):
            finding = enc._check_plaintext_at_rest(config)

        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(real_dlq_path), finding.message)


class PlaintextAtRestTests(unittest.TestCase):
    """`_check_plaintext_at_rest`: ACTIVATION when plaintext index/WAL residue
    remains; WARN when a probe could not verify; never echoes record content.
    Encryption is unconditional, so store absence never skips the check."""

    def _check(self, *, present, index=None, index_probe=None, wal_residue=()):
        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc
        presence = ('present', None) if present else ('absent', None)
        if index_probe is None:
            index_probe = (
                ('exposed', str(index)) if index is not None else ('clean', None)
            )
        with patch.object(enc, '_encrypted_store_presence', return_value=presence), \
             patch.object(enc, '_serving_index_memory_probe', return_value=index_probe), \
             patch.object(enc, '_plaintext_wal_residues', return_value=list(wal_residue)), \
             patch.object(enc, '_plaintext_auxiliary_residues', return_value=[]), \
             patch.object(enc, '_plaintext_index_residues', return_value=[]):
            return enc._check_plaintext_at_rest(None)

    def test_absent_store_still_enforces_at_rest_policy(self):
        """Encryption is unconditional: no store on disk never skips the check."""
        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-absent-'))
        self.addCleanup(shutil.rmtree, home, True)
        wal = home / 'write_queue.wal.jsonl'
        wal.write_text(json.dumps({'content': 'body'}) + '\n', encoding='utf-8')
        finding = self._check(present=False, wal_residue=[wal])
        self.assertEqual(finding.name, 'plaintext-at-rest')
        self.assertEqual(finding.status, 'ACTIVATION')

    def test_index_encryption_enforced_before_first_store(self):
        import types as _types
        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc

        home = Path(tempfile.mkdtemp(prefix='daecore-at-rest-prestore-'))
        self.addCleanup(shutil.rmtree, home, True)
        config = _types.SimpleNamespace(
            memory_root=home / 'memory',
            index_path=home / 'index.db',
        )
        with patch.object(enc, '_encrypted_store_presence', return_value=('absent', None)), \
             patch.object(enc, '_serving_index_memory_probe', return_value=('exposed', str(config.index_path))), \
             patch.object(enc, '_plaintext_wal_residues', return_value=[]), \
             patch.object(enc, '_plaintext_auxiliary_residues', return_value=[]), \
             patch.object(enc, '_plaintext_index_residues', return_value=[]):
            finding = enc._check_plaintext_at_rest(config)

        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(config.index_path), finding.message)

    def test_ok_when_encrypted_store_has_no_plaintext_residue(self):
        finding = self._check(present=True, index=None, wal_residue=[])
        self.assertEqual(finding.status, 'OK')

    def test_ok_when_wal_present_but_empty(self):
        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-test-'))
        self.addCleanup(shutil.rmtree, home, True)
        wal = home / 'write_queue.wal.jsonl'
        wal.write_text('', encoding='utf-8')  # exists but zero-length
        finding = self._check(present=True, wal_residue=[wal])
        self.assertEqual(finding.status, 'OK')

    def test_activation_names_wal_path_but_never_record_body(self):
        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-test-'))
        self.addCleanup(shutil.rmtree, home, True)
        wal = home / 'write_queue.wal.jsonl'
        secret = 'TOP-SECRET-MEMORY-BODY-must-not-leak'
        wal.write_text(json.dumps({'content': secret}) + '\n', encoding='utf-8')
        finding = self._check(present=True, wal_residue=[wal])
        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(wal), finding.message)          # names the path
        self.assertNotIn(secret, finding.message)         # never the body
        # Remediation names only commands that exist: an encrypted rebuild
        # heals a plaintext index; residue disposal is manual.
        self.assertIn('daecore refresh --all', finding.message)
        # Regression guard: the message describes the remediation action in
        # neutral terms and never cites a private planning document.
        self.assertNotIn('master-design', finding.message)

    def test_activation_when_index_holds_projected_memory(self):
        finding = self._check(present=True, index=Path('h/index.db'), wal_residue=[])
        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn('index.db', finding.message)

    def test_warn_when_index_probe_cannot_verify(self):
        """An unreadable index is NOT evidence of no exposure: the check must
        say 'cannot verify' (WARN) rather than report a clean OK."""
        finding = self._check(
            present=True,
            index_probe=('unknown', 'serving index could not be opened: h/index.db'),
            wal_residue=[],
        )
        self.assertEqual(finding.status, 'WARN')
        self.assertIn('could not be verified', finding.message)
        self.assertIn('index.db', finding.message)

    def test_exposure_outranks_an_unverifiable_probe(self):
        """A confirmed plaintext WAL body stays ACTIVATION even when the index
        probe could not run — the loud verdict is never softened to WARN."""
        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-mixed-'))
        self.addCleanup(shutil.rmtree, home, True)
        wal = home / 'write_queue.wal.jsonl'
        wal.write_text(json.dumps({'content': 'body'}) + '\n', encoding='utf-8')
        finding = self._check(
            present=True,
            index_probe=('unknown', 'serving index unreadable: h/index.db'),
            wal_residue=[wal],
        )
        self.assertEqual(finding.status, 'ACTIVATION')

    def test_ecs_projects_level_wal_location_is_probed(self):
        """The encrypted daemon derives its queue from the ACTIVE store's
        memory_dir parent — `<home>/projects/` under ECS routing — so a
        content-bearing WAL there must surface, not just the legacy
        home-level location."""
        import types as _types
        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc
        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-ecs-'))
        self.addCleanup(shutil.rmtree, home, True)
        projects = home / 'projects'
        projects.mkdir()
        live_wal = projects / 'write_queue.wal.jsonl'
        live_wal.write_text(json.dumps({'content': 'body'}) + '\n', encoding='utf-8')

        config = _types.SimpleNamespace(memory_root=home / 'memory')
        with patch.object(enc, '_encrypted_store_presence', return_value=('present', None)), \
             patch.object(enc, '_serving_index_memory_probe', return_value=('clean', None)):
            finding = enc._check_plaintext_at_rest(config)

        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(live_wal), finding.message)

    def test_plaintext_stamp_ledger_is_a_release_blocker(self):
        import types as _types
        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc

        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-stamp-'))
        self.addCleanup(shutil.rmtree, home, True)
        project = home / 'projects' / 'default'
        project.mkdir(parents=True)
        (project / 'store.enc').write_bytes(b'ciphertext-placeholder')
        ledger = project / 'stamp_ledger.jsonl'
        ledger.write_text('{"content":"classified body"}\n', encoding='utf-8')
        config = _types.SimpleNamespace(
            memory_root=home / 'memory', index_path=home / 'index.db',
        )
        with patch.object(enc, '_encrypted_store_presence', return_value=('present', None)), \
             patch.object(enc, '_serving_index_memory_probe', return_value=('clean', None)):
            finding = enc._check_plaintext_at_rest(config)
        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(ledger), finding.message)

    def test_plaintext_forget_snapshot_is_a_release_blocker(self):
        import types as _types
        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc

        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-forget-'))
        self.addCleanup(shutil.rmtree, home, True)
        snapshot_memory = home / 'quarantine' / 'pre-forget-x' / 'memory'
        snapshot_memory.mkdir(parents=True)
        records = snapshot_memory / 'records.jsonl'
        records.write_text('{"content":"forgotten body"}\n', encoding='utf-8')
        config = _types.SimpleNamespace(
            memory_root=home / 'memory', index_path=home / 'index.db',
        )
        with patch.object(enc, '_encrypted_store_presence', return_value=('present', None)), \
             patch.object(enc, '_serving_index_memory_probe', return_value=('clean', None)):
            finding = enc._check_plaintext_at_rest(config)
        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(records), finding.message)

    def test_retired_plaintext_index_backup_is_a_release_blocker(self):
        import sqlite3
        import types as _types
        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc

        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-bak-'))
        self.addCleanup(shutil.rmtree, home, True)
        backup = home / 'index.db.bak'
        conn = sqlite3.connect(backup)
        conn.execute('CREATE TABLE chunks(content TEXT)')
        conn.execute('INSERT INTO chunks VALUES (?)', ('derived memory body',))
        conn.commit()
        conn.close()
        config = _types.SimpleNamespace(
            memory_root=home / 'memory', index_path=home / 'index.db',
        )
        with patch.object(enc, '_encrypted_store_presence', return_value=('present', None)), \
             patch.object(enc, '_serving_index_memory_probe', return_value=('clean', None)):
            finding = enc._check_plaintext_at_rest(config)
        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(backup), finding.message)

    def test_orphan_plaintext_index_sidecar_is_a_release_blocker(self):
        """A database deleted before its sidecar must still read as exposed.

        `is_plaintext_sqlite` cannot confirm a bare ``-wal``/``-shm`` file (no
        SQLite header), and the superseded-database scan never reports it
        once the parent database is gone -- exactly the state a crash between
        the two unlinks leaves behind. The doctor check must not read this as
        clean just because no plaintext database survives to point at it.
        """
        import types as _types
        from unittest.mock import patch

        from daecore.doctor.checks import encryption as enc

        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-orphan-'))
        self.addCleanup(shutil.rmtree, home, True)
        orphan_wal = home / 'index.db.bak-wal'
        # Non-empty: an empty sidecar is the "checkpointed, nothing pending"
        # case the doctor deliberately treats as clean (see
        # test_ok_when_wal_present_but_empty above); this fixture is the
        # "a crash left frames behind" case, which must read as exposed.
        orphan_wal.write_bytes(b'orphan wal frame bytes')
        config = _types.SimpleNamespace(
            memory_root=home / 'memory', index_path=home / 'index.db',
        )
        with patch.object(enc, '_encrypted_store_presence', return_value=('present', None)), \
             patch.object(enc, '_serving_index_memory_probe', return_value=('clean', None)):
            finding = enc._check_plaintext_at_rest(config)
        self.assertEqual(finding.status, 'ACTIVATION')
        self.assertIn(str(orphan_wal), finding.message)

    def test_serving_index_flags_every_plaintext_index_after_ecs(self):
        import sqlite3
        import types as _types

        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-idx-'))
        self.addCleanup(shutil.rmtree, home, True)
        idx = home / 'index.db'
        conn = sqlite3.connect(str(idx))
        conn.execute('CREATE TABLE chunks (source TEXT, content TEXT)')
        conn.execute("INSERT INTO chunks (source, content) VALUES ('corpus', 'x')")
        conn.commit()
        conn.close()

        from daecore.doctor.checks.encryption import _serving_index_memory_probe
        config = _types.SimpleNamespace(index_path=idx)
        # Whole-at-rest covers the derived index itself, not only generated
        # memory rows. A corpus-only plaintext database is still a residue.
        state, detail = _serving_index_memory_probe(config)
        self.assertEqual(state, 'exposed')
        self.assertTrue(Path(str(detail)).samefile(idx))
        conn = sqlite3.connect(str(idx))
        conn.execute("INSERT INTO chunks (source, content) VALUES ('memory', 'body')")
        conn.commit()
        conn.close()
        state, detail = _serving_index_memory_probe(config)
        self.assertEqual(state, 'exposed')
        self.assertTrue(Path(str(detail)).samefile(idx))

    def test_serving_index_probe_leaves_no_wal_shm_sidecars(self):
        """Finding-2 regression: a checkpointed WAL-mode serving index must
        gain no ``-wal``/``-shm`` sidecars from the read-only probe.

        A bare ``sqlite3.connect(...mode=ro...)`` can still create these
        sidecars on a WAL-mode database even though the DB is opened
        read-only; only ``immutable=1`` (via ``open_db_readonly``) prevents
        it. This directly contradicts the function's own "never mutates the
        index" contract when the hand-rolled connect is used.
        """
        import sqlite3
        import types as _types

        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-wal-'))
        self.addCleanup(shutil.rmtree, home, True)
        idx = home / 'index.db'
        conn = sqlite3.connect(str(idx))
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('CREATE TABLE chunks (source TEXT, content TEXT)')
        conn.execute("INSERT INTO chunks (source, content) VALUES ('memory', 'body')")
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        conn.close()

        wal_sidecar = Path(f'{idx}-wal')
        shm_sidecar = Path(f'{idx}-shm')
        self.assertFalse(wal_sidecar.exists())
        self.assertFalse(shm_sidecar.exists())

        from daecore.doctor.checks.encryption import _serving_index_memory_probe
        config = _types.SimpleNamespace(index_path=idx)
        result = _serving_index_memory_probe(config)

        self.assertEqual(result, ('exposed', str(idx)))
        self.assertFalse(
            wal_sidecar.exists(),
            'a read-only diagnostic probe must never create a -wal sidecar '
            'beside the serving index',
        )
        self.assertFalse(
            shm_sidecar.exists(),
            'a read-only diagnostic probe must never create a -shm sidecar '
            'beside the serving index',
        )

    def test_serving_index_probe_reports_unknown_on_uncheckpointed_wal(self):
        """``open_db_readonly`` refuses an index with a non-empty ``-wal``
        sidecar (uncheckpointed WAL data). The probe must swallow that
        refusal as ``('unknown', reason)`` — never crash ``daecore doctor``,
        and never report the index verifiably clean (the old ``None`` collapse
        let an unreadable index read back as OK)."""
        import types as _types

        home = Path(tempfile.mkdtemp(prefix='daecore-plaintext-unckpt-'))
        self.addCleanup(shutil.rmtree, home, True)
        idx = home / 'index.db'
        idx.write_bytes(b'placeholder-content')
        resolved = idx.resolve(strict=False)
        # A non-empty -wal sidecar is all open_db_readonly checks for before
        # it refuses to open -- the target need not be a valid sqlite file.
        Path(f'{resolved}-wal').write_bytes(b'\x00' * 32)

        from daecore.doctor.checks.encryption import _serving_index_memory_probe
        config = _types.SimpleNamespace(index_path=idx)
        state, detail = _serving_index_memory_probe(config)  # must not raise
        self.assertEqual(state, 'unknown')
        self.assertIn('index.db', str(detail))


if __name__ == '__main__':  # pragma: no cover — direct-run convenience
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
