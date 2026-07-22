"""Tests for the `daecore store encrypt` command.

Verifies the migrate state machine:

  - dry-run default
  - --no-dry-run mutates
  - row-count + content-hash verification
  - plaintext preserved at .migrated_plaintext/ for the 7-day grace
  - marker written last after a successful mutation
  - idempotency on rerun (marker present → no-op)
  - --confirm-cleanup gated by 7-day window
  - virtualized-FS guard
  - migration_to_encrypted_succeeded event landed inside store.enc

Every test uses ``tempfile.mkdtemp(prefix='daecore-ecs-test-')`` and
sets DAECORE_HOME so the operator's live ``~/.daecore`` is never touched.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )


def _make_record_dict(idx: int) -> dict:
    """Build a plaintext JSONL record line (matches MemoryRecord.to_dict).

    The migrate verb reads via JsonlBackend's ``_read_records()`` which
    calls ``MemoryRecord.from_dict(json.loads(line))``, so the fixture
    must be a valid serialized form. The fixture round-trips through to_dict to
    guarantee the line passes from_dict's validation.
    """
    from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
    created = datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    rec = MemoryRecord(
        id=f'mem_mig_{idx:04d}',
        content=f'plaintext source record content {idx}',
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['trap'],
        facet_confidence=0.80,
        facet_posteriors={'trap': 0.80},
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        workspace_id='migrate-test',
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


def _make_event_dict(record_id: str, idx: int) -> dict:
    from daecore.memory.schema import MemoryEvent, MemoryEventType
    ev = MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.RECALLED,
        created_at=datetime(2026, 5, 26, 13, 0, 0, tzinfo=UTC)
        + timedelta(seconds=idx),
        reason=f'fixture-{idx}',
        delta_strength=0.05 * idx,
        half_life_multiplier=1.0,
        coactivated_ids=[],
        metadata={'idx': idx},
    )
    return ev.to_dict()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows),
        encoding='utf-8',
    )


class MigrateVerbTestsBase(unittest.TestCase):
    """Shared fixture: tempfile.mkdtemp DAECORE_HOME + fake keystore."""

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)

        # Isolate DAECORE_HOME so any code path inside the verb that
        # falls back to paths.home() stays on the tempdir. The verb
        # itself resolves memory_dir via config.memory_root so this is
        # defense-in-depth, not the primary anchor.
        self._prev_env: dict[str, str | None] = {
            'DAECORE_HOME': os.environ.get('DAECORE_HOME'),
            'DAECORE_MEMORY_HOME': os.environ.get('DAECORE_MEMORY_HOME'),
        }
        os.environ['DAECORE_HOME'] = str(self._home)
        os.environ['DAECORE_MEMORY_HOME'] = str(self._memory_dir)

        # Patch _load_config so the verb gets a deterministic config
        # pointed at the tempdir — the real loader walks for daecore.toml
        # and could pick up unrelated state.
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir,
            repo_root=self._home,
            security=types.SimpleNamespace(encrypt_at_rest=True),
        )
        from daecore.cli import migrate_commands as _mod
        self._orig_load_config = _mod._load_config

        def fake_load_config(_args):
            return self._config
        _mod._load_config = fake_load_config

        # Patch the keystore resolver so the verb doesn't depend on a
        # real OS keychain. Returns a fixed 32-byte master so HKDF
        # derivation is deterministic across test runs.
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )
        self._sentinel_master = b'\xaa' * 32
        self._resolve_calls: list[dict] = []

        def fake_resolve(**kwargs):
            self._resolve_calls.append(kwargs)
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM, key=self._sentinel_master,
            )
        self._orig_resolve = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve

        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        from daecore.cli import migrate_commands as _mod
        from daecore.security import sqlcipher_keystore as _keystore
        _mod._load_config = self._orig_load_config
        _keystore.resolve_key = self._orig_resolve
        for k, v in self._prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self._home, ignore_errors=True)

    def _seed_plaintext(
        self, *, n_records: int = 3, n_events: int = 2,
    ) -> None:
        """Write synthetic records.jsonl + events.jsonl + archon.jsonl."""
        records = [_make_record_dict(i) for i in range(n_records)]
        events = [
            _make_event_dict(records[i % max(1, len(records))]['id'], i)
            for i in range(n_events)
        ]
        _write_jsonl(self._memory_dir / 'records.jsonl', records)
        _write_jsonl(self._memory_dir / 'events.jsonl', events)
        # Cross-project archon log encrypted via Fernet during migration.
        (self._home / 'archon.jsonl').write_text(
            '{"kind":"forget_started","timestamp":"2026-05-26T00:00:00Z"}\n',
            encoding='utf-8',
        )

    def _build_args(self, **overrides) -> argparse.Namespace:
        """Argparse namespace shaped like parser.add_argument outputs."""
        defaults = {
            'config': None,
            'project': None,
            'all': False,
            'no_dry_run': False,
            'confirm_cleanup': False,
            'force_virtualized_fs': False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)


class MigrateDryRunDefaultTests(MigrateVerbTestsBase):
    def test_migrate_dry_run_default(self) -> None:
        """No --no-dry-run flag → dry-run output, no mutation, no marker."""
        self._seed_plaintext(n_records=5, n_events=3)
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.memory.store import ECS_MARKER_FILENAME

        out = io.StringIO()
        with redirect_stdout(out):
            rc = cmd_migrate_to_encrypted(self._build_args())

        self.assertEqual(rc, 0)
        text = out.getvalue()
        # Output mentions the per-table counts so the operator can
        # eyeball the migration before --no-dry-run.
        self.assertIn('records: 5', text)
        self.assertIn('events: 3', text)
        self.assertIn('encryption preview ready · no changes applied', text)
        self.assertIn('0.0s', text)
        self.assertNotIn('lifecycle:', text)
        # store.enc is not written.
        self.assertFalse(
            (self._memory_dir / 'store.enc').exists(),
            'dry-run must not create the encrypted store',
        )
        # Marker is not written.
        self.assertFalse(
            (self._home / ECS_MARKER_FILENAME).exists(),
            'dry-run must not write the ECS marker',
        )

    def test_fresh_migration_explicitly_allows_key_creation(self) -> None:
        self._seed_plaintext(n_records=1, n_events=0)
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )

        self.assertEqual(rc, 0)
        create_calls = [call for call in self._resolve_calls if call.get('create')]
        self.assertEqual(len(create_calls), 1)
        self.assertFalse(create_calls[0]['existing_store'])


class MigrateMutateTests(MigrateVerbTestsBase):
    def test_migrate_no_dry_run_mutates(self) -> None:
        """--no-dry-run writes store.enc + marker + .migrated_plaintext/."""
        self._seed_plaintext(n_records=4, n_events=2)
        from daecore.cli.migrate_commands import (
            MIGRATED_SUBDIR,
            cmd_migrate_to_encrypted,
        )
        from daecore.memory.store import (
            DEFAULT_PROJECT_ID,
            ECS_MARKER_FILENAME,
        )

        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )

        self.assertEqual(rc, 0, f'migrate failed: stderr={err.getvalue()}')
        self.assertEqual(out.getvalue().count('lifecycle: daecore store encrypt'), 1)
        self.assertEqual(out.getvalue().count('  Success! --'), 1)
        # Canonical layout: <home>/projects/<id>/store.enc. The
        # historical <home>/memory/store.enc single-store layout is
        # gone — it was the source of a salt-convention masker that
        # broke export round-trip.
        expected_store = (
            self._home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
        )
        self.assertTrue(
            expected_store.exists(),
            f'mutate must produce {expected_store}',
        )
        self.assertTrue(
            (self._home / ECS_MARKER_FILENAME).exists(),
            'mutate must write the ECS marker last',
        )
        migrated_dir = self._memory_dir / MIGRATED_SUBDIR
        self.assertIn('plaintext preserved', out.getvalue())
        self.assertIn(str(migrated_dir), out.getvalue())
        self.assertIn('cleanup available after 7d', out.getvalue())
        self.assertTrue(
            migrated_dir.exists(),
            'plaintext must be preserved at .migrated_plaintext/',
        )
        # Plaintext files moved (no longer present in memory_dir).
        self.assertFalse(
            (self._memory_dir / 'records.jsonl').exists(),
            'plaintext records.jsonl must be relocated after mutate',
        )


class MigrateVerifyRowCountTests(MigrateVerbTestsBase):
    def test_migrate_verifies_row_count(self) -> None:
        """N records on disk → N records in encrypted store + verify-pass."""
        self._seed_plaintext(n_records=7, n_events=4)
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )
        self.assertEqual(rc, 0)

        # Open store.enc with the same project key the verb derived and
        # confirm row count matches. Canonical layout planted by
        # migrate is <home>/projects/<id>/store.enc keyed by the bare
        # project_id (DEFAULT_PROJECT_ID when no --project flag).
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import DEFAULT_PROJECT_ID
        project_dir = self._home / 'projects' / DEFAULT_PROJECT_ID
        project_key = derive_project_key(
            self._sentinel_master, DEFAULT_PROJECT_ID,
        )
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            self.assertEqual(len(backend.read_records()), 7)
            # 4 source events + 1 migration_to_encrypted_succeeded event
            # = 5 total in the encrypted store.
            self.assertEqual(len(backend.list_events()), 5)
        finally:
            backend.close()


class MigrateVerifyContentHashTests(MigrateVerbTestsBase):
    def test_migrate_verifies_content_hash(self) -> None:
        """Mid-flight write_records corruption → abort + plaintext intact."""
        self._seed_plaintext(n_records=3, n_events=1)
        from daecore.cli import migrate_commands as _mod
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import ECS_MARKER_FILENAME

        # Patch SqlcipherBackend.write_records to drop one record so
        # the post-write row count + content hash both fail verification.
        original = SqlcipherBackend.write_records

        def corrupting_write_records(self, records):
            if records:
                # Drop one — the verb's row-count check will catch this.
                first_key = next(iter(records))
                corrupted = {k: v for k, v in records.items() if k != first_key}
                return original(self, corrupted)
            return original(self, records)

        SqlcipherBackend.write_records = corrupting_write_records
        try:
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = _mod.cmd_migrate_to_encrypted(
                    self._build_args(no_dry_run=True),
                )
        finally:
            SqlcipherBackend.write_records = original

        self.assertEqual(rc, 1, 'verification failure must exit non-zero')
        # Plaintext intact — verification failed BEFORE the move step.
        self.assertTrue(
            (self._memory_dir / 'records.jsonl').exists(),
            'verify-fail must leave plaintext records.jsonl in place',
        )
        # Marker not written.
        self.assertFalse(
            (self._home / ECS_MARKER_FILENAME).exists(),
            'verify-fail must not write the ECS marker',
        )
        # Partial store.enc cleaned up.
        from daecore.memory.store import DEFAULT_PROJECT_ID
        partial_store = (
            self._home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
        )
        self.assertFalse(
            partial_store.exists(),
            'verify-fail must delete the partial store.enc',
        )


class MigrateVerifyFailEmitsPlaintextEventTests(MigrateVerbTestsBase):
    def test_migrate_verify_fail_writes_failed_event_to_plaintext(
        self,
    ) -> None:
        """Verify-fail must persist the failed event to plaintext events.jsonl.

        Doctor reads ``migration_to_encrypted_failed`` events from the live
        event log to surface the F-encstore-migration-verify-fail signal.
        Writing the event into store.enc and then unlinking store.enc — as
        the original implementation did — would lose the signal entirely.
        This test pins the contract between the migration writer and the
        doctor reader.
        """
        self._seed_plaintext(n_records=3, n_events=1)
        from daecore.cli import migrate_commands as _mod
        from daecore.memory.jsonl_backend import JsonlBackend
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        # Drop one record mid-write so verify-fails.
        original = SqlcipherBackend.write_records

        def corrupting_write_records(self, records):
            if records:
                first_key = next(iter(records))
                corrupted = {
                    k: v for k, v in records.items() if k != first_key
                }
                return original(self, corrupted)
            return original(self, records)

        SqlcipherBackend.write_records = corrupting_write_records
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = _mod.cmd_migrate_to_encrypted(
                    self._build_args(no_dry_run=True),
                )
        finally:
            SqlcipherBackend.write_records = original
        self.assertEqual(rc, 1, 'verification failure must exit non-zero')

        # Plaintext events.jsonl should now contain the original
        # seeded event PLUS one MIGRATION_TO_ENCRYPTED_FAILED event.
        from daecore.memory.schema import MemoryEventType
        backend = JsonlBackend(self._config)
        events = backend.list_events()
        failure_events = [
            ev for ev in events
            if ev.event_type == MemoryEventType.MIGRATION_TO_ENCRYPTED_FAILED
        ]
        self.assertEqual(
            len(failure_events), 1,
            'verify-fail must append exactly one '
            'MIGRATION_TO_ENCRYPTED_FAILED event to plaintext events.jsonl',
        )
        self.assertIn(
            'detail', failure_events[0].metadata,
            'failure event must carry the verify-problem detail string',
        )
        # store.enc unlinked, marker absent.
        from daecore.memory.store import DEFAULT_PROJECT_ID
        partial_store = (
            self._home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
        )
        self.assertFalse(partial_store.exists())


class MigratePreservesPlaintextTests(MigrateVerbTestsBase):
    def test_migrate_preserves_plaintext_in_migrated_subdir(self) -> None:
        """Plaintext bytes survive the move into .migrated_plaintext/."""
        self._seed_plaintext(n_records=2, n_events=1)
        # Capture pre-migration bytes for the records file.
        records_path = self._memory_dir / 'records.jsonl'
        events_path = self._memory_dir / 'events.jsonl'
        records_bytes = records_path.read_bytes()
        events_bytes = events_path.read_bytes()

        from daecore.cli.migrate_commands import (
            METADATA_FILENAME,
            MIGRATED_SUBDIR,
            cmd_migrate_to_encrypted,
        )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )
        self.assertEqual(rc, 0)

        migrated_dir = self._memory_dir / MIGRATED_SUBDIR
        self.assertEqual(
            (migrated_dir / 'records.jsonl').read_bytes(),
            records_bytes,
            'records.jsonl bytes must be byte-equal after the move',
        )
        self.assertEqual(
            (migrated_dir / 'events.jsonl').read_bytes(),
            events_bytes,
            'events.jsonl bytes must be byte-equal after the move',
        )
        # Metadata records the move.
        metadata = json.loads(
            (migrated_dir / METADATA_FILENAME).read_text(encoding='utf-8'),
        )
        self.assertEqual(metadata['counts']['records'], 2)
        self.assertEqual(metadata['counts']['events'], 1)
        self.assertIn('records.jsonl', metadata['moved_files'])


class MigrateEmitsEventTests(MigrateVerbTestsBase):
    def test_migrate_emits_event(self) -> None:
        """A MIGRATION_TO_ENCRYPTED_SUCCEEDED event lands in store.enc.

        Verifies R-3: typed enum member used (not USED/metadata workaround),
        and metadata['project_id'] is stamped for Archon consumers.
        """
        self._seed_plaintext(n_records=2, n_events=1)
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.memory.schema import MemoryEventType
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )
        self.assertEqual(rc, 0)

        from daecore.memory.store import DEFAULT_PROJECT_ID
        project_dir = self._home / 'projects' / DEFAULT_PROJECT_ID
        project_key = derive_project_key(
            self._sentinel_master, DEFAULT_PROJECT_ID,
        )
        backend = SqlcipherBackend(project_dir, project_key)
        try:
            events = backend.list_events()
        finally:
            backend.close()
        success_events = [
            ev for ev in events
            if ev.event_type == MemoryEventType.MIGRATION_TO_ENCRYPTED_SUCCEEDED
        ]
        self.assertEqual(
            len(success_events), 1,
            'exactly one MIGRATION_TO_ENCRYPTED_SUCCEEDED event must be '
            'appended after the verify-pass step',
        )
        self.assertEqual(success_events[0].record_id, '__migration_to_encrypted__')
        self.assertEqual(
            success_events[0].metadata.get('project_id'),
            DEFAULT_PROJECT_ID,
            'metadata["project_id"] must be stamped for Archon consumers',
        )

    def test_migrate_failure_emits_typed_event(self) -> None:
        """Verify-fail path emits MIGRATION_TO_ENCRYPTED_FAILED to plaintext.

        Verifies R-3: the failure event uses the typed enum member and
        carries metadata['project_id'] so doctor can derive real project_id
        instead of falling back to path.parent.name (which yields 'memory').
        """
        self._seed_plaintext(n_records=3, n_events=1)
        from daecore.cli import migrate_commands as _mod
        from daecore.memory.jsonl_backend import JsonlBackend
        from daecore.memory.schema import MemoryEventType
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import DEFAULT_PROJECT_ID

        original = SqlcipherBackend.write_records

        def corrupting_write_records(self, records):
            if records:
                first_key = next(iter(records))
                corrupted = {k: v for k, v in records.items() if k != first_key}
                return original(self, corrupted)
            return original(self, records)

        SqlcipherBackend.write_records = corrupting_write_records
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = _mod.cmd_migrate_to_encrypted(
                    self._build_args(no_dry_run=True),
                )
        finally:
            SqlcipherBackend.write_records = original

        self.assertEqual(rc, 1, 'verification failure must exit non-zero')

        backend = JsonlBackend(self._config)
        events = backend.list_events()
        failure_events = [
            ev for ev in events
            if ev.event_type == MemoryEventType.MIGRATION_TO_ENCRYPTED_FAILED
        ]
        self.assertEqual(
            len(failure_events), 1,
            'verify-fail must emit exactly one MIGRATION_TO_ENCRYPTED_FAILED event',
        )
        self.assertEqual(
            failure_events[0].metadata.get('project_id'),
            DEFAULT_PROJECT_ID,
            'metadata["project_id"] must be stamped (not derived from path)',
        )
        self.assertIn(
            'detail', failure_events[0].metadata,
            'failure event must carry the verify-problem detail string',
        )


class MigrateVirtualizedFsTests(MigrateVerbTestsBase):
    def test_forced_preview_does_not_persist_filesystem_ack(self) -> None:
        """A preview may assess risk but must remain write-free."""
        self._seed_plaintext(n_records=1, n_events=0)
        from daecore.cli import migrate_commands as _mod
        from daecore.setup.fs_probe import FsVirtualizationFinding

        synthetic_finding = FsVirtualizationFinding(
            kind='onedrive-cldflt',
            path=self._memory_dir,
            detail='synthetic OneDrive detection for test',
            action_hint='pass --force-virtualized-fs to acknowledge risk',
        )
        with patch.object(
            _mod,
            '_detect_virtualized',
            return_value=synthetic_finding,
        ), patch(
            'daecore.setup.fs_probe.write_virtualization_ack',
        ) as write_ack, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = _mod.cmd_migrate_to_encrypted(
                self._build_args(
                    no_dry_run=False,
                    force_virtualized_fs=True,
                ),
            )

        self.assertEqual(rc, 0)
        write_ack.assert_not_called()

    def test_migrate_refuses_on_virtualized_fs(self) -> None:
        """detect_virtualized_path → finding → refuse unless --force."""
        self._seed_plaintext(n_records=1, n_events=0)
        from daecore.cli import migrate_commands as _mod
        from daecore.setup.fs_probe import FsVirtualizationFinding

        synthetic_finding = FsVirtualizationFinding(
            kind='onedrive-cldflt',
            path=self._memory_dir,
            detail='synthetic OneDrive detection for test',
            action_hint='pass --force-virtualized-fs to acknowledge risk',
        )

        original = _mod._detect_virtualized
        _mod._detect_virtualized = lambda _md: synthetic_finding
        try:
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                rc = _mod.cmd_migrate_to_encrypted(
                    self._build_args(no_dry_run=True),
                )
        finally:
            _mod._detect_virtualized = original

        self.assertEqual(rc, 2, 'virtualized-FS guard must exit 2')
        self.assertIn('synthetic OneDrive', err.getvalue())
        from daecore.memory.store import DEFAULT_PROJECT_ID
        partial_store = (
            self._home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
        )
        self.assertFalse(partial_store.exists())

        # Same scenario with --force-virtualized-fs proceeds.
        _mod._detect_virtualized = lambda _md: synthetic_finding
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc2 = _mod.cmd_migrate_to_encrypted(
                    self._build_args(
                        no_dry_run=True, force_virtualized_fs=True,
                    ),
                )
        finally:
            _mod._detect_virtualized = original
        self.assertEqual(rc2, 0, '--force-virtualized-fs must override guard')

    def test_force_cannot_bypass_hard_fs_rule_or_delete_existing_store(self) -> None:
        self._seed_plaintext(n_records=1, n_events=0)
        from daecore.cli import migrate_commands as _mod
        from daecore.storage.fs_safety import FsSafetyVerdict

        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True)
        existing = project_dir / 'store.enc'
        existing.write_bytes(b'existing-encrypted-store')
        verdict = FsSafetyVerdict(
            status='unsafe',
            rule='cloud-tag',
            detail='cloud-backed reparse tag',
            final_path=self._home,
            overridable=False,
        )

        with patch(
            'daecore.storage.fs_safety.probe_path_safety',
            return_value=verdict,
        ):
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                rc = _mod.cmd_migrate_to_encrypted(
                    self._build_args(
                        no_dry_run=True,
                        force_virtualized_fs=True,
                    ),
                )

        self.assertEqual(rc, 2)
        self.assertIn('cloud-tag', err.getvalue())
        self.assertEqual(existing.read_bytes(), b'existing-encrypted-store')
        self.assertEqual(self._resolve_calls, [])


class MigrateIdempotentTests(MigrateVerbTestsBase):
    def test_migrate_idempotent_after_success(self) -> None:
        """Marker-present home → second invocation is a no-op."""
        self._seed_plaintext(n_records=2, n_events=1)
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.memory.store import ECS_MARKER_FILENAME

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc1 = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )
        self.assertEqual(rc1, 0)
        marker = self._home / ECS_MARKER_FILENAME
        self.assertTrue(marker.exists())
        marker_mtime_first = marker.stat().st_mtime_ns

        # Second invocation — marker is present, store.enc exists,
        # plaintext has been moved. The verb must short-circuit cleanly.
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            rc2 = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )
        self.assertEqual(rc2, 0)
        self.assertIn('marker present', out.getvalue())
        # Marker mtime unchanged — second pass did not rewrite it.
        self.assertEqual(
            marker.stat().st_mtime_ns, marker_mtime_first,
            'idempotent rerun must not touch the marker',
        )


class ConfirmCleanupRefusesBeforeGraceTests(MigrateVerbTestsBase):
    def test_confirm_cleanup_refuses_before_7_days(self) -> None:
        """Same-day --confirm-cleanup → refuse with clear message."""
        self._seed_plaintext(n_records=2, n_events=1)
        from daecore.cli.migrate_commands import (
            MIGRATED_SUBDIR,
            cmd_migrate_to_encrypted,
        )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )
        self.assertEqual(rc, 0)
        # Now run --confirm-cleanup immediately. Metadata timestamp is
        # current; grace is 7 days; verb refuses.
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            rc2 = cmd_migrate_to_encrypted(
                self._build_args(confirm_cleanup=True),
            )
        self.assertEqual(rc2, 1, 'cleanup before grace must fail')
        self.assertIn('grace period', err.getvalue())
        # .migrated_plaintext/ still present.
        self.assertTrue((self._memory_dir / MIGRATED_SUBDIR).exists())


class ConfirmCleanupAfterGraceTests(MigrateVerbTestsBase):
    def test_confirm_cleanup_after_7_days_deletes_migrated_plaintext(
        self,
    ) -> None:
        """Monkeypatch metadata timestamp → cleanup removes the dir."""
        self._seed_plaintext(n_records=2, n_events=1)
        from daecore.cli.migrate_commands import (
            METADATA_FILENAME,
            MIGRATED_SUBDIR,
            cmd_migrate_to_encrypted,
        )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cmd_migrate_to_encrypted(
                self._build_args(no_dry_run=True),
            )
        self.assertEqual(rc, 0)
        migrated_dir = self._memory_dir / MIGRATED_SUBDIR
        metadata_path = migrated_dir / METADATA_FILENAME
        # Rewind the timestamp to 8 days ago — past the 7-day grace.
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        eight_days_ago = (datetime.now(UTC) - timedelta(days=8)).isoformat()
        metadata['migrated_at'] = eight_days_ago
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )

        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            rc2 = cmd_migrate_to_encrypted(
                self._build_args(confirm_cleanup=True),
            )
        self.assertEqual(rc2, 0, 'cleanup after grace must succeed')
        self.assertFalse(
            migrated_dir.exists(),
            '.migrated_plaintext/ must be removed after cleanup',
        )


if __name__ == '__main__':
    unittest.main()
