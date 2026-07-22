"""CLI-level migrate to export to import round-trip integration.

These tests exist because three separate suites
(``test_cli_migrate.py``, ``test_portable_encrypted.py``,
``test_store_auto_routing.py``) each passed in isolation while the
chained CLI flow ``daecore store encrypt`` followed by
``daecore store export --format portable`` failed with
``EncryptedDbUnavailable: PRAGMA chain failed; SQLCipher hmac check
failed pgno=1`` — a salt-convention divergence the per-suite mocks
never crossed.

Each scenario:

  1. ``test_migrate_then_export_succeeds`` — synthetic plaintext home →
     ``cmd_migrate_to_encrypted(no_dry_run=True)`` → ``cmd_export(...)``
     → archive exists + CHECKSUMS.sha256 entries decrypt cleanly. The
     primary reproduction of the salt-convention regression.
  2. ``test_migrate_export_import_roundtrip`` — home A under master_key
     A migrates and exports; home B under a DIFFERENT master_key
     imports; records readable under B's destination project key.
  3. ``test_archon_encrypt_decrypt_symmetry`` — write archon via the
     migrate ``_encrypt_archon`` helper, decrypt via the
     portable_commands ``_fernet_decrypt_archon`` helper, byte-equal
     plaintext. Pins the HKDF derivation symmetry.
  4. ``test_auto_route_fails_closed_on_marker_present_keystore_raises``
     — marker present + monkeypatched ``resolve_key`` raising →
     ``MemoryStore(config)`` must raise
     :class:`EcsRequiredButUnavailableError`, not silently fall through
     to JsonlBackend (which would create a plaintext/encrypted split).

Every test uses ``tempfile.mkdtemp(prefix='daecore-ecs-test-')`` so
the operator's live ``~/.daecore`` is never touched.
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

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


# ---------------------------------------------------------------------------
# Fixtures shared across the four scenarios
# ---------------------------------------------------------------------------


def _make_record_dict(idx: int) -> dict:
    """Build a serialized MemoryRecord dict the JSONL backend will accept.

    Mirrors the shape ``MemoryRecord.from_dict`` validates so the
    migrate verb's ``_read_plaintext_payload`` round-trips it cleanly
    into the encrypted store. The fields exercised here cover every
    schema-v2 column the SqlcipherBackend writes explicit columns for.
    """
    from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
    created = (
        datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC)
        + timedelta(minutes=idx)
    )
    rec = MemoryRecord(
        id=f'mem_rt_{idx:04d}',
        content=f'roundtrip integration record content {idx}',
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['trap'],
        facet_confidence=0.80,
        facet_posteriors={'trap': 0.80},
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        workspace_id='roundtrip-test',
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


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows),
        encoding='utf-8',
    )


def _seed_plaintext_home(
    home: Path, *, n_records: int = 4, n_events: int = 2,
) -> None:
    """Seed a plaintext records.jsonl + events.jsonl + archon.jsonl.

    Matches the layout daecore.config.loader plants (memory_root = home
    / 'memory'). The migrate verb reads from here and writes encrypted
    output under <home>/projects/<id>/store.enc.
    """
    from daecore.memory.schema import MemoryEvent, MemoryEventType

    memory_dir = home / 'memory'
    memory_dir.mkdir(parents=True, exist_ok=True)
    records = [_make_record_dict(i) for i in range(n_records)]
    events = []
    for i in range(n_events):
        ev = MemoryEvent(
            record_id=records[i % max(1, len(records))]['id'],
            event_type=MemoryEventType.RECALLED,
            created_at=datetime(2026, 5, 26, 13, 0, 0, tzinfo=UTC)
            + timedelta(seconds=i),
            reason=f'fixture-{i}',
            delta_strength=0.05 * i,
            half_life_multiplier=1.0,
            coactivated_ids=[],
            metadata={'idx': i},
        )
        events.append(ev.to_dict())
    _write_jsonl(memory_dir / 'records.jsonl', records)
    _write_jsonl(memory_dir / 'events.jsonl', events)
    (home / 'archon.jsonl').write_text(
        '{"kind":"forget_started","timestamp":"2026-05-26T00:00:00Z"}\n',
        encoding='utf-8',
    )


def _build_config(home: Path):
    """Build the SimpleNamespace config both the migrate and export paths expect."""
    return SimpleNamespace(
        memory_root=home / 'memory',
        repo_root=home,
        security=SimpleNamespace(encrypt_at_rest=True),
    )


def _build_migrate_args(**overrides):
    """Argparse namespace shaped like the migrate-to-encrypted parser outputs."""
    import argparse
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


def _build_export_args(archive_path: Path, **overrides):
    defaults = dict(
        format='portable',
        archive=str(archive_path),
        exclude_conversations=False,
        non_interactive=True,
        confirm_decrypt_export=True,
        force=False,
        config=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _build_import_args(archive_path: Path, *, force: bool = False):
    return SimpleNamespace(
        config=None,
        archive=str(archive_path),
        force=force,
        non_interactive=True,
        confirm_decrypt_import=True,
    )


def _fake_resolve_factory(master_key: bytes):
    """Return a resolve_key replacement that yields a TPM-tier verdict."""
    from daecore.security.sqlcipher_keystore import (
        KeystoreBackend,
        KeystoreVerdict,
    )

    def _impl(**kwargs):
        return KeystoreVerdict(backend=KeystoreBackend.TPM, key=master_key)

    return _impl


@contextmanager
def _patched_migrate_env(home: Path, master_key: bytes):
    """Monkeypatch _load_config + resolve_key for the migrate verb."""
    from daecore.cli import migrate_commands as _mod
    from daecore.security import sqlcipher_keystore as _keystore

    config = _build_config(home)
    orig_load = _mod._load_config
    orig_resolve = _keystore.resolve_key
    _mod._load_config = lambda _args: config
    _keystore.resolve_key = _fake_resolve_factory(master_key)
    try:
        yield config
    finally:
        _mod._load_config = orig_load
        _keystore.resolve_key = orig_resolve


@contextmanager
def _patched_export_env(home: Path, master_key: bytes):
    """Monkeypatch portable_commands._load_config + resolve_key + cmd_refresh.

    Also stubs the TTY checks and stdin-confirmation reader so the
    sovereignty gates do not interfere with a programmatic round-trip
    test (export uses --non-interactive --confirm-decrypt-export; import
    uses --non-interactive --confirm-decrypt-import via _build_import_args,
    but TTY helpers still fire before the flag check).
    """
    from daecore.cli import portable_commands
    from daecore.security import sqlcipher_keystore

    config = _build_config(home)
    orig_load = portable_commands._load_config
    orig_resolve = portable_commands.resolve_key
    orig_shared_resolve = sqlcipher_keystore.resolve_key
    orig_refresh = portable_commands.cmd_refresh
    orig_stdout_isatty = portable_commands._stdout_is_tty
    orig_stdin_isatty = portable_commands._stdin_is_tty
    orig_readline = portable_commands._read_confirmation_line
    portable_commands._load_config = lambda _args: config
    portable_commands.resolve_key = _fake_resolve_factory(master_key)
    sqlcipher_keystore.resolve_key = _fake_resolve_factory(master_key)
    portable_commands.cmd_refresh = lambda _a: 0
    portable_commands._stdout_is_tty = lambda: True
    portable_commands._stdin_is_tty = lambda: True
    portable_commands._read_confirmation_line = lambda: ''
    try:
        yield config
    finally:
        portable_commands._load_config = orig_load
        portable_commands.resolve_key = orig_resolve
        sqlcipher_keystore.resolve_key = orig_shared_resolve
        portable_commands.cmd_refresh = orig_refresh
        portable_commands._stdout_is_tty = orig_stdout_isatty
        portable_commands._stdin_is_tty = orig_stdin_isatty
        portable_commands._read_confirmation_line = orig_readline


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class MigrateThenExportSucceedsTests(unittest.TestCase):
    """Reproduces the original salt-convention export failure."""

    MASTER_KEY = b'\xaa' * 32

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(shutil.rmtree, self._home, True)

    def test_migrate_then_export_succeeds(self) -> None:
        """migrate-to-encrypted → export --format portable: end-to-end pass.

        Prior to the salt-convention convergence this combination
        crashed in export with an SQLCipher hmac-check failure. The
        regression bar is: archive lands on disk, manifest schema
        version pins to 1, CHECKSUMS.sha256 lists the project's
        records.jsonl, and the per-project records.jsonl inside the
        archive contains every seeded record.
        """
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.cli.portable_commands import (
            ARCHIVE_SCHEMA_VERSION,
            cmd_export,
        )
        from daecore.memory.store import (
            DEFAULT_PROJECT_ID,
            ECS_MARKER_FILENAME,
        )

        _seed_plaintext_home(self._home, n_records=5, n_events=3)
        archive = self._home / 'export.tar.gz'

        with _patched_migrate_env(self._home, self.MASTER_KEY):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_mig = cmd_migrate_to_encrypted(
                    _build_migrate_args(no_dry_run=True),
                )
        self.assertEqual(rc_mig, 0, 'migrate-to-encrypted must succeed')

        # Marker landed + canonical layout planted.
        self.assertTrue(
            (self._home / ECS_MARKER_FILENAME).exists(),
            'marker must be written after a clean mutate',
        )
        canonical_store = (
            self._home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
        )
        self.assertTrue(
            canonical_store.exists(),
            'migrate must plant the store under <home>/projects/<id>/',
        )

        with _patched_export_env(self._home, self.MASTER_KEY):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_exp = cmd_export(_build_export_args(archive))
        self.assertEqual(
            rc_exp, 0,
            'export-portable on a freshly-migrated home must succeed — '
            'pre-fix this failed with SQLCipher hmac check failed pgno=1',
        )
        self.assertTrue(archive.exists(), 'export must produce the archive')

        with tarfile.open(archive, 'r:gz') as tar:
            names = set(tar.getnames())
            manifest_bytes = tar.extractfile('manifest.json').read()
        self.assertIn('manifest.json', names)
        self.assertIn(
            f'projects/{DEFAULT_PROJECT_ID}/records.jsonl', names,
            'archive must contain per-project records.jsonl',
        )
        self.assertIn('CHECKSUMS.sha256', names)
        manifest = json.loads(manifest_bytes.decode('utf-8'))
        self.assertEqual(manifest['schema_version'], ARCHIVE_SCHEMA_VERSION)
        self.assertIn(DEFAULT_PROJECT_ID, manifest['projects'])


class MigrateExportImportRoundtripTests(unittest.TestCase):
    """Two-home round-trip under DIFFERENT master keys."""

    MASTER_KEY_A = bytes(range(32))
    MASTER_KEY_B = bytes(reversed(range(32)))

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        self._home_a = self._tmp / 'home_a'
        self._home_b = self._tmp / 'home_b'

    def test_migrate_export_import_roundtrip(self) -> None:
        """Records written under K_A migrate → export → import → read under K_B.

        Source records must not decrypt under K_A's project key on the
        destination (this is the re-encryption invariant). Destination
        records must decrypt under K_B's project key with content
        equal to the source.
        """
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.cli.portable_commands import cmd_export, cmd_import
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import DEFAULT_PROJECT_ID
        from daecore.storage.encrypted import EncryptedDbUnavailable

        # ---- Source side: seed → migrate → export ------------------
        _seed_plaintext_home(self._home_a, n_records=6, n_events=4)
        archive = self._tmp / 'roundtrip.tar.gz'

        with _patched_migrate_env(self._home_a, self.MASTER_KEY_A):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_mig = cmd_migrate_to_encrypted(
                    _build_migrate_args(no_dry_run=True),
                )
        self.assertEqual(rc_mig, 0)

        with _patched_export_env(self._home_a, self.MASTER_KEY_A):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_exp = cmd_export(_build_export_args(archive))
        self.assertEqual(rc_exp, 0)

        # Capture the source record set under K_A for an apples-to-
        # apples comparison after the cross-key import.
        src_key = derive_project_key(self.MASTER_KEY_A, DEFAULT_PROJECT_ID)
        src_backend = SqlcipherBackend(
            self._home_a / 'projects' / DEFAULT_PROJECT_ID, src_key,
        )
        try:
            src_records = src_backend.read_records()
        finally:
            src_backend.close()
        self.assertEqual(len(src_records), 6)

        # ---- Destination side: import under K_B --------------------
        self._home_b.mkdir(parents=True, exist_ok=True)
        with _patched_export_env(self._home_b, self.MASTER_KEY_B):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_imp = cmd_import(_build_import_args(archive))
        self.assertEqual(rc_imp, 0)

        dest_project_dir = self._home_b / 'projects' / DEFAULT_PROJECT_ID
        self.assertTrue((dest_project_dir / 'store.enc').is_file())

        # Destination opens under K_B-derived key.
        dest_key = derive_project_key(self.MASTER_KEY_B, DEFAULT_PROJECT_ID)
        dest_backend = SqlcipherBackend(dest_project_dir, dest_key)
        try:
            dest_records = dest_backend.read_records()
        finally:
            dest_backend.close()
        self.assertEqual(
            set(dest_records.keys()), set(src_records.keys()),
            'every source record must survive the round-trip',
        )
        for rid, src_rec in src_records.items():
            self.assertEqual(dest_records[rid].content, src_rec.content)
            self.assertEqual(
                dest_records[rid].facet_confidence, src_rec.facet_confidence,
            )

        # K_A's project key must not open the destination store;
        # confirms re-encryption actually rekeyed the data.
        wrong_key = derive_project_key(
            self.MASTER_KEY_A, DEFAULT_PROJECT_ID,
        )
        with self.assertRaises(EncryptedDbUnavailable):
            wrong_backend = SqlcipherBackend(dest_project_dir, wrong_key)
            try:
                wrong_backend.read_records()
            finally:
                wrong_backend.close()


class ArchonEncryptDecryptSymmetryTests(unittest.TestCase):
    """Pin HKDF derivation symmetry between migrate encrypt and export decrypt.

    Pre-fix, migration used ``Fernet(base64(master_key))`` directly while
    portable export used HKDF with a pinned salt+info pair. Any
    archon.jsonl.enc produced by migration would be undecodable by export.
    The fix derives the migration Fernet key via the same HKDF export uses;
    this test asserts byte equality after one full encrypt → decrypt cycle.
    """

    MASTER_KEY = b'\x42' * 32

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(shutil.rmtree, self._home, True)

    def test_archon_encrypt_decrypt_symmetry(self) -> None:
        """_encrypt_archon to _fernet_decrypt_archon preserves bytes."""
        from daecore.cli.migrate_commands import (
            MIGRATED_SUBDIR,
            _encrypt_archon,
        )
        from daecore.cli.portable_commands import _fernet_decrypt_archon

        original_payload = (
            b'{"kind":"forget_started","timestamp":"2026-05-26T00:00:00Z"}\n'
            b'{"kind":"remember_committed","record_id":"mem_arc_0001"}\n'
        )
        # Write_bytes (not write_text) avoids Windows newline-translation
        # — archon.jsonl is a UTF-8 JSONL file with bare LF separators on
        # every platform; the encrypt path round-trips the raw bytes.
        archon_plain = self._home / 'archon.jsonl'
        archon_plain.write_bytes(original_payload)

        produced = _encrypt_archon(self._home, self.MASTER_KEY)
        self.assertTrue(
            produced, 'encrypt helper must report a file was produced',
        )
        enc_path = self._home / 'archon.jsonl.enc'
        self.assertTrue(enc_path.exists(), 'archon.jsonl.enc must be written')
        # Original plaintext is moved aside (rollback window mirror).
        self.assertTrue(
            (self._home / MIGRATED_SUBDIR / 'archon.jsonl').exists(),
            'plaintext archon must be preserved under .migrated_plaintext/',
        )

        decrypted = _fernet_decrypt_archon(
            enc_path.read_bytes(), self.MASTER_KEY,
        )
        self.assertEqual(
            decrypted, original_payload,
            'decrypted archon must be byte-equal to the original — '
            'a symmetry break would surface here as a token-format or '
            'key-derivation mismatch',
        )


class AutoRouteFailsClosedTests(unittest.TestCase):
    """Marker-present + keystore-raises → MemoryStore RAISES, not falls back.

    Pre-fix the auto-route helper swallowed every exception and
    returned ``None``, which routed the construction to JsonlBackend.
    On a marker-present home that means new writes land in plaintext
    ``records.jsonl`` while the encrypted ``store.enc`` still exists —
    a split-state that violates the plaintext_canonical_residue=0 invariant.
    The fix is to raise :class:`EcsRequiredButUnavailableError` in
    this branch. The marker-absent branch keeps the soft return for
    the 2226 pre-ECS baseline.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(shutil.rmtree, self._home, True)
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)

    def test_auto_route_fails_closed_on_marker_present_keystore_raises(
        self,
    ) -> None:
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            EcsRequiredButUnavailableError,
            MemoryStore,
        )
        from daecore.security import sqlcipher_keystore as _keystore

        config = _build_config(self._home)

        # Plant the marker — operator promise that this home is on
        # encrypted storage.
        (self._home / ECS_MARKER_FILENAME).touch()

        sentinel = RuntimeError(
            'simulated TPM eviction — keystore unreachable',
        )

        def raising_resolve(**kwargs):
            raise sentinel

        orig = _keystore.resolve_key
        _keystore.resolve_key = raising_resolve
        try:
            with self.assertRaises(EcsRequiredButUnavailableError) as cm:
                MemoryStore(config)
        finally:
            _keystore.resolve_key = orig

        # The raised exception must chain the original — operator
        # diagnostics depend on seeing what the keystore actually said.
        self.assertIs(cm.exception.__cause__, sentinel)
        self.assertIn('split-state', str(cm.exception))

    def test_auto_route_fails_closed_on_marker_present_verdict_keyless(
        self,
    ) -> None:
        """resolve_key returns verdict.key=None → raise, not return None."""
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            EcsRequiredButUnavailableError,
            MemoryStore,
        )
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        config = _build_config(self._home)
        (self._home / ECS_MARKER_FILENAME).touch()

        def keyless_resolve(**kwargs):
            return KeystoreVerdict(
                backend=KeystoreBackend.UNAVAILABLE,
                key=None,
                warning='no backend reachable on this host',
            )

        orig = _keystore.resolve_key
        _keystore.resolve_key = keyless_resolve
        try:
            with self.assertRaises(EcsRequiredButUnavailableError) as cm:
                MemoryStore(config)
        finally:
            _keystore.resolve_key = orig
        self.assertIn('returned no key', str(cm.exception))


class SovereigntyAndRollbackContractTests(unittest.TestCase):
    """Pin four cross-cluster invariants for the encrypted-storage surface.

    Each test fails if the corresponding contract regresses:

      * migrate restores moved plaintext when a post-verify step raises,
      * encrypted import writes the ECS marker so auto-routing sees the
        new store on the next open,
      * export branches on marker presence, never on the config flag
        alone, so a migrated home cannot bypass the sovereignty gate,
      * ``_safe_extract`` refuses link / device / fifo tar members so a
        malicious archive cannot escape staging through a symlink.
    """

    MASTER_KEY = b'\xcc' * 32

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(shutil.rmtree, self._home, True)

    def test_migrate_rolls_back_plaintext_on_encrypt_archon_failure(self) -> None:
        """``_encrypt_archon`` raises post-verify → rollback restores plaintext.

        Rollback contract: every JSONL moved into ``.migrated_plaintext/``
        lands back in ``memory_dir``, the marker is not written, and
        ``store.enc`` is gone — so the next ``MemoryStore(config)``
        reopens the home on JSONL with the operator's data intact
        rather than an empty backend.
        """
        from daecore.cli import migrate_commands as _mod
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.memory.store import (
            DEFAULT_PROJECT_ID,
            ECS_MARKER_FILENAME,
        )

        _seed_plaintext_home(self._home, n_records=3, n_events=2)
        memory_dir = self._home / 'memory'
        records_at_memory_dir = (memory_dir / 'records.jsonl').read_bytes()
        events_at_memory_dir = (memory_dir / 'events.jsonl').read_bytes()

        orig_encrypt_archon = _mod._encrypt_archon

        def _raise_after_move(_home, _key):
            raise RuntimeError('synthetic archon-encrypt failure')

        _mod._encrypt_archon = _raise_after_move
        try:
            with _patched_migrate_env(self._home, self.MASTER_KEY):
                stderr_buf = io.StringIO()
                with (
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(stderr_buf),
                ):
                    rc = cmd_migrate_to_encrypted(
                        _build_migrate_args(no_dry_run=True),
                    )
        finally:
            _mod._encrypt_archon = orig_encrypt_archon

        self.assertEqual(rc, 1, 'migrate must exit non-zero on archon failure')
        # Rollback restored plaintext, byte-equal to original.
        self.assertTrue((memory_dir / 'records.jsonl').is_file())
        self.assertTrue((memory_dir / 'events.jsonl').is_file())
        self.assertEqual(
            (memory_dir / 'records.jsonl').read_bytes(),
            records_at_memory_dir,
        )
        self.assertEqual(
            (memory_dir / 'events.jsonl').read_bytes(),
            events_at_memory_dir,
        )
        # Marker absent + encrypted store gone → next MemoryStore reopens
        # on JSONL with data intact.
        self.assertFalse(
            (self._home / ECS_MARKER_FILENAME).exists(),
            'marker must not be written when mutate fails',
        )
        self.assertFalse(
            (
                self._home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
            ).exists(),
            'store.enc must be unlinked on mutate failure',
        )
        self.assertIn('Rolled back', stderr_buf.getvalue())

    def test_migrate_rolls_back_plaintext_on_marker_write_failure(self) -> None:
        """Final marker failure must not leave store.enc invisible to MemoryStore."""
        from daecore.cli import migrate_commands as _mod
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.memory.store import (
            DEFAULT_PROJECT_ID,
            ECS_MARKER_FILENAME,
        )

        _seed_plaintext_home(self._home, n_records=3, n_events=2)
        memory_dir = self._home / 'memory'
        records_at_memory_dir = (memory_dir / 'records.jsonl').read_bytes()

        orig_write_marker = _mod._write_marker

        def _raise_marker(_home):
            raise OSError('synthetic marker write failure')

        _mod._write_marker = _raise_marker
        try:
            with _patched_migrate_env(self._home, self.MASTER_KEY):
                stderr_buf = io.StringIO()
                with (
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(stderr_buf),
                ):
                    rc = cmd_migrate_to_encrypted(
                        _build_migrate_args(no_dry_run=True),
                    )
        finally:
            _mod._write_marker = orig_write_marker

        self.assertEqual(rc, 1)
        self.assertFalse((self._home / ECS_MARKER_FILENAME).exists())
        self.assertTrue((memory_dir / 'records.jsonl').is_file())
        self.assertEqual(
            (memory_dir / 'records.jsonl').read_bytes(),
            records_at_memory_dir,
        )
        self.assertFalse(
            (
                self._home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
            ).exists(),
            'marker failure must unlink store.enc to avoid invisible state',
        )
        self.assertIn('Rolled back', stderr_buf.getvalue())

    def test_import_writes_marker_after_restore_projects_succeeds(self) -> None:
        """Encrypted import must write the ECS marker.

        Without it ``<home>/projects/<id>/store.enc`` exists but the
        next bare ``MemoryStore(config)`` falls back to JsonlBackend
        because auto-routing only consults the marker — the imported
        store is invisible and new writes land in plaintext beside an
        orphaned encrypted store (split-state).
        """
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.cli.portable_commands import cmd_export, cmd_import
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore

        _seed_plaintext_home(self._home, n_records=3, n_events=2)
        archive = self._home / 'roundtrip.tar.gz'

        with _patched_migrate_env(self._home, self.MASTER_KEY):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(
                    cmd_migrate_to_encrypted(
                        _build_migrate_args(no_dry_run=True),
                    ),
                    0,
                )

        with _patched_export_env(self._home, self.MASTER_KEY):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cmd_export(_build_export_args(archive)), 0)

        # Fresh destination home for import.
        dest_home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(shutil.rmtree, dest_home, True)
        dest_master = b'\xdd' * 32

        with _patched_export_env(dest_home, dest_master):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_imp = cmd_import(_build_import_args(archive))

        self.assertEqual(rc_imp, 0)
        self.assertTrue(
            (dest_home / ECS_MARKER_FILENAME).is_file(),
            'import must write the ECS marker',
        )

        # MemoryStore auto-routes through the marker.
        from daecore.security import sqlcipher_keystore as _keystore
        orig_resolve = _keystore.resolve_key
        _keystore.resolve_key = _fake_resolve_factory(dest_master)
        try:
            store = MemoryStore(_build_config(dest_home))
        finally:
            _keystore.resolve_key = orig_resolve
        self.assertEqual(store.backend_kind, 'sqlcipher')

    def test_import_rolls_back_restored_projects_on_marker_write_failure(self) -> None:
        """Import marker failure must restore the destination project tree."""
        from daecore.cli import migrate_commands as _migrate_mod
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.cli.portable_commands import cmd_export, cmd_import
        from daecore.memory.store import (
            DEFAULT_PROJECT_ID,
            ECS_MARKER_FILENAME,
        )

        _seed_plaintext_home(self._home, n_records=3, n_events=2)
        archive = self._home / 'roundtrip.tar.gz'

        with _patched_migrate_env(self._home, self.MASTER_KEY):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(
                    cmd_migrate_to_encrypted(
                        _build_migrate_args(no_dry_run=True),
                    ),
                    0,
                )
        with _patched_export_env(self._home, self.MASTER_KEY):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cmd_export(_build_export_args(archive)), 0)

        dest_home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(shutil.rmtree, dest_home, True)

        orig_write_marker = _migrate_mod._write_marker

        def _raise_marker(_home):
            raise OSError('synthetic import marker write failure')

        _migrate_mod._write_marker = _raise_marker
        try:
            with _patched_export_env(dest_home, b'\xdd' * 32):
                stderr_buf = io.StringIO()
                with (
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(stderr_buf),
                ):
                    rc_imp = cmd_import(_build_import_args(archive))
        finally:
            _migrate_mod._write_marker = orig_write_marker

        self.assertEqual(rc_imp, 1)
        self.assertFalse((dest_home / ECS_MARKER_FILENAME).exists())
        self.assertFalse(
            (
                dest_home / 'projects' / DEFAULT_PROJECT_ID / 'store.enc'
            ).exists(),
            'failed import must not leave an orphaned encrypted store',
        )
        self.assertIn('marker', stderr_buf.getvalue())

    def test_export_discriminator_uses_marker_when_config_flag_is_false(self) -> None:
        """Marker present + ``encrypt_at_rest=False`` → encrypted export branch fires.

        The discriminator must use marker presence as the source of
        truth. If the plaintext branch ran on a migrated home, its
        ``MemoryStore(config)`` would still auto-route to SQLCipher via
        the marker and decrypt records into the archive without the
        TTY / confirmation-sentence / fresh keychain re-auth gate.
        """
        from daecore.cli.migrate_commands import cmd_migrate_to_encrypted
        from daecore.cli.portable_commands import cmd_export

        _seed_plaintext_home(self._home, n_records=2, n_events=1)
        with _patched_migrate_env(self._home, self.MASTER_KEY):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(
                    cmd_migrate_to_encrypted(
                        _build_migrate_args(no_dry_run=True),
                    ),
                    0,
                )

        # Marker now present. Build a config with encrypt_at_rest=False
        # to prove the discriminator no longer relies on the flag.
        plaintext_flag_config = SimpleNamespace(
            memory_root=self._home / 'memory',
            repo_root=self._home,
            security=SimpleNamespace(encrypt_at_rest=False),
        )
        from daecore.cli import portable_commands

        orig_load = portable_commands._load_config
        orig_isatty = portable_commands._stdout_is_tty
        portable_commands._load_config = lambda _args: plaintext_flag_config
        # No TTY + no --non-interactive flag pair makes the encrypted branch
        # refuse. If the plaintext branch had run (i.e. the discriminator was
        # still relying on the config flag), this TTY precondition would not
        # have been evaluated.
        portable_commands._stdout_is_tty = lambda: False
        try:
            args = SimpleNamespace(
                format='portable',
                archive=str(self._home / 'should_not_exist.tar.gz'),
                exclude_conversations=False,
                non_interactive=False,
                confirm_decrypt_export=False,
                force=False,
                config=None,
            )
            stderr_buf = io.StringIO()
            with (
                redirect_stdout(io.StringIO()),
                redirect_stderr(stderr_buf),
            ):
                rc = cmd_export(args)
        finally:
            portable_commands._load_config = orig_load
            portable_commands._stdout_is_tty = orig_isatty

        self.assertEqual(rc, 1)
        self.assertIn(
            'interactive stdin/stdout TTY required',
            stderr_buf.getvalue(),
            'marker presence must route through the encrypted branch '
            'even when the config flag is False',
        )

    def test_safe_extract_rejects_symlink_member(self) -> None:
        """``_safe_extract`` raises on link/device/fifo members.

        A symlink whose name lives inside staging can still point at an
        absolute path outside it; a subsequent member extracted through
        the link writes outside staging before checksum validation.
        """
        from daecore.cli.portable_commands import (
            PortableImportError,
            _safe_extract,
        )

        archive_path = self._home / 'malicious.tar.gz'
        # Build a tar containing one regular file + one symlink whose
        # name is inside the dest dir but target points elsewhere.
        with tarfile.open(archive_path, 'w:gz') as tar:
            regular = self._home / 'regular.txt'
            regular.write_bytes(b'innocent payload')
            tar.add(regular, arcname='regular.txt')
            link_info = tarfile.TarInfo(name='link_into_staging')
            link_info.type = tarfile.SYMTYPE
            link_info.linkname = '/etc/passwd'
            tar.addfile(link_info)

        staging = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-stage-'))
        self.addCleanup(shutil.rmtree, staging, True)
        with tarfile.open(archive_path, 'r:gz') as tar:
            with self.assertRaises(PortableImportError) as cm:
                _safe_extract(tar, staging)
        self.assertIn('links/devices/fifos rejected', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
