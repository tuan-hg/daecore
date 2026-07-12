"""MemoryStore.__init__ encrypted-store auto-routing.

Verifies that bare ``MemoryStore(config)`` calls consult
``<home>/.daecore_ecs_enabled`` and auto-route to SqlcipherBackend when
the marker is present, while remaining identical to the pre-encryption
baseline when the marker is absent.

Also covers the ``_resolve_project_dir_for_auto_route`` ambiguity guard:
when >1 per-project ``store.enc`` exists and no explicit project id is
supplied, the helper raises
``EcsRequiredButUnavailableError`` rather than silently routing to the
first alphabetical project.

Every test uses ``tempfile.mkdtemp(prefix='daecore-ecs-test-')`` so the
operator's live ``~/.daecore`` is never touched.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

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


class StoreAutoRoutingTests(unittest.TestCase):
    """Auto-routing invariants for the encrypted-store marker pattern."""

    def setUp(self) -> None:
        # Every test mkdtemps its own DAECORE_HOME and never touches the
        # operator's live ~/.daecore. The marker lookup anchors to <home>
        # derived from config.memory_root.parent, so the config is shaped
        # with memory_root=<tmp>/memory.
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._home, ignore_errors=True)

    def test_legacy_no_marker_routes_to_jsonl_when_encryption_not_enabled(self) -> None:
        """Marker absent + no encryption flag → legacy tests stay on JSONL."""
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            MemoryStore,
        )

        # Sanity: marker is NOT present.
        self.assertFalse(
            (self._home / ECS_MARKER_FILENAME).exists(),
            'precondition: marker must not exist on a fresh home',
        )

        store = MemoryStore(self._config)
        self.assertEqual(
            store.backend_kind, 'jsonl',
            'bare MemoryStore(config) on a marker-less home must route to '
            'JsonlBackend; auto-routing would break the 2226-test baseline.',
        )
        # Backend class identity confirms — defends against future
        # backend_kind label drift.
        from daecore.memory.jsonl_backend import JsonlBackend
        self.assertIsInstance(store.backend, JsonlBackend)

    def test_fresh_default_encryption_home_routes_to_sqlcipher(self) -> None:
        """Fresh config-default encrypted home writes store.enc, not JSONL."""
        self._config.security = types.SimpleNamespace(encrypt_at_rest=True)
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore

        self.assertFalse((self._home / ECS_MARKER_FILENAME).exists())

        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        sentinel_master = b'\x08' * 32

        def fake_resolve(**kwargs):
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM, key=sentinel_master,
            )

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store = MemoryStore(self._config)
            _remember_typed(store, 'fresh encrypted default probe', ['observation'])
        finally:
            _keystore.resolve_key = original

        self.assertEqual(store.backend_kind, 'sqlcipher')
        self.assertIsInstance(store.backend, SqlcipherBackend)
        self.assertTrue(
            (self._home / 'projects' / 'default' / 'store.enc').is_file(),
        )
        self.assertFalse(
            (self._memory_dir / 'records.jsonl').exists(),
            'fresh encryption-enabled homes must not create plaintext residue',
        )

    def test_marker_present_auto_routes_to_sqlcipher(self) -> None:
        """Marker present + resolvable keystore → SqlcipherBackend auto-routes.

        After migration, the marker exists and every bare
        ``MemoryStore(config)`` call site picks up the encrypted backend
        without source modification.
        """
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            MemoryStore,
        )

        # Write the marker — mere presence is the signal per the
        # plan's marker-design rule.
        marker = self._home / ECS_MARKER_FILENAME
        marker.touch()

        # Patch the keystore resolver so the test does not depend on a
        # real OS keychain — return a fixed 32-byte verdict that the
        # HKDF derivation will reduce to a stable project key.
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        sentinel_master = b'\x07' * 32

        def fake_resolve(**kwargs):
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM, key=sentinel_master,
            )

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store = MemoryStore(self._config)
        finally:
            _keystore.resolve_key = original

        self.assertEqual(
            store.backend_kind, 'sqlcipher',
            'marker-present home with resolvable keystore must auto-route '
            'to SqlcipherBackend.',
        )
        self.assertIsInstance(store.backend, SqlcipherBackend)

    def test_create_false_raises_for_unprovisioned_routed_project(self) -> None:
        """Read-only construction (create=False) against an ECS home whose
        ROUTED project has no store.enc raises StoreNotProvisionedError WITHOUT
        resolving a key or creating a store — closing the gap where a
        home-scoped presence probe read 'present' but the project-scoped
        constructor would have provisioned a DIFFERENT routed project."""
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            MemoryStore,
            StoreNotProvisionedError,
        )
        (self._home / ECS_MARKER_FILENAME).touch()
        with patch.dict(os.environ, {'DAECORE_PROJECT_ID': 'ghost'}):
            with self.assertRaises(StoreNotProvisionedError):
                MemoryStore(self._config, create=False)
            # Nothing provisioned as a side effect (no key sealed, no store).
            self.assertFalse(
                (self._home / 'projects' / 'ghost' / 'store.enc').exists()
            )

    def test_create_false_forwards_get_only_to_keystore_for_existing_store(self) -> None:
        """An EXISTING-store read under create=False must resolve the key
        GET-ONLY. `create=False` has to be forwarded to `keystore.resolve_key`
        so a higher-priority tier that only became available AFTER the store was
        sealed (e.g. TPM appearing on a store first keyed via the OS keychain)
        cannot MINT a fresh key, win the tier order, and lock the store out. The
        store-absent short-circuit does not cover this: here the store exists, so
        resolution actually runs and the create flag must ride through."""
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            _load_ecs_marker_and_resolve_key,
        )
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        (self._home / ECS_MARKER_FILENAME).touch()
        # A single PROVISIONED project so auto-routing is unambiguous and the
        # create=False store-absent short-circuit does NOT fire.
        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / 'store.enc').touch()

        captured: dict = {}

        def fake_resolve(**kwargs):
            captured.update(kwargs)
            return KeystoreVerdict(
                backend=KeystoreBackend.OS_KEYCHAIN, key=b'\x05' * 32,
            )

        from daecore.security import sqlcipher_keystore as _keystore
        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop('DAECORE_PROJECT_ID', None)
                result = _load_ecs_marker_and_resolve_key(
                    self._config, create=False,
                )
        finally:
            _keystore.resolve_key = original

        self.assertIsNotNone(result, 'existing store must resolve, not bail')
        self.assertIs(
            captured.get('create'), False,
            'create=False must be forwarded to keystore.resolve_key so an '
            'existing-store read is get-only and never mints a replacement key',
        )
        self.assertIs(
            captured.get('existing_store'), True,
            'an existing routed store must be identified to the keychain tier',
        )

    def test_default_create_true_forces_get_only_over_existing_store(self) -> None:
        """F1 regression: a bare MemoryStore(config) (create=True default)
        over an EXISTING store.enc must never mint a replacement key, even
        in the scenario where the resolver would otherwise mint (namespaced
        + legacy both miss). Forwarding the caller's create=True unchanged
        here would let a higher-priority tier that only became available
        AFTER the store was sealed MINT a fresh key, win the tier order,
        and render the existing store.enc PERMANENTLY unreadable. The fix
        forces get-only whenever the store already exists, regardless of
        what the caller passed -- so construction must fail closed
        (EcsRequiredButUnavailableError) rather than mint."""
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

        master_key = b'\x30' * 32
        self._create_encrypted_store(master_key)
        (self._home / ECS_MARKER_FILENAME).touch()

        captured: dict = {}

        def fake_resolve(**kwargs):
            captured.update(kwargs)
            # A genuinely get-only resolution finding nothing (namespaced
            # and legacy keychain entries both miss) -- the realistic
            # outcome of a get-only resolve on a host where the fix did
            # NOT force create=False would instead be a MINT.
            return KeystoreVerdict(backend=KeystoreBackend.UNAVAILABLE, key=None)

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            with self.assertRaises(EcsRequiredButUnavailableError):
                MemoryStore(self._config)
        finally:
            _keystore.resolve_key = original

        self.assertIs(
            captured.get('create'), False,
            'a default MemoryStore(config) (create=True) over an EXISTING '
            'store must force create=False through to resolve_key -- '
            'minting a fresh key over an existing store would render it '
            'permanently unreadable',
        )
        self.assertIs(captured.get('existing_store'), True)

    def test_default_create_true_over_existing_store_reaches_real_resolver_get_only(
        self,
    ) -> None:
        """Same regression, exercised through the REAL sqlcipher_keystore.
        resolve_key (not mocked at the store.py boundary): both the TPM and
        OS-keychain tiers are stubbed to fall through (no real keychain /
        DPAPI touched), so resolve_key would normally escalate to the
        MACHINE_DERIVED tier and then refuse (encryption required, weak
        tier not allowed without the explicit opt-out env var) -- this
        proves the create=False force threads all the way through the real
        resolver's tier chain, not just a store.py-level mock."""
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            EcsRequiredButUnavailableError,
            MemoryStore,
        )
        from daecore.security import sqlcipher_keystore as sk

        master_key = b'\x41' * 32
        self._create_encrypted_store(master_key)
        (self._home / ECS_MARKER_FILENAME).touch()

        keychain_calls: list = []

        def _tpm_none(**kwargs):
            return None

        def _keychain_none(**kwargs):
            keychain_calls.append(kwargs)
            return None

        with patch.object(sk, '_try_tpm_backend', _tpm_none), \
                patch.object(sk, '_try_os_keychain_backend', _keychain_none):
            with self.assertRaises(EcsRequiredButUnavailableError):
                MemoryStore(self._config)

        self.assertTrue(keychain_calls, 'the OS keychain tier must be consulted')
        self.assertIs(
            keychain_calls[-1].get('create'), False,
            'a default MemoryStore(config) (create=True) over an EXISTING '
            'store must reach the real resolver with create=False',
        )

    def test_fresh_home_default_create_true_still_forwards_create_true(self) -> None:
        """Regression guard: the store_exists gate must not block fresh
        minting. A genuinely fresh encryption-enabled home (no existing
        store.enc) must still forward create=True unchanged so first-time
        provisioning mints normally."""
        from daecore.memory.store import MemoryStore
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        self._config.security = types.SimpleNamespace(encrypt_at_rest=True)
        captured: dict = {}
        sentinel_master = b'\x31' * 32

        def fake_resolve(**kwargs):
            captured.update(kwargs)
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM, key=sentinel_master,
            )

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store = MemoryStore(self._config)
        finally:
            _keystore.resolve_key = original

        self.assertEqual(store.backend_kind, 'sqlcipher')
        self.assertIs(
            captured.get('create'), True,
            'a genuinely fresh home (no existing store.enc) must still '
            'mint normally',
        )
        self.assertIs(captured.get('existing_store'), False)

    def _create_encrypted_store(self, master_key: bytes) -> None:
        from daecore.security.keys import derive_project_key
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema

        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True, exist_ok=True)
        key = derive_project_key(master_key, 'default')
        conn = open_encrypted_db(project_dir / 'store.enc', key)
        try:
            init_encrypted_schema(conn)
        finally:
            conn.close()

    def test_legacy_key_promotes_only_after_existing_store_validates(self) -> None:
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore
        from daecore.security import keychain_common
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        master_key = b'\x19' * 32
        self._create_encrypted_store(master_key)
        (self._home / ECS_MARKER_FILENAME).touch()

        with patch.object(
            _keystore,
            'resolve_key',
            return_value=KeystoreVerdict(
                backend=KeystoreBackend.OS_KEYCHAIN,
                key=master_key,
                legacy_source=True,
            ),
        ), patch.object(
            keychain_common, 'promote_legacy_key', return_value=True,
        ) as promote:
            store = MemoryStore(self._config)
            try:
                self.assertIsNotNone(store.backend._conn)
                promote.assert_called_once_with()
            finally:
                store.backend.close()

    def test_wrong_legacy_key_never_promotes(self) -> None:
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore
        from daecore.security import keychain_common
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )
        from daecore.storage.encrypted import EncryptedDbUnavailable

        self._create_encrypted_store(b'\x20' * 32)
        (self._home / ECS_MARKER_FILENAME).touch()

        with patch.object(
            _keystore,
            'resolve_key',
            return_value=KeystoreVerdict(
                backend=KeystoreBackend.OS_KEYCHAIN,
                key=b'\x21' * 32,
                legacy_source=True,
            ),
        ), patch.object(
            keychain_common, 'promote_legacy_key', return_value=True,
        ) as promote:
            with self.assertRaises(EncryptedDbUnavailable):
                MemoryStore(self._config)

        promote.assert_not_called()


class ResolveProjectDirAutoRoutingTests(unittest.TestCase):
    """_resolve_project_dir_for_auto_route ambiguity guard.

    Tests exercise the helper directly to avoid the keystore + SqlcipherBackend
    machinery needed for full MemoryStore construction with multiple stores.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._home, ignore_errors=True)

    def _make_store_enc(self, project_id: str) -> Path:
        """Create a <home>/projects/<id>/store.enc stub for testing."""
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / 'store.enc').touch()
        return project_dir

    def test_multi_project_auto_route_raises_without_explicit_project_id(self) -> None:
        """Two store.enc files + no explicit id → EcsRequiredButUnavailableError."""
        from daecore.memory.store import (
            EcsRequiredButUnavailableError,
            _resolve_project_dir_for_auto_route,
        )
        self._make_store_enc('alpha')
        self._make_store_enc('beta')

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            with self.assertRaises(EcsRequiredButUnavailableError) as ctx:
                _resolve_project_dir_for_auto_route(self._home, self._config)

        self.assertIn(
            'DAECORE_PROJECT_ID', str(ctx.exception),
            'error message must name DAECORE_PROJECT_ID so the operator '
            'knows how to resolve the ambiguity',
        )

    def test_multi_project_auto_route_uses_config_project_id(self) -> None:
        """Two store.enc files + config.project_id='beta' → routes to beta."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        self._make_store_enc('alpha')
        beta_dir = self._make_store_enc('beta')

        config = types.SimpleNamespace(
            memory_root=self._memory_dir,
            repo_root=self._home,
            project_id='beta',
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            result = _resolve_project_dir_for_auto_route(self._home, config)

        self.assertEqual(result, beta_dir)

    def test_multi_project_auto_route_uses_env_project_id(self) -> None:
        """Two store.enc files + DAECORE_PROJECT_ID=alpha → routes to alpha."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        alpha_dir = self._make_store_enc('alpha')
        self._make_store_enc('beta')

        with patch.dict(os.environ, {'DAECORE_PROJECT_ID': 'alpha'}):
            result = _resolve_project_dir_for_auto_route(self._home, self._config)

        self.assertEqual(result, alpha_dir)

    def test_single_project_auto_route_still_works(self) -> None:
        """Regression: exactly one store.enc → auto-routes without error."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        only_dir = self._make_store_enc('solo')

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            result = _resolve_project_dir_for_auto_route(self._home, self._config)

        self.assertEqual(result, only_dir)

    def test_explicit_project_id_for_nonexistent_project_uses_lazy_target(self) -> None:
        """Explicit id with no matching dir on disk → lazy target path returned."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        # No projects dir at all — nothing on disk.
        config = types.SimpleNamespace(
            memory_root=self._memory_dir,
            repo_root=self._home,
            project_id='ghost',
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            result = _resolve_project_dir_for_auto_route(self._home, config)

        expected = self._home / 'projects' / 'ghost'
        self.assertEqual(result, expected)
        # Lazy target — the directory need not exist yet.
        self.assertFalse(result.exists())


class MemoryStoreRecoveryReadOnlyTests(unittest.TestCase):
    """MemoryStore(recovery_ro=True): F5 primitive.

    Read-only construction over a home the active filesystem guard would
    otherwise refuse, without ever minting a key or writing to the
    keychain. Every test uses a mkdtemp home; the real ``~/.daecore`` and
    the real OS keychain are never touched.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._home, ignore_errors=True)

    def _seed_encrypted_store(self, master_key: bytes) -> None:
        from daecore.security.keys import derive_project_key
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema

        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True, exist_ok=True)
        key = derive_project_key(master_key, 'default')
        conn = open_encrypted_db(project_dir / 'store.enc', key)
        try:
            init_encrypted_schema(conn)
        finally:
            conn.close()

    def test_recovery_ro_skips_active_guard_and_opens_read_only(self) -> None:
        """A home the active guard refuses still opens under recovery_ro
        (bypassing the guard, mode='recovery-ro'); a write attempt through
        the resulting connection is refused."""
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )
        from daecore.storage import encrypted as _encrypted
        from daecore.storage import fs_safety

        master_key = b'\x50' * 32
        self._seed_encrypted_store(master_key)
        (self._home / ECS_MARKER_FILENAME).touch()

        def fake_resolve(**kwargs):
            return KeystoreVerdict(backend=KeystoreBackend.TPM, key=master_key)

        def _refuse(*_args, **_kwargs):
            raise fs_safety.StoreFsUnsafeError('synthetic: unsafe for active use')

        original_resolve = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            with patch.object(fs_safety, 'ensure_active_store_fs', _refuse):
                # Active (default) construction is refused by the guard.
                with self.assertRaises(fs_safety.StoreFsUnsafeError):
                    MemoryStore(self._config)
                # recovery_ro bypasses the guard and opens read-only.
                store = MemoryStore(self._config, recovery_ro=True)
        finally:
            _keystore.resolve_key = original_resolve

        try:
            self.assertEqual(store.backend_kind, 'sqlcipher')
            self.assertEqual(store.backend._mode, 'recovery-ro')
            with self.assertRaises(_encrypted._sqlcipher.DatabaseError):
                store.backend.write_records({})
        finally:
            store.backend.close()

    def test_recovery_ro_never_mints_over_absent_store(self) -> None:
        """recovery_ro over a project with no store.enc yet must fail
        closed before ever consulting the keystore -- never mint."""
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            MemoryStore,
            StoreNotProvisionedError,
        )
        from daecore.security import sqlcipher_keystore as _keystore

        (self._home / ECS_MARKER_FILENAME).touch()
        calls: list = []

        def fake_resolve(**kwargs):
            calls.append(kwargs)
            raise AssertionError('resolve_key must not be called in this scenario')

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            with self.assertRaises(StoreNotProvisionedError):
                MemoryStore(self._config, recovery_ro=True)
        finally:
            _keystore.resolve_key = original
        self.assertEqual(
            calls, [],
            'recovery_ro over an absent store must never consult the keystore',
        )

    def test_safe_home_default_recovery_ro_false_behavior_unchanged(self) -> None:
        """Default (recovery_ro=False) construction on a SAFE home is
        unaffected: active mode, normal writes succeed."""
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        master_key = b'\x51' * 32
        self._seed_encrypted_store(master_key)
        (self._home / ECS_MARKER_FILENAME).touch()

        def fake_resolve(**kwargs):
            return KeystoreVerdict(backend=KeystoreBackend.TPM, key=master_key)

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store = MemoryStore(self._config)
        finally:
            _keystore.resolve_key = original
        try:
            self.assertEqual(store.backend_kind, 'sqlcipher')
            self.assertIsInstance(store.backend, SqlcipherBackend)
            self.assertEqual(store.backend._mode, 'active')
            _remember_typed(
                store, 'safe-home unchanged behavior probe', ['observation'],
            )
        finally:
            store.backend.close()


if __name__ == '__main__':
    unittest.main()


class BareDeclaredTypesProvenanceTests(unittest.TestCase):
    """A bare ``types=`` without posteriors never routes but IS provenance.

    Classify-only writes ignore caller-declared facets for routing; the
    label must survive in ``declared_types`` (provenance) instead of being
    silently dropped -- the legacy-WAL drain path forwards exactly this
    shape.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(
            lambda: shutil.rmtree(self._home, ignore_errors=True))

    def test_bare_types_land_in_declared_types_not_routing(self) -> None:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        with patch(
            'daecore.memory.engine._get_write_classifier', return_value=None,
        ):
            rec = store.remember('a free-form body', types=['trap'])
        self.assertEqual(rec.types, ['observation'])
        self.assertEqual(rec.declared_types, ['trap'])

    def test_explicit_declared_types_win_over_bare_types(self) -> None:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        with patch(
            'daecore.memory.engine._get_write_classifier', return_value=None,
        ):
            rec = store.remember(
                'a free-form body', types=['trap'],
                declared_types=['legacy-label'],
            )
        self.assertEqual(rec.declared_types, ['legacy-label'])
