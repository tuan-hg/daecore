"""MemoryStore construction invariants for the mandatory encrypted store.

The canonical store is always SQLCipher — there is no plaintext fallback and
no routing marker. These tests pin the construction contract: fresh homes
provision ``store.enc`` with no plaintext residue, read-only construction
never provisions, and key resolution is forced GET-ONLY whenever a store
already exists (minting a replacement key over an existing store would render
it permanently unreadable).

Also covers the global-memory location rule: other project-scoped stores and
the retired ``DAECORE_PROJECT_ID`` environment variable cannot partition or
redirect generated memory.

Every test builds its home under ``tmp_path``, so the operator's live
``~/.daecore`` is never touched.
"""
from __future__ import annotations

import os
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from tests._helpers.evidence_ids import mem_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    ).record


class _IsolatedHome:
    """Each test owns a home under ``tmp_path``. Location resolution anchors to
    the home derived from ``config.memory_root.parent``, so the config is shaped
    with ``memory_root=<home>/memory``."""

    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path):
        self._home = tmp_path
        self._memory_dir = tmp_path / 'memory'
        self._memory_dir.mkdir()
        self._config = types.SimpleNamespace(memory_root=self._memory_dir, repo_root=tmp_path)

    def _patched_master(self, master_key: bytes):
        """Pin both key-material entries to one master for this construction."""
        from contextlib import ExitStack

        from daecore.security import key_material as km

        pinned = km.MasterKey(master_key, km.ProviderId.OS_KEYCHAIN)
        stack = ExitStack()
        stack.enter_context(patch.object(km, 'resolve_master', lambda **_k: pinned))
        stack.enter_context(patch.object(km, 'bootstrap_master', lambda *_a, **_k: pinned))
        return stack


class StoreConstructionTests(_IsolatedHome):
    """Construction invariants for the mandatory encrypted canonical store."""

    def _create_encrypted_store(self, master_key: bytes) -> None:
        from daecore.memory.canonical.store_schema import init_encrypted_schema
        from daecore.security.key_material import derive_project_key
        from daecore.storage.database import open_encrypted_db

        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True, exist_ok=True)
        key = derive_project_key(master_key, 'default')
        conn = open_encrypted_db(project_dir / 'store.enc', key)
        try:
            init_encrypted_schema(conn)
        finally:
            conn.close()

    def test_fresh_home_provisions_encrypted_store(self) -> None:
        """A fresh home provisions store.enc and leaves no plaintext residue."""
        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        try:
            _remember_typed(store, 'fresh encrypted default probe', ['observation'])
            assert isinstance(store.backend, SqlcipherBackend)
            assert (self._home / 'projects' / 'default' / 'store.enc').is_file()
            assert not (self._memory_dir / 'records.jsonl').exists(), 'fresh encrypted homes must not create plaintext residue'
        finally:
            store.backend.close()

    def test_a_master_provisioned_before_the_store_file_is_reused(self) -> None:
        """A key may legitimately predate the first memory store file."""
        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.memory.store import MemoryStore, ensure_master_key_provisioned
        from daecore.security import key_material as km

        master, store_dir = b'\x17' * 32, self._home / 'projects' / 'default'
        with self._patched_master(master), patch.object(
            km, 'bootstrap_master', wraps=km.bootstrap_master,
        ) as resolve:
            ensure_master_key_provisioned(self._config)
            resolve.assert_called_once_with(config=self._config, home=self._home)
            assert not (store_dir / 'store.enc').exists()
            store = MemoryStore(self._config)
            try:
                _remember_typed(store, 'a memory under the provisioned master', ['observation'])
            finally:
                store.backend.close()
        # The store it then opens is keyed by that master's fixed-domain project key:
        # the backend opens lazily, so read through it to prove the key decrypts.
        reopened = SqlcipherBackend(store_dir, km.derive_project_key(master, 'default'))
        try:
            assert reopened.record_revision() > 0
        finally:
            reopened.close()

    def test_create_false_raises_for_unprovisioned_global_store(self) -> None:
        """Read-only construction never provisions the global store."""
        from daecore.memory.store import (
            MemoryStore,
            StoreNotProvisionedError,
        )
        with pytest.raises(StoreNotProvisionedError):
            MemoryStore(self._config, create=False)
        # Nothing provisioned as a side effect (no key sealed, no store).
        assert not (self._home / 'projects' / 'default' / 'store.enc').exists()

    def test_construction_over_an_existing_store_fails_closed_rather_than_minting(
        self,
    ) -> None:
        """Minting over a sealed store would make it permanently unreadable.

        A bare ``MemoryStore(config)`` defaults to ``create=True``. Over an
        existing ``store.enc`` whose key cannot be resolved, construction must
        refuse rather than provision a replacement.
        """
        from daecore.memory.store import (
            EcsRequiredButUnavailableError,
            MemoryStore,
        )
        from daecore.security import key_material as km

        self._create_encrypted_store(b'\x30' * 32)

        def refuse(*_args, **_kwargs):
            raise km.KeyMaterialUnavailableError('synthetic: provider unavailable')

        with patch.object(km, 'resolve_master', refuse), \
                patch.object(km, 'bootstrap_master', refuse):
            with pytest.raises(EcsRequiredButUnavailableError):
                MemoryStore(self._config)

        assert (self._home / 'projects' / 'default' / 'store.enc').is_file(), 'the existing store must survive a refused construction'

    def test_an_existing_store_reads_through_get_only_resolution(self) -> None:
        """An existing store resolves; it never enters the provisioning path."""
        from daecore.memory.store import MemoryStore
        from daecore.security import key_material as km

        master = b'\x41' * 32
        self._create_encrypted_store(master)
        minted: list[str] = []

        def never(*_args, **_kwargs):
            minted.append('bootstrap')
            raise AssertionError('an existing store must never provision')

        with patch.object(
            km, 'resolve_master',
            lambda **_k: km.MasterKey(master, km.ProviderId.OS_KEYCHAIN),
        ), patch.object(km, 'bootstrap_master', never):
            store = MemoryStore(self._config)
            try:
                # A real read proves the resolved key opens the independently
                # seeded store; a different derivation cannot pass silently.
                assert store.list_records() == []
            finally:
                store.close()
        assert minted == []


class GlobalMemoryStoreRoutingTests(_IsolatedHome):
    """Generated memory always resolves to one installation-global store."""

    def _make_store_enc(self, project_id: str) -> Path:
        """Create a <home>/projects/<id>/store.enc stub for testing."""
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / 'store.enc').touch()
        return project_dir

    def test_other_project_stores_never_make_memory_routing_ambiguous(self) -> None:
        from daecore.memory.canonical.location import resolve_memory_store_location

        self._make_store_enc('alpha')
        self._make_store_enc('beta')

        assert resolve_memory_store_location(self._config).store_dir == self._home / 'projects' / 'default'

    def test_environment_project_id_cannot_partition_memory(self) -> None:
        from daecore.memory.canonical.location import resolve_memory_store_location

        self._make_store_enc('alpha')
        self._make_store_enc('beta')

        with patch.dict(os.environ, {'DAECORE_PROJECT_ID': 'alpha'}):
            result = resolve_memory_store_location(self._config).store_dir

        assert result == self._home / 'projects' / 'default'

    def test_global_memory_store_uses_one_lazy_target(self) -> None:
        from daecore.memory.canonical.location import resolve_memory_store_location

        expected = self._home / 'projects' / 'default'
        assert resolve_memory_store_location(self._config).store_dir == expected
        # Lazy target — the directory need not exist yet.
        assert not expected.exists()

    def test_resolved_home_and_config_share_the_same_store_layout(self) -> None:
        from daecore.memory.canonical.location import (
            memory_store_location_for_home,
            resolve_memory_store_location,
        )

        from_home = memory_store_location_for_home(self._home)
        from_config = resolve_memory_store_location(self._config)
        assert from_home.home == from_config.home
        assert from_home.store_dir == from_config.store_dir
        assert from_home.repo_root is None


class MemoryStoreRecoveryReadOnlyTests(_IsolatedHome):
    """MemoryStore(recovery_ro=True): F5 primitive.

    Read-only construction over a home the active filesystem guard would
    otherwise refuse, without ever minting a key or writing to the
    keychain. Every test uses a mkdtemp home; the real ``~/.daecore`` and
    the real OS keychain are never touched.
    """

    def _seed_encrypted_store(self, master_key: bytes) -> None:
        from daecore.memory.canonical.store_schema import init_encrypted_schema
        from daecore.security.key_material import derive_project_key
        from daecore.storage.database import open_encrypted_db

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
        from daecore_core import sqlcipher

        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.memory.store import MemoryStore
        from daecore.storage import database

        master_key = b'\x50' * 32
        self._seed_encrypted_store(master_key)

        def _refuse(*_args, **_kwargs):
            raise database.StoreFsUnsafeError('synthetic: unsafe for active use')

        with self._patched_master(master_key):
            with patch.object(database, 'ensure_active_store_fs', _refuse):
                # Active (default) construction is refused by the guard.
                with pytest.raises(database.StoreFsUnsafeError):
                    MemoryStore(self._config)
                # recovery_ro bypasses the guard and opens read-only.
                store = MemoryStore(self._config, recovery_ro=True)

        try:
            assert isinstance(store.backend, SqlcipherBackend)
            assert store.backend._mode == 'recovery-ro'
            with pytest.raises(sqlcipher.DatabaseError):
                store.backend.enqueue_projection(mem_ref('recovery_probe'))
        finally:
            store.backend.close()

    def test_recovery_ro_never_mints_over_absent_store(self) -> None:
        """recovery_ro over a project with no store.enc must fail closed
        before ever consulting key material -- never mint."""
        from daecore.memory.store import (
            MemoryStore,
            StoreNotProvisionedError,
        )
        from daecore.security import key_material as km

        calls: list = []

        def never(*_args, **_kwargs):
            calls.append('consulted')
            raise AssertionError('key material must not be consulted here')

        with patch.object(km, 'resolve_master', never), \
                patch.object(km, 'bootstrap_master', never):
            with pytest.raises(StoreNotProvisionedError):
                MemoryStore(self._config, recovery_ro=True)

        assert calls == [], 'recovery_ro over an absent store must never consult key material'

    def test_safe_home_default_recovery_ro_false_behavior_unchanged(self) -> None:
        """Default (recovery_ro=False) construction on a SAFE home is
        unaffected: active mode, normal writes succeed."""
        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.memory.store import MemoryStore

        master_key = b'\x51' * 32
        self._seed_encrypted_store(master_key)

        with self._patched_master(master_key):
            store = MemoryStore(self._config)
        try:
            assert isinstance(store.backend, SqlcipherBackend)
            assert store.backend._mode == 'active'
            _remember_typed(
                store, 'safe-home unchanged behavior probe', ['observation'],
            )
        finally:
            store.backend.close()


class BareDeclaredTypesProvenanceTests(_IsolatedHome):
    """A bare ``content_types=`` without posteriors never routes but is provenance.

    Classify-only writes ignore caller-declared facets for routing; the
    label must survive in ``declared_types`` (provenance) instead of being
    silently dropped -- the legacy-WAL drain path forwards exactly this
    shape.
    """

    def test_bare_types_land_in_declared_types_not_routing(self) -> None:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        rec = store.remember('a free-form body', content_types=['trap']).record
        assert rec.content_types == ['observation']
        assert rec.declared_types == ['trap']

    def test_explicit_declared_types_win_over_bare_types(self) -> None:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        rec = store.remember(
            'a free-form body', content_types=['trap'],
            declared_types=['legacy-label'],
        ).record
        assert rec.declared_types == ['legacy-label']
