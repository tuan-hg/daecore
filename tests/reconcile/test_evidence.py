"""Evidence-read tests for the reconcile planning module.

Real I/O against an isolated index and store: stored-fingerprint reads,
the classifier split-brain rule, subject eligibility, and the read-only
store probe contract."""
from __future__ import annotations

from argparse import Namespace

import pytest

from daecore import reconcile as rc
from daecore.cli.common import _load_config
from daecore.reconcile import plan_reconciliations

_EMPTY_INDEX_FINGERPRINTS = dict.fromkeys((
    'schema_version', 'embedder_fingerprint', 'embed_compat_contract',
    'corpus_embed_provider', 'corpus_embed_realization',
    'query_embed_realization', 'classifier_version',
))

@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Keep read-only drift probes away from the operator's real home."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


# --- stored fingerprints: real I/O against an isolated index + store ---------

def _fp_args(tmp_path, monkeypatch):
    from tests._authority_fixtures import write_authority

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'mem'))
    write_authority(
        home,
        top_level=(
            '[index]\n'
            f'path = "{(tmp_path / "index.db").as_posix()}"'
        ),
    )
    # These probes exercise real store/index I/O; resolve keys from a fixed
    # test verdict so no real TPM/OS keychain is ever consulted.
    from daecore.security import key_material as keystore
    from daecore.security.key_material import MasterKey, ProviderId
    from daecore.storage.index import key as index_key
    # Both entry points must yield the same key: pinning only one lets a
    # bootstrap mint a different master and the store then fails to open.
    pinned = MasterKey(b'k' * 32, ProviderId.WINDOWS_DPAPI)
    monkeypatch.setattr(keystore, 'resolve_master', lambda *_a, **_k: pinned)
    monkeypatch.setattr(keystore, 'bootstrap_master', lambda *_a, **_k: pinned)
    index_key.clear_index_key_cache()
    return Namespace()


def _seed_store_meta(config, key, value):
    """Seed one store-meta anchor under the registered internal writer."""
    from daecore.memory.facet_restamp import write_store_meta
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
        initiator=Initiator.INTERNAL,
    ):
        store = MemoryStore(config)
        try:
            write_store_meta(store, key, value)
        finally:
            store.close()


def _seed_store_record(config):
    """Create one real memory identity under the canonical mutation owner."""
    from daecore.memory.store import MemoryStore
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
        initiator=Initiator.INTERNAL,
    ):
        store = MemoryStore(config)
        try:
            store.remember('A stored memory requires classifier reconciliation.')
        finally:
            store.close()


def test_stored_fingerprints_no_index_yields_none_fingerprints(tmp_path, monkeypatch):
    args = _fp_args(tmp_path, monkeypatch)
    fp = rc.stored_fingerprints_for(_load_config(args))
    assert fp == _EMPTY_INDEX_FINGERPRINTS
    assert not (tmp_path / 'mem').exists()
    assert not (tmp_path / 'index.db').exists()


def test_stored_fingerprints_degrades_when_store_filesystem_is_unsafe(
    tmp_path,
    monkeypatch,
):
    import daecore.memory.store as memory_store
    from daecore import paths
    from daecore.storage.database.fs_safety import StoreFsUnsafeError

    args = _fp_args(tmp_path, monkeypatch)
    monkeypatch.setattr(paths, 'store_presence', lambda _config: ('present', None))
    opens = []

    def refuse(*_args, **_kwargs):
        opens.append(True)
        raise StoreFsUnsafeError('rule=drive-remote')

    monkeypatch.setattr(memory_store, 'MemoryStore', refuse)

    fingerprints = rc.stored_fingerprints_for(_load_config(args))

    assert fingerprints == _EMPTY_INDEX_FINGERPRINTS
    assert opens == [True]


def test_old_index_plans_its_schema_rebuild_before_current_population_queries(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections, metadata, schema

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        conn.execute('DROP TABLE chunk_parents')
        metadata.set_meta(conn, 'schema_version', str(schema.SCHEMA_VERSION - 1))
        conn.commit()
    finally:
        conn.close()
    plan = rc.plan_current(config)
    assert [(rule.name, rule.command) for rule in plan] == [('schema', ['refresh', '--all'])]


def test_stored_fingerprints_reads_agreeing_classifier_version(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections, metadata, schema
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        metadata.set_meta(conn, 'schema_version', str(schema.SCHEMA_VERSION))
        metadata.set_meta(conn, 'embedder_fingerprint', 'embed-fp')
        metadata.set_meta(conn, 'classifier_version', 'clf-v1')
        conn.commit()
    finally:
        conn.close()
    _seed_store_meta(config, 'classifier_version', 'clf-v1')

    fp = rc.stored_fingerprints_for(_load_config(args))
    assert fp == {
        **_EMPTY_INDEX_FINGERPRINTS,
        'schema_version': str(schema.SCHEMA_VERSION),
        'embedder_fingerprint': 'embed-fp',
        'classifier_version': 'clf-v1',
    }


def test_stored_fingerprints_split_brain_forces_mismatch(tmp_path, monkeypatch):
    """Index says clf-v1, store still says clf-v0 (a prior reclassify crashed
    between the two anchor writes) -- must read as a mismatch, never as
    "current", so the classifier rule re-fires and both sides converge."""
    from daecore.storage.index import chunk_projection, connections, metadata
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        metadata.set_meta(conn, 'classifier_version', 'clf-v1')
        conn.commit()
    finally:
        conn.close()
    _seed_store_meta(config, 'classifier_version', 'clf-v0')

    fp = rc.stored_fingerprints_for(_load_config(args))
    assert fp['classifier_version'] is None


def test_stored_fingerprints_no_index_trusts_store_classifier_anchor(tmp_path, monkeypatch):
    """Regression: a memory-only workspace with NO corpus index must trust the
    store-side classifier anchor alone. `_anchor_classifier_version` skips the
    index write when no index exists (and `refresh` never writes a classifier
    anchor), so requiring index==store here would be permanently unsatisfiable
    -- re-firing `memory reclassify` on every update and growing its backup set.
    Once a reclassify has written the store anchor, the fingerprint must read
    THAT value (not None), so a no-change update plans zero classifier
    reconciles."""
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    assert not config.index_path.exists()  # memory-only: no corpus index
    _seed_store_meta(config, 'classifier_version', 'clf-v1')

    fp = rc.stored_fingerprints_for(_load_config(args))
    # Trusts the store anchor rather than collapsing to None (the pre-fix bug).
    assert fp['classifier_version'] == 'clf-v1'
    # schema/embedder stay None (no index to read them from) -- those self-heal
    # via the index `refresh` builds; only the classifier axis could get stuck.
    assert fp['schema_version'] is None
    assert fp['embedder_fingerprint'] is None


# --- eligibility: absence is not drift ---------------------------------------


def test_eligible_rules_empty_home_plans_nothing(tmp_path, monkeypatch):
    """A never-installed home (no index, no store) is eligible for NO rules:
    there is nothing to converge, so a fresh system must not read as drifted
    (the pre-fix behavior planned refresh + reclassify on an empty home)."""
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    assert rc.eligible_rules(config) == ()


def test_eligible_rules_index_only_excludes_classifier(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    names = [r.name for r in rc.eligible_rules(config)]
    assert names == ['schema', 'embedder', 'embedding-compatibility', 'corpus-embedding-provider', 'corpus-embedding-realization', 'query-embedding-realization']


def test_eligible_rules_store_only_excludes_index_rules(tmp_path, monkeypatch):
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    _seed_store_record(config)
    _seed_store_meta(config, 'classifier_version', 'clf-v1')
    names = [r.name for r in rc.eligible_rules(config)]
    assert names == ['classifier']


def test_eligible_rules_empty_store_excludes_classifier(tmp_path, monkeypatch):
    """Daemon startup may provision the authority before any memory exists.

    A database file with zero records has nothing to restamp, so its missing
    classifier anchor is not operator migration work.
    """
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    _seed_store_meta(config, 'some_other_key', 'present')

    assert rc.eligible_rules(config) == ()


def test_eligible_rules_split_brain_failsafe_still_fires(tmp_path, monkeypatch):
    """Eligibility must not weaken the None-anchor fail-safe: when the subject
    EXISTS but its anchor is missing/mismatched, the rule still plans."""
    from daecore.storage.index import chunk_projection, connections
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    rules = rc.eligible_rules(config)
    stored = rc.stored_fingerprints_for(_load_config(args))
    package = rc.package_fingerprints(rules)
    plan = plan_reconciliations(stored, package, rules=rules)
    # init_schema stamps schema_version (matches the package), but the
    # embedder anchor is absent — the None-mismatch fail-safe still plans it.
    assert [r.name for r in plan] == ['embedder']

def test_package_fingerprints_threads_config_to_embedder():
    """Package fingerprints use resolved config, not ambient workspace env."""
    from types import SimpleNamespace

    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.reconcile import RECONCILE_RULES

    embedder_rule = next(r for r in RECONCILE_RULES if r.name == 'embedder')
    cfg = SimpleNamespace(embedder_model='explicit-model-xyz')
    fps = rc.package_fingerprints((embedder_rule,), cfg)
    expected = embed_model_fingerprint('explicit-model-xyz')
    assert fps['embedder_fingerprint'] == expected


def test_store_classifier_probe_opens_read_only(monkeypatch):
    """The classifier fingerprint probe (boot, update handoff, readiness)
    must open the store in the stronger read-only mode so it never mutates
    security or storage state (create=False alone still opens writable)."""
    import daecore.memory.store as memory_store
    from daecore.memory import facet_restamp

    captured = {}

    class _FakeStore:
        def __init__(self, config, **kwargs):
            captured.update(kwargs)

        def close(self):
            captured['closed'] = True

    monkeypatch.setattr('daecore.paths.store_presence', lambda _c: ('present', None))
    monkeypatch.setattr(memory_store, 'MemoryStore', _FakeStore)
    monkeypatch.setattr(
        facet_restamp, 'read_store_meta', lambda _s: {'classifier_version': 'v1'},
    )
    result = rc.store_classifier_state(object())
    assert result == ('v1', True)
    assert captured.get('create') is False
    assert captured.get('recovery_ro') is True
    assert captured.get('closed') is True


def test_path_probes_never_open_the_store(tmp_path, monkeypatch):
    """The CLI drift pass and the convergence short-circuit run on every boot,
    so they may ask what exists on disk but must not unseal the store to do it.
    """
    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    _seed_store_meta(config, 'some_other_key', 'present')

    from daecore.memory import store as store_module

    def _refuse_open(self, *a, **kw):
        raise AssertionError('a path probe opened the memory store')

    monkeypatch.setattr(store_module.MemoryStore, '__init__', _refuse_open)

    assert rc.subjects_on_disk(config) == frozenset({'store'})
    index_rules = tuple(rule for rule in rc.RECONCILE_RULES if rule.subject == 'index')
    assert rc.eligible_rules(config, index_rules) == ()

