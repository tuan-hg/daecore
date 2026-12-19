"""Evidence-read tests for the reconcile planning module.

Real I/O against an isolated index and store: stored-fingerprint reads,
index eligibility, and the contract that drift probes never open the store."""
from __future__ import annotations

import pytest

from daecore import reconcile as rc
from daecore.config import load_config
from daecore.reconcile import plan_reconciliations

_EMPTY_INDEX_FINGERPRINTS = dict.fromkeys((
    'schema_version', 'embedder_fingerprint', 'embed_compat_contract',
    'corpus_embed_provider', 'corpus_embed_realization',
    'query_embed_realization', 'chunking_contract_version', 'geometry_version',
    'word_rule', 'authority_geometry_hash',
))

@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Keep read-only drift probes away from the operator's real home."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


# --- stored fingerprints: real I/O against an isolated index + store ---------

def _prepare_home(tmp_path, monkeypatch):
    from tests._authority_fixtures import write_authority

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    write_authority(home)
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
            store.remember('A stored memory that owes no index migration.')
        finally:
            store.close()


def test_stored_fingerprints_no_index_yields_none_fingerprints(tmp_path, monkeypatch):
    _prepare_home(tmp_path, monkeypatch)
    fp = rc.stored_fingerprints_for(load_config())
    assert fp == _EMPTY_INDEX_FINGERPRINTS
    assert not (tmp_path / 'mem').exists()
    assert not (tmp_path / 'home' / 'index.db').exists()


def test_stored_fingerprints_never_open_the_store(tmp_path, monkeypatch):
    import daecore.memory.store as memory_store
    from daecore import paths

    _prepare_home(tmp_path, monkeypatch)
    monkeypatch.setattr(paths, 'store_presence', lambda: ('present', None))
    opens = []
    monkeypatch.setattr(memory_store, 'MemoryStore', lambda *_args, **_kwargs: opens.append(True))

    fingerprints = rc.stored_fingerprints_for(load_config())

    assert fingerprints == _EMPTY_INDEX_FINGERPRINTS
    assert opens == []


def test_old_index_plans_its_schema_rebuild(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections, metadata, schema

    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        metadata.set_meta(conn, 'schema_version', str(schema.SCHEMA_VERSION - 1))
        conn.commit()
    finally:
        conn.close()
    plan = rc.plan_current(config)
    assert [(rule.name, rule.command) for rule in plan] == [('schema', ['refresh', '--all'])]


def test_the_update_rebuilds_an_index_whose_keywords_another_rule_split(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections, metadata
    from tests._helpers.earlier_words import forget_word_rule

    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        for key, value in rc.package_fingerprints(rc.RECONCILE_RULES, config).items():
            metadata.set_meta(conn, key, value)
        conn.commit()
    finally:
        conn.close()
    assert rc.plan_current(config) == ()

    forget_word_rule(config.index_path)  # As versions before the rule had a name left it.

    assert [(rule.name, rule.command) for rule in rc.plan_current(config)] == [('word-rule', ['refresh', '--all'])]


def test_the_update_rebuilds_an_index_whose_passages_were_cut_under_other_rules(tmp_path, monkeypatch):
    from daecore.chunking.contract import passage_contract_meta
    from daecore.storage.index import chunk_projection, connections, metadata

    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    # Every marker the serving check reads names a rebuild here, so an update never starts a runtime
    # that refuses the index it inherits.
    assert {rule.meta_key: rule.command for rule in rc.RECONCILE_RULES if rule.meta_key in passage_contract_meta()} \
        == dict.fromkeys(passage_contract_meta(), ['refresh', '--all'])

    current = rc.package_fingerprints(rc.RECONCILE_RULES, config)
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        for key, value in current.items():
            metadata.set_meta(conn, key, value)
        conn.commit()
    finally:
        conn.close()
    assert rc.plan_current(config) == ()

    conn = connections.open_db(config.index_path)
    try:
        metadata.set_meta(conn, 'chunking_contract_version', '1')
        metadata.set_meta(conn, 'geometry_version', 'hybrid-token-true-parent-child.v1')
        conn.commit()
    finally:
        conn.close()
    plan = rc.plan_current(config)
    assert [(rule.name, rule.command) for rule in plan] == [('chunking-contract', ['refresh', '--all'])]


def test_stored_fingerprints_read_the_index_anchors(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections, lexical, metadata, schema
    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        metadata.set_meta(conn, 'schema_version', str(schema.SCHEMA_VERSION))
        metadata.set_meta(conn, 'embedder_fingerprint', 'embed-fp')
        conn.commit()
    finally:
        conn.close()

    fp = rc.stored_fingerprints_for(load_config())
    assert fp == {
        **_EMPTY_INDEX_FINGERPRINTS,
        'schema_version': str(schema.SCHEMA_VERSION),
        'embedder_fingerprint': 'embed-fp',
        'word_rule': lexical.WORD_RULE,
    }


# --- eligibility: absence is not drift ---------------------------------------


def test_eligible_rules_empty_home_plans_nothing(tmp_path, monkeypatch):
    """A never-installed home (no index, no store) is eligible for NO rules:
    there is nothing to converge, so a fresh system must not read as drifted."""
    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    assert rc.eligible_rules(config) == ()


def test_the_update_rebuilds_an_index_published_under_another_settings_identity(tmp_path, monkeypatch):
    from daecore.config import AUTHORITY_GEOMETRY_HASH_META
    from daecore.storage.index import chunk_projection, connections, metadata

    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    # The service refuses an index whose recorded settings identity differs from the live one,
    # so an update that changes how that identity is computed must rebuild rather than start a
    # runtime that cannot serve what it inherits.
    assert config.authority_geometry_hash
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        for key, value in rc.package_fingerprints(rc.RECONCILE_RULES, config).items():
            metadata.set_meta(conn, key, value)
        conn.commit()
    finally:
        conn.close()
    assert rc.plan_current(config) == ()

    conn = connections.open_db(config.index_path)
    try:
        metadata.set_meta(conn, AUTHORITY_GEOMETRY_HASH_META, 'f' * 64)
        conn.commit()
    finally:
        conn.close()
    assert [(rule.name, rule.command) for rule in rc.plan_current(config)] == [
        ('authority-geometry', ['refresh', '--all'])]


def test_eligible_rules_with_an_index_are_every_rule(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections
    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    names = [r.name for r in rc.eligible_rules(config)]
    assert names == ['schema', 'embedder', 'embedding-compatibility', 'corpus-embedding-provider',
                     'corpus-embedding-realization', 'query-embedding-realization', 'chunking-contract',
                     'passage-geometry', 'word-rule', 'authority-geometry']


def test_a_store_without_an_index_owes_no_migration(tmp_path, monkeypatch):
    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    _seed_store_record(config)

    assert rc.eligible_rules(config) == ()
    assert rc.plan_current(config) == ()


def test_eligible_rules_split_brain_failsafe_still_fires(tmp_path, monkeypatch):
    """Eligibility must not weaken the None-anchor fail-safe: when the index
    EXISTS but its anchor is missing/mismatched, the rule still plans."""
    from daecore.storage.index import chunk_projection, connections
    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    rules = rc.eligible_rules(config)
    stored = rc.stored_fingerprints_for(load_config())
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


def test_drift_probes_never_open_the_store(tmp_path, monkeypatch):
    """Drift detection and the convergence short-circuit run on every boot and
    CLI dispatch, so they must never unseal the store."""
    _prepare_home(tmp_path, monkeypatch)
    config = load_config()
    _seed_store_record(config)

    from daecore.memory import store as store_module

    def _refuse_open(self, *a, **kw):
        raise AssertionError('a drift probe opened the memory store')

    monkeypatch.setattr(store_module.MemoryStore, '__init__', _refuse_open)

    assert rc.eligible_rules(config) == ()
    assert rc.plan_current(config) == ()

