"""Internal drift evidence/action tests and retired public-verb contract."""
from __future__ import annotations

from argparse import Namespace
from unittest import mock

import pytest

from daecore.cli import drift_commands as rc
from daecore.cli.drift_planner import ReconcileRule, plan_reconciliations


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Keep read-only drift probes away from the operator's real home."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _args(**kw):
    base = {'config': None, 'check': False}
    base.update(kw)
    return Namespace(**base)


def _rule(name, command, order=0, cost='cheap'):
    return ReconcileRule(
        name=name, meta_key=f'{name}_key', package_fp=lambda config=None: 'pkg',
        command=command, cost=cost, order=order,
    )

def test_run_rule_schema_runs_refresh_all_directly():
    with mock.patch('daecore.cli.retrieval_commands.cmd_refresh', return_value=0) as refresh:
        result = rc._run_rule(_rule('schema', ['refresh', '--all']), _args())
    assert result == 0
    refresh.assert_called_once()
    called_args = refresh.call_args[0][0]
    assert called_args.rebuild_global is True


def test_run_rule_embedder_runs_refresh_all_directly():
    with mock.patch('daecore.cli.retrieval_commands.cmd_refresh', return_value=0) as refresh:
        result = rc._run_rule(_rule('embedder', ['refresh', '--all']), _args())
    assert result == 0
    called_args = refresh.call_args[0][0]
    assert called_args.rebuild_global is True


def test_run_rule_classifier_refuses_implicit_restamp():
    with pytest.raises(ValueError, match='explicit offline operation'):
        rc._run_rule(_rule('classifier', ['reclassify', '--all']), _args())


def test_run_rule_unknown_name_raises():
    with pytest.raises(ValueError):
        rc._run_rule(_rule('mystery', ['nope']), _args())

def test_args_for_threads_through_operator_config_and_overrides():
    ns = rc._args_for(_args(config='/tmp/daecore.toml'), rebuild_global=True)
    assert ns.config == '/tmp/daecore.toml'
    assert ns.rebuild_global is True


# --- `_stored_fingerprints`: real I/O against an isolated index + store ---

def _fp_args(tmp_path, monkeypatch):
    cfg = tmp_path / 'daecore.toml'
    cfg.write_text(
        '[daecore]\nrepo_root = "."\n'
        '[[sources]]\nname = "docs"\npath_glob = "docs/**/*.md"\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'mem'))
    monkeypatch.setenv('DAECORE_INDEX', str(tmp_path / 'index.db'))
    # These probes exercise real store/index I/O; resolve keys from a fixed
    # test verdict so no real TPM/OS keychain is ever consulted.
    from daecore.security import sqlcipher_keystore as keystore
    from daecore.storage import index_key
    monkeypatch.setattr(
        keystore, 'resolve_key',
        lambda **_kwargs: keystore.KeystoreVerdict(
            backend=keystore.KeystoreBackend.TPM, key=b'k' * 32,
        ),
    )
    index_key.clear_index_key_cache()
    return Namespace(config=str(cfg))


def _seed_store_meta(config, key, value):
    """Seed one store-meta anchor under the registered internal writer."""
    from daecore.memory import MemoryStore
    from daecore.memory.facet_restamp import write_store_meta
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


def test_stored_fingerprints_no_index_yields_none_fingerprints(tmp_path, monkeypatch):
    args = _fp_args(tmp_path, monkeypatch)
    fp = rc._stored_fingerprints(args)
    assert fp == {'schema_version': None, 'embedder_fingerprint': None, 'classifier_version': None}
    # Zero-state pin: reading fingerprints on a never-installed home is a pure
    # probe — it must not lazily provision a memory store to answer.
    assert not (tmp_path / 'mem').exists()
    assert not (tmp_path / 'index.db').exists()


def test_stored_fingerprints_degrades_when_store_filesystem_is_unsafe(
    tmp_path,
    monkeypatch,
):
    from daecore import memory, paths
    from daecore.storage.fs_safety import StoreFsUnsafeError

    args = _fp_args(tmp_path, monkeypatch)
    monkeypatch.setattr(paths, 'store_on_disk', lambda _config: True)

    def refuse(*_args, **_kwargs):
        raise StoreFsUnsafeError('rule=drive-remote')

    monkeypatch.setattr(memory, 'MemoryStore', refuse)

    fingerprints = rc._stored_fingerprints(args)

    assert fingerprints == {
        'schema_version': None,
        'embedder_fingerprint': None,
        'classifier_version': None,
    }


def test_stored_fingerprints_reads_agreeing_classifier_version(tmp_path, monkeypatch):
    from daecore import storage
    from daecore.cli.common import _load_config

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, 'schema_version', str(storage.SCHEMA_VERSION))
        storage.set_meta(conn, 'embedder_fingerprint', 'embed-fp')
        storage.set_meta(conn, 'classifier_version', 'clf-v1')
        conn.commit()
    finally:
        conn.close()
    _seed_store_meta(config, 'classifier_version', 'clf-v1')

    fp = rc._stored_fingerprints(args)
    assert fp == {
        'schema_version': str(storage.SCHEMA_VERSION),
        'embedder_fingerprint': 'embed-fp',
        'classifier_version': 'clf-v1',
    }


def test_stored_fingerprints_split_brain_forces_mismatch(tmp_path, monkeypatch):
    """Index says clf-v1, store still says clf-v0 (a prior reclassify crashed
    between the two anchor writes) -- must read as a mismatch, never as
    "current", so the classifier rule re-fires and both sides converge."""
    from daecore import storage
    from daecore.cli.common import _load_config

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, 'classifier_version', 'clf-v1')
        conn.commit()
    finally:
        conn.close()
    _seed_store_meta(config, 'classifier_version', 'clf-v0')

    fp = rc._stored_fingerprints(args)
    assert fp['classifier_version'] is None


def test_stored_fingerprints_no_index_trusts_store_classifier_anchor(tmp_path, monkeypatch):
    """Regression: a memory-only workspace with NO corpus index must trust the
    store-side classifier anchor alone. `_anchor_classifier_version` skips the
    index write when no index exists (and `refresh` never writes a classifier
    anchor), so requiring index==store here would be permanently unsatisfiable
    -- re-firing `reclassify --all` on every update and growing its backup set.
    Once a reclassify has written the store anchor, the fingerprint must read
    THAT value (not None), so a no-change update plans zero classifier
    reconciles."""
    from daecore.cli.common import _load_config

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    assert not config.index_path.exists()  # memory-only: no corpus index
    _seed_store_meta(config, 'classifier_version', 'clf-v1')

    fp = rc._stored_fingerprints(args)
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
    from daecore.cli.common import _load_config

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    assert rc._eligible_rules(config) == ()


def test_eligible_rules_index_only_excludes_classifier(tmp_path, monkeypatch):
    from daecore import storage
    from daecore.cli.common import _load_config

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    names = [r.name for r in rc._eligible_rules(config)]
    assert names == ['schema', 'embedder']


def test_eligible_rules_store_only_excludes_index_rules(tmp_path, monkeypatch):
    from daecore.cli.common import _load_config

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    _seed_store_meta(config, 'classifier_version', 'clf-v1')
    names = [r.name for r in rc._eligible_rules(config)]
    assert names == ['classifier']


def test_eligible_rules_split_brain_failsafe_still_fires(tmp_path, monkeypatch):
    """Eligibility must not weaken the None-anchor fail-safe: when the subject
    EXISTS but its anchor is missing/mismatched, the rule still plans."""
    from daecore import storage
    from daecore.cli.common import _load_config

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn)
        conn.commit()
    finally:
        conn.close()
    rules = rc._eligible_rules(config)
    stored = rc._stored_fingerprints(args)
    package = rc._package_fingerprints(rules)
    plan = plan_reconciliations(stored, package, rules=rules)
    # init_schema stamps schema_version (matches the package), but the
    # embedder anchor is absent — the None-mismatch fail-safe still plans it.
    assert [r.name for r in plan] == ['embedder']

def test_public_reconcile_verb_is_removed_and_internal_drift_bridge_is_hidden():
    from daecore.cli.parser import _build_command_handlers, build_parser

    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(['reconcile'])
    assert exc.value.code == 2

    args = parser.parse_args(['_drift-plan'])
    assert args.cmd == '_drift-plan'
    handlers = _build_command_handlers()
    assert 'reconcile' not in handlers
    assert handlers['_drift-plan'] is rc.cmd_drift_plan
def test_package_fingerprints_threads_config_to_embedder():
    """The daemon convergence pass passes its resolved config to
    `_package_fingerprints`; the embedder rule's package fingerprint must then
    read THAT config's embedder, not re-resolve the ambient workspace env --
    otherwise a workspace-launched daemon loops a false embedder-rebuild."""
    from types import SimpleNamespace

    from daecore.cli.drift_planner import RECONCILE_RULES
    from daecore.inference.model_registry import embed_model_fingerprint

    embedder_rule = next(r for r in RECONCILE_RULES if r.name == 'embedder')
    cfg = SimpleNamespace(embedder_model='explicit-model-xyz')
    fps = rc._package_fingerprints((embedder_rule,), cfg)
    expected = embed_model_fingerprint('explicit-model-xyz')
    assert fps['embedder_fingerprint'] == expected


def test_store_classifier_probe_opens_read_only(monkeypatch):
    """The classifier fingerprint probe (doctor / boot detection / `reconcile
    --check`) must open the store in the STRONGER read-only mode so it never
    mutates security or storage state (create=False alone still opens writable)."""
    from daecore import memory
    from daecore.memory import facet_restamp

    captured = {}

    class _FakeStore:
        def __init__(self, config, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr('daecore.paths.store_on_disk', lambda _c: True)
    monkeypatch.setattr(memory, 'MemoryStore', _FakeStore)
    monkeypatch.setattr(
        facet_restamp, 'read_store_meta', lambda _s: {'classifier_version': 'v1'},
    )
    result = rc._store_classifier_version(object())
    assert result == 'v1'
    assert captured.get('create') is False
    assert captured.get('recovery_ro') is True
