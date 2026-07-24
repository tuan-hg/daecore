"""`daecore reconcile` executor tests (cost-tag visibility and per-rule
failure-isolation verification hooks)."""
from __future__ import annotations

from argparse import Namespace
from unittest import mock

import pytest

from daecore.cli import reconcile_commands as rc
from daecore.cli.update_reconcile import ReconcileRule, plan_reconciliations

pytestmark = pytest.mark.usefixtures("reconcile_authority")


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Keep the shared `reconcile.lock` out of the operator's real ~/.daecore.

    The executing path now acquires that lock, and `acquire_held_lock` would
    otherwise `mkdir` + touch the real home during unit runs. Index/store I/O
    tests below set DAECORE_INDEX / DAECORE_MEMORY_HOME explicitly, so a
    home override never collides with them.
    """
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


def test_no_diff_runs_nothing():
    with mock.patch.object(rc, 'plan_reconciliations', return_value=[]), \
         mock.patch.object(rc, '_run_rule') as run_rule:
        assert rc.cmd_reconcile(_args()) == 0
    run_rule.assert_not_called()


def test_check_prints_plan_without_running_and_exits_drift(capsys):
    # Exit-code contract: --check with work planned reports the drift as
    # exit 3 (DRIFT) — detected but deliberately not fixed — so callers can
    # key on the code without parsing output.
    from daecore.cli import exit_codes
    plan = [_rule('schema', ['refresh', '--all'])]
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule') as run_rule:
        assert rc.cmd_reconcile(_args(check=True)) == exit_codes.DRIFT
    run_rule.assert_not_called()
    rendered = capsys.readouterr().out
    assert '▲ schema' in rendered
    assert '✔ 1 reconcile(s) planned' in rendered


def test_check_with_empty_plan_exits_zero():
    # The no-drift half of the --check contract: nothing planned is exit 0,
    # distinct from DRIFT — `update` skips its nested reconcile on this code.
    with mock.patch.object(rc, 'plan_reconciliations', return_value=[]), \
         mock.patch.object(rc, '_run_rule') as run_rule:
        assert rc.cmd_reconcile(_args(check=True)) == 0
    run_rule.assert_not_called()


def test_classifier_restamp_is_reported_but_not_run_by_generic_reconcile(capsys):
    from daecore.cli import exit_codes

    plan = [_rule('schema', ['refresh', '--all'], order=0), _rule('classifier', ['reclassify', '--all'], order=1)]
    calls = []
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(
             rc, '_run_rule',
             side_effect=lambda rule, args, **_kw: calls.append(rule.name) or 0,
         ):
        assert rc.cmd_reconcile(_args()) == exit_codes.DRIFT
    assert calls == ['schema']
    rendered = capsys.readouterr().out
    assert 'memory reclassify --all' in rendered
    assert 'offline maintenance' in rendered


def test_execution_defers_when_reconcile_lock_is_held():
    # The shared `reconcile.lock` serializes the operator verb
    # against the daemon's auto-reconcile (and `update`'s post-install
    # subprocess). A second entrant defers and never runs a rule -- it never
    # queues, and never double-builds a generational index. It reports DRIFT
    # (drift still pending, converging elsewhere), NOT a false OK, so automation
    # never records a convergence this invocation did not perform.
    from daecore.cli import exit_codes
    from daecore.daemon.convergence import reconcile_lock_path
    from daecore.daemon.filelock import acquire_held_lock

    plan = [_rule('schema', ['refresh', '--all'])]
    held = acquire_held_lock(reconcile_lock_path())  # a peer holds it
    assert held is not None
    try:
        with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
             mock.patch.object(rc, '_run_rule') as run_rule:
            rc_code = rc.cmd_reconcile(_args())
    finally:
        held.release()
    assert rc_code == exit_codes.DRIFT
    run_rule.assert_not_called()


def test_a_failing_rule_still_reports_manual_classifier_work():
    """A reconcile failure does not hide separately-owned offline work."""
    plan = [_rule('schema', ['refresh', '--all'], order=0), _rule('classifier', ['reclassify', '--all'], order=1)]
    calls = []

    def _side_effect(rule, args, **_kw):
        calls.append(rule.name)
        if rule.name == 'schema':
            raise RuntimeError('boom')
        return 0

    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule', side_effect=_side_effect):
        result = rc.cmd_reconcile(_args())
    assert calls == ['schema']
    assert result == 1


def test_a_nonzero_exit_from_a_live_rule_marks_overall_failure():
    plan = [_rule('schema', ['refresh', '--all'])]
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule', return_value=1):
        assert rc.cmd_reconcile(_args()) == 1


# --- `_run_rule` dispatch: maps each planned rule to the actual in-process verb ---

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


def test_reconcile_composes_real_refresh_under_one_ordered_terminal_verdict(
    tmp_path, monkeypatch, capsys,
):
    """A real refresh child contributes detail without a nested command rail."""
    from types import SimpleNamespace

    from daecore.cli import retrieval_commands as retrieval
    from daecore.retrieval import indexer

    config = SimpleNamespace(index_path=tmp_path / 'index.db', sources=())
    plan = [_rule('embedder', ['refresh', '--all'])]
    monkeypatch.setattr(rc, '_load_config', lambda _args: config)
    monkeypatch.setattr(rc, '_eligible_rules', lambda _config: ())
    monkeypatch.setattr(rc, '_stored_fingerprints_for', lambda _config: {})
    monkeypatch.setattr(rc, '_package_fingerprints', lambda *_a, **_kw: {})
    monkeypatch.setattr(rc, 'plan_reconciliations', lambda *_a, **_kw: plan)
    monkeypatch.setattr(retrieval, '_load_config', lambda _args: config)
    monkeypatch.setattr(retrieval, '_require_registered_workspace', lambda _args: True)
    monkeypatch.setattr('daecore.inference.accelerator.accelerator_notice', lambda: None)
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(workspaces=[object()]),
    )
    monkeypatch.setattr(
        indexer,
        'build_global_index',
        lambda _config, _registry: {
            'chunk_count': 1,
            'cached': 0,
            'embedded': 1,
            'workspaces': 1,
        },
    )
    monkeypatch.setattr(
        'daecore.doctor.live_status.build_snapshot',
        lambda **_kw: {'alive': False},
    )
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')

    assert rc.cmd_reconcile(_args()) == 0

    out = capsys.readouterr().out
    assert out.count('lifecycle: daecore reconcile') == 1
    assert 'lifecycle: daecore refresh' not in out
    assert out.count('  Success! — all fingerprints match expected state') == 1
    kinds = [
        line.strip().split(':', 1)[0]
        for line in out.splitlines()
        if line.startswith(('  resolved:', '  preflight:', '  apply:', '  verify:'))
    ]
    rank = {'resolved': 0, 'preflight': 1, 'apply': 2, 'verify': 3}
    assert [rank[kind] for kind in kinds] == sorted(rank[kind] for kind in kinds)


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
    assert fp == {'schema_version': None, 'embedder_model': None, 'classifier_version': None}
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
        'embedder_model': None,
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
        storage.set_meta(conn, 'embedder_model', 'gte')
        storage.set_meta(conn, 'classifier_version', 'clf-v1')
        conn.commit()
    finally:
        conn.close()
    _seed_store_meta(config, 'classifier_version', 'clf-v1')

    # The embedder anchor is a composite `<model>|maxseq=<clamp>` (mirrors
    # `_embedder_package_fp`): the stored bare model id plus its resolved dense
    # clamp, so the reconcile fingerprint is geometry-aware. Derive the expected
    # clamp through the same helper so this stays correct if the registry's
    # default `max_seq_len` changes.
    from daecore.config.schema import _effective_embedder_max_seq
    expected_embedder = f'gte|maxseq={_effective_embedder_max_seq("gte")}'
    fp = rc._stored_fingerprints(args)
    assert fp == {
        'schema_version': str(storage.SCHEMA_VERSION),
        'embedder_model': expected_embedder,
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
    assert fp['embedder_model'] is None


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


def test_cmd_reconcile_empty_home_plans_nothing_and_creates_nothing(
    tmp_path, monkeypatch, capsys,
):
    """The end-to-end zero-state contract: `daecore reconcile` on a
    never-installed home plans nothing, exits 0, and writes NOTHING —
    planning is a read-only probe, never a provisioning event."""
    args = _fp_args(tmp_path, monkeypatch)
    before = {str(p) for p in tmp_path.rglob('*')}
    rc_code = rc.cmd_reconcile(Namespace(config=args.config, check=False))
    after = {str(p) for p in tmp_path.rglob('*')}
    assert rc_code == 0
    assert after == before
    out = capsys.readouterr().out
    assert 'nothing to reconcile' in out


def test_cli_wiring_reconcile_check_dispatches_through_parser():
    """End-to-end wiring smoke test: `daecore reconcile --check` parses and
    dispatches to `cmd_reconcile` through the real argparse + handler table."""
    from daecore.cli.parser import _build_command_handlers, build_parser

    parser = build_parser()
    args = parser.parse_args(['reconcile', '--check'])
    assert args.cmd == 'reconcile'
    assert args.check is True
    handlers = _build_command_handlers()
    assert handlers['reconcile'] is rc.cmd_reconcile


# --- operator reconcile clears the daemon's retry/backoff state on success ---


def test_manual_reconcile_clears_recorded_backoff_on_success():
    """Doctor's reconcile-drift FAIL tells the operator to run `daecore
    reconcile` because "it clears the backoff and retries". A successful
    operator reconcile must therefore erase the rule's daemon-recorded
    retry/cap state so auto-convergence can act on the rule's next drift."""
    from daecore.daemon.drift_state import (
        RULE_FAILURE_ATTEMPTS_CAP,
        read_rule_failures,
        rule_failures_path,
        write_rule_failures,
    )

    rule_failures_path().parent.mkdir(parents=True, exist_ok=True)
    write_rule_failures({'schema': {
        'attempts': RULE_FAILURE_ATTEMPTS_CAP, 'last_error': 'boom',
        'next_eligible_at': '2000-01-01T00:00:00+00:00',
    }})
    plan = [_rule('schema', ['refresh', '--all'])]
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule', return_value=0):
        assert rc.cmd_reconcile(_args()) == 0
    assert read_rule_failures() == {}  # cap cleared — the doctor promise honored


def test_manual_reconcile_keeps_backoff_when_the_rule_still_fails():
    """A reconcile that does NOT fix the rule must not clear its backoff — the
    retry cap still protects auto-convergence from re-firing a broken rebuild."""
    from daecore.daemon.drift_state import (
        RULE_FAILURE_ATTEMPTS_CAP,
        read_rule_failures,
        rule_failures_path,
        write_rule_failures,
    )

    rule_failures_path().parent.mkdir(parents=True, exist_ok=True)
    write_rule_failures({'schema': {
        'attempts': RULE_FAILURE_ATTEMPTS_CAP, 'last_error': 'boom',
        'next_eligible_at': '2000-01-01T00:00:00+00:00',
    }})
    plan = [_rule('schema', ['refresh', '--all'])]
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule', return_value=1):  # still failing
        assert rc.cmd_reconcile(_args()) == 1
    assert read_rule_failures().get('schema', {}).get('attempts') == RULE_FAILURE_ATTEMPTS_CAP


# --- config-identity: package fingerprints resolve from the PASSED config -----


def test_package_fingerprints_threads_config_to_embedder():
    """The daemon convergence pass passes its resolved config to
    `_package_fingerprints`; the embedder rule's package fingerprint must then
    read THAT config's embedder, not re-resolve the ambient workspace env --
    otherwise a workspace-launched daemon loops a false embedder-rebuild."""
    from types import SimpleNamespace

    from daecore.cli.update_reconcile import RECONCILE_RULES
    from daecore.config.schema import _effective_embedder_max_seq

    embedder_rule = next(r for r in RECONCILE_RULES if r.name == 'embedder')
    cfg = SimpleNamespace(embedder_model='explicit-model-xyz')
    fps = rc._package_fingerprints((embedder_rule,), cfg)
    expected = f'explicit-model-xyz|maxseq={_effective_embedder_max_seq("explicit-model-xyz")}'
    assert fps['embedder_model'] == expected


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
