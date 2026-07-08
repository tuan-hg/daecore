"""`daecore reconcile` executor tests (cost-tag visibility and per-rule
failure-isolation verification hooks)."""
from __future__ import annotations

from argparse import Namespace
from unittest import mock

import pytest

from daecore.cli import reconcile_commands as rc
from daecore.cli.update_reconcile import ReconcileRule


def _args(**kw):
    base = {'config': None, 'check': False}
    base.update(kw)
    return Namespace(**base)


def _rule(name, command, order=0, cost='cheap'):
    return ReconcileRule(
        name=name, meta_key=f'{name}_key', package_fp=lambda: 'pkg',
        command=command, cost=cost, order=order,
    )


def test_no_diff_runs_nothing():
    with mock.patch.object(rc, 'plan_reconciliations', return_value=[]), \
         mock.patch.object(rc, '_run_rule') as run_rule:
        assert rc.cmd_reconcile(_args()) == 0
    run_rule.assert_not_called()


def test_check_prints_plan_without_running():
    plan = [_rule('schema', ['refresh', '--all'])]
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule') as run_rule:
        assert rc.cmd_reconcile(_args(check=True)) == 0
    run_rule.assert_not_called()


def test_planned_rules_run_in_order_and_return_0_on_success():
    plan = [_rule('schema', ['refresh', '--all'], order=0), _rule('classifier', ['reclassify', '--all'], order=1)]
    calls = []
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule', side_effect=lambda rule, args: calls.append(rule.name) or 0):
        assert rc.cmd_reconcile(_args()) == 0
    assert calls == ['schema', 'classifier']


def test_a_failing_rule_does_not_abort_remaining_rules_and_returns_nonzero():
    """A reconcile failure surfaces loudly but never aborts the run --
    the remaining planned rules still get a chance to reconcile."""
    plan = [_rule('schema', ['refresh', '--all'], order=0), _rule('classifier', ['reclassify', '--all'], order=1)]
    calls = []

    def _side_effect(rule, args):
        calls.append(rule.name)
        if rule.name == 'schema':
            raise RuntimeError('boom')
        return 0

    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule', side_effect=_side_effect):
        result = rc.cmd_reconcile(_args())
    assert calls == ['schema', 'classifier']   # classifier still ran despite schema's crash
    assert result == 1


def test_a_nonzero_exit_from_a_rule_marks_overall_failure():
    plan = [_rule('classifier', ['reclassify', '--all'])]
    with mock.patch.object(rc, 'plan_reconciliations', return_value=plan), \
         mock.patch.object(rc, '_run_rule', return_value=1):
        assert rc.cmd_reconcile(_args()) == 1


# --- `_run_rule` dispatch: maps each planned rule to the actual in-process verb ---

def test_run_rule_schema_stops_at_migrate_when_current():
    with mock.patch('daecore.cli.schema_commands.cmd_migrate_schema', return_value=0) as migrate, \
         mock.patch('daecore.cli.retrieval_commands.cmd_refresh') as refresh:
        result = rc._run_rule(_rule('schema', ['refresh', '--all']), _args())
    assert result == 0
    migrate.assert_called_once()
    refresh.assert_not_called()


def test_run_rule_schema_escalates_to_refresh_all_on_needs_rebuild():
    from daecore.cli.schema_commands import NEEDS_REBUILD
    with mock.patch('daecore.cli.schema_commands.cmd_migrate_schema', return_value=NEEDS_REBUILD), \
         mock.patch('daecore.cli.retrieval_commands.cmd_refresh', return_value=0) as refresh:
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


def test_run_rule_classifier_runs_reclassify_all():
    with mock.patch('daecore.cli.memory_commands.cmd_reclassify', return_value=0) as reclassify:
        result = rc._run_rule(_rule('classifier', ['reclassify', '--all']), _args())
    assert result == 0
    called_args = reclassify.call_args[0][0]
    assert called_args.all_workspaces is True
    assert called_args.dry_run is False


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
        '[daecore]\nrepo_root = "."\n[security]\nencrypt_at_rest = false\n'
        '[[sources]]\nname = "docs"\npath_glob = "docs/**/*.md"\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'mem'))
    monkeypatch.setenv('DAECORE_INDEX', str(tmp_path / 'index.db'))
    return Namespace(config=str(cfg))


def test_stored_fingerprints_no_index_yields_none_fingerprints(tmp_path, monkeypatch):
    args = _fp_args(tmp_path, monkeypatch)
    fp = rc._stored_fingerprints(args)
    assert fp == {'schema_version': None, 'embedder_model': None, 'classifier_version': None}


def test_stored_fingerprints_reads_agreeing_classifier_version(tmp_path, monkeypatch):
    from daecore import storage
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import write_store_meta

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, 'schema_version', '13.1')
        storage.set_meta(conn, 'embedder_model', 'gte')
        storage.set_meta(conn, 'classifier_version', 'clf-v1')
        conn.commit()
    finally:
        conn.close()
    write_store_meta(MemoryStore(config), 'classifier_version', 'clf-v1')

    # The embedder anchor is a composite `<model>|maxseq=<clamp>` (mirrors
    # `_embedder_package_fp`): the stored bare model id plus its resolved dense
    # clamp, so the reconcile fingerprint is geometry-aware. Derive the expected
    # clamp through the same helper so this stays correct if the registry's
    # default `max_seq_len` changes.
    from daecore.config.schema import _effective_embedder_max_seq
    expected_embedder = f'gte|maxseq={_effective_embedder_max_seq("gte")}'
    fp = rc._stored_fingerprints(args)
    assert fp == {
        'schema_version': '13.1',
        'embedder_model': expected_embedder,
        'classifier_version': 'clf-v1',
    }


def test_stored_fingerprints_split_brain_forces_mismatch(tmp_path, monkeypatch):
    """Index says clf-v1, store still says clf-v0 (a prior reclassify crashed
    between the two anchor writes) -- must read as a mismatch, never as
    "current", so the classifier rule re-fires and both sides converge."""
    from daecore import storage
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import write_store_meta

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, 'classifier_version', 'clf-v1')
        conn.commit()
    finally:
        conn.close()
    write_store_meta(MemoryStore(config), 'classifier_version', 'clf-v0')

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
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import write_store_meta

    args = _fp_args(tmp_path, monkeypatch)
    config = _load_config(args)
    assert not config.index_path.exists()  # memory-only: no corpus index
    write_store_meta(MemoryStore(config), 'classifier_version', 'clf-v1')

    fp = rc._stored_fingerprints(args)
    # Trusts the store anchor rather than collapsing to None (the pre-fix bug).
    assert fp['classifier_version'] == 'clf-v1'
    # schema/embedder stay None (no index to read them from) -- those self-heal
    # via the index `refresh` builds; only the classifier axis could get stuck.
    assert fp['schema_version'] is None
    assert fp['embedder_model'] is None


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
