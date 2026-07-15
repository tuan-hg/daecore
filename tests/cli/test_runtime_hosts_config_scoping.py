"""``runtime hosts`` host-config targeting must never shadow the global --config.

The global ``--config`` (daecore.toml path, dest ``config``) is injected onto
every subparser so it works position-independently after the subcommand
(``_accept_config_after_subcommand`` in ``daecore.cli.parser``). The injector
skips any subparser that already owns the ``--config`` spelling — so when
``runtime hosts`` defined its host-config list AS ``--config``, the leaf
shadowed the global flag in the postfix position: ``runtime hosts --config
daecore.toml --apply`` parsed the daecore.toml path into ``host_configs`` and
left the global ``config`` unset, rewriting host files under the DEFAULT
configuration. The fix renames the leaf flag to ``--host-config`` (dest
``host_configs``) and pins a tree-wide invariant that no subcommand ever owns
the ``--config`` spelling again.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from daecore.cli import align_commands, exit_codes
from daecore.cli.parser import build_parser


def _subparsers_action(p):
    for action in p._actions:  # noqa: SLF001
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            return action
    return None


def _hosts_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    runtime_p = _subparsers_action(parser).choices['runtime']
    return _subparsers_action(runtime_p).choices['hosts']


def _walk_subparsers(parser):
    action = _subparsers_action(parser)
    if action is None:
        return
    for name, sub in action.choices.items():
        yield name, sub
        yield from _walk_subparsers(sub)


# --- parse_args: the global --config must survive every position ------------


def test_global_config_before_subcommand_reaches_runtime_hosts_intact():
    args = build_parser().parse_args(['--config', 'global.toml', 'runtime', 'hosts'])
    assert args.config == 'global.toml'
    assert args.host_configs == []


def test_global_config_between_subcommand_and_leaf_reaches_runtime_hosts_intact():
    args = build_parser().parse_args(['runtime', '--config', 'global.toml', 'hosts'])
    assert args.config == 'global.toml'
    assert args.host_configs == []


def test_global_config_after_leaf_reaches_runtime_hosts_intact():
    """The postfix position is the one the old leaf ``--config`` shadowed:
    the value must land on the GLOBAL dest, not on host_configs."""
    args = build_parser().parse_args(['runtime', 'hosts', '--config', 'global.toml'])
    assert args.config == 'global.toml'
    assert args.host_configs == []


def test_host_config_flag_lands_on_its_own_dest_not_the_global_one():
    args = build_parser().parse_args(['runtime', 'hosts', '--host-config', 'myhosts.json'])
    assert args.host_configs == ['myhosts.json']
    assert args.config is None


def test_both_flags_coexist_on_runtime_hosts():
    args = build_parser().parse_args([
        'runtime', 'hosts',
        '--host-config', 'myhosts.json',
        '--config', 'global.toml',
    ])
    assert args.host_configs == ['myhosts.json']
    assert args.config == 'global.toml'


def test_no_subcommand_owns_the_config_spelling():
    """Tree-wide invariant: only the injected global ``--config`` (dest
    ``config``) may exist on any subparser. A leaf that owns the spelling
    makes the injector skip it, silently shadowing the global flag in the
    postfix position — the exact defect the ``--host-config`` rename fixed."""
    offenders = []
    for name, sub in _walk_subparsers(build_parser()):
        action = sub._option_string_actions.get('--config')  # noqa: SLF001
        if action is not None and action.dest != 'config':
            offenders.append((name, action.dest))
    assert not offenders, (
        f'subcommands owning --config with a non-global dest: {offenders}'
    )


# --- cmd_hosts: an operator-supplied --host-config must never be silently ---
# --- discarded in favor of default_host_config_paths() ----------------------


def test_cmd_hosts_preview_targets_operator_path_not_defaults(monkeypatch):
    args = build_parser().parse_args(['runtime', 'hosts', '--host-config', 'myhosts.json'])
    assert args.host_configs == ['myhosts.json']

    def _fail_default(_cwd):
        raise AssertionError(
            'cmd_hosts must not fall back to default_host_config_paths() '
            'once the operator supplied --host-config'
        )
    monkeypatch.setattr(align_commands, 'default_host_config_paths', _fail_default)

    seen_paths = []

    def _fake_align(paths, apply):
        seen_paths.append(paths)
        return SimpleNamespace(checked=1, drifted=0, changed=0, hosts=[])
    monkeypatch.setattr(align_commands, 'align_hosts', _fake_align)

    code = align_commands.cmd_hosts(args)

    assert code == exit_codes.OK
    assert seen_paths == [[Path('myhosts.json')]]


def test_cmd_hosts_apply_targets_operator_path_not_defaults(monkeypatch):
    """The `--apply` path is the dangerous one: a misdirected default would
    silently rewrite the wrong host-config files instead of the ones the
    operator named."""
    args = build_parser().parse_args(
        ['runtime', 'hosts', '--host-config', 'myhosts.json', '--apply']
    )
    assert args.host_configs == ['myhosts.json']
    assert args.apply is True

    def _fail_default(_cwd):
        raise AssertionError(
            'cmd_hosts must not fall back to default_host_config_paths() '
            'once the operator supplied --host-config'
        )
    monkeypatch.setattr(align_commands, 'default_host_config_paths', _fail_default)

    seen_paths = []

    def _fake_align(paths, apply):
        seen_paths.append(paths)
        # First call is the dry-run plan (apply=False), second is the real
        # apply; report at least one drifted host so cmd_hosts proceeds into
        # the apply branch instead of short-circuiting on "already aligned".
        drifted = 1 if not apply else 0
        changed = 0 if not apply else 1
        return SimpleNamespace(checked=1, drifted=drifted, changed=changed, hosts=[])
    monkeypatch.setattr(align_commands, 'align_hosts', _fake_align)

    code = align_commands.cmd_hosts(args)

    assert code == exit_codes.OK
    assert seen_paths, 'align_hosts was never invoked'
    assert all(paths == [Path('myhosts.json')] for paths in seen_paths)


def test_cmd_hosts_never_treats_the_global_config_as_a_host_target(monkeypatch):
    """A postfix global ``--config`` names the daecore.toml, not a host file:
    cmd_hosts must consult the default host paths, not align daecore.toml."""
    args = build_parser().parse_args(['runtime', 'hosts', '--config', 'global.toml'])
    assert args.config == 'global.toml'
    assert args.host_configs == []

    monkeypatch.setattr(
        align_commands, 'default_host_config_paths',
        lambda cwd: [Path('fallback.json')],
    )
    seen_paths = []
    monkeypatch.setattr(
        align_commands, 'align_hosts',
        lambda paths, apply: seen_paths.append(paths) or SimpleNamespace(
            checked=len(paths), drifted=0, changed=0, hosts=[],
        ),
    )

    code = align_commands.cmd_hosts(args)

    assert code == exit_codes.OK
    assert seen_paths == [[Path('fallback.json')]]


def test_cmd_hosts_still_falls_back_to_defaults_when_no_host_config_given(monkeypatch):
    """No regression on the legitimate default-paths case: an operator who
    never passed --host-config still gets default_host_config_paths()."""
    args = build_parser().parse_args(['runtime', 'hosts'])
    assert args.host_configs == []

    calls = []
    monkeypatch.setattr(
        align_commands, 'default_host_config_paths',
        lambda cwd: calls.append(cwd) or [Path('fallback.json')],
    )
    monkeypatch.setattr(
        align_commands, 'align_hosts',
        lambda paths, apply: SimpleNamespace(checked=len(paths), drifted=0, changed=0, hosts=[]),
    )

    code = align_commands.cmd_hosts(args)

    assert code == exit_codes.OK
    assert calls  # default_host_config_paths WAS consulted
