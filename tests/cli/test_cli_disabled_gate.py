"""Default-deny CLI gate for the durable disable sentinel.

Pins dispatch refusal, the exact set of operations that stay reachable while
the fence holds, and the absence of any per-invocation escape hatch.
"""
from __future__ import annotations

import json
import sys
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.cli import parser as _parser
from daecore.operations.registry import (
    CLI_ENTRYPOINT_OPERATION_TYPES,
    while_disabled_permission,
)

# The gate's whole contract, spelled leaf by leaf. Anything absent refuses.
_EXEMPT_OPERATIONS = frozenset({
    'daecore.cli.enable',
    'daecore.cli.disable',
    'daecore.cli.status',
    'daecore.cli.version',
    'daecore.cli.sync.status',
    'daecore.cli.sync.off',
    'daecore.cli.doctor.standard',
    'daecore.cli.doctor.deep',
    'daecore.cli.update',
    'daecore.cli.models.prepare',
    'daecore.cli.uninstall.preview',
    'daecore.cli.uninstall.host',
    'daecore.cli.uninstall.system',
    'daecore.cli.reports.stats',
    'daecore.cli.reports.audit',
    'daecore.cli.reports.monitoring',
    'daecore.cli.reports.ingestion',
    'daecore.cli.reports.inspect',
    'daecore.cli.reports.explain',
    'daecore.cli.reports.telemetry.view',
})
_DRY_RUN_ONLY_OPERATIONS = frozenset({'daecore.cli.doctor.fix'})
_UPDATE_CHILD_OPERATIONS = frozenset({
    'daecore.cli.setup',
    'daecore.cli._drift_plan',
    'daecore.cli.refresh',
    'daecore.cli.memory.reclassify.apply',
})

# One argv per exempt operation, so the declared set is checked against argv a
# person actually types rather than against itself.
_EXEMPT_ARGV = [
    ['daecore', 'enable'],
    ['daecore', 'disable'],
    ['daecore', 'status'],
    ['daecore', 'version'],
    ['daecore', 'sync', '--status'],
    ['daecore', 'sync', '--off'],
    ['daecore', 'doctor'],
    ['daecore', 'doctor', '--deep'],
    ['daecore', 'doctor', '--fix', '--dry-run'],
    ['daecore', 'update', '--source', 'C:\\candidate'],
    ['daecore', 'models', 'prepare'],
    ['daecore', 'uninstall', '--dry-run'],
    ['daecore', 'uninstall', '--scope', 'user', '--yes'],
    ['daecore', 'uninstall', '--yes'],
    ['daecore', 'reports', 'stats'],
    ['daecore', 'reports', 'audit'],
    ['daecore', 'reports', 'monitoring'],
    ['daecore', 'reports', 'ingestion'],
    ['daecore', 'reports', 'inspect', 'note-id'],
    ['daecore', 'reports', 'explain', 'a query'],
    ['daecore', 'reports', 'telemetry', '--routing'],
]


@pytest.fixture
def disabled_home(tmp_path, monkeypatch):
    """A user-scope sentinel in an isolated home, with cwd off any project."""
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    (home / 'disabled').write_text('{}', encoding='utf-8')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.chdir(workspace)
    return home


@pytest.fixture
def enabled_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.chdir(tmp_path)
    return home


def _run(argv, monkeypatch, *, handlers=None):
    """Drive _dispatch() with argv, optionally overriding the handler map."""
    monkeypatch.setattr(sys, 'argv', list(argv))
    stack = [
        mock.patch.object(_parser, '_maybe_autonomous_forget_sweep'),
        mock.patch.object(_parser, '_maybe_capture_drift'),
    ]
    if handlers is not None:
        stack.append(
            mock.patch.object(
                _parser, '_build_command_handlers', return_value=handlers
            )
        )
    for patcher in stack:
        patcher.start()
    try:
        return _parser._dispatch()
    finally:
        for patcher in reversed(stack):
            patcher.stop()


def _exploding_handlers(command):
    handlers = _parser._build_command_handlers()

    def _never(_args):
        pytest.fail(f'{command!r} handler ran while Daecore was disabled')

    handlers[command] = _never
    return handlers


def _reaching_handlers(command, reached):
    handlers = _parser._build_command_handlers()
    handlers[command] = lambda _args: reached.append(command) or exit_codes.OK
    return handlers


def test_the_exempt_operation_set_is_exactly_the_declared_leaves():
    """The allowlist is derived from declared effect, not from verb names.

    Comparing the derived answer against a written-out leaf set is what makes
    a widened effect or a new mode visible in review: the policy row's
    permitted claims are a ceiling the registry enforces at construction, and
    this is the census of what survived it.
    """
    every = {
        operation_type
        for operation_types in CLI_ENTRYPOINT_OPERATION_TYPES.values()
        for operation_type in operation_types
    }

    assert {t for t in every if while_disabled_permission(t, dry_run=False)} == (
        _EXEMPT_OPERATIONS
    )
    assert {t for t in every if while_disabled_permission(t, dry_run=True)} == (
        _EXEMPT_OPERATIONS | _DRY_RUN_ONLY_OPERATIONS
    )
    assert {
        t for t in every
        if while_disabled_permission(t, dry_run=False, active_update=True)
    } == _EXEMPT_OPERATIONS | _UPDATE_CHILD_OPERATIONS


@pytest.mark.parametrize('argv', _EXEMPT_ARGV, ids=lambda a: ' '.join(a[1:]))
def test_every_exempt_operation_still_dispatches(disabled_home, monkeypatch, argv):
    """The operations that report or undo the fenced state stay reachable.

    Their exit code is their own business -- `reports stats` legitimately fails
    with no index. What matters is that the handler RAN rather than being
    refused at the boundary.
    """
    reached: list[str] = []

    code = _run(argv, monkeypatch, handlers=_reaching_handlers(argv[1], reached))

    assert reached == [argv[1]]
    assert code != exit_codes.DISABLED


@pytest.mark.parametrize(
    'argv',
    [
        ['daecore', 'refresh'],
        ['daecore', 'absorb'],
        ['daecore', 'restart'],
        ['daecore', 'memory', 'search', 'anything'],
    ],
    ids=['refresh', 'absorb', 'restart', 'memory-search'],
)
def test_blocked_command_refuses_without_running_its_handler(
    disabled_home, monkeypatch, capsys, argv,
):
    command = argv[1]

    code = _run(argv, monkeypatch, handlers=_exploding_handlers(command))

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert captured.out == ''
    assert 'Daecore is disabled' in captured.err
    assert 'enable: daecore enable' in captured.err
    assert '✗' not in captured.err
    assert command in captured.err


@pytest.mark.parametrize(
    ('argv', 'display'),
    [
        (['daecore', 'doctor', '--fix'], 'doctor --fix'),
        (['daecore', 'reports', 'telemetry', '--reset'],
         'reports telemetry --reset'),
        (['daecore', 'sync'], 'sync'),
        (['daecore', 'sync', '--auto'], 'sync'),
    ],
    ids=['doctor-fix', 'telemetry-reset', 'sync', 'sync-auto'],
)
def test_a_mutating_mode_refuses_under_an_otherwise_exempt_verb(
    disabled_home, monkeypatch, capsys, argv, display,
):
    """Exemption is per leaf: a verb's read modes never carry its write modes.

    `doctor --fix` executes remediations, `reports telemetry --reset` erases
    query telemetry, and a sync catch-up rebuilds the index -- all on a
    workspace the operator fenced. Runtime update and its model preparation
    are separately admitted maintenance paths that keep the daemon stopped.
    """
    code = _run(argv, monkeypatch, handlers=_exploding_handlers(argv[1]))

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert display in captured.err


def test_doctor_fix_dry_run_still_dispatches_while_disabled(
    disabled_home, monkeypatch,
):
    # The dry-run plan is read-only and exactly what an operator wants to see
    # before enabling; the policy admits it on that condition alone.
    reached: list[str] = []

    code = _run(
        ['daecore', 'doctor', '--fix', '--dry-run'],
        monkeypatch,
        handlers=_reaching_handlers('doctor', reached),
    )

    assert reached == ['doctor']
    assert code == exit_codes.OK


def test_mutating_leaves_run_when_enabled(enabled_home, monkeypatch):
    # Kills a mutant that refuses the leaves unconditionally instead of only
    # while the sentinel is set (or unreadable).
    for argv in (
        ['daecore', 'doctor', '--fix'],
        ['daecore', 'reports', 'telemetry', '--reset'],
        ['daecore', 'models', 'prepare'],
    ):
        reached: list[str] = []

        code = _run(argv, monkeypatch, handlers=_reaching_handlers(argv[1], reached))

        assert reached == [argv[1]], argv
        assert code == exit_codes.OK, argv


def test_the_retired_override_flag_no_longer_parses_anywhere(
    disabled_home, monkeypatch, capsys,
):
    """`--while-disabled` is gone: no flag, no alias, no pre-parse strip.

    A token that once lifted the gate must now fail as an unknown argument
    rather than being silently accepted and ignored -- an operator repeating a
    remembered incantation has to learn that the answer is `daecore enable`.
    """
    for argv in (
        ['daecore', 'refresh', '--while-disabled'],
        ['daecore', '--while-disabled', 'refresh'],
        ['daecore', '--while-dis', 'refresh'],
    ):
        with pytest.raises(SystemExit) as exc:
            _run(argv, monkeypatch, handlers=_exploding_handlers('refresh'))

        assert exc.value.code == exit_codes.USAGE, argv
        assert 'while-dis' in capsys.readouterr().err, argv


def test_the_token_after_an_end_of_options_marker_is_ordinary_data(
    enabled_home, monkeypatch,
):
    """`daecore memory search -- --while-disabled` searches for that string.

    Nothing strips argv any more, so the token reaches the handler verbatim
    and the invocation is an ordinary search.
    """
    reached: list[object] = []
    handlers = _parser._build_command_handlers()
    handlers['memory'] = (
        lambda args: reached.append(getattr(args, 'query', None)) or exit_codes.OK
    )

    code = _run(
        ['daecore', 'memory', 'search', '--', '--while-disabled'],
        monkeypatch, handlers=handlers,
    )

    assert code == exit_codes.OK
    assert sys.argv[1:] == ['memory', 'search', '--', '--while-disabled']
    assert reached == ['--while-disabled']


def test_delegated_setup_path_is_gated_too(disabled_home, monkeypatch, capsys):
    """`setup`/`install` short-circuit before the top-level parser.

    They never reach argparse, so the gate has to resolve their operation type
    from the command name alone -- and neither is exempt.
    """
    with mock.patch('daecore.cli.setup_commands.cmd_setup') as cmd_setup:
        code = _run(['daecore', 'setup'], monkeypatch)

    assert code == exit_codes.DISABLED
    cmd_setup.assert_not_called()
    assert 'Daecore is disabled' in capsys.readouterr().err


def test_marked_setup_child_runs_only_while_the_update_lock_is_live(
    disabled_home, monkeypatch,
):
    from daecore.daemon import update

    reached: list[str] = []
    monkeypatch.setenv(update.UPDATE_CONVERGENCE_ENV_VAR, '1')
    monkeypatch.setattr(update, 'update_in_progress', lambda: True)

    code = _run(
        ['daecore', 'setup'],
        monkeypatch,
        handlers=_reaching_handlers('setup', reached),
    )

    assert code == exit_codes.OK
    assert reached == ['setup']


def test_update_child_marker_without_a_live_update_stays_fenced(
    disabled_home, monkeypatch,
):
    from daecore.daemon import update

    monkeypatch.setenv(update.UPDATE_CONVERGENCE_ENV_VAR, '1')
    monkeypatch.setattr(update, 'update_in_progress', lambda: False)

    code = _run(
        ['daecore', 'setup'],
        monkeypatch,
        handlers=_exploding_handlers('setup'),
    )

    assert code == exit_codes.DISABLED


def test_project_scope_sentinel_gates_commands_inside_that_project(
    tmp_path, monkeypatch, capsys,
):
    # The workspace-root sentinel is the registry-owned mirror of a
    # per-workspace disable; the refusal names the workspace's enable verb
    # (generic when the cwd is not a registered root, as here).
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    project = tmp_path / 'project'
    (project / '.daecore').mkdir(parents=True)
    (project / '.daecore' / 'disabled').write_text('{}', encoding='utf-8')
    monkeypatch.chdir(project)

    code = _run(
        ['daecore', 'refresh'], monkeypatch, handlers=_exploding_handlers('refresh')
    )

    assert code == exit_codes.DISABLED
    rendered = capsys.readouterr().err
    assert 'Daecore is disabled' in rendered
    assert 'this workspace' in rendered
    assert 'enable: daecore enable <workspace>' in rendered


def test_the_workspace_refusal_names_the_registered_workspace_safely(
    tmp_path, monkeypatch, capsys,
):
    """The exact command uses the shell-safe human workspace name."""
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    project = tmp_path / 'repo-a'
    (project / '.daecore').mkdir(parents=True)
    (project / '.daecore' / 'disabled').write_text('{}', encoding='utf-8')
    register_workspace(WorkspaceEntry(
        workspace_id='ws-aaa', display_name='repo a', root_path=str(project),
    ))
    monkeypatch.chdir(project)

    code = _run(
        ['daecore', 'remember', 'blocked write', '--json'],
        monkeypatch,
        handlers=_exploding_handlers('remember'),
    )

    assert code == exit_codes.DISABLED
    envelope = json.loads(capsys.readouterr().out)
    assert envelope['code'] == 'workspace-disabled'
    assert envelope['enable_command'] == 'daecore enable "repo a"'
    assert 'repo a' in envelope['scope']


def test_project_sentinel_does_not_refuse_the_cross_workspace_daemon(
    tmp_path, monkeypatch,
):
    """One project's sentinel must not decide whether the singleton may run.

    `serve` is the shared daemon every workspace proxies to, and project scope
    means "stay quiet in this project", never "stop the daemon other
    workspaces depend on" -- the same boundary
    tests/scripts/mcp_launcher/test_identity.py::test_project_disabled_launcher_exits_without_stopping_shared_daemon
    already pins on the launcher side. Reachable in practice: `enable` run from
    inside a project-disabled directory spawns the daemon as `python -m
    daecore.cli serve`, and the child inherits that cwd.
    """
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    project = tmp_path / 'project'
    (project / '.daecore').mkdir(parents=True)
    (project / '.daecore' / 'disabled').write_text('{}', encoding='utf-8')
    monkeypatch.chdir(project)
    reached: list[str] = []

    code = _run(
        ['daecore', 'serve'], monkeypatch, handlers=_reaching_handlers('serve', reached)
    )

    assert reached == ['serve']
    assert code == exit_codes.OK


def test_user_sentinel_still_refuses_the_daemon(disabled_home, monkeypatch, capsys):
    # The scope carve-out above is narrow: a user-wide disable is exactly the
    # state that must stop the singleton, and it still does.
    code = _run(
        ['daecore', 'serve'], monkeypatch, handlers=_exploding_handlers('serve')
    )

    assert code == exit_codes.DISABLED
    assert 'Daecore is disabled' in capsys.readouterr().err


def test_project_sentinel_still_gates_every_other_verb(tmp_path, monkeypatch):
    # Kills a mutant that widens the user-scope carve-out past the daemon.
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    project = tmp_path / 'project'
    (project / '.daecore').mkdir(parents=True)
    (project / '.daecore' / 'disabled').write_text('{}', encoding='utf-8')
    monkeypatch.chdir(project)

    for command in ('refresh', 'absorb', 'restart'):
        code = _run(
            ['daecore', command],
            monkeypatch,
            handlers=_exploding_handlers(command),
        )
        assert code == exit_codes.DISABLED, command


def test_enabled_workspace_is_untouched_by_the_gate(enabled_home, monkeypatch):
    reached: list[str] = []

    assert _run(
        ['daecore', 'refresh'],
        monkeypatch,
        handlers=_reaching_handlers('refresh', reached),
    ) == exit_codes.OK
    assert reached == ['refresh']


def test_json_refusal_uses_the_machine_channel_only(
    disabled_home, monkeypatch, capsys,
):
    """A `--json` consumer must receive a parseable object, not prose.

    Failure envelopes go to stdout by contract: a caller that redirected
    stdout to capture the result must still get an object on a refused run.
    """
    code = _run(
        ['daecore', 'remember', 'blocked write', '--json'],
        monkeypatch,
        handlers=_exploding_handlers('remember'),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert captured.err == ''
    envelope = json.loads(captured.out)
    assert envelope['ok'] is False
    assert envelope['code'] == 'disabled'
    assert envelope['scope'] == 'the whole installation'
    assert envelope['enable_command'] == 'daecore enable'
    assert 'daecore enable' in envelope['error']


def test_format_json_leaf_also_gets_the_machine_channel(
    disabled_home, monkeypatch, capsys,
):
    # `--format json` is the other machine spelling; a refusal must not emit
    # human chrome onto a stream a parser owns.
    code = _run(
        ['daecore', 'store', 'import', 'list', '--format', 'json'],
        monkeypatch,
        handlers=_exploding_handlers('store'),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert captured.err == ''
    assert json.loads(captured.out)['ok'] is False


def test_gate_fails_closed_when_the_sentinel_probe_raises(
    disabled_home, monkeypatch, capsys,
):
    """An unreadable fence cannot be ruled out, so gated verbs must refuse.

    The refusal names the probe fault rather than claiming Daecore is
    disabled — the operator needs to know which of the two states they are
    repairing.
    """
    def _boom(**_kwargs):
        raise OSError('sentinel probe exploded')

    monkeypatch.setattr('daecore.sentinel.lifecycle.sentinel_state_any', _boom)
    code = _run(
        ['daecore', 'refresh'], monkeypatch, handlers=_exploding_handlers('refresh')
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert 'could not be read' in captured.err


def test_indeterminate_state_also_fails_closed(disabled_home, monkeypatch, capsys):
    # The probe reporting indeterminate (rather than raising) is the designed
    # path for a permission fault; it must refuse identically.
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.sentinel_state_any',
        lambda **_kwargs: 'indeterminate',
    )
    code = _run(
        ['daecore', 'refresh'], monkeypatch, handlers=_exploding_handlers('refresh')
    )

    assert code == exit_codes.DISABLED
    assert 'could not be read' in capsys.readouterr().err


def test_exempt_operations_stay_reachable_on_an_unreadable_sentinel(
    disabled_home, monkeypatch,
):
    """Fail-closed must never lock the operator out of inspection and repair."""
    def _boom(**_kwargs):
        raise OSError('sentinel probe exploded')

    monkeypatch.setattr('daecore.sentinel.lifecycle.sentinel_state_any', _boom)
    monkeypatch.setattr('daecore.sentinel.lifecycle.sentinel_state', _boom)
    for argv in (
        ['daecore', 'status'],
        ['daecore', 'enable'],
        ['daecore', 'doctor'],
    ):
        reached: list[str] = []

        code = _run(argv, monkeypatch, handlers=_reaching_handlers(argv[1], reached))

        assert reached == [argv[1]], argv
        assert code != exit_codes.DISABLED, argv


def test_indeterminate_json_refusal_carries_a_distinct_code(
    disabled_home, monkeypatch, capsys,
):
    # A machine consumer must be able to tell "definitely fenced" from
    # "fence unreadable" without parsing prose.
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.sentinel_state_any',
        lambda **_kwargs: 'indeterminate',
    )
    code = _run(
        ['daecore', 'remember', 'blocked write', '--json'],
        monkeypatch,
        handlers=_exploding_handlers('remember'),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    envelope = json.loads(captured.out)
    assert envelope['ok'] is False
    assert envelope['code'] == 'sentinel-indeterminate'


def _dispatch_observing_housekeeping(argv, monkeypatch, *, command):
    """Run _dispatch with the command's handler stubbed, returning the
    passive/background mocks so a test can assert whether any hidden write
    path ran."""
    handlers = _parser._build_command_handlers()
    handlers[command] = lambda _args: exit_codes.OK
    monkeypatch.setattr(sys, 'argv', list(argv))
    with mock.patch(
            'daecore.cli.parser.dispatch._maybe_release_notice',
        ) as release_notice, \
            mock.patch.object(_parser, '_maybe_autonomous_forget_sweep') as sweep, \
            mock.patch.object(_parser, '_maybe_capture_drift') as drift, \
            mock.patch.object(
                _parser, '_build_command_handlers', return_value=handlers,
            ):
        code = _parser._dispatch()
    return code, sweep, drift, release_notice


def test_fenced_dispatch_suppresses_autonomous_housekeeping(
    disabled_home, monkeypatch,
):
    """An exempt operation on a fenced workspace must not run the sweep.

    The forget sweep executes durable record deletions and rides on any
    invocation; an operator running `daecore status` to INSPECT the fence
    did not ask for deletions on the workspace they just fenced.
    """
    code, sweep, drift, release_notice = _dispatch_observing_housekeeping(
        ['daecore', 'status'], monkeypatch, command='status',
    )

    assert code == exit_codes.OK
    sweep.assert_not_called()
    drift.assert_not_called()
    release_notice.assert_not_called()


def test_indeterminate_fence_also_suppresses_housekeeping(
    disabled_home, monkeypatch,
):
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.sentinel_state_any',
        lambda **_kwargs: 'indeterminate',
    )
    code, sweep, _drift, release_notice = _dispatch_observing_housekeeping(
        ['daecore', 'status'], monkeypatch, command='status',
    )

    assert code == exit_codes.OK
    sweep.assert_not_called()
    release_notice.assert_not_called()


def test_unfenced_dispatch_still_runs_housekeeping(enabled_home, monkeypatch):
    # Kills a mutant that suppresses housekeeping unconditionally: on an
    # enabled workspace the activation-opportunity contract stands.
    code, sweep, drift, release_notice = _dispatch_observing_housekeeping(
        ['daecore', 'status'], monkeypatch, command='status',
    )

    assert code == exit_codes.OK
    sweep.assert_called_once()
    drift.assert_called_once()
    release_notice.assert_called_once()


def test_disabled_exit_code_is_distinct_from_every_other_outcome():
    values = [
        exit_codes.OK,
        exit_codes.FAILED,
        exit_codes.USAGE,
        exit_codes.DRIFT,
        exit_codes.PARTIAL,
        exit_codes.DISABLED,
        exit_codes.INTERRUPTED,
    ]
    assert len(set(values)) == len(values)
    assert exit_codes.DISABLED in exit_codes.__all__ or 'DISABLED' in exit_codes.__all__


def test_mcp_stdio_entry_point_never_reaches_this_gate():
    """The MCP path must stay a silent exit-0 no-op for hosts.

    It is a separate console script (`daecore-mcp` ->
    `daecore.scripts.mcp_launcher:main`) whose own gate exits 0 with one
    stderr line, covered by
    tests/scripts/mcp_launcher/test_identity.py::test_user_disabled_launcher_exits_before_proxy_or_spawn.
    Registering an `mcp` verb on this parser would silently route that traffic
    through the refusal above and turn a clean host no-op into an error, so the
    absence of such a verb is pinned here rather than assumed.
    """
    import argparse

    parser = _parser.build_parser()
    action = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    assert 'mcp' not in action.choices
    assert 'mcp' not in _parser._build_command_handlers()
