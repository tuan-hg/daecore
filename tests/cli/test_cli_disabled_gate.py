"""Default-deny CLI gate for the durable disable sentinel.

Pins dispatch refusal, the verbs needed to inspect or undo the fence, and the
explicit operator override.
"""
from __future__ import annotations

import json
import os
import sys
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.cli import parser as _parser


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
    assert '--while-disabled' not in captured.err
    assert '✗' not in captured.err
    assert command in captured.err


@pytest.mark.parametrize(
    'argv',
    [
        ['daecore', 'status'],
        ['daecore', 'version'],
        ['daecore', 'enable', '--dry-run'],
        ['daecore', 'disable', '--dry-run'],
        ['daecore', 'doctor'],
        ['daecore', 'reports', 'stats'],
    ],
    ids=['status', 'version', 'enable', 'disable', 'doctor', 'report-stats'],
)
def test_allowlisted_command_still_dispatches(disabled_home, monkeypatch, argv):
    """The verbs that report or undo the disabled state must stay reachable.

    Their exit code is their own business -- `reports stats` legitimately fails
    with no index. What matters is that the handler RAN rather than being
    refused at the boundary.
    """
    reached = []
    handlers = _parser._build_command_handlers()
    handlers[argv[1]] = lambda _args: reached.append(argv[1]) or exit_codes.OK

    code = _run(argv, monkeypatch, handlers=handlers)

    assert reached == [argv[1]]
    assert code != exit_codes.DISABLED


def test_while_disabled_bypasses_the_gate(disabled_home, monkeypatch):
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['refresh'] = lambda _args: reached.append('refresh') or exit_codes.OK

    code = _run(
        ['daecore', 'refresh', '--while-disabled'], monkeypatch, handlers=handlers
    )

    assert reached == ['refresh']
    assert code == exit_codes.OK


def test_while_disabled_is_scoped_to_the_invocation_and_forwarded_to_children(
    disabled_home,
    monkeypatch,
) -> None:
    from daecore.cli.parser import dispatch

    observed = []
    handlers = _parser._build_command_handlers()
    handlers['update'] = lambda _args: observed.append(
        os.environ.get(dispatch._CHILD_DISABLED_OVERRIDE_ENV)
    ) or exit_codes.OK
    monkeypatch.delenv(dispatch._CHILD_DISABLED_OVERRIDE_ENV, raising=False)

    code = _run(
        ['daecore', '--while-disabled', 'update'],
        monkeypatch,
        handlers=handlers,
    )

    assert code == exit_codes.OK
    assert observed == ['1']
    assert dispatch._CHILD_DISABLED_OVERRIDE_ENV not in os.environ


def test_child_override_inherits_the_parent_invocations_authority(
    disabled_home,
    monkeypatch,
) -> None:
    from daecore.cli.parser import dispatch

    reached = []
    handlers = _parser._build_command_handlers()
    handlers['refresh'] = lambda _args: reached.append('refresh') or exit_codes.OK
    monkeypatch.setenv(dispatch._CHILD_DISABLED_OVERRIDE_ENV, '1')

    code = _run(['daecore', 'refresh'], monkeypatch, handlers=handlers)

    assert code == exit_codes.OK
    assert reached == ['refresh']


def test_while_disabled_is_position_independent_and_never_reaches_argparse(
    disabled_home, monkeypatch, capsys,
):
    # The flag is stripped pre-parse, so a leaf that never declares it still
    # accepts it in the postfix position.
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['refresh'] = lambda _args: reached.append('refresh') or exit_codes.OK

    code = _run(
        ['daecore', '--while-disabled', 'refresh'], monkeypatch, handlers=handlers
    )

    assert reached == ['refresh']
    assert code == exit_codes.OK
    assert 'unrecognized arguments' not in capsys.readouterr().err


def test_the_token_after_an_end_of_options_marker_is_data_not_an_override(
    disabled_home, monkeypatch,
):
    """`daecore memory search -- --while-disabled` passes the literal string
    as the query. The pre-parse strip must neither consume it (mutating an
    argument the operator meant as data) nor read it as the gate override."""
    handlers = _parser._build_command_handlers()

    def _capture(_args):  # pragma: no cover — must NOT run while disabled
        pytest.fail('handler ran: the data token acted as an override')

    handlers['memory'] = _capture

    code = _run(
        ['daecore', 'memory', 'search', '--', '--while-disabled'],
        monkeypatch, handlers=handlers,
    )

    assert code == exit_codes.DISABLED, 'a data token must not lift the gate'
    # And the token survives in argv for the parse that would consume it.
    assert sys.argv[1:] == ['memory', 'search', '--', '--while-disabled']


def test_the_override_before_the_marker_still_lifts_the_gate_and_keeps_data(
    disabled_home, monkeypatch,
):
    reached: list[object] = []
    handlers = _parser._build_command_handlers()
    handlers['memory'] = (
        lambda args: reached.append(getattr(args, 'query', None)) or exit_codes.OK
    )

    code = _run(
        ['daecore', '--while-disabled', 'memory', 'search', '--', '--while-disabled'],
        monkeypatch, handlers=handlers,
    )

    assert code == exit_codes.OK
    # Only the option-region token was stripped; the data token survived.
    assert sys.argv[1:] == ['memory', 'search', '--', '--while-disabled']
    assert reached == ['--while-disabled']


def test_delegated_setup_path_is_gated_too(disabled_home, monkeypatch, capsys):
    """`setup`/`install` short-circuit before the top-level parser.

    Their resolver stops at the first unknown flag, so the override has to be
    consumed before it runs or `daecore --while-disabled setup` would misroute
    into the empty stub subparser instead of the delegated surface.
    """
    with mock.patch('daecore.cli.setup_commands.cmd_setup') as cmd_setup:
        code = _run(['daecore', 'setup'], monkeypatch)

    assert code == exit_codes.DISABLED
    cmd_setup.assert_not_called()
    assert 'Daecore is disabled' in capsys.readouterr().err


def test_delegated_setup_path_honors_the_override(disabled_home, monkeypatch):
    with mock.patch(
        'daecore.cli.setup_commands.cmd_setup', return_value=exit_codes.OK,
    ) as cmd_setup:
        code = _run(['daecore', '--while-disabled', 'setup'], monkeypatch)

    assert code == exit_codes.OK
    cmd_setup.assert_called_once()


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


def test_project_sentinel_does_not_refuse_the_cross_workspace_daemon(
    tmp_path, monkeypatch,
):
    """One project's sentinel must not decide whether the singleton may run.

    `serve` is the shared daemon every workspace proxies to, and project scope
    means "stay quiet in this project", never "stop the daemon other
    workspaces depend on" -- the same boundary
    tests/server/test_mcp_launcher.py::test_project_disabled_launcher_exits_without_stopping_shared_daemon
    already pins on the launcher side. Reachable in practice: `enable --scope
    user` run from inside a project-disabled directory spawns the daemon as
    `python -m daecore.cli serve`, and the child inherits that cwd.
    """
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    project = tmp_path / 'project'
    (project / '.daecore').mkdir(parents=True)
    (project / '.daecore' / 'disabled').write_text('{}', encoding='utf-8')
    monkeypatch.chdir(project)
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['serve'] = lambda _args: reached.append('serve') or exit_codes.OK

    code = _run(['daecore', 'serve'], monkeypatch, handlers=handlers)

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


def test_enabled_workspace_is_untouched_by_the_gate(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.chdir(tmp_path)
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['refresh'] = lambda _args: reached.append('refresh') or exit_codes.OK

    assert _run(['daecore', 'refresh'], monkeypatch, handlers=handlers) == exit_codes.OK
    assert reached == ['refresh']


def test_json_refusal_uses_the_machine_channel_only(
    disabled_home, monkeypatch, capsys,
):
    """A `--json` consumer must receive a parseable object, not prose.

    Failure envelopes go to stdout by contract: a caller that redirected
    stdout to capture the result must still get an object on a refused run.
    """
    code = _run(
        ['daecore', 'remember', 'blocked write', '--format', 'json'],
        monkeypatch,
        handlers=_exploding_handlers('remember'),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert captured.err == ''
    envelope = json.loads(captured.out)
    assert envelope['ok'] is False
    assert envelope['code'] == 'disabled'
    assert 'daecore enable' in envelope['error']


def test_format_json_leaf_also_gets_the_machine_channel(
    disabled_home, monkeypatch, capsys,
):
    # `--format json` is the other machine spelling; a refusal must not emit
    # human chrome onto a stream a parser owns.
    handlers = _parser._build_command_handlers()

    def _never(_args):
        pytest.fail('runtime handler ran while Daecore was disabled')

    handlers['runtime'] = _never

    code = _run(
        ['daecore', 'runtime', 'hosts', '--format', 'json'],
        monkeypatch,
        handlers=handlers,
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
    assert '--while-disabled' not in captured.err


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


def test_recovery_verbs_stay_reachable_on_an_unreadable_sentinel(
    disabled_home, monkeypatch,
):
    """Fail-closed must never lock the operator out of inspection and repair."""
    def _boom(**_kwargs):
        raise OSError('sentinel probe exploded')

    monkeypatch.setattr('daecore.sentinel.lifecycle.sentinel_state_any', _boom)
    monkeypatch.setattr('daecore.sentinel.lifecycle.sentinel_state', _boom)
    for argv in (
        ['daecore', 'status'],
        ['daecore', 'enable', '--dry-run'],
        ['daecore', 'doctor'],
    ):
        reached = []
        handlers = _parser._build_command_handlers()
        handlers[argv[1]] = (
            lambda _args, _c=argv[1], _reached=reached:
            _reached.append(_c) or exit_codes.OK
        )

        code = _run(argv, monkeypatch, handlers=handlers)

        assert reached == [argv[1]], argv
        assert code != exit_codes.DISABLED, argv


def test_while_disabled_overrides_an_unreadable_sentinel(disabled_home, monkeypatch):
    def _boom(**_kwargs):
        raise OSError('sentinel probe exploded')

    monkeypatch.setattr('daecore.sentinel.lifecycle.sentinel_state_any', _boom)
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['refresh'] = lambda _args: reached.append('refresh') or exit_codes.OK

    code = _run(
        ['daecore', 'refresh', '--while-disabled'], monkeypatch, handlers=handlers
    )

    assert reached == ['refresh']
    assert code == exit_codes.OK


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
        ['daecore', 'remember', 'blocked write', '--format', 'json'],
        monkeypatch,
        handlers=_exploding_handlers('remember'),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    envelope = json.loads(captured.out)
    assert envelope['ok'] is False
    assert envelope['code'] == 'sentinel-indeterminate'


def test_doctor_fix_refuses_while_disabled(disabled_home, monkeypatch, capsys):
    """The allowlist is leaf-aware: `doctor --fix` mutates and must refuse."""
    code = _run(
        ['daecore', 'doctor', '--fix'],
        monkeypatch,
        handlers=_exploding_handlers('doctor'),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert 'doctor --fix' in captured.err
    assert '--while-disabled' not in captured.err


def test_doctor_fix_dry_run_still_dispatches_while_disabled(
    disabled_home, monkeypatch,
):
    # The dry-run plan is read-only and exactly what an operator wants to see
    # before overriding; it must stay reachable.
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['doctor'] = lambda _args: reached.append('doctor') or exit_codes.OK

    code = _run(
        ['daecore', 'doctor', '--fix', '--dry-run'], monkeypatch, handlers=handlers
    )

    assert reached == ['doctor']
    assert code == exit_codes.OK


def test_telemetry_reset_refuses_while_disabled(
    disabled_home, monkeypatch, capsys,
):
    """`reports telemetry --reset` erases telemetry — incident evidence."""
    code = _run(
        ['daecore', 'reports', 'telemetry', '--reset'],
        monkeypatch,
        handlers=_exploding_handlers('reports'),
    )

    captured = capsys.readouterr()
    assert code == exit_codes.DISABLED
    assert 'reports telemetry --reset' in captured.err


def test_mutating_leaves_run_when_enabled(tmp_path, monkeypatch):
    # Kills a mutant that refuses the leaves unconditionally instead of only
    # while the sentinel is set (or unreadable).
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.chdir(tmp_path)
    for argv in (
        ['daecore', 'doctor', '--fix'],
        ['daecore', 'reports', 'telemetry', '--reset'],
    ):
        reached = []
        handlers = _parser._build_command_handlers()
        handlers[argv[1]] = (
            lambda _args, _c=argv[1], _reached=reached:
            _reached.append(_c) or exit_codes.OK
        )

        code = _run(argv, monkeypatch, handlers=handlers)

        assert reached == [argv[1]], argv
        assert code == exit_codes.OK, argv


def test_while_disabled_overrides_the_leaf_gate(disabled_home, monkeypatch):
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['doctor'] = lambda _args: reached.append('doctor') or exit_codes.OK

    code = _run(
        ['daecore', 'doctor', '--fix', '--while-disabled'],
        monkeypatch,
        handlers=handlers,
    )

    assert reached == ['doctor']
    assert code == exit_codes.OK


def test_abbreviated_while_disabled_prefix_is_honored(disabled_home, monkeypatch):
    """argparse resolves unambiguous prefixes; the override must see them.

    The exact-token strip cannot, so the parsed attribute is the second
    override source — without it the operator who abbreviated the documented
    escape hatch was refused with a message telling them to pass the flag
    they had just passed.
    """
    reached = []
    handlers = _parser._build_command_handlers()
    handlers['refresh'] = lambda _args: reached.append('refresh') or exit_codes.OK

    code = _run(
        ['daecore', '--while-dis', 'refresh'], monkeypatch, handlers=handlers
    )

    assert reached == ['refresh']
    assert code == exit_codes.OK


def _dispatch_observing_housekeeping(argv, monkeypatch, *, command):
    """Run _dispatch with the command's handler stubbed, returning the
    housekeeping mocks so a test can assert whether the forget sweep and
    drift capture ran."""
    handlers = _parser._build_command_handlers()
    handlers[command] = lambda _args: exit_codes.OK
    monkeypatch.setattr(sys, 'argv', list(argv))
    with mock.patch.object(_parser, '_maybe_autonomous_forget_sweep') as sweep, \
            mock.patch.object(_parser, '_maybe_capture_drift') as drift, \
            mock.patch.object(
                _parser, '_build_command_handlers', return_value=handlers,
            ):
        code = _parser._dispatch()
    return code, sweep, drift


def test_fenced_dispatch_suppresses_autonomous_housekeeping(
    disabled_home, monkeypatch,
):
    """An allow-listed verb on a fenced workspace must not run the sweep.

    The forget sweep executes durable record deletions and rides on any
    invocation; an operator running `daecore status` to INSPECT the fence
    did not ask for deletions on the workspace they just fenced.
    """
    code, sweep, drift = _dispatch_observing_housekeeping(
        ['daecore', 'status'], monkeypatch, command='status',
    )

    assert code == exit_codes.OK
    sweep.assert_not_called()
    drift.assert_not_called()


def test_indeterminate_fence_also_suppresses_housekeeping(
    disabled_home, monkeypatch,
):
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.sentinel_state_any',
        lambda **_kwargs: 'indeterminate',
    )
    code, sweep, _drift = _dispatch_observing_housekeeping(
        ['daecore', 'status'], monkeypatch, command='status',
    )

    assert code == exit_codes.OK
    sweep.assert_not_called()


def test_unfenced_dispatch_still_runs_housekeeping(tmp_path, monkeypatch):
    # Kills a mutant that suppresses housekeeping unconditionally: on an
    # enabled workspace the activation-opportunity contract stands.
    home = tmp_path / 'home'
    home.mkdir(parents=True)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.chdir(tmp_path)

    code, sweep, drift = _dispatch_observing_housekeeping(
        ['daecore', 'status'], monkeypatch, command='status',
    )

    assert code == exit_codes.OK
    sweep.assert_called_once()
    drift.assert_called_once()


def test_while_disabled_override_unfences_housekeeping(disabled_home, monkeypatch):
    # "Act anyway" is exactly what the operator asked for — housekeeping
    # included, matching every other effect of the override.
    code, sweep, _drift = _dispatch_observing_housekeeping(
        ['daecore', 'refresh', '--while-disabled'], monkeypatch, command='refresh',
    )

    assert code == exit_codes.OK
    sweep.assert_called_once()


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
    tests/server/test_mcp_launcher.py::test_user_disabled_launcher_exits_before_proxy_or_spawn.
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
