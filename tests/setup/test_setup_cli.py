"""Integration coverage for the `daecore setup` CLI surface.

Covers the flag surface (including the spellings the user-scope rewrite
retired), how a run chooses hosts, the read-only `--check` and
ownership-derived refresh paths, the approval boundary, plan files, and the
stale-preimage refusals that must precede every mutation.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.setup import cli
from daecore.setup import render as render_mod
from daecore.setup.hosts import HOST_KEYS

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    """Direct handler calls reach guarded host/configuration writers that
    refuse without the registered operation; run under it like dispatch."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


@pytest.fixture
def wired(tmp_path, monkeypatch, relay_renderer):
    """An isolated user environment with every host root redirected.

    All four hosts write under the user home or one of the two host-home
    overrides, so redirecting those three roots is the whole isolation.
    """
    home = tmp_path / 'home'
    home.mkdir()
    codex = tmp_path / 'codex'
    copilot = tmp_path / 'copilot'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('CODEX_HOME', str(codex))
    monkeypatch.setenv('COPILOT_HOME', str(copilot))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'daecore-home'))
    monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
    monkeypatch.chdir(tmp_path)
    # The relay fixture pins the base interpreter; public CLI hooks stay stable.
    monkeypatch.setattr(render_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(render_mod, '_console_script', lambda name: f'C:/bin/{name}.exe')
    return SimpleNamespace(
        home=home,
        codex=codex,
        copilot=copilot,
        claude_rule=home / '.claude' / 'rules' / 'daecore-continuity.md',
        claude_mcp=home / '.claude.json',
        cursor_mcp=home / '.cursor' / 'mcp.json',
        codex_config=codex / 'config.toml',
        codex_agents=codex / 'AGENTS.md',
        copilot_mcp=copilot / 'mcp-config.json',
    )


def _options(**overrides) -> cli.CliOptions:
    defaults = dict(
        hosts=(),
        plan_file=None,
        yes=True,
        force=False,
        refresh_templates=False,
        check=False,
        emit_plan=False,
        interactive=False,
        allow_editable_runtime=True,
    )
    defaults.update(overrides)
    return cli.CliOptions(**defaults)


def _non_tty(monkeypatch) -> None:
    monkeypatch.setattr(
        cli.sys, 'stdin', type('S', (), {'isatty': lambda self: False})(),
    )


def _tty_answering(monkeypatch, answer: str) -> None:
    monkeypatch.setattr(
        cli.sys, 'stdin', type('S', (), {'isatty': lambda self: True})(),
    )
    monkeypatch.setattr('builtins.input', lambda *_a, **_kw: answer)


def _edit_installed_section(path: Path) -> bytes:
    """Edit inside a Daecore-owned markdown section, leaving markers intact."""
    path.write_text(
        path.read_text(encoding='utf-8').replace(
            'Daecore is the agent', 'Daecore is the operator-edited agent',
        ),
        encoding='utf-8',
    )
    return path.read_bytes()


# === Flag surface ===


@pytest.mark.parametrize('host', [*HOST_KEYS, 'detected'])
def test_parser_accepts_every_supported_host_selector(host):
    args = cli.build_parser().parse_args(['--host', host])

    assert args.host == [host]


def test_parser_accepts_the_full_supported_flag_surface(tmp_path):
    args = cli.build_parser().parse_args([
        '--plan', str(tmp_path / 'plan.yaml'),
        '--yes', '--force', '--refresh-templates', '--check',
        '--allow-editable-runtime',
    ])

    assert args.plan == tmp_path / 'plan.yaml'
    assert (args.yes, args.force, args.refresh_templates) == (True, True, True)
    assert (args.check, args.allow_editable_runtime) == (True, True)
    assert args.emit_plan is False


@pytest.mark.parametrize('argv', [
    ['--scope', 'user'],
    ['--scope', 'project'],
    ['--project-root', '.'],
    ['--migrate'],
    ['--dry-run'],
    ['--upgrade'],
    ['--host', 'all'],
    ['--host', 'agents_md'],
    ['--host', 'claude_md'],
])
def test_retired_flag_spellings_are_unparseable(argv):
    """Every one of these named a project-scoped or migration surface the
    user-scope rewrite removed; silently accepting one would let an old
    script believe it still installed something."""
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(argv)

    assert exc.value.code == 2


def test_host_and_plan_selectors_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args([
            '--host', 'codex', '--plan', str(tmp_path / 'setup.yaml'),
        ])

    assert exc.value.code == 2


def test_setup_help_names_every_supported_host():
    description = cli.build_parser().description

    for name in ('Claude Code', 'Cursor', 'Codex', 'GitHub Copilot'):
        assert name in description


def test_setup_refusal_uses_the_designed_error_frame(monkeypatch, capsys):
    def _refuse(_options, **_kwargs):
        raise ValueError('editable runtime requires an explicit override')

    monkeypatch.setattr(cli, '_run', _refuse)

    code = cli.main(['--check', '--host', 'claude'])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ''
    assert 'setup refused' in captured.err
    assert 'editable runtime requires an explicit override' in captured.err
    assert 'fix: daecore setup --help' in captured.err
    assert 'unexpected error' not in captured.err


# === Host selection ===


def test_emit_plan_writes_yaml(capsys):
    rc = cli.main(['--emit-plan'])

    out = capsys.readouterr().out
    assert rc == 0
    assert 'daecore setup plan v1' in out
    assert 'hosts:' in out


def test_non_interactive_run_without_a_selector_refuses(wired, monkeypatch, capsys):
    _non_tty(monkeypatch)

    rc = cli.main([])

    assert rc == 2
    assert 'non-interactive runs must pass' in capsys.readouterr().err
    assert not wired.claude_mcp.exists()


def test_detected_selector_installs_only_the_hosts_present_on_disk(wired):
    (wired.home / '.cursor').mkdir()

    assert cli.main(['--host', 'detected', '--yes']) == 0

    assert wired.cursor_mcp.is_file()
    assert not wired.claude_mcp.exists()
    assert not wired.codex_config.exists()
    assert not wired.copilot_mcp.exists()


def test_explicit_host_installs_an_undetected_host(wired):
    """`--host copilot` is an instruction, not a detection hint: positive
    detection is never required to wire a host the operator named."""
    assert cli.main(['--host', 'copilot', '--yes']) == 0

    assert wired.copilot_mcp.is_file()
    assert (wired.copilot / 'copilot-instructions.md').is_file()
    assert not wired.claude_mcp.exists()


# === `--check` and ownership-derived refresh ===


def test_check_with_an_explicit_host_reports_pending_writes_without_making_them(
    wired, capsys,
):
    rc = cli.main(['--host', 'claude', '--check'])

    out = capsys.readouterr().out
    assert rc == 1
    assert 'file(s) need update' in out
    assert not wired.claude_mcp.exists()
    assert not wired.claude_rule.exists()


def test_owned_check_ignores_unwired_hosts_then_reports_drift_once_owned(
    wired, capsys,
):
    """A bare `--check` derives its scope from Daecore-owned artifacts on
    disk, so an untouched host is not "stale" — but an owned surface that has
    drifted must be reported, and the check itself must never write."""
    assert cli.main(['--check']) == 0
    assert 'All Daecore setup artifacts are current.' in capsys.readouterr().out

    assert cli.main(['--host', 'claude', '--yes']) == 0
    capsys.readouterr()

    assert cli.main(['--check']) == 0
    assert 'All Daecore setup artifacts are current.' in capsys.readouterr().out

    edited = _edit_installed_section(wired.claude_rule)

    assert cli.main(['--check']) == 1
    assert 'file(s) need update' in capsys.readouterr().out
    assert wired.claude_rule.read_bytes() == edited


def test_owned_refresh_does_not_onboard_an_unwired_host(wired):
    assert cli.main(['--host', 'codex', '--yes']) == 0
    assert not wired.claude_mcp.exists()

    assert cli.main(['--refresh-templates', '--yes', '--force']) == 0

    assert not wired.claude_mcp.exists()
    assert not wired.cursor_mcp.exists()
    assert not wired.copilot_mcp.exists()
    assert wired.codex_config.is_file()


# === Editable-runtime guard ===


@pytest.mark.parametrize('host', HOST_KEYS)
def test_every_host_refuses_an_editable_runtime_without_opt_in(
    wired, monkeypatch, capsys, host,
):
    monkeypatch.delenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', raising=False)
    monkeypatch.setattr(cli, 'runtime_project_location', lambda: ROOT)

    rc = cli.main(['--host', host, '--yes'])

    assert rc == 2
    assert 'editable/source Daecore runtime' in capsys.readouterr().err


def test_allow_editable_runtime_opt_in_permits_the_write(wired, monkeypatch):
    monkeypatch.delenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', raising=False)
    monkeypatch.setattr(cli, 'runtime_project_location', lambda: ROOT)

    rc = cli.main(['--host', 'codex', '--yes', '--allow-editable-runtime'])

    assert rc == 0
    assert wired.codex_config.is_file()


def test_check_reports_drift_from_a_source_runtime_instead_of_refusing(
    wired, monkeypatch,
):
    """`--check` writes no host config, so the accidental-wiring refusal has
    nothing to protect: a read-only drift check from a checkout must answer."""
    monkeypatch.delenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', raising=False)
    monkeypatch.setattr(cli, 'runtime_project_location', lambda: ROOT)

    rc = cli.main(['--host', 'claude', '--check'])

    assert rc == 1
    assert not wired.claude_mcp.exists()


# === Approval boundary ===


def test_non_tty_run_without_yes_refuses_before_any_write(wired, monkeypatch):
    _non_tty(monkeypatch)
    monkeypatch.setattr(
        'daecore.daemon.runtime.publish_selected_relay',
        lambda *_a, **_kw: pytest.fail('refusal must precede relay publication'),
    )

    rc = cli.main(['--host', 'claude'])

    assert rc == 2
    assert not wired.claude_mcp.exists()


def test_force_does_not_replace_approval_in_a_non_tty(wired, monkeypatch):
    _non_tty(monkeypatch)

    rc = cli.main(['--host', 'claude', '--force'])

    assert rc == 2
    assert not wired.claude_mcp.exists()


def test_unapproved_refresh_keeps_a_customized_file(wired, monkeypatch):
    assert cli.main(['--host', 'claude', '--yes']) == 0
    edited = _edit_installed_section(wired.claude_rule)
    _non_tty(monkeypatch)

    rc = cli.main(['--host', 'claude', '--refresh-templates'])

    assert rc == 2
    assert wired.claude_rule.read_bytes() == edited


def test_interactive_all_refresh_replaces_the_customized_file(wired, monkeypatch):
    """A real TTY answering [a]ll is informed per-file consent: the file is
    overwritten in place, and no `.new` sidecar is left behind."""
    assert cli.main(['--host', 'claude', '--yes']) == 0
    _edit_installed_section(wired.claude_rule)
    _tty_answering(monkeypatch, 'a')

    rc = cli.main(['--host', 'claude', '--refresh-templates'])

    assert rc == 0
    assert 'operator-edited' not in wired.claude_rule.read_text(encoding='utf-8')
    assert not wired.claude_rule.with_name(wired.claude_rule.name + '.new').exists()


def test_yes_refresh_replaces_the_same_file_as_interactive_all(wired):
    assert cli.main(['--host', 'claude', '--yes']) == 0
    _edit_installed_section(wired.claude_rule)

    rc = cli.main(['--host', 'claude', '--refresh-templates', '--yes'])

    assert rc == 0
    assert 'operator-edited' not in wired.claude_rule.read_text(encoding='utf-8')
    assert not wired.claude_rule.with_name(wired.claude_rule.name + '.new').exists()


# === Stale-preimage refusals ===


def test_plan_wide_preimage_failure_precedes_every_setup_mutation(wired):
    """A target that appears after resolution must abort the whole plan
    before the earlier target in the same host is touched."""
    wired.codex.mkdir(parents=True)
    wired.codex_agents.write_text('# My rules\n', encoding='utf-8')
    resolved = cli.resolve_setup_plan(
        _options(hosts=('codex',)), connected=True,
    )
    assert not isinstance(resolved, int)
    agents_before = wired.codex_agents.read_bytes()
    wired.codex_config.write_text('# appeared after planning\n', encoding='utf-8')

    rc = cli.apply_setup_plan(resolved)

    assert rc == 1
    assert wired.codex_agents.read_bytes() == agents_before
    assert wired.codex_config.read_text(encoding='utf-8') == '# appeared after planning\n'


def test_noop_target_preimage_change_refuses_the_entire_plan(wired):
    from daecore.setup.merge.types import MergeAction

    assert cli.main(['--host', 'copilot', '--yes']) == 0
    resolved = cli.resolve_setup_plan(
        _options(hosts=('copilot',)), connected=True,
    )
    assert not isinstance(resolved, int)
    instructions = wired.copilot / 'copilot-instructions.md'
    item = next(
        item
        for host_plan in resolved.host_plans
        for item in host_plan.items
        if item.target_path == instructions
    )
    assert item.merge_plan.action == MergeAction.NOOP
    instructions.write_text(
        instructions.read_text(encoding='utf-8') + '\n# operator edit\n',
        encoding='utf-8',
    )
    edited = instructions.read_bytes()

    assert cli.apply_setup_plan(resolved) == 1
    assert instructions.read_bytes() == edited


def test_invalid_utf8_in_a_selected_host_is_a_failed_preflight(wired, capsys):
    wired.codex.mkdir(parents=True)
    wired.codex_agents.write_bytes(b'\xff\xfe')

    rc = cli.main(['--host', 'codex', '--yes'])

    assert rc == 1
    assert 'codex planning failed' in capsys.readouterr().err
    assert not wired.codex_config.exists()


def test_only_install_rebuild_may_apply_setup_behind_completed_uninstall(monkeypatch):
    from daecore.daemon.uninstall_transaction import RecoveryResult, RecoveryStatus

    recovery = RecoveryResult(
        RecoveryStatus.UNINSTALLED,
        False,
        'system was uninstalled',
        disposition='uninstalled',
    )
    monkeypatch.setattr(
        'daecore.daemon.uninstall_transaction.recover_uninstall_transaction',
        lambda: recovery,
    )
    released: list[bool] = []
    lease = SimpleNamespace(release=lambda: released.append(True))
    monkeypatch.setattr(
        'daecore.lifecycle_gate.acquire_host_config_lease',
        lambda **_kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    applied: list[object] = []
    monkeypatch.setattr(
        cli, '_apply_setup_plan_locked',
        lambda plan, **_kwargs: applied.append(plan) or 0,
    )
    plan = SimpleNamespace(options=SimpleNamespace())

    assert cli.apply_setup_plan(plan) == 1
    assert applied == []

    assert cli.apply_setup_plan(plan, allow_completed_uninstall=True) == 0
    assert applied == [plan]
    assert released == [True]


# === Stable relay ===


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows host launcher policy')
def test_unusable_host_interpreter_refuses_before_writing_configuration(wired, tmp_path, monkeypatch, capsys):
    scripts = tmp_path / 'broken-venv' / 'Scripts'
    scripts.mkdir(parents=True)
    (scripts / 'python.exe').touch()
    (scripts / 'pythonw.exe').touch()
    monkeypatch.setattr(sys, 'executable', str(scripts / 'python.exe'))

    assert cli.main(['--host', 'codex', '--yes']) == 1
    assert 'repair the venv base interpreter' in capsys.readouterr().err
    assert not wired.codex_config.exists()
    assert not render_mod.relay_script_path().exists()


def test_mcp_and_authoring_hook_depend_on_the_stable_relay(wired, monkeypatch):
    """A failed relay copy blocks MCP registration and the authoring hook; the
    constitution surface launches nothing and has no relay dependency."""
    relay_source = wired.home / 'fake-relay' / 'mcp_relay.py'
    relay_source.parent.mkdir(parents=True)
    relay_source.write_text('# fake relay\n', encoding='utf-8')
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: str(relay_source))

    resolved = cli.resolve_setup_plan(_options(hosts=('claude',)), connected=True)

    assert not isinstance(resolved, int)
    dependent = {item.target_path for _host_plan, item in resolved.relay_dependent_items}
    assert dependent == {wired.claude_mcp, wired.home / '.claude' / 'settings.json'}


def _relay_plan(source: Path, destination: Path) -> cli.ResolvedSetupPlan:
    return cli.ResolvedSetupPlan(
        options=_options(),
        host_plans=(),
        relay=cli.StableRelayPlan(
            source=source,
            destination=destination,
            needs_write=True,
            payload=source.read_bytes(),
            destination_exists=False,
            destination_hash=None,
        ),
        has_actions=True,
    )


def test_stable_relay_apply_refuses_a_source_changed_after_approval(
    wired, tmp_path, monkeypatch,
):
    """The approved bytes must still be the bytes custody reads at
    publication; a source rewritten after approval is refused there, so
    nothing nobody approved reaches the stable path."""
    from daecore.daemon import runtime
    from daecore.paths import relay_script_path

    destination = relay_script_path()
    source = tmp_path / 'mcp_relay.py'
    source.write_bytes(b'approved relay bytes\n')
    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: source)
    plan = _relay_plan(source, destination)
    source.write_bytes(b'changed after approval\n')

    assert cli.apply_setup_plan(plan) == 1
    assert not destination.exists()


def test_stable_relay_publication_refuses_bytes_the_plan_did_not_approve(
    wired, tmp_path, monkeypatch,
):
    """Validation passed on the approved file, but by publication custody
    resolves a relay with other bytes (the selection moved in between): the
    publisher, not the plan, is the last check, and it refuses."""
    from daecore.daemon import runtime
    from daecore.paths import relay_script_path

    destination = relay_script_path()
    approved = tmp_path / 'approved' / 'relay.py'
    approved.parent.mkdir()
    approved.write_bytes(b'approved relay bytes\n')
    live = tmp_path / 'live' / 'relay.py'
    live.parent.mkdir()
    live.write_bytes(b'a relay nobody approved\n')
    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: live)

    assert cli.apply_setup_plan(_relay_plan(approved, destination)) == 1
    assert not destination.exists()


# === Plan files ===


def _load(tmp_path: Path, text: str):
    from daecore.setup.plan_file import load_plan_file

    path = tmp_path / 'plan.yaml'
    path.write_text(text, encoding='utf-8')
    return load_plan_file(path)


def test_unknown_top_level_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unknown keys in root'):
        _load(tmp_path, 'version: 1\ndaemon:\n  port: 7424\n')


def test_retired_host_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unknown host'):
        _load(tmp_path, 'version: 1\nhosts:\n  agents_md:\n    enabled: true\n')


def test_retired_per_host_scope_key_is_rejected(tmp_path):
    """A plan file that still routes a host to project scope must fail loudly
    rather than quietly installing the user-scoped surface instead."""
    with pytest.raises(ValueError, match='hosts.claude'):
        _load(
            tmp_path,
            'version: 1\nhosts:\n  claude:\n    enabled: true\n    scope: project\n',
        )


def test_valid_plan_maps_every_named_host(tmp_path):
    parsed = _load(
        tmp_path,
        'version: 1\nhosts:\n'
        '  claude:\n    enabled: true\n'
        '  cursor:\n    enabled: false\n',
    )

    assert parsed.version == 1
    assert parsed.enabled_hosts == {'claude': True, 'cursor': False}


def test_emitted_sample_plan_round_trips(tmp_path):
    from daecore.setup.plan_file import SAMPLE_PLAN_YAML

    parsed = _load(tmp_path, SAMPLE_PLAN_YAML)

    assert set(parsed.enabled_hosts) == set(HOST_KEYS)


def test_plan_file_selection_drives_the_apply(wired, tmp_path):
    plan = tmp_path / 'plan.yaml'
    plan.write_text(
        'version: 1\nhosts:\n'
        '  cursor:\n    enabled: true\n'
        '  codex:\n    enabled: false\n',
        encoding='utf-8',
    )

    assert cli.main(['--plan', str(plan), '--yes']) == 0

    assert wired.cursor_mcp.is_file()
    assert not wired.codex_config.exists()
    assert not wired.claude_mcp.exists()


# === Interactive picker ===


def test_interactive_picker_offers_one_user_scope_group(monkeypatch, capsys):
    captured: dict[str, object] = {}

    class Separator:
        def __init__(self, title):
            self.title = title

    class Choice:
        def __init__(self, title, *, value, checked):
            self.title = title
            self.value = value
            self.checked = checked

    def checkbox(message, **kwargs):
        captured.update(message=message, **kwargs)
        return SimpleNamespace(ask=lambda: ['codex'])

    monkeypatch.setitem(sys.modules, 'questionary', SimpleNamespace(
        Separator=Separator, Choice=Choice, checkbox=checkbox,
    ))
    signals = {
        host: SimpleNamespace(detected=host == 'codex') for host in HOST_KEYS
    }

    selected = cli._interactive_pick(signals)

    assert selected == {'claude': False, 'cursor': False, 'codex': True, 'copilot': False}
    assert captured['message'] == 'Select hosts to set up:'
    assert captured['instruction'] == '↑↓ move  ·  space toggle  ·  enter confirm'
    choices = captured['choices']
    assert [c.value for c in choices if isinstance(c, Choice)] == list(HOST_KEYS)
    assert all(isinstance(c.title, list) for c in choices if isinstance(c, Choice))
    assert [c.title for c in choices if isinstance(c, Separator)] == [
        '── Agent hosts · user scope · every workspace ──',
    ]
    rules = dict(captured['style'].style_rules)
    assert 'bg:' not in rules['selected']
    assert 'noreverse' in rules['selected']
    capsys.readouterr()


def test_connected_picker_does_not_repeat_the_command_header(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'questionary', SimpleNamespace(
        Separator=lambda title: SimpleNamespace(title=title),
        Choice=lambda title, **kwargs: SimpleNamespace(title=title, **kwargs),
        checkbox=lambda *_a, **_kw: SimpleNamespace(ask=lambda: []),
    ))
    signals = {host: SimpleNamespace(detected=False) for host in HOST_KEYS}

    cli._interactive_pick(signals, connected=True)

    assert 'daecore setup' not in capsys.readouterr().err


# === Uninstall-recovery receipts ===


def test_recovery_receipt_survives_a_standalone_setup_lifecycle(monkeypatch, capsys):
    from daecore import term
    from daecore.daemon.uninstall_transaction import RecoveryResult, RecoveryStatus

    recovery = RecoveryResult(
        RecoveryStatus.ROLLED_BACK,
        True,
        'staged host changes were restored before setup',
        transaction_id='tx-setup-recovery',
        applied=True,
    )
    monkeypatch.setattr(
        'daecore.daemon.uninstall_transaction.recover_uninstall_transaction',
        lambda: recovery,
    )
    resolved = SimpleNamespace(has_actions=False)
    monkeypatch.setattr(cli, 'resolve_setup_plan', lambda _opts, **_kwargs: resolved)

    def apply_setup_plan(_plan, *, flow=None, **_kwargs):
        flow.finish('ready', detail='host configuration verified; written=0; unchanged=1')
        return 0

    monkeypatch.setattr(cli, 'apply_setup_plan', apply_setup_plan)

    with term.lifecycle('daecore setup') as flow:
        rc = cli._run(SimpleNamespace(check=False), flow=flow)

    rendered = capsys.readouterr().out
    assert rc == 0
    assert 'prior uninstall recovery applied' in rendered
    assert 'staged host changes were restored before setup' in rendered
    assert rendered.count('  Ready —') == 1


def test_previously_completed_rollback_does_not_print_an_applied_receipt(
    monkeypatch, capsys,
):
    from daecore import term
    from daecore.daemon.uninstall_transaction import RecoveryResult, RecoveryStatus

    recovery = RecoveryResult(
        RecoveryStatus.ROLLED_BACK,
        True,
        'prepared uninstall staging was already rolled back',
        transaction_id='tx-rolled-back',
        applied=False,
    )
    monkeypatch.setattr(
        'daecore.daemon.uninstall_transaction.recover_uninstall_transaction',
        lambda: recovery,
    )
    monkeypatch.setattr(
        cli, 'resolve_setup_plan',
        lambda _opts, **_kwargs: SimpleNamespace(has_actions=False),
    )
    monkeypatch.setattr(cli, 'apply_setup_plan', lambda *_a, **_kw: 0)

    with term.lifecycle('daecore setup') as flow:
        rc = cli._run(SimpleNamespace(check=False), flow=flow)

    assert rc == 0
    assert 'prior uninstall recovery applied' not in capsys.readouterr().out


def test_cursor_node_advisory_fires_only_for_cursor_without_node(monkeypatch):
    """The Cursor hook is the one surface needing a runtime interpreter, so
    the missing-`node` gap is warned about instead of read back as a green
    check — and never warned for hosts that deliver statically."""
    cursor = SimpleNamespace(enabled=True, host='cursor')
    claude = SimpleNamespace(enabled=True, host='claude')

    monkeypatch.setattr('shutil.which', lambda _name: None)
    assert cli._cursor_node_advisory([claude]) is None
    advisory = cli._cursor_node_advisory([claude, cursor])
    assert advisory is not None and 'node' in advisory

    monkeypatch.setattr('shutil.which', lambda _name: 'C:/tools/node.exe')
    assert cli._cursor_node_advisory([claude, cursor]) is None


def test_host_sandbox_notes_name_the_sandbox_of_a_selected_host_on_its_platform():
    """Codex's Windows sandbox reaches the daemon through a grant the
    operator never made, so setup says how that grant will be reported —
    only for a selected Codex, and only on the platform the sandbox exists."""
    codex = SimpleNamespace(enabled=True, host='codex')
    claude = SimpleNamespace(enabled=True, host='claude')
    skipped_codex = SimpleNamespace(enabled=False, host='codex')

    assert cli._host_sandbox_notes([claude], platform='nt') == []
    assert cli._host_sandbox_notes([skipped_codex], platform='nt') == []
    assert cli._host_sandbox_notes([claude, codex], platform='posix') == []

    (note,) = cli._host_sandbox_notes([claude, codex], platform='nt')
    assert note[0] == 'codex sandbox'
    assert 'CodexSandboxUsers' in note[1]
    assert 'Codex sandbox' in note[1]
    assert 'not as exposure' in note[1]
