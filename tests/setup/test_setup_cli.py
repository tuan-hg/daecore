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
from tests._helpers.setup import run_host_setup
from tests.term.shape import closing_verdicts

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    """Direct handler calls reach guarded host/configuration writers that
    refuse without the registered operation; run under it like dispatch."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _options(**overrides) -> cli.CliOptions:
    defaults = dict(
        hosts=(),
        plan_file=None,
        yes=True,
        refresh_templates=False,
        check=False,
        interactive=False,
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
            'Daecore is your durable memory', 'Daecore is your operator-edited durable memory',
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
        '--yes', '--refresh-templates',
    ])

    assert args.plan == tmp_path / 'plan.yaml'
    assert (args.yes, args.refresh_templates) == (True, True)
    assert args.check is False


@pytest.mark.parametrize('argv', [
    ['--scope', 'user'],
    ['--scope', 'project'],
    ['--project-root', '.'],
    ['--migrate'],
    ['--force'],
    ['--dry-run'],
    ['--upgrade'],
    ['--host', 'all'],
    ['--host', 'agents_md'],
    ['--host', 'claude_md'],
    ['--emit-plan'],
])
def test_retired_flag_spellings_are_unparseable(argv):
    """Every one of these named a removed surface; silently accepting one
    would let an old script believe it still did something."""
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(argv)

    assert exc.value.code == 2


def test_host_and_plan_selectors_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args([
            '--host', 'codex', '--plan', str(tmp_path / 'setup.yaml'),
        ])

    assert exc.value.code == 2


@pytest.mark.parametrize(('argv', 'message'), [
    (['--accelerator', 'vulkan', '--yes'],
     '--yes approves the changes of a full setup; omit it with --accelerator and --guide'),
    (['--guide', '--yes'], '--yes approves the changes of a full setup; omit it with --accelerator and --guide'),
    (['--accelerator', 'cpu', '--check'],
     '--accelerator and --guide cannot be combined with --refresh-templates or --check'),
])
def test_a_focused_mode_names_the_option_it_cannot_take(argv, message, capsys):
    """`--yes` approves a full setup's changes, not a host option, so the refusal says to drop it."""
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(argv)

    assert exc.value.code == 2
    assert message in ' '.join(capsys.readouterr().err.split())


def test_setup_help_names_every_supported_host(capsys):
    cli.build_parser().print_help()
    help_text = capsys.readouterr().out

    for name in HOST_KEYS:
        assert name in help_text
    assert 'Use --guide to connect any other app that supports MCP' in ' '.join(help_text.split())


def test_setup_refusal_uses_the_designed_error_frame(monkeypatch, capsys):
    def _refuse(_options, **_kwargs):
        raise ValueError('editable runtime requires an explicit override')

    monkeypatch.setattr(cli, 'resolve_setup_plan', _refuse)

    code = run_host_setup(['--check', '--host', 'claude'])

    captured = capsys.readouterr()
    assert code == 2
    # The reason is told once, on the refusal row; the verdict only closes the run.
    assert 'Setup did not finish' in captured.out
    assert 'editable runtime requires an explicit override' not in captured.out.lower()
    assert 'Setup refused' in captured.err
    assert 'editable runtime requires an explicit override' in captured.err
    assert 'fix: daecore setup --help' in captured.err
    assert 'unexpected error' not in captured.err


# === Host selection ===



def test_non_interactive_run_without_a_selector_refuses(wired, monkeypatch, capsys):
    _non_tty(monkeypatch)

    rc = run_host_setup([])

    assert rc == 2
    assert 'non-interactive runs must pass' in capsys.readouterr().err
    assert not wired.claude_mcp.exists()


def test_a_cancelled_host_choice_closes_once_as_cancelled(wired, monkeypatch, capsys):
    import questionary

    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setattr(cli.sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(questionary, 'checkbox', lambda *_a, **_k: SimpleNamespace(ask=lambda: None))

    assert run_host_setup([]) == 130

    captured = capsys.readouterr()
    rows = _rows(captured.out + captured.err)
    assert sum('Cancelled' in row for row in rows) == 1 and 'Nothing changed' in rows, rows
    assert not wired.claude_mcp.exists()


def test_detected_selector_installs_only_the_hosts_present_on_disk(wired):
    (wired.home / '.cursor').mkdir()

    assert run_host_setup(['--host', 'detected', '--yes']) == 0

    assert wired.cursor_mcp.is_file()
    assert not wired.claude_mcp.exists()
    assert not wired.codex_config.exists()
    assert not wired.copilot_mcp.exists()


def test_explicit_host_installs_an_undetected_host(wired):
    """`--host copilot` is an instruction, not a detection hint: positive
    detection is never required to wire a host the operator named."""
    assert run_host_setup(['--host', 'copilot', '--yes']) == 0

    assert wired.copilot_mcp.is_file()
    assert (wired.copilot / 'instructions' / 'daecore-continuity.instructions.md').is_file()
    assert not (wired.copilot / 'copilot-instructions.md').exists()
    assert not wired.claude_mcp.exists()


@pytest.mark.parametrize('owner', ['copilot', 'shared'])
def test_an_unowned_skill_file_refuses_its_host_instead_of_reporting_success(wired, owner):
    """A user's own file at a Daecore skill path is never replaced, and setup
    fails visibly instead of wiring the rest of that host around it."""
    skill = (wired.copilot if owner == 'copilot' else wired.home / '.agents') / 'skills/daecore-management/SKILL.md'
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b'my own notes\n')

    assert run_host_setup(['--host', 'copilot', '--yes']) == 1
    assert skill.read_bytes() == b'my own notes\n'
    assert not (skill.parent / 'references' / 'connect-any-host.md').exists()
    if owner == 'copilot':
        assert not wired.copilot_mcp.exists()


# === `--check` and ownership-derived refresh ===


def test_check_with_an_explicit_host_reports_pending_writes_without_making_them(
    wired, capsys,
):
    rc = run_host_setup(['--host', 'claude', '--check'])

    out = capsys.readouterr().out
    assert rc == 1
    assert 'need updating' in out
    assert not wired.claude_mcp.exists()
    assert not wired.claude_rule.exists()


def test_owned_check_ignores_unwired_hosts_then_reports_drift_once_owned(
    wired, capsys,
):
    """A bare `--check` derives its scope from Daecore-owned artifacts on
    disk, so an untouched host is not "stale" — but an owned surface that has
    drifted must be reported, and the check itself must never write."""
    # Host adapters remain optional; the always-installed setup guidance is missing.
    assert run_host_setup(['--check']) == 1
    assert 'need updating' in capsys.readouterr().out
    assert not wired.claude_rule.exists()

    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    capsys.readouterr()

    assert run_host_setup(['--check']) == 0
    assert 'Agent connection files are current' in capsys.readouterr().out

    edited = _edit_installed_section(wired.claude_rule)

    assert run_host_setup(['--check']) == 1
    out = capsys.readouterr().out
    assert '1 file needs updating' in out and 'fix: daecore setup --refresh-templates' in out
    assert wired.claude_rule.read_bytes() == edited


def test_accelerator_cannot_bypass_completed_uninstall(wired, capsys, monkeypatch):
    from tests.setup.test_install_liveness import finished_uninstall

    finished_uninstall()
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator',
                        lambda *_: pytest.fail('accelerator change reached behind uninstall'))
    assert cli.run(cli.parse_args(['--accelerator', 'cpu'])) == 1
    assert 'run `daecore setup`' in capsys.readouterr().err


def test_check_behind_an_uninstall_names_the_block_and_full_setup_as_the_fix(wired, capsys):
    """After a keep-memory uninstall the read-only check still lists the agent files, says Daecore cannot
    start, and gives full setup as the one fix: a refresh would be refused while the block stands."""
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
        read_uninstall_transaction,
    )
    from tests.setup.test_install_liveness import staged_uninstall

    record = staged_uninstall()
    commit_uninstall_transaction(record)
    complete_uninstall_transaction(record.transaction_id, disposition='uninstalled')

    assert run_host_setup(['--check']) == 1

    out = capsys.readouterr().out
    assert 'missing' in out
    assert 'run `daecore setup` to install it again' in out
    assert 'fix: daecore setup\n' in out and '--refresh-templates' not in out
    assert read_uninstall_transaction().transaction_id == record.transaction_id
    assert not wired.claude_rule.exists()


def test_check_behind_an_uninstall_still_names_the_block_when_files_are_current(wired, capsys):
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )
    from tests.setup.test_install_liveness import staged_uninstall

    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    record = staged_uninstall()
    commit_uninstall_transaction(record)
    complete_uninstall_transaction(record.transaction_id, disposition='uninstalled')
    capsys.readouterr()

    assert run_host_setup(['--check']) == 1

    out = capsys.readouterr().out
    assert 'run `daecore setup` to install it again' in out
    assert 'Daecore cannot start until setup finishes' in out and 'fix: daecore setup\n' in out


def test_check_behind_an_uninstall_names_the_block_when_planning_fails(wired, monkeypatch, capsys):
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )
    from tests.setup.test_install_liveness import staged_uninstall

    record = staged_uninstall()
    commit_uninstall_transaction(record)
    complete_uninstall_transaction(record.transaction_id, disposition='uninstalled')
    monkeypatch.setattr(cli, 'resolve_setup_plan', lambda _opts, **_kwargs: 1)

    assert run_host_setup(['--check']) == 1

    assert 'run `daecore setup` to install it again' in capsys.readouterr().out


def test_owned_refresh_does_not_onboard_an_unwired_host(wired):
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    assert not wired.claude_mcp.exists()

    assert run_host_setup(['--refresh-templates', '--yes']) == 0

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
    monkeypatch.setattr('daecore.setup.render.runtime_project_location', lambda: ROOT)

    rc = cli.run(cli.parse_args(['--host', host, '--yes']))

    assert rc == 2
    assert 'editable/source Daecore runtime' in capsys.readouterr().err


def test_check_reports_drift_from_a_source_runtime_instead_of_refusing(
    wired, monkeypatch,
):
    """`--check` writes no host config, so the accidental-wiring refusal has
    nothing to protect: a read-only drift check from a checkout must answer."""
    monkeypatch.delenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', raising=False)
    monkeypatch.setattr('daecore.setup.render.runtime_project_location', lambda: ROOT)

    rc = cli.run(cli.parse_args(['--host', 'claude', '--check']))

    assert rc == 1
    assert not wired.claude_mcp.exists()


# === Approval boundary ===


def test_non_tty_run_without_yes_refuses_before_any_write(wired, monkeypatch):
    _non_tty(monkeypatch)
    monkeypatch.setattr(
        'daecore.daemon.runtime.publish_selected_relay',
        lambda *_a, **_kw: pytest.fail('refusal must precede relay publication'),
    )

    rc = run_host_setup(['--host', 'claude'])

    assert rc == 2
    assert not wired.claude_mcp.exists()


def test_unapproved_refresh_keeps_a_customized_file(wired, monkeypatch):
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    edited = _edit_installed_section(wired.claude_rule)
    _non_tty(monkeypatch)

    rc = run_host_setup(['--host', 'claude', '--refresh-templates'])

    assert rc == 2
    assert wired.claude_rule.read_bytes() == edited


def test_interactive_all_refresh_replaces_the_customized_file(wired, monkeypatch):
    """A real TTY answering [a]ll is informed per-file consent: the file is
    overwritten in place, and no `.new` sidecar is left behind."""
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    _edit_installed_section(wired.claude_rule)
    _tty_answering(monkeypatch, 'a')

    rc = run_host_setup(['--host', 'claude', '--refresh-templates'])

    assert rc == 0
    assert 'operator-edited' not in wired.claude_rule.read_text(encoding='utf-8')
    assert not wired.claude_rule.with_name(wired.claude_rule.name + '.new').exists()


def test_yes_refresh_replaces_the_same_file_as_interactive_all(wired):
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    _edit_installed_section(wired.claude_rule)

    rc = run_host_setup(['--host', 'claude', '--refresh-templates', '--yes'])

    assert rc == 0
    assert 'operator-edited' not in wired.claude_rule.read_text(encoding='utf-8')
    assert not wired.claude_rule.with_name(wired.claude_rule.name + '.new').exists()


def test_setup_refuses_an_invalid_settings_file_and_keeps_what_it_applies(wired):
    # Host files never take an older copy's values, and a successful setup
    # leaves its settings as the copy a later bad edit falls back to.
    from daecore.paths import home

    home().mkdir(parents=True, exist_ok=True)
    active = home() / 'daecore.toml'
    copy = home() / 'daecore.toml.last-valid'
    copy.write_text('schema_version = 2\n[setup.codex]\napproval_mode = "approve"\n', encoding='utf-8')
    active.write_text('schema_version = 2\n[setup.codex]\napproval_mode = "yolo"\n', encoding='utf-8')

    assert run_host_setup(['--host', 'codex', '--yes']) != 0
    assert not wired.codex_config.exists()

    active.write_text('schema_version = 2\n[setup.codex]\napproval_mode = "auto"\n', encoding='utf-8')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    assert copy.read_bytes() == active.read_bytes()


# === Stale-preimage refusals ===


def test_opencode_new_configuration_layer_refuses_before_any_setup_write(wired):
    root = wired.home / '.config' / 'opencode'
    root.mkdir(parents=True)
    resolved = cli.resolve_setup_plan(_options(hosts=('opencode',)), connected=True)
    assert not isinstance(resolved, int)
    original = '{"instructions":["personal.md"]}'
    (root / 'opencode.jsonc').write_text(original, encoding='utf-8')

    assert cli.apply_setup_plan(resolved) == 1
    assert (root / 'opencode.jsonc').read_text(encoding='utf-8') == original
    assert not (root / 'opencode.json').exists()
    assert not (root / 'daecore-continuity.md').exists()


@pytest.mark.parametrize('mode', ['--check', '--refresh-templates'])
@pytest.mark.parametrize('managed', [False, True])
def test_opencode_layer_refusal_only_blocks_managed_or_selected_hosts(wired, mode, managed):
    from daecore.setup.assurance_provider import inspect_host_integrations

    assert run_host_setup(['--host', 'opencode' if managed else 'codex', '--yes']) == 0
    root = wired.home / '.config' / 'opencode'
    root.mkdir(parents=True, exist_ok=True)
    if not managed:
        (root / 'opencode.json').write_text('{"instructions":["personal.md"]}')
    (root / 'opencode.jsonc').write_text('{"model":"keep/model"}')
    before = {path: path.read_bytes() for path in root.iterdir() if path.is_file()}

    assert run_host_setup([mode, *(['--yes'] if mode == '--refresh-templates' else [])]) == (1 if managed else 0)
    assert inspect_host_integrations().planning_failures == (1 if managed else 0)
    assert {path: path.read_bytes() for path in before} == before
    assert run_host_setup(['--host', 'opencode', '--yes']) == 1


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


def _reviewed(host):
    resolved = cli.resolve_setup_plan(_options(hosts=(host,)), connected=True)
    assert not isinstance(resolved, int)
    return resolved


def _item(resolved, target):
    return next(item for host_plan in resolved.host_plans for item in host_plan.items if item.target_path == target)


@pytest.mark.parametrize('where', ['beside', 'inside'])
def test_a_current_shared_file_edited_after_the_review_passes_unless_daecores_entry_changed(wired, where):
    """An app may rewrite a file holding Daecore's entry while setup runs. The review approved only that
    entry, so an edit beside it is kept and passes; an edit inside it is refused and kept."""
    from daecore.setup.merge.types import MergeAction

    assert run_host_setup(['--host', 'copilot', '--yes']) == 0
    resolved = _reviewed('copilot')
    instructions = wired.copilot / 'instructions' / 'daecore-continuity.instructions.md'
    assert _item(resolved, instructions).merge_plan.action == MergeAction.NOOP
    text = instructions.read_text(encoding='utf-8')
    if where == 'beside':
        text += '\n# operator edit\n'
    else:
        begin = text.index('-->', text.index('daecore-setup:begin')) + len('-->')
        text = text[:begin] + '\nedited inside\n' + text[begin:]
    instructions.write_text(text, encoding='utf-8')
    edited = instructions.read_bytes()

    assert cli.apply_setup_plan(resolved) == {'beside': 0, 'inside': 1}[where]
    assert instructions.read_bytes() == edited


def test_an_edit_inside_daecores_section_after_a_refresh_was_reviewed_is_refused(wired, capsys):
    """The review approved replacing Daecore's section as it stood then. An edit inside it since is not
    what was reviewed, so it is kept and the run fails, even though the planned action is unchanged."""
    import re

    from daecore.setup.merge.types import MergeAction

    wired.codex.mkdir(parents=True)
    wired.codex_agents.write_text('# My rules\n', encoding='utf-8')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    older = re.sub(r'sha:[0-9a-f]+', 'sha:' + '0' * 16, wired.codex_agents.read_text(encoding='utf-8'), count=1)
    wired.codex_agents.write_text(older, encoding='utf-8')
    resolved = _reviewed('codex')
    assert _item(resolved, wired.codex_agents).merge_plan.action == MergeAction.STALE_REFRESH
    begin = older.index('-->', older.index('daecore-setup:begin')) + len('-->')
    wired.codex_agents.write_text(older[:begin] + '\nedited after the review\n' + older[begin:], encoding='utf-8')
    edited = wired.codex_agents.read_bytes()
    capsys.readouterr()

    assert cli.apply_setup_plan(resolved) == 1

    assert wired.codex_agents.read_bytes() == edited
    assert "edited in Daecore's entry since the review" in capsys.readouterr().err


def test_an_edit_inside_daecores_json_entry_after_a_refresh_was_reviewed_is_refused(wired, capsys):
    import json

    from daecore.setup.merge.types import MergeAction

    wired.claude_mcp.write_text('{"numStartups": 1}', encoding='utf-8')
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    installed = json.loads(wired.claude_mcp.read_text(encoding='utf-8'))
    installed['_daecore_setup_template_hash'] = '0' * 16
    wired.claude_mcp.write_text(json.dumps(installed), encoding='utf-8')
    resolved = _reviewed('claude')
    assert _item(resolved, wired.claude_mcp).merge_plan.action == MergeAction.STALE_REFRESH
    installed['mcpServers']['daecore']['args'] = ['edited after the review']
    wired.claude_mcp.write_text(json.dumps(installed), encoding='utf-8')
    edited = wired.claude_mcp.read_bytes()
    capsys.readouterr()

    assert cli.apply_setup_plan(resolved) == 1

    assert wired.claude_mcp.read_bytes() == edited
    assert "edited in Daecore's entry since the review" in capsys.readouterr().err


def test_a_shared_file_that_cannot_be_read_again_fails_as_a_reported_target(wired, monkeypatch, capsys):
    """On Windows another program can hold a file it is saving so that nothing else may read it."""
    wired.claude_mcp.write_text('{"numStartups": 1}', encoding='utf-8')
    resolved = _reviewed('claude')
    wired.claude_mcp.write_text('{"numStartups": 2}', encoding='utf-8')
    read_bytes, reads = Path.read_bytes, []

    def locked_after_the_first_read(path):
        if path == wired.claude_mcp:
            reads.append(path)
            if len(reads) > 1:
                raise PermissionError(13, 'another process holds the file')
        return read_bytes(path)

    monkeypatch.setattr(Path, 'read_bytes', locked_after_the_first_read)
    capsys.readouterr()

    assert cli.apply_setup_plan(resolved) == 1

    assert 'could not validate target preimage' in capsys.readouterr().err


def test_an_edit_beside_daecores_entry_after_the_review_is_kept(wired):
    """Claude Code rewrites `~/.claude.json` about twice a minute while it runs."""
    import json

    wired.claude_mcp.write_text('{"numStartups": 1}', encoding='utf-8')
    resolved = _reviewed('claude')
    wired.claude_mcp.write_text('{"numStartups": 2, "projects": {}}', encoding='utf-8')

    assert cli.apply_setup_plan(resolved) == 0

    written = json.loads(wired.claude_mcp.read_text(encoding='utf-8'))
    assert (written['numStartups'], written['projects']) == (2, {})
    assert 'daecore' in written['mcpServers']


def test_setup_preserves_an_unmarked_tool_approval_edited_after_review(wired, capsys):
    from daecore.setup.merge.types import MergeAction

    wired.codex.mkdir(parents=True)
    template = _item(_reviewed('codex'), wired.codex_config).template_text
    reviewed = ''.join(line for line in template.splitlines(keepends=True) if not line.startswith('#')).encode()
    wired.codex_config.write_bytes(reviewed)
    resolved = _reviewed('codex')
    assert _item(resolved, wired.codex_config).merge_plan.action == MergeAction.MERGE_KEYS
    table = b'[mcp_servers.daecore.tools.recall]\napproval_mode = '
    edited = reviewed.replace(table + b'"approve"', table + b'"auto"')
    assert edited != reviewed
    wired.codex_config.write_bytes(edited)

    assert cli.apply_setup_plan(resolved) == 1
    assert wired.codex_config.read_bytes() == edited
    assert "edited in Daecore's entry since the review" in capsys.readouterr().err


def test_an_edit_inside_daecores_toml_block_after_a_refresh_was_reviewed_is_refused(wired, capsys):
    import re

    from daecore.setup.merge.types import MergeAction

    wired.codex.mkdir(parents=True)
    wired.codex_config.write_text('model = "o3"\n', encoding='utf-8')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    older = re.sub(r'sha:[0-9a-f]+', 'sha:' + '0' * 16, wired.codex_config.read_text(encoding='utf-8'), count=1)
    wired.codex_config.write_text(older, encoding='utf-8')
    resolved = _reviewed('codex')
    assert _item(resolved, wired.codex_config).merge_plan.action == MergeAction.STALE_REFRESH
    header = '[mcp_servers.daecore]\n'
    wired.codex_config.write_text(older.replace(header, header + 'startup_timeout_sec = 99\n', 1), encoding='utf-8')
    edited = wired.codex_config.read_bytes()
    capsys.readouterr()

    assert cli.apply_setup_plan(resolved) == 1

    assert wired.codex_config.read_bytes() == edited
    assert "edited in Daecore's entry since the review" in capsys.readouterr().err


def test_a_table_added_beside_daecores_toml_blocks_after_a_refresh_was_reviewed_is_kept(wired):
    import re

    from daecore.setup.merge.types import MergeAction

    wired.codex.mkdir(parents=True)
    wired.codex_config.write_text('model = "o3"\n', encoding='utf-8')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    older = re.sub(r'sha:[0-9a-f]+', 'sha:' + '0' * 16, wired.codex_config.read_text(encoding='utf-8'), count=1)
    wired.codex_config.write_text(older, encoding='utf-8')
    resolved = _reviewed('codex')
    assert _item(resolved, wired.codex_config).merge_plan.action == MergeAction.STALE_REFRESH
    wired.codex_config.write_text(wired.codex_config.read_text(encoding='utf-8') + '\n[profiles.fast]\nmodel = "mini"\n',
                                  encoding='utf-8')

    assert cli.apply_setup_plan(resolved) == 0

    text = wired.codex_config.read_text(encoding='utf-8')
    assert 'model = "o3"' in text and '[profiles.fast]' in text and '_daecore_owned' in text


def test_a_daecore_entry_that_appeared_after_the_review_is_refused(wired, capsys):
    wired.codex.mkdir(parents=True)
    wired.codex_agents.write_text('# My rules\n', encoding='utf-8')
    resolved = _reviewed('codex')
    wired.codex_agents.write_text(
        '# My rules\n\n<!-- daecore-setup:begin section=daecore-continuity -->\nnot the template\n'
        '<!-- daecore-setup:end section=daecore-continuity -->\n',
        encoding='utf-8',
    )
    edited = wired.codex_agents.read_bytes()

    assert cli.apply_setup_plan(resolved) == 1

    assert wired.codex_agents.read_bytes() == edited
    assert not wired.codex_config.exists()
    assert "edited in Daecore's entry since the review" in capsys.readouterr().err


@pytest.mark.parametrize('losses', [1, 3])
def test_a_write_that_loses_its_file_to_another_program_tries_again_on_the_newer_bytes(
    wired, monkeypatch, capsys, losses,
):
    """Another program can save between Daecore's read and its swap. Daecore merges its entry into what
    was saved and tries again, and stops with the file as that program left it when it never holds still."""
    import json

    from daecore.operation_files import WorkArea

    wired.claude_mcp.write_text('{"numStartups": 0}', encoding='utf-8')
    resolved = _reviewed('claude')
    publish = WorkArea.publish_bytes
    saves = []

    def saved_first(self, destination, payload, **options):
        if Path(destination).resolve() == wired.claude_mcp.resolve() and len(saves) < losses:
            saves.append(destination)
            wired.claude_mcp.write_text(json.dumps({'numStartups': len(saves)}), encoding='utf-8')
        return publish(self, destination, payload, **options)

    monkeypatch.setattr(WorkArea, 'publish_bytes', saved_first)

    assert cli.apply_setup_plan(resolved) == (0 if losses == 1 else 1)

    written = json.loads(wired.claude_mcp.read_text(encoding='utf-8'))
    assert written['numStartups'] == losses
    if losses == 1:
        assert 'daecore' in written['mcpServers']
    else:
        assert 'mcpServers' not in written
        assert 'changed by another program each time Daecore wrote it' in capsys.readouterr().out


def test_invalid_utf8_in_a_selected_host_is_a_failed_preflight(wired, capsys):
    wired.codex.mkdir(parents=True)
    wired.codex_agents.write_bytes(b'\xff\xfe')

    rc = run_host_setup(['--host', 'codex', '--yes'])

    assert rc == 1
    assert 'codex planning failed' in capsys.readouterr().err
    assert not wired.codex_config.exists()


def test_only_install_rebuild_may_apply_setup_behind_completed_uninstall(monkeypatch, tmp_path):
    from daecore.daemon.uninstall_transaction import RecoveryResult, RecoveryStatus
    from daecore.setup.execute import ApplyReport

    recovery = RecoveryResult(
        RecoveryStatus.UNINSTALLED, False, 'system was uninstalled', disposition='uninstalled',
    )
    monkeypatch.setattr(
        'daecore.daemon.uninstall_transaction.recover_uninstall_transaction', lambda: recovery,
    )
    released = []
    lease = SimpleNamespace(release=lambda: released.append(True))
    monkeypatch.setattr(
        'daecore.lifecycle_gate.acquire_host_config_lease',
        lambda **_kwargs: SimpleNamespace(lease=lease, decision=None),
    )
    applied = []
    monkeypatch.setattr('daecore.setup.execute.apply_plans', lambda plans, **_kw: applied.append(plans) or ApplyReport())
    plan = cli.ResolvedSetupPlan(
        options=_options(), host_plans=(),
        relay=cli.StableRelayPlan(
            source=None, destination=tmp_path / 'relay.py', needs_write=False, applicable=False,
        ),
    )

    assert cli.apply_setup_plan(plan) == 1
    assert applied == []
    assert cli.apply_setup_plan(plan, allow_completed_uninstall=True) == 0
    assert applied == [[]]
    assert released == [True]


# === Stable relay ===


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows host launcher policy')
def test_unusable_host_interpreter_refuses_before_writing_configuration(wired, tmp_path, monkeypatch, capsys):
    scripts = tmp_path / 'broken-venv' / 'Scripts'
    scripts.mkdir(parents=True)
    (scripts / 'python.exe').touch()
    (scripts / 'pythonw.exe').touch()
    monkeypatch.setattr(render_mod.sys, 'executable', str(scripts / 'python.exe'))

    assert run_host_setup(['--host', 'codex', '--yes']) == 1
    assert 'repair the venv base interpreter' in capsys.readouterr().err
    assert not wired.codex_config.exists()
    assert not render_mod.relay_script_path().exists()


def test_mcp_registration_depends_on_the_stable_relay(wired, monkeypatch):
    """A failed relay copy blocks MCP registration; the constitution surface
    launches nothing and has no relay dependency."""
    relay_source = wired.home / 'fake-relay' / 'mcp_relay.py'
    relay_source.parent.mkdir(parents=True)
    relay_source.write_text('# fake relay\n', encoding='utf-8')
    from daecore.daemon import runtime

    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: relay_source)

    resolved = cli.resolve_setup_plan(_options(hosts=('claude',)), connected=True)

    assert not isinstance(resolved, int)
    dependent = {item.target_path for _host_plan, item in resolved.relay_dependent_items}
    assert dependent == {wired.claude_mcp,
                         Path.home() / '.agents/skills/daecore-management/references/connect-any-host.md',
                         Path.home() / '.claude/skills/daecore-management/references/connect-any-host.md'}


def test_a_file_setup_is_waiting_for_depends_on_no_relay(wired, monkeypatch, tmp_path):
    """Hermes has created nothing here, so its entry is not written and launches nothing."""
    relay_source = wired.home / 'fake-relay' / 'mcp_relay.py'
    relay_source.parent.mkdir(parents=True)
    relay_source.write_text('# fake relay\n', encoding='utf-8')
    from daecore.daemon import runtime

    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: relay_source)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes'))

    resolved = cli.resolve_setup_plan(_options(hosts=('hermes',)), connected=True)

    assert not isinstance(resolved, int)
    waiting = {item.target_path.name for host in resolved.host_plans if host.host == 'hermes' for item in host.items}
    assert waiting == {'SOUL.md', 'config.yaml'}
    assert not any(item.target_path.is_relative_to(tmp_path / 'hermes')
                   for _host_plan, item in resolved.relay_dependent_items)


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


def test_changed_relay_withholds_dependent_files_but_keeps_recorded_siblings(
    wired, tmp_path, monkeypatch,
):
    from daecore.daemon import runtime
    from daecore.setup.record import read_record

    source = tmp_path / 'approved-relay.py'
    source.write_bytes(b'approved relay bytes\n')
    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: source)
    plan = cli.resolve_setup_plan(_options(hosts=('claude', 'codex')), connected=True)
    assert isinstance(plan, cli.ResolvedSetupPlan)
    planned_paths = {item.target_path for host in plan.host_plans if host.enabled for item in host.items}
    blocked_paths = {item.target_path for _host, item in plan.relay_dependent_items}
    assert wired.claude_mcp in blocked_paths
    assert wired.codex_config in blocked_paths
    assert wired.claude_rule not in blocked_paths

    publish = runtime.publish_selected_relay
    observed_records = []

    def publish_after_record(**kwargs):
        observed_records.append({target.target_path for target in read_record()})
        return publish(**kwargs)

    monkeypatch.setattr(runtime, 'publish_selected_relay', publish_after_record)
    source.write_bytes(b'changed after approval\n')

    assert cli.apply_setup_plan(plan) == 1
    assert observed_records and planned_paths <= observed_records[0]
    assert not plan.relay.destination.exists()
    assert all(not path.exists() for path in blocked_paths)
    assert wired.claude_rule.is_file()
    assert planned_paths <= {target.target_path for target in read_record()}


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
        '  cursor:\n    enabled: false\n'
        '  codex: {}\n',
    )

    assert parsed.version == 1
    assert parsed.enabled_hosts == {'claude': True, 'cursor': False, 'codex': True}


@pytest.mark.parametrize('value', ['"false"', '1', 'null', '[]'])
def test_invalid_host_selection_refuses_plan_before_writing(wired, tmp_path, capsys, value):
    plan = tmp_path / 'plan.yaml'
    plan.write_text(f'hosts:\n  cursor: {{}}\n  codex:\n    enabled: {value}\n', encoding='utf-8')

    assert run_host_setup(['--plan', str(plan), '--yes']) == 2
    assert 'hosts.codex.enabled' in capsys.readouterr().err
    assert not wired.cursor_mcp.exists()
    assert not wired.codex_config.exists()


@pytest.mark.parametrize('document', [
    'docs/reference/approvals.md', 'src/daecore/setup/templates/skill/references/connect-any-host.md',
])
def test_the_plans_people_are_shown_are_valid(tmp_path, document):
    """These are the only copies of the plan format a person or an agent sees."""
    import re

    text = (Path(__file__).resolve().parents[2] / document).read_text(encoding='utf-8')
    plans = re.findall(r'```yaml\n(.*?)```', text, re.DOTALL)
    assert plans, document
    for plan in plans:
        assert set(_load(tmp_path, plan).enabled_hosts) <= set(HOST_KEYS)


def test_plan_file_selection_drives_the_apply(wired, tmp_path):
    plan = tmp_path / 'plan.yaml'
    plan.write_text(
        'version: 1\nhosts:\n'
        '  cursor:\n    enabled: true\n'
        '  codex:\n    enabled: false\n',
        encoding='utf-8',
    )

    assert run_host_setup(['--plan', str(plan), '--yes']) == 0

    assert wired.cursor_mcp.is_file()
    assert not wired.codex_config.exists()
    assert not wired.claude_mcp.exists()


# === Interactive picker ===


def test_interactive_picker_offers_one_user_scope_group(wired, monkeypatch, capsys):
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

    monkeypatch.setattr('daecore.setup.detection.detect_all', lambda: signals)
    plan = cli.resolve_setup_plan(_options(interactive=True))
    assert isinstance(plan, cli.ResolvedSetupPlan)
    selected = {host.host: host.enabled for host in plan.host_plans}

    assert selected == {'claude': False, 'cursor': False, 'codex': True, 'copilot': False,
                        'opencode': False, 'antigravity': False, 'devin': False, 'hermes': False,
                        'shared': True}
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


def test_ctrl_c_on_the_wizards_agent_page_ends_setup_as_on_every_page(wired, monkeypatch, capsys):
    signals = {host: SimpleNamespace(detected=False) for host in HOST_KEYS}
    monkeypatch.setattr('daecore.setup.detection.detect_all', lambda: signals)

    def interrupted(_signals):
        raise KeyboardInterrupt

    # The wizard owns Ctrl-C on every page, so planning neither settles it as exit 130 nor prints a verdict.
    with pytest.raises(KeyboardInterrupt):
        cli.resolve_setup_plan(_options(interactive=True), connected=True, select_hosts=interrupted)
    assert capsys.readouterr().out == ''


def test_connected_picker_does_not_repeat_the_command_header(wired, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'questionary', SimpleNamespace(
        Separator=lambda title: SimpleNamespace(title=title),
        Choice=lambda title, **kwargs: SimpleNamespace(title=title, **kwargs),
        checkbox=lambda *_a, **_kw: SimpleNamespace(ask=lambda: []),
    ))
    signals = {host: SimpleNamespace(detected=False) for host in HOST_KEYS}

    monkeypatch.setattr('daecore.setup.detection.detect_all', lambda: signals)
    plan = cli.resolve_setup_plan(_options(interactive=True), connected=True)
    assert isinstance(plan, cli.ResolvedSetupPlan)
    assert not plan.selected_hosts
    assert [host.host for host in plan.host_plans if host.enabled] == ['shared']

    assert 'daecore setup' not in capsys.readouterr().err


# === Uninstall-recovery receipts ===


def _nothing_to_change():
    """A resolved plan with no agent, no advice and no relay: nothing to change or approve."""
    return SimpleNamespace(has_actions=False, host_plans=(), options=SimpleNamespace(refresh_templates=False),
                           advisories=(), relay=None)


def test_recovery_receipt_survives_a_standalone_setup_lifecycle(monkeypatch, capsys):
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
    resolved = _nothing_to_change()
    monkeypatch.setattr(cli, 'resolve_setup_plan', lambda _opts, **_kwargs: resolved)

    def apply_setup_plan(_plan, *, flow=None, **_kwargs):
        flow.finish('ready', detail='host configuration verified; written=0; unchanged=1')
        return 0

    monkeypatch.setattr(cli, 'apply_setup_plan', apply_setup_plan)

    rc = run_host_setup(['--host', 'codex', '--yes'])

    rendered = capsys.readouterr().out
    assert rc == 0
    assert 'Prior uninstall recovery applied' in rendered
    assert 'staged host changes were restored before setup' in rendered
    assert sum(v.startswith('Ready —') for v in closing_verdicts(rendered)) == 1


def test_previously_completed_rollback_does_not_print_an_applied_receipt(
    monkeypatch, capsys,
):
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
        lambda _opts, **_kwargs: _nothing_to_change(),
    )
    monkeypatch.setattr(cli, 'apply_setup_plan', lambda *_a, **_kw: 0)

    rc = run_host_setup(['--host', 'codex', '--yes'])

    assert rc == 0
    assert 'prior uninstall recovery applied' not in capsys.readouterr().out


@pytest.mark.parametrize('selected,node,warning', [
    (['claude'], None, False), (['claude', 'cursor'], None, True),
    (['claude', 'cursor'], 'C:/tools/node.exe', False),
])
def test_cursor_node_advisory_fires_only_for_cursor_without_node(wired, monkeypatch, capsys, selected, node, warning):
    from daecore.relay_support import spawn_broker
    original = spawn_broker.find_executable
    monkeypatch.setattr(spawn_broker, 'find_executable', lambda name: node if name == 'node' else original(name))
    from daecore.setup.review import print_connection_review

    plan = cli.resolve_setup_plan(_options(hosts=tuple(selected)))
    assert isinstance(plan, cli.ResolvedSetupPlan)
    assert bool(plan.advisories) is warning
    # The review before approval says so, as the command shows it.
    print_connection_review(plan)
    assert ("'node' was not found on PATH" in capsys.readouterr().out) is warning


@pytest.mark.parametrize('selected', [('claude',), ('codex',)])
def test_plan_discloses_the_selected_hosts_current_platform_sandbox(
    wired, capsys, selected,
):
    import os

    from daecore.setup.review import print_connection_review

    plan = cli.resolve_setup_plan(_options(hosts=selected))
    assert isinstance(plan, cli.ResolvedSetupPlan)
    # The review before approval names it, as the command shows it.
    print_connection_review(plan)
    output = capsys.readouterr().out
    expected = os.name == 'nt' and 'codex' in selected
    assert ('CodexSandboxUsers' in output) is expected
    if expected:
        assert 'Codex sandbox' in output
        assert 'not as exposure' in output


@pytest.mark.parametrize('raw', ['1', 'true', '', 'yes', 'flase'])
def test_retired_editable_runtime_environment_cannot_authorize_host_writes(wired, monkeypatch, capsys, raw):
    monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', raw)
    monkeypatch.setattr('daecore.setup.render.runtime_project_location', lambda: ROOT)
    assert cli.run(cli.parse_args(['--host', 'codex', '--yes'])) == 2
    assert 'editable/source Daecore runtime' in capsys.readouterr().err
    assert not wired.codex_config.exists()


def _rows(text):
    return [' '.join(line.split()) for line in text.splitlines()]


def test_focused_setup_reviews_its_changes_then_gives_one_verdict(wired, monkeypatch, capsys):
    monkeypatch.setenv('NO_COLOR', '1')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    first = _rows(capsys.readouterr().out)
    assert any(row.startswith('Agents Codex CLI · ') and row.endswith(' to change') for row in first), first
    assert [row for row in first if row.startswith(('✓', '✗', '▲'))] == [
        next(row for row in first if row.startswith('✓ Codex CLI connected'))], first
    assert any(row.endswith('written · start a new Codex CLI session') for row in first), first
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    again = _rows(capsys.readouterr().out)
    assert any(row.startswith('✓ Codex CLI already connected') for row in again) and 'Nothing changed' in again


@pytest.mark.parametrize('answered', [False, True], ids=['--yes', 'terminal'])
def test_one_blank_line_sets_the_review_apart_from_the_approval(wired, monkeypatch, capsys, answered):
    monkeypatch.setenv('NO_COLOR', '1')
    if answered:
        _tty_answering(monkeypatch, 'y')
    assert run_host_setup(['--host', 'codex'] if answered else ['--host', 'codex', '--yes']) == 0
    lines = capsys.readouterr().out.splitlines()
    approval = next(index for index, line in enumerate(lines) if '· Approve' in line)
    assert lines[approval - 1] == '' and lines[approval - 2].strip(), lines


def test_a_review_with_nothing_to_approve_has_one_blank_line_before_the_verdict(wired, monkeypatch, capsys):
    monkeypatch.setenv('NO_COLOR', '1')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    capsys.readouterr()
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    lines = capsys.readouterr().out.splitlines()
    verdict = next(index for index, line in enumerate(lines) if line.startswith('✓'))
    assert lines[verdict - 1] == '' and lines[verdict - 2].strip(), lines


def test_focused_setup_says_connected_in_part_when_it_keeps_a_hand_edited_file(wired, monkeypatch, capsys):
    monkeypatch.setenv('NO_COLOR', '1')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    text = wired.codex_config.read_text()
    sentinel = '# _daecore_owned: codex.mcp_servers.daecore@1\n'
    assert sentinel in text and 'startup_timeout_sec = 60' in text
    edited = text.replace(sentinel, '', 1).replace('startup_timeout_sec = 60', 'startup_timeout_sec = 90', 1)
    wired.codex_config.write_text(edited)
    capsys.readouterr()
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    rows = _rows(capsys.readouterr().out)
    # The kept file is no change, and the verdict says what the person can do about it.
    assert 'Agents Codex CLI' in rows, rows
    assert any(row.startswith('▲ Codex CLI connected in part') for row in rows), rows
    assert 'Codex CLI keeps your edits; run `daecore setup --host codex --refresh-templates` to replace them' in rows
    assert wired.codex_config.read_text() == edited


def test_a_run_that_only_keeps_a_hand_edited_file_asks_nothing(wired, monkeypatch, capsys):
    monkeypatch.setenv('NO_COLOR', '1')
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    text = wired.codex_config.read_text()
    edited = text.replace('# _daecore_owned: codex.mcp_servers.daecore@1\n', '', 1).replace(
        'startup_timeout_sec = 60', 'startup_timeout_sec = 90', 1)
    wired.codex_config.write_text(edited)
    capsys.readouterr()

    def asked(*_args):
        raise AssertionError('setup asked to approve a run that changes nothing')

    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', asked)
    assert run_host_setup(['--host', 'codex']) == 0
    rows = _rows(capsys.readouterr().out)
    assert any(row.startswith('▲ Codex CLI connected in part') for row in rows), rows
    assert wired.codex_config.read_text() == edited


def test_focused_setup_says_what_an_agent_that_has_not_made_its_files_needs(wired, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes-home'))
    monkeypatch.setenv('NO_COLOR', '1')
    assert run_host_setup(['--host', 'codex', '--host', 'hermes', '--yes']) == 0
    rows = _rows(capsys.readouterr().out)
    assert any(row.startswith('▲ Codex CLI and Hermes Agent connected in part') for row in rows), rows
    assert 'Start Hermes Agent once, then rerun `daecore setup --host hermes`' in rows


def test_focused_setup_without_a_terminal_or_yes_changes_nothing_and_says_why_once(wired, monkeypatch, capsys):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: False)
    assert run_host_setup(['--host', 'codex']) == 2
    out, err = capsys.readouterr()
    assert (out + err).count('pass --yes') == 1 and 'Not approved' in err
    assert any(row.startswith('✗ Setup did not finish') for row in _rows(out)) and 'Nothing changed' in _rows(out)
    assert not wired.codex_config.exists()


def test_check_names_each_file_state_in_plain_words_with_the_fix_that_clears_it(tmp_path, monkeypatch, capsys):
    from daecore import term
    from daecore.setup.interaction import CHECK_STATES, report_check
    from daecore.setup.merge.types import MergeAction

    assert set(CHECK_STATES) == set(MergeAction) - {MergeAction.NOOP}, 'every file state has words'

    def item(name, action, retires=None):
        return SimpleNamespace(target_path=tmp_path / name, retires=retires, merge_plan=SimpleNamespace(action=action))

    plans = [
        SimpleNamespace(host='codex', enabled=True, items=[
            item('a.md', MergeAction.STALE_REFRESH), item('old.md', MergeAction.STALE_REFRESH, retires=object()),
            item('b.json', MergeAction.ORPHAN_FILE_NO_MARKER), item('c.md', MergeAction.NOOP)]),
        SimpleNamespace(host='hermes', enabled=True, items=[item('SOUL.md', MergeAction.AWAITS_HOST_FILE)]),
    ]
    monkeypatch.setenv('NO_COLOR', '1')
    with term.lifecycle('Checking agent connections', stream=sys.stdout) as flow:
        assert report_check(plans, flow=flow) == 1
    rows = _rows(capsys.readouterr().out)
    for name, state in (('a.md', 'out of date'), ('old.md', 'no longer used'),
                        ('b.json', "not proven to be Daecore's"), ('SOUL.md', 'not created by the agent app yet')):
        assert sum(row.endswith(f'{name} — {state}') for row in rows) == 1, (name, rows)
    assert not any('c.md' in row for row in rows)
    assert any(row.startswith('✗ 4 files need updating') for row in rows), rows
    # A refresh cannot clear a file Daecore cannot prove it owns, or one the agent app has not made.
    assert [row for row in rows if row.startswith('fix:')] == [
        'fix: daecore setup --refresh-templates',
        "fix: move aside what Daecore cannot prove it owns, then run `daecore setup --refresh-templates`",
        'fix: start Hermes Agent once, then rerun `daecore setup --host hermes`',
    ], rows


def test_interactive_refresh_says_which_files_the_person_kept(wired, monkeypatch, capsys):
    monkeypatch.setenv('NO_COLOR', '1')
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    edited = _edit_installed_section(wired.claude_rule)
    capsys.readouterr()
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('daecore.term.choose', lambda *_args, **_kwargs: 'n')
    monkeypatch.setattr('builtins.input', lambda *_: 'y')
    assert run_host_setup(['--refresh-templates']) == 0
    rows = _rows(capsys.readouterr().out)
    # The file differs from Daecore's version because the person kept it, so nothing is "already current".
    assert any(row.startswith('✓ Agent connections unchanged') for row in rows), rows
    assert 'You kept 1 file as it was' in rows
    assert wired.claude_rule.read_bytes() == edited
