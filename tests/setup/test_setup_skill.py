"""The printed guide and real user-level skill copies share ownership and bytes."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.setup import cli
from daecore.setup.hosts import HOST_KEYS, SKILL_DOCUMENTS
from tests._helpers.setup import run_host_setup


@pytest.fixture
def no_detected_hosts(wired, monkeypatch):
    monkeypatch.setattr('daecore.setup.detection.detect_all', lambda: {
        host: SimpleNamespace(detected=False) for host in HOST_KEYS
    })
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield wired


def skill_files():
    return [Path.home() / directory / name
            for directory in ('.agents/skills/daecore-management', '.claude/skills/daecore-management')
            for name in SKILL_DOCUMENTS]


def test_guide_is_read_only_and_matches_both_installed_copies(no_detected_hosts, capsys):
    from daecore.sentinel.frontmatter import read_frontmatter
    from daecore.setup.guide import rendered_guide

    paths = skill_files()
    guide = rendered_guide()
    assert cli.run(cli.parse_args(['--guide'])) == 0
    assert capsys.readouterr().out.rstrip() == guide.rstrip()
    assert not any(path.exists() for path in paths)
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    count = len(SKILL_DOCUMENTS)
    assert '\n'.join(path.read_text(encoding='utf-8') for path in paths[:count]) == guide
    for left, right in zip(paths[:count], paths[count:], strict=True):
        assert left.read_bytes() == right.read_bytes()
        assert read_frontmatter(left.read_text(encoding='utf-8')).ownership is not None
        assert not left.is_symlink()
    main = paths[0].read_text(encoding='utf-8')
    assert 'forget' not in main and '14 tools' not in main
    assert 'Continuity constitution' not in main
    assert not no_detected_hosts.claude_mcp.exists()
    assert run_host_setup(['--check']) == 0


def test_guide_shows_diagnosis_without_a_broken_connection(no_detected_hosts, monkeypatch, capsys):
    monkeypatch.setattr('daecore.daemon.runtime.selected_native_relay', lambda: None)
    assert cli.run(cli.parse_args(['--guide'])) == 1
    output = capsys.readouterr()
    assert 'No verified connection program' in output.err
    assert '# Diagnose Daecore' in output.out and 'daecore doctor' in output.out
    assert '```json' not in output.out and '{{' not in output.out
    assert not any(path.exists() for path in skill_files())


def test_manual_entry_reaches_the_same_port_as_a_managed_host_on_cold_start(
    no_detected_hosts, tmp_path, monkeypatch, capsys,
):
    from daecore.paths import home
    from daecore.relay_support.identity import resolve_daemon_url

    home().mkdir(parents=True, exist_ok=True)
    (home() / 'daecore.toml').write_text('schema_version = 2\n[setup.daemon]\nport = 8123\n', encoding='utf-8')
    assert cli.run(cli.parse_args(['--guide'])) == 0
    snippet = capsys.readouterr().out.split('```json\n', 1)[1].split('```', 1)[0]
    manual = json.loads(snippet)
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    managed = json.loads(no_detected_hosts.claude_mcp.read_text(encoding='utf-8'))['mcpServers']['daecore']

    monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
    monkeypatch.delenv('DAECORE_DAEMON_PORT', raising=False)
    for entry in (managed, manual):
        with monkeypatch.context() as client:
            for key, value in entry.get('env', {}).items():
                client.setenv(key, value)
            assert resolve_daemon_url(tmp_path / 'no-pid-file')[2] == 8123
    assert manual['command'] == managed['command']
    assert manual['args'] == managed['args']
    assert manual['env']['DAECORE_CLI'] == managed['env']['DAECORE_CLI']


def test_custom_client_plan_installs_shared_files_without_changing_detected_hosts(
    no_detected_hosts, monkeypatch, tmp_path,
):
    from daecore.paths import relay_script_path

    monkeypatch.setattr('daecore.setup.detection.detect_all', lambda: {
        host: SimpleNamespace(detected=True) for host in HOST_KEYS
    })
    host_paths = [
        no_detected_hosts.claude_mcp, no_detected_hosts.claude_rule,
        no_detected_hosts.codex_config, no_detected_hosts.codex_agents,
        no_detected_hosts.cursor_mcp, no_detected_hosts.copilot_mcp,
    ]
    original = b'Existing client configuration.\n'
    for path in host_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(original)

    # The plan the skill tells an agent to save, word for word.
    reference = Path(__file__).resolve().parents[2] / 'src/daecore/setup/templates/skill/references/connect-any-host.md'
    plan = reference.read_text(encoding='utf-8').split('```yaml\n', 1)[1].split('```', 1)[0]
    plan_path = tmp_path / 'custom-client.yaml'
    plan_path.write_text(plan, encoding='utf-8')

    assert run_host_setup(['--plan', str(plan_path), '--yes']) == 0
    assert all(path.is_file() for path in skill_files())
    from daecore.daemon import runtime

    assert not relay_script_path().exists()
    guide = next(path for path in skill_files() if path.name == 'connect-any-host.md')
    assert Path(runtime.native_relay_command()[0]).as_posix() in guide.read_text(encoding='utf-8')
    assert all(path.read_bytes() == original for path in host_paths)


def test_edited_guidance_is_detected_and_restored_by_setup(no_detected_hosts):
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    path = skill_files()[0]
    original = path.read_bytes()
    path.write_bytes(original + b'\nUser customization.\n')
    assert run_host_setup(['--check']) == 1
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    assert path.read_bytes() == original
    assert run_host_setup(['--check']) == 0


def test_doctor_checks_shared_guidance_without_a_selected_host(no_detected_hosts):
    from daecore.doctor.session import run_doctor
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    skill_files()[0].unlink()
    with yield_operation_admission():
        with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
            result = run_doctor()
    check = next(check for area in result.areas for check in area.checks if check.check_id == 'host.integrations.health')
    assert check.available
    assert check.reason_code == 'host_integration_drift'
    assert check.counts['managed_hosts'] == 0
    assert check.counts['drifted_targets'] == 1


@pytest.mark.parametrize('metadata', ['',
    'metadata:\n  _daecore_owned: |\n    Quoted example\n    # _daecore_owned: shared.skill.daecore-management@1\n',
    'metadata:\n  _daecore_owned: "shared.skill.daecore-management@1\\n"\n',
])
def test_foreign_skill_blocks_refresh_and_uninstall_without_overwriting_it(no_detected_hosts, metadata):
    from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan

    path = skill_files()[0]
    path.parent.mkdir(parents=True)
    original = f'---\nname: daecore-management\n{metadata}---\nUser-owned skill.\n'
    path.write_text(original)
    assert run_host_setup(['--host', 'detected', '--yes']) == 1
    assert run_host_setup(['--refresh-templates', '--yes']) == 1
    apply_uninstall(build_uninstall_plan())
    assert path.read_text() == original
    assert not any(target.exists() for target in skill_files()[1:])


@pytest.mark.parametrize('action', ['create', 'noop', 'retired'])
def test_link_inserted_after_planning_refuses_skill_actions(no_detected_hosts, tmp_path, action):
    import os
    import subprocess

    from daecore.setup.execute import apply_plans, validate_plan_preimages
    from daecore.setup.plan import build_plan
    from daecore.setup.render import build_render_params

    exists = action != 'create'
    if exists:
        assert run_host_setup(['--host', 'detected', '--yes']) == 0
    target = skill_files()[0].parent
    if action == 'retired':
        from daecore.setup.hosts import RemovalSpec
        from daecore.setup.record import RecordedTarget, read_record, write_record

        target = tmp_path / 'retired-guidance'
        target.mkdir()
        retired = target / 'SKILL.md'
        retired.write_bytes(skill_files()[0].read_bytes())
        write_record((*read_record(), RecordedTarget('shared', retired,
                     RemovalSpec(kind='delete-file', sentinels=('shared.skill.daecore-management@1',)), 'Retired guidance')))
    from daecore import __version__
    plans = build_plan(enabled_hosts={host: False for host in HOST_KEYS},
                       render_params=build_render_params(daecore_version=__version__))
    outside = tmp_path / 'outside-guidance'
    assert target.resolve().is_relative_to(tmp_path.resolve())
    assert outside.resolve().is_relative_to(tmp_path.resolve())
    if exists:
        target.rename(outside)
    else:
        outside.mkdir()
        target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == 'nt':
            subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command',
                            'New-Item -ItemType Junction -Path $env:TEST_SKILL_LINK -Value $env:TEST_SKILL_TARGET | Out-Null'],
                           env=dict(os.environ, TEST_SKILL_LINK=str(target), TEST_SKILL_TARGET=str(outside)),
                           check=True, capture_output=True)
        else:
            target.symlink_to(outside, target_is_directory=True)
    except OSError:
        if exists:
            outside.rename(target)
        pytest.skip('directory symlink creation unavailable')
    before = {p.relative_to(outside): p.read_bytes() for p in outside.rglob('*') if p.is_file()}
    try:
        assert 'link' in validate_plan_preimages(plans, include_customized=False)
        report = apply_plans(plans)
        assert report.failed > 0
        if action == 'retired':
            item = next(item for plan in plans for item in plan.items if item.retires is not None)
            with pytest.raises(OSError, match='link'):
                item.engine.apply(item.target_path, item.merge_plan, preimage=item.expected_content_hash)
        assert {p.relative_to(outside): p.read_bytes() for p in outside.rglob('*') if p.is_file()} == before
    finally:
        target.rmdir() if target.is_junction() else target.unlink()


def test_relocated_claude_guidance_is_loaded_refreshed_and_removed_without_self_detection(
    no_detected_hosts, monkeypatch, tmp_path,
):
    from daecore.setup.detection import detect_all
    from daecore.setup.record import read_record
    from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan

    relocated = tmp_path / 'relocated-claude'
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(relocated))
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    expected = {relocated / 'skills/daecore-management' / name for name in SKILL_DOCUMENTS}
    assert expected <= {target.target_path for target in read_record()}
    assert all(path.is_file() for path in expected)
    assert not (Path.home() / '.claude').exists()
    assert not detect_all()['claude'].detected
    main = relocated / 'skills/daecore-management/SKILL.md'
    original = main.read_bytes()
    main.write_bytes(original + b'\nUser customization.\n')
    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert main.read_bytes() == original
    reports = apply_uninstall(build_uninstall_plan())
    assert not any(report.status == 'error' for report in reports)
    assert not any(path.exists() for path in expected)


def test_uninstall_removes_only_owned_guidance_and_keeps_extra_files(no_detected_hosts):
    from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan

    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    extra = skill_files()[0].with_name('user-notes.md')
    extra.write_text('Keep these notes.')
    reports = apply_uninstall(build_uninstall_plan())
    assert not any(report.status == 'error' for report in reports)
    assert not any(path.exists() for path in skill_files())
    assert extra.read_text() == 'Keep these notes.'


@pytest.mark.parametrize('options', [['--host', 'codex'], ['--yes'], ['--check'], ['--accelerator', 'cpu']])
def test_guide_does_not_admit_write_options(options):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(['--guide', *options])
    assert error.value.code == 2
