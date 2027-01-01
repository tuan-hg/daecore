"""Setup records the files it manages, so what a later version stops writing is removed.

Each test builds the state an earlier version left behind (a file, or a whole
host, that no current row declares) beside a real setup run, and checks that
setup, check, Doctor and uninstall act on exactly what the record names.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from daecore.setup import record
from daecore.setup.hosts import CONSTITUTION_SECTION, SHARED_ARTIFACTS, RemovalSpec
from daecore.setup.merge.types import SetupError
from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan
from tests._helpers.setup import run_host_setup

_HOOK = {'_daecore_owned': 'claude.hooks.authoring@1', 'matcher': 'mcp__daecore__remember',
         'hooks': [{'type': 'command', 'command': 'owned-hook'}]}
_USER_HOOK = {'matcher': 'Bash', 'hooks': [{'type': 'command', 'command': 'user-guard'}]}
_STAMPS = {'_daecore_setup_version': '0.2.0', '_daecore_setup_template_hash': '0a1b2c3d',
           '_daecore_setup_content_hash': '4e5f6a7b', '_daecore_setup_hash_basis': 2}
_HOOK_REMOVAL = RemovalSpec(kind='json-remove-by-sentinel', sentinels=('claude.hooks.authoring@1',),
                            json_paths=('/hooks/PreToolUse',))
_ALWAYS_INSTALLED = len(SHARED_ARTIFACTS.artifacts)


@pytest.fixture(autouse=True)
def _setup_operation():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _settings(env):
    return env.home / '.claude' / 'settings.json'


def _record_settings(env, document, *, host='claude'):
    """An earlier version's attribution hook file, and its record entry."""
    path = _settings(env)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding='utf-8')
    target = record.RecordedTarget(host, path, _HOOK_REMOVAL, 'Daecore model attribution hook')
    record.write_record((*record.read_record(), target))
    return target


def _recorded_paths():
    return {target.target_path for target in record.read_record()}


def test_the_record_round_trips_and_an_unchanged_write_leaves_it_alone(wired):
    targets = (*record.declared_targets(['codex']),
               record.RecordedTarget('claude', _settings(wired), _HOOK_REMOVAL, 'hook'))
    record.write_record(targets)
    first = record.record_path().stat().st_mtime_ns

    record.write_record(reversed(targets))

    assert set(record.read_record()) == set(targets)
    assert record.record_path().stat().st_mtime_ns == first


@pytest.mark.parametrize('damage', [
    b'{"schema_version": 1, "targets": [',
    b'{"schema_version": 2, "targets": []}',
    b'{"schema_version": 1, "targets": [], "extra": 1}',
    b'{"schema_version": 1, "targets": [{"host": "claude", "path": "relative.js", "kind": "delete-file",'
    b' "sentinels": ["a.b@1"], "json_paths": [], "md_section": null, "rationale": "r"}]}',
    b'{"schema_version": 1, "targets": [{"host": "claude", "path": "C:/x.json", "kind": "erase",'
    b' "sentinels": [], "json_paths": [], "md_section": null, "rationale": "r"}]}',
    b'{"schema_version": 1, "targets": [{"host": "claude", "path": "C:/x.json", "kind": "json-remove-by-key",'
    b' "sentinels": ["a@1"], "json_paths": [], "md_section": null, "rationale": "r"}]}',
    b'{"schema_version": 1, "targets": [{"host": "claude", "path": "C:/x.js", "kind": "delete-file",'
    b' "sentinels": [], "json_paths": [], "md_section": null, "rationale": "r"}]}',
])
def test_a_damaged_record_stops_setup_and_uninstall(wired, damage, capsys):
    path = record.record_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(damage)

    assert run_host_setup(['--host', 'codex', '--yes']) == 1
    assert 'setup target record' in capsys.readouterr().err
    assert not wired.codex_config.exists()
    with pytest.raises(SetupError, match='setup target record'):
        build_uninstall_plan()
    assert path.read_bytes() == damage


def test_setup_removes_what_only_the_record_names_and_keeps_the_users(wired, capsys):
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    current = _recorded_paths()
    assert wired.claude_mcp in current and wired.claude_rule in current
    _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK, _USER_HOOK]}, 'theme': 'dark', **_STAMPS})
    before = record.record_path().read_bytes()
    capsys.readouterr()

    assert run_host_setup(['--check']) == 1
    assert record.record_path().read_bytes() == before

    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert json.loads(_settings(wired).read_text(encoding='utf-8')) == {
        'hooks': {'PreToolUse': [_USER_HOOK]}, 'theme': 'dark'}
    assert _recorded_paths() == current
    capsys.readouterr()
    assert run_host_setup(['--check']) == 0


def test_cleanup_alone_never_wires_a_host(wired):
    _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK]}, **_STAMPS})

    assert run_host_setup(['--refresh-templates', '--yes']) == 0

    # Cleanup does not opt into a host. The shared files are always installed.
    assert not _settings(wired).exists()
    assert not wired.claude_rule.exists() and not wired.claude_mcp.exists()
    assert len(record.read_record()) == _ALWAYS_INSTALLED
    assert {target.host for target in record.read_record()} == {'shared'}


def _record_grok_as_cursor():
    """What 0.3.14 recorded: the same files under the name Grok Build had then."""
    record.write_record(replace(target, host='cursor') if target.host == 'grok' else target
                        for target in record.read_record())


def _grok_files(env):
    folder = env.home / '.cursor'
    return {folder / 'hooks' / 'daecore-continuity.js', folder / 'hooks.json', folder / 'mcp.json',
            folder / 'rules' / 'daecore-continuity.md'}


@pytest.mark.parametrize('arguments', [['--refresh-templates'], ['--host', 'grok']])
def test_an_installation_recorded_under_cursor_moves_to_grok(wired, capsys, arguments):
    """An update refreshes what it owns; naming the agent again is what a reader of the release note does."""
    (wired.home / '.cursor').mkdir(parents=True)
    (wired.home / '.cursor' / 'mcp.json').write_text('{"mcpServers": {"mine": {"command": "x"}}}', encoding='utf-8')
    assert run_host_setup(['--host', 'grok', '--host', 'codex', '--yes']) == 0
    _record_grok_as_cursor()
    before = {path: path.read_bytes() for path in _grok_files(wired)}
    capsys.readouterr()
    assert run_host_setup(['--check']) == 0

    assert run_host_setup([*arguments, '--yes']) == 0

    assert {path: path.read_bytes() for path in _grok_files(wired)} == before
    named = {target.host: target.target_path for target in record.read_record()}
    assert 'cursor' not in named and {'grok', 'codex'} <= set(named)
    assert {t.target_path for t in record.read_record() if t.host == 'grok'} == _grok_files(wired)


def test_uninstall_removes_files_recorded_under_cursor(wired):
    (wired.home / '.cursor').mkdir(parents=True)
    (wired.home / '.cursor' / 'mcp.json').write_text('{"mcpServers": {"mine": {"command": "x"}}}', encoding='utf-8')
    assert run_host_setup(['--host', 'grok', '--yes']) == 0
    _record_grok_as_cursor()

    apply_uninstall(build_uninstall_plan())

    folder = wired.home / '.cursor'
    assert json.loads((folder / 'mcp.json').read_text(encoding='utf-8')) == {'mcpServers': {'mine': {'command': 'x'}}}
    assert not (folder / 'hooks' / 'daecore-continuity.js').exists()
    assert not (folder / 'rules' / 'daecore-continuity.md').exists()


def test_an_explicit_host_subset_reconciles_only_its_own_records(wired):
    claude = _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK]}, **_STAMPS})

    assert run_host_setup(['--host', 'codex', '--yes']) == 0

    assert _settings(wired).exists()
    assert claude in record.read_record()
    assert wired.codex_config in _recorded_paths()


def test_a_host_the_inventory_dropped_is_cleaned_only_when_every_host_is_selected(wired, monkeypatch):
    import io
    from types import SimpleNamespace

    from daecore.setup.bootstrap.types import AcceleratorInstallPlan, NativeMemoryPlan
    from daecore.setup.bootstrap.wizard import InstallWizard
    from daecore.setup.bootstrap.words import Downloads
    from daecore.setup.hosts import HOST_KEYS
    from daecore.setup.plan import build_plan
    from daecore.setup.render import build_render_params

    path = wired.home / '.retired-host' / 'mcp.json'
    path.parent.mkdir()
    entry = {'_daecore_owned': 'retired.mcp.daecore@1', 'command': 'retired-relay'}
    path.write_text(json.dumps({'mcpServers': {'daecore': entry, 'other': {'command': 'keep'}}, **_STAMPS}),
                    encoding='utf-8')
    retired = record.RecordedTarget(
        'retired-host', path,
        RemovalSpec(kind='json-remove-by-key', sentinels=('retired.mcp.daecore@1',), json_paths=('/mcpServers/daecore',)),
        'Daecore MCP entry for a retired host')
    record.write_record((retired,))

    # Feed the real retained-target planner into the review renderer before the
    # existing real apply/cleanup proof. Only the final keyboard page is captured.
    plans = build_plan(enabled_hosts=dict.fromkeys(HOST_KEYS, True),
                       render_params=build_render_params(daecore_version='0.2.0'))
    wizard = InstallWizard(stream=io.StringIO())
    pages = []
    # The part of the review page that always shows, without pressing `d`.
    monkeypatch.setattr(wizard, 'page', lambda _number, _title, page, **_kw: pages.extend(page.paragraphs))
    plan = SimpleNamespace(
        options=SimpleNamespace(refresh_templates=True, skip=()),
        runtime_config=SimpleNamespace(config=SimpleNamespace(embedder_model='fixture', reranker_model='fixture')),
        accelerator=AcceleratorInstallPlan('record', 'cpu', 'explicit', mode='cpu'), downloads=Downloads(),
        setup=SimpleNamespace(advisories=(), host_plans=plans, relay=SimpleNamespace(needs_write=False)),
        native_memory=NativeMemoryPlan(), refresh=None,
        fs=SimpleNamespace(finding=None), orphan_manifest=None,
    )
    wizard.approve(plan)
    retired_page = next(page for page in pages if page.startswith('retired-host\n'))
    assert 'Remove retired Daecore configuration: ' + str(path) in retired_page
    assert 'retired-relay' in path.read_text(encoding='utf-8')  # review did not apply

    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    assert 'retired-relay' in path.read_text(encoding='utf-8')
    assert retired in record.read_record()

    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert json.loads(path.read_text(encoding='utf-8')) == {'mcpServers': {'other': {'command': 'keep'}}}
    assert retired not in record.read_record()


_SCRIPT_REMOVAL = RemovalSpec(kind='delete-file', sentinels=('retired.hooks.script@1',))
_OWNED_SCRIPT = ('// daecore-setup-template: v0.2.0 sha:0a1b content_hash:2c3d\n'
                 '// _daecore_owned: retired.hooks.script@1\nconsole.log("owned");\n')
_NOT_OURS = pytest.mark.parametrize('text', [
    "const diagnostic = '_daecore_owned: retired.hooks.script@1';\nconsole.log('user script');\n",
    'const diagnostic = `\n// _daecore_owned: retired.hooks.script@1\n`;\nconsole.log(diagnostic);\n',
    '/*\n// _daecore_owned: retired.hooks.script@1\n*/\nconsole.log("example");\n',
    "'use strict';\n// _daecore_owned: retired.hooks.script@1\n",
    '// note\u2028const marker = `\n// _daecore_owned: retired.hooks.script@1\n`;\nconsole.log(marker);\n',
    '// _daecore_owned: retired.hooks.script\nconsole.log("no version");\n',
    '// _daecore_owned retired.hooks.script@1\nconsole.log("no colon");\n',
    '// _daecore_owned: someone.else.script@1\nconsole.log("foreign");\n',
], ids=['quoted', 'template-literal', 'block-comment', 'after-code', 'js-line-separator', 'no-version', 'no-colon',
        'foreign-owner'])


def _record_script(env, text):
    path = env.home / '.retired-host' / 'hook.js'
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(text.encode('utf-8'))
    record.write_record((record.RecordedTarget('retired-host', path, _SCRIPT_REMOVAL, 'retired script'),))
    return path


@_NOT_OURS
def test_setup_keeps_a_recorded_script_whose_ownership_line_does_not_name_its_owner(wired, text):
    path = _record_script(wired, text)

    assert run_host_setup(['--refresh-templates', '--yes']) == 0

    assert path.read_bytes() == text.encode('utf-8')


@_NOT_OURS
def test_uninstall_keeps_a_recorded_script_whose_ownership_line_does_not_name_its_owner(wired, text):
    path = _record_script(wired, text)

    reports = apply_uninstall(build_uninstall_plan(), dry_run=False)

    assert path.read_bytes() == text.encode('utf-8')
    assert [report.status for report in reports if report.item.target_path == path] == ['skip']


@pytest.mark.parametrize('newline', ['\n', '\r\n'], ids=['lf', 'crlf'])
def test_a_recorded_script_that_names_its_owner_is_removed_by_setup_and_uninstall(wired, newline):
    path = _record_script(wired, _OWNED_SCRIPT.replace('\n', newline))

    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert not path.exists()
    assert len(record.read_record()) == _ALWAYS_INSTALLED
    assert {target.host for target in record.read_record()} == {'shared'}

    _record_script(wired, _OWNED_SCRIPT.replace('\n', newline))
    reports = apply_uninstall(build_uninstall_plan(), dry_run=False)
    assert [report.status for report in reports if report.item.target_path == path] == ['removed']
    assert not path.exists()


def _save_during_removal(monkeypatch, path, edited):
    from daecore.setup import plan

    authorize = plan.require_setup_write_authority

    def save_then_authorize():
        path.write_bytes(edited)
        authorize()

    monkeypatch.setattr(plan, 'require_setup_write_authority', save_then_authorize)


def test_setup_keeps_a_recorded_script_saved_after_its_removal_was_checked(wired, monkeypatch):
    """A file Daecore owns outright is removed only while it holds the bytes the review read: a save
    landing between the comparison and the removal survives, the run fails, and the record keeps it."""
    path = _record_script(wired, _OWNED_SCRIPT)
    edited = path.read_bytes() + b'\n'
    _save_during_removal(monkeypatch, path, edited)

    assert run_host_setup(['--refresh-templates', '--yes']) == 1

    assert path.read_bytes() == edited
    assert path in _recorded_paths()


def test_setup_removes_daecores_entry_from_a_shared_file_saved_during_the_removal(wired, monkeypatch):
    """In a file other programs also write, a save beside Daecore's entry is kept and the removal is
    made again on what was saved."""
    path = _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK, _USER_HOOK]}, **_STAMPS}).target_path
    _save_during_removal(monkeypatch, path, json.dumps(
        {'hooks': {'PreToolUse': [_HOOK, _USER_HOOK]}, 'theme': 'light', **_STAMPS}).encode('utf-8'))

    assert run_host_setup(['--refresh-templates', '--yes']) == 0

    assert json.loads(path.read_text(encoding='utf-8')) == {'hooks': {'PreToolUse': [_USER_HOOK]}, 'theme': 'light'}
    assert path not in _recorded_paths()


@pytest.mark.parametrize('initial', [[], [_HOOK]], ids=['absent-entry', 'edited-entry'])
def test_a_retired_entry_restored_or_edited_after_review_stays_recorded(wired, initial):
    from daecore.setup import cli

    target = _record_settings(wired, {'hooks': {'PreToolUse': initial}})
    options = cli.CliOptions(hosts=(), plan_file=None, yes=True, refresh_templates=True,
                             check=False, interactive=False)
    approved = cli.resolve_setup_plan(options, connected=True)
    assert not isinstance(approved, int)
    edited = json.dumps({'hooks': {'PreToolUse': [{**_HOOK, 'matcher': 'edited'}]}}).encode()
    target.target_path.write_bytes(edited)

    assert cli.apply_setup_plan(approved) == 1
    assert target.target_path.read_bytes() == edited
    assert target in record.read_record()


def test_a_retired_file_still_free_of_daecore_entries_leaves_the_record(wired):
    target = _record_settings(wired, {'hooks': {'PreToolUse': [_USER_HOOK]}})
    original = target.target_path.read_bytes()

    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert target.target_path.read_bytes() == original
    assert target not in record.read_record()


@pytest.mark.parametrize('host', ['claude', 'codex'])
def test_retiring_an_entry_in_a_current_file_requires_its_reviewed_value(wired, host):
    from daecore.setup import cli

    assert run_host_setup(['--host', host, '--yes']) == 0
    if host == 'claude':
        target = wired.claude_mcp
        document = json.loads(target.read_bytes())
        document['retired'] = {'_daecore_owned': 'old.server@1', 'command': 'old-command'}
        reviewed = json.dumps(document).encode()
    else:
        target = wired.codex_config
        reviewed = target.read_bytes() + b'\n[mcp_servers.daecore.tools.retired]\nmode = "old-command"\n'
    target.write_bytes(reviewed)
    options = cli.CliOptions(hosts=(host,), plan_file=None, yes=True, refresh_templates=True,
                             check=False, interactive=False)
    approved = cli.resolve_setup_plan(options, connected=True)
    assert not isinstance(approved, int)
    edited = reviewed.replace(b'old-command', b'personal')
    target.write_bytes(edited)

    assert cli.apply_setup_plan(approved) == 1
    assert target.read_bytes() == edited


def test_a_malformed_retired_toml_block_stops_a_refresh(wired):
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    broken = wired.codex_config.read_bytes() + b'\n# _daecore_owned: old.block@1\n[old]\nkey = "unfinished\n'
    wired.codex_config.write_bytes(broken)

    assert run_host_setup(['--host', 'codex', '--refresh-templates', '--yes']) == 1
    assert wired.codex_config.read_bytes() == broken


def test_declining_a_retired_removal_still_keeps_its_recipe(wired, monkeypatch):
    import sys

    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    target = _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK]}})
    original = target.target_path.read_bytes()
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('daecore.term.choose', lambda *_args, **_kwargs: 'n')
    monkeypatch.setattr('builtins.input', lambda *_: 'y')

    assert run_host_setup(['--refresh-templates']) == 0
    assert target.target_path.read_bytes() == original
    assert target in record.read_record()


def test_a_file_another_row_now_declares_is_never_removed_wholesale(wired):
    moved = record.RecordedTarget('cursor', wired.claude_mcp, _HOOK_REMOVAL, 'an earlier Cursor row')
    record.write_record((moved,))

    assert record.retired_targets(record.read_record()) == ()


@pytest.mark.parametrize('own_text', ['# Mine\n\nAlways cite sources.\n\n', ''])
def test_copilot_instructions_leave_the_users_own_file(wired, own_text):
    """An earlier version's section in `copilot-instructions.md` goes; the user's text stays."""
    assert run_host_setup(['--host', 'copilot', '--yes']) == 0
    current = wired.copilot / 'instructions' / 'daecore-continuity.instructions.md'
    earlier = wired.copilot / 'copilot-instructions.md'
    earlier.write_text(own_text + current.read_text(encoding='utf-8'), encoding='utf-8')
    record.write_record((*record.read_record(), record.RecordedTarget(
        'copilot', earlier, RemovalSpec(kind='markdown-remove-section', md_section=CONSTITUTION_SECTION),
        'Daecore continuity section in Copilot user instructions')))

    assert run_host_setup(['--refresh-templates', '--yes']) == 0

    assert current.is_file()
    if own_text:
        assert earlier.read_text(encoding='utf-8').strip() == own_text.strip()
    else:
        assert not earlier.exists()
    assert earlier not in _recorded_paths()


def test_one_file_recorded_twice_with_different_rules_is_refused(wired):
    first = record.RecordedTarget('claude', _settings(wired), _HOOK_REMOVAL, 'hook')
    second = record.RecordedTarget('retired-host', _settings(wired),
                                   RemovalSpec(kind='delete-file', sentinels=('retired.hooks.script@1',)), 'file')

    with pytest.raises(SetupError, match='twice with different removal rules'):
        record.retired_targets((first, second))


def test_doctor_reports_a_pending_removal_on_a_machine_with_no_managed_host(wired):
    from daecore.setup.assurance_provider import inspect_host_integrations

    _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK]}, **_STAMPS})

    inspection = inspect_host_integrations()

    unsettled = _ALWAYS_INSTALLED + 1
    assert (inspection.managed_hosts, inspection.targets, inspection.drifted_targets) == (0, unsettled, unsettled)


def test_uninstall_removes_what_only_the_record_names(wired):
    _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK, _USER_HOOK]}, **_STAMPS})

    reports = apply_uninstall(build_uninstall_plan(), dry_run=False)

    assert json.loads(_settings(wired).read_text(encoding='utf-8')) == {'hooks': {'PreToolUse': [_USER_HOOK]}}
    assert any(report.item.target_path == _settings(wired) and report.status == 'removed' for report in reports)


def test_a_record_that_cannot_be_saved_first_blocks_every_host_write(wired, monkeypatch, capsys):
    def refuse(_targets):
        raise OSError('disk full')

    monkeypatch.setattr(record, 'write_record', refuse)

    assert run_host_setup(['--host', 'codex', '--yes']) == 1
    out, err = capsys.readouterr()
    assert 'disk full' in err and 'Nothing changed' in out
    assert not wired.codex_config.exists()


def test_a_failed_compaction_keeps_every_target_recorded_and_fails_the_run(wired, monkeypatch):
    retired = _record_settings(wired, {'hooks': {'PreToolUse': [_HOOK]}, **_STAMPS})
    publish = record.write_record
    calls = []

    def second_fails(targets):
        calls.append(1)
        if len(calls) == 2:
            raise OSError('disk full')
        publish(targets)

    monkeypatch.setattr(record, 'write_record', second_fails)
    assert run_host_setup(['--refresh-templates', '--yes']) == 1
    assert not _settings(wired).exists()
    # The record written before any host write still names the removed file.
    assert retired in record.read_record()

    monkeypatch.setattr(record, 'write_record', publish)
    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert retired not in record.read_record()


def test_an_interrupted_apply_leaves_every_planned_target_recorded(wired, monkeypatch):
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr('daecore.setup.execute.apply_plans', interrupted)

    with pytest.raises(KeyboardInterrupt):
        run_host_setup(['--host', 'codex', '--yes'])
    assert {wired.codex_config, wired.codex_agents} <= _recorded_paths()
