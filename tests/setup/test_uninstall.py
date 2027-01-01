"""Coverage for `daecore uninstall`.

Two surfaces live here. The first half drives the host-wiring plan
(`build_uninstall_plan` / `apply_uninstall`) over a hand-seeded install that
also carries third-party siblings setup itself never writes, so removal
precision is proven against foreign content. The second half drives
`cmd_uninstall` so the destructive sequencing — stop daemon, unwire hosts,
remove the runtime root, optional purge, receipt — is proven end to end.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import exit_codes, term
from daecore.cli.commands.uninstall import cmd_uninstall
from daecore.paths import program_connection_path
from daecore.setup.hosts import host_integration
from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan, resolve_uninstall_plan
from daecore.setup.uninstall_types import UninstallItem
from tests.term.shape import closing_verdicts

_OWNED_SECTION = (
    '<!-- daecore-setup-template: v1.0.0 sha:abc12345 content_hash:def67890 -->\n'
    '<!-- daecore-setup:begin section=daecore-continuity -->\n'
    '## Daecore continuity\n\nContinuity constitution · digest 0123456789abcdef\n'
    '<!-- daecore-setup:end section=daecore-continuity -->\n'
)


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Redirect every host root so each test starts from an empty user home."""
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('APPDATA', str(home / 'AppData' / 'Roaming'))
    monkeypatch.setenv('CODEX_HOME', str(home / '.codex'))
    monkeypatch.setenv('COPILOT_HOME', str(home / '.copilot'))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    from daecore.setup import uninstall_bundle_proof

    def _proved_bundle(target, *, config=None):
        del config
        root = Path(target).resolve(strict=False)
        store = root / 'projects' / 'default' / 'store.enc'
        stores = ()
        if store.is_file():
            stat_result = store.stat()
            stores = (uninstall_bundle_proof.BundleStoreProof(
                relative_path=str(Path('projects') / 'default'),
                physical_path=store.parent.resolve(strict=False),
                identity=(
                    stat_result.st_dev,
                    stat_result.st_ino,
                    stat_result.st_size,
                    stat_result.st_mtime_ns,
                ),
                record_count=0,
            ),)
        return uninstall_bundle_proof.BundleAdoptionProof(
            root, None, 'test-provider', stores, False, 0,
        )

    monkeypatch.setattr(uninstall_bundle_proof, 'prove_bundle_adoptable', _proved_bundle)
    return home


def _targets(home: Path) -> dict[str, Path]:
    return {
        'claude_rule': home / '.claude' / 'rules' / 'daecore-continuity.md',
        'claude_mcp': home / '.claude.json',
        'cursor_hook': home / '.cursor' / 'hooks' / 'daecore-continuity.js',
        'cursor_hooks': home / '.cursor' / 'hooks.json',
        'cursor_mcp': home / '.cursor' / 'mcp.json',
        'codex_agents': home / '.codex' / 'AGENTS.md',
        'codex_config': home / '.codex' / 'config.toml',
        'copilot_md': home / '.copilot' / 'instructions' / 'daecore-continuity.instructions.md',
        'copilot_mcp': home / '.copilot' / 'mcp-config.json',
    }


def _mcp_document(sentinel: str) -> str:
    """One Daecore-owned MCP entry beside a third-party peer entry."""
    return json.dumps({
        'mcpServers': {
            'daecore': {
                '_daecore_owned': sentinel,
                'command': 'C:/bin/daecore-mcp.exe',
                'args': [],
            },
            'brave-search': {'command': 'cmd', 'args': ['/c', 'npx', 'brave']},
        },
    }, indent=2)


def _seed_install(home: Path) -> dict[str, Path]:
    """Drop a complete Daecore host install plus foreign sibling content."""
    paths = _targets(home)
    paths['claude_rule'].parent.mkdir(parents=True)
    paths['claude_rule'].write_text(_OWNED_SECTION, encoding='utf-8')
    paths['claude_mcp'].write_text(
        _mcp_document('claude.mcp.daecore@1'), encoding='utf-8',
    )

    paths['cursor_hook'].parent.mkdir(parents=True)
    paths['cursor_hook'].write_text(
        '// daecore-setup-template: v1.0.0 sha:abc12345 content_hash:def67890\n'
        '// _daecore_owned: cursor.hooks.continuity@1\n'
        "'use strict';\n",
        encoding='utf-8',
    )
    paths['cursor_hooks'].write_text(json.dumps({
        'version': 1,
        'hooks': {
            'sessionStart': [
                {
                    '_daecore_owned': 'cursor.hooks.continuity@1',
                    'type': 'command',
                    'command': 'node "C:/hooks/daecore-continuity.js"',
                    'timeout': 5,
                },
                {'type': 'command', 'command': 'node "C:/hooks/user.js"'},
            ],
        },
    }, indent=2), encoding='utf-8')
    paths['cursor_mcp'].write_text(
        _mcp_document('cursor.mcp.daecore@1'), encoding='utf-8',
    )

    paths['codex_agents'].parent.mkdir(parents=True)
    paths['codex_agents'].write_text(
        '# Project Rules\n\nUser-authored content above.\n\n'
        + _OWNED_SECTION
        + '\n## Local Conventions\nUser-authored content below.\n',
        encoding='utf-8',
    )
    paths['codex_config'].write_text(
        '[mcp_servers.other]\n'
        "command = 'other'\n"
        '\n'
        '# daecore-setup-template: v1.0.0 sha:abc12345 content_hash:def67890\n'
        '\n'
        '# _daecore_owned: codex.mcp_servers.daecore@1\n'
        '[mcp_servers.daecore]\n'
        "command = 'C:/bin/daecore-mcp.exe'\n"
        '\n'
        '# _daecore_owned: codex.mcp_servers.daecore.env@1\n'
        '[mcp_servers.daecore.env]\n'
        "DAECORE_DAEMON_PORT = '7424'\n"
        '\n'
        '# _daecore_owned: codex.mcp_servers.daecore.tools.recall@1\n'
        '[mcp_servers.daecore.tools.recall]\n'
        'approval_mode = "approve"\n'
        '\n# _daecore_owned: codex.hooks.authoring@1\n'
        '[[hooks.PreToolUse]]\nmatcher = "mcp__daecore__remember"\n'
        '[[hooks.PreToolUse.hooks]]\ntype = "command"\ncommand = "owned-hook"\n',
        encoding='utf-8',
    )

    paths['copilot_md'].parent.mkdir(parents=True)
    paths['copilot_md'].write_text(
        '# Copilot instructions\n\nAlways cite sources.\n\n' + _OWNED_SECTION,
        encoding='utf-8',
    )
    paths['copilot_mcp'].write_text(
        _mcp_document('copilot.mcp.daecore@1'), encoding='utf-8',
    )

    # Canonical encrypted memory store — never a host-wiring target.
    store = home / '.daecore' / 'projects' / 'default' / 'store.enc'
    store.parent.mkdir(parents=True)
    store.write_bytes(b'encrypted-store-fixture')
    return paths


# === Host-wiring plan ===


def test_the_plan_is_exactly_the_registry_derived_host_targets(fake_home):
    """All supported integration is user-scoped; the plan is that inventory."""
    expected = {*_targets(fake_home).values(), program_connection_path()}
    expected.update(fake_home / directory / filename
                    for directory in ('.agents/skills/daecore-management', '.claude/skills/daecore-management')
                    for filename in ('SKILL.md', 'references/connect-any-host.md',
                                     'references/maintain.md', 'references/diagnose.md'))
    expected.update(fake_home / path for path in (
        '.cursor/rules/daecore-continuity.md',
        '.config/opencode/daecore-continuity.md', '.config/opencode/opencode.json',
        '.gemini/config/mcp_config.json', '.gemini/config/rules/daecore-continuity.md',
    ))
    expected.update((fake_home / '.devin/rules/daecore-continuity.md',
                     host_integration('devin').root() / 'mcp_config.json'))
    # Hermes has created no files here, so its skill copy is not declared.
    expected.update(host_integration('hermes').root() / name for name in ('SOUL.md', 'config.yaml'))
    expected.update(fake_home / '.gemini/config/skills/daecore-management' / relative
                    for relative in ('SKILL.md', 'references/connect-any-host.md',
                                     'references/maintain.md', 'references/diagnose.md'))
    # The fixture sets COPILOT_HOME, so Copilot's own skill copy is declared.
    expected.update(fake_home / '.copilot/skills/daecore-management' / relative
                    for relative in ('SKILL.md', 'references/connect-any-host.md',
                                     'references/maintain.md', 'references/diagnose.md'))

    plan = build_uninstall_plan()

    assert len(plan) == 35
    assert {item.target_path for item in plan} == expected


def test_uninstall_removes_a_block_only_an_earlier_template_shipped(fake_home):
    """Every owned block in a managed file goes, including one the current
    template no longer ships, so an install no update reached is unwound."""
    paths = _seed_install(fake_home)

    apply_uninstall(build_uninstall_plan(), dry_run=False)

    config = paths['codex_config'].read_text(encoding='utf-8')
    assert '_daecore_owned' not in config and 'owned-hook' not in config
    assert "command = 'other'" in config


def test_json_removal_drops_only_the_owned_mcp_entry(fake_home):
    paths = _seed_install(fake_home)

    apply_uninstall(build_uninstall_plan(), dry_run=False)

    for key in ('claude_mcp', 'cursor_mcp', 'copilot_mcp'):
        doc = json.loads(paths[key].read_text(encoding='utf-8'))
        assert 'daecore' not in doc['mcpServers'], key
        assert doc['mcpServers']['brave-search']['command'] == 'cmd', key


def test_hook_array_removal_keeps_the_users_other_session_hook(fake_home):
    paths = _seed_install(fake_home)

    apply_uninstall(build_uninstall_plan(), dry_run=False)

    hooks = json.loads(paths['cursor_hooks'].read_text(encoding='utf-8'))
    assert hooks['version'] == 1
    assert hooks['hooks']['sessionStart'] == [
        {'type': 'command', 'command': 'node "C:/hooks/user.js"'},
    ]


def test_toml_removal_takes_the_whole_owned_subtree_and_spares_peers(fake_home):
    """Stripping the base block alone would leave `.env` / `.tools.*` behind
    transport-less, which Codex rejects as an invalid config."""
    paths = _seed_install(fake_home)

    apply_uninstall(build_uninstall_plan(), dry_run=False)

    config = paths['codex_config'].read_text(encoding='utf-8')
    assert '[mcp_servers.daecore]' not in config
    assert '[mcp_servers.daecore.env]' not in config
    assert '[mcp_servers.daecore.tools.recall]' not in config
    assert '_daecore_owned' not in config
    assert 'daecore-setup-template:' not in config
    assert "[mcp_servers.other]" in config
    assert "command = 'other'" in config


def test_markdown_removal_closes_the_seam_between_prose_on_both_sides(fake_home):
    """The managed section sits BETWEEN user prose here, so removal has to
    rejoin two halves — a seam that can eat a neighbouring line or strand the
    template-marker comment. Line content is pinned; blank-line count is not."""
    paths = _seed_install(fake_home)

    apply_uninstall(build_uninstall_plan(), dry_run=False)

    text = paths['codex_agents'].read_text(encoding='utf-8')
    assert [line for line in text.splitlines() if line.strip()] == [
        '# Project Rules',
        'User-authored content above.',
        '## Local Conventions',
        'User-authored content below.',
    ]
    assert 'daecore-setup:' not in text
    assert 'daecore-setup-template:' not in text


def test_dry_run_reports_the_removals_without_touching_disk(fake_home):
    paths = _seed_install(fake_home)
    before = {name: path.read_bytes() for name, path in paths.items()}

    reports = apply_uninstall(build_uninstall_plan(), dry_run=True)

    assert {name: path.read_bytes() for name, path in paths.items()} == before
    removed = [report for report in reports if report.status == 'removed']
    assert len(removed) == len(paths)
    assert all('dry-run' in report.detail for report in removed)


def test_a_stale_owned_file_aborts_before_any_target_changes(fake_home):
    """Plan-wide compare-and-swap: a file Daecore owns outright, edited after
    approval, stops the run before any other target changes."""
    paths = _seed_install(fake_home)
    items = resolve_uninstall_plan(build_uninstall_plan())
    edited = paths['cursor_hook'].read_bytes() + b'// edited\n'
    paths['cursor_hook'].write_bytes(edited)

    reports = apply_uninstall(items, dry_run=False)

    assert paths['cursor_hook'].read_bytes() == edited
    assert 'daecore' in json.loads(
        paths['claude_mcp'].read_text(encoding='utf-8')
    )['mcpServers']
    assert '_daecore_owned' in paths['codex_config'].read_text(encoding='utf-8')
    assert any(
        report.status == 'error' and report.detail == 'edited since the review'
        for report in reports
    )


def test_a_save_beside_daecores_entry_after_approval_is_kept(fake_home):
    """In a file other programs also write, only Daecore's entry is held to
    the review: a save beside it is kept and the entry is still removed."""
    paths = _seed_install(fake_home)
    items = resolve_uninstall_plan(build_uninstall_plan())
    paths['codex_config'].write_text(
        paths['codex_config'].read_text(encoding='utf-8') + '\n# edited\n',
        encoding='utf-8',
    )

    reports = apply_uninstall(items, dry_run=False)

    [report] = [report for report in reports if report.item.target_path == paths['codex_config']]
    assert report.status == 'removed'
    remaining = paths['codex_config'].read_text(encoding='utf-8')
    assert '# edited' in remaining and '_daecore_owned' not in remaining
    assert not paths['cursor_hook'].exists()


@pytest.mark.parametrize(('name', 'inside', 'edit'), [
    ('codex_agents', '## Daecore continuity\n', '## Daecore continuity\n\nA note the user added.\n'),
    ('codex_config', "DAECORE_DAEMON_PORT = '7424'\n", "DAECORE_DAEMON_PORT = '7525'\n"),
    ('claude_mcp', 'daecore-mcp.exe', 'edited.exe'),
    ('cursor_hooks', 'daecore-continuity.js', 'changed.js'),
], ids=['markdown', 'toml', 'json-key', 'json-array'])
def test_an_edit_inside_daecores_entry_after_approval_stops_its_removal(fake_home, name, inside, edit):
    """Only Daecore's entry is held to the review in a file others also write: an edit made inside it since
    the review is the user's, so uninstall stops there instead of deleting it."""
    paths = _seed_install(fake_home)
    items = resolve_uninstall_plan(build_uninstall_plan())
    edited = paths[name].read_text(encoding='utf-8').replace(inside, edit)
    paths[name].write_text(edited, encoding='utf-8')

    reports = apply_uninstall(items, dry_run=False)

    [report] = [report for report in reports if report.item.target_path == paths[name]]
    assert report.status == 'error' and report.detail == "edited in Daecore's entry since the review"
    assert paths[name].read_text(encoding='utf-8') == edited
    assert paths['cursor_hook'].exists()  # Validate the entire plan before the first removal.


@pytest.mark.parametrize(('key', 'extra'), [
    (b'"command":', b'"command": "personal", '),
    (b'"daecore":', b'"daecore": {"command": "personal"}, '),
], ids=['command', 'server'])
def test_a_duplicate_json_key_cannot_hide_a_new_value_from_the_review(fake_home, key, extra):
    paths = _seed_install(fake_home)
    path = paths['claude_mcp']
    items = resolve_uninstall_plan(build_uninstall_plan())
    edited = path.read_bytes().replace(key, extra + key, 1)
    path.write_bytes(edited)

    reports = apply_uninstall(items)

    [report] = [report for report in reports if report.item.target_path == path]
    assert report.status == 'error' and 'Duplicate object key' in report.detail
    assert path.read_bytes() == edited
    assert paths['cursor_hook'].exists()


def test_an_entry_an_app_saves_back_after_the_review_found_none_needs_a_new_review(fake_home):
    paths = _seed_install(fake_home)
    paths['claude_mcp'].write_text('{"numStartups": 1}', encoding='utf-8')
    items = resolve_uninstall_plan(build_uninstall_plan())
    [item] = [item for item in items if item.target_path == paths['claude_mcp']]
    assert item.planned_status == 'noop'
    saved_back = json.loads(_mcp_document('claude.mcp.daecore@1'))
    paths['claude_mcp'].write_text(json.dumps({**saved_back, 'numStartups': 2}), encoding='utf-8')

    reports = apply_uninstall(items, dry_run=False)

    [report] = [report for report in reports if report.item.target_path == paths['claude_mcp']]
    assert report.status == 'error' and report.detail == "edited in Daecore's entry since the review"
    assert json.loads(paths['claude_mcp'].read_text(encoding='utf-8')) == {**saved_back, 'numStartups': 2}
    assert paths['cursor_hook'].exists()


@pytest.mark.parametrize(('kind', 'text'), [
    ('jsonc-remove-by-key', '// comment\n{"mcp":{"old":{"_daecore_owned":"old@1","command":"old"}}}'),
    ('yaml-remove-by-key', 'mcp_servers:\n  old:\n    _daecore_owned: old@1\n    command: old\n'),
    ('json-remove-by-key', '{"_daecore_setup_version":"old"}'),
    ('toml-remove-blocks', '# _daecore_owned: codex.mcp_servers.daecore@1\n[mcp_servers.daecore]\n'
                           'command="run"\n[mcp_servers.daecore.tools.recall]\nmode="old"\n'),
], ids=['jsonc', 'yaml', 'stamps', 'toml-dependent-table'])
def test_a_change_to_content_the_removal_would_strip_stops_the_write(tmp_path, kind, text):
    path = tmp_path / 'settings'
    path.write_bytes(text.encode())
    [item] = resolve_uninstall_plan([UninstallItem(path, kind)])
    assert item.planned_status == 'removed'
    edited = text.replace('old', 'edited').encode()
    path.write_bytes(edited)

    [report] = apply_uninstall([item])

    assert report.status == 'error' and report.detail == "edited in Daecore's entry since the review"
    assert path.read_bytes() == edited


def test_an_unparseable_owned_toml_block_stops_removal_before_any_write(fake_home):
    paths = _seed_install(fake_home)
    path = paths['codex_config']
    broken = path.read_bytes().replace(b"'7424'", b"'7424")
    path.write_bytes(broken)

    reports = apply_uninstall(build_uninstall_plan())

    assert any(r.item.target_path == path and r.status == 'error' and 'TOML' in r.detail for r in reports)
    assert path.read_bytes() == broken
    assert paths['cursor_hook'].exists()


@pytest.mark.parametrize(('name', 'note'), [
    ('cursor_hook', b'// saved after approval\n'),
    ('codex_config', b'# saved after approval\n'),
], ids=['owned', 'shared'])
def test_an_edit_saved_after_validation_is_kept(fake_home, monkeypatch, name, note):
    """Validation covers the whole plan before the first target changes, so each
    write compares its own target again. A save landing after validation is
    never deleted or overwritten: a file Daecore owns outright is refused, and
    in a file other programs also write the removal is made on what was saved."""
    from daecore.setup import uninstall

    paths = _seed_install(fake_home)
    target = paths[name]
    edited = target.read_bytes() + note
    validate = uninstall.validate_uninstall_plan

    def validate_then_save(items):
        stale = validate(items)
        target.write_bytes(edited)
        return stale

    monkeypatch.setattr(uninstall, 'validate_uninstall_plan', validate_then_save)

    reports = apply_uninstall(build_uninstall_plan(), dry_run=False)

    [report] = [report for report in reports if report.item.target_path == target]
    if name == 'cursor_hook':
        assert (report.status, report.detail) == ('error', 'edited since the review')
        assert target.read_bytes() == edited
    else:
        assert report.status == 'removed'
        remaining = target.read_text(encoding='utf-8')
        assert '# saved after approval' in remaining and '_daecore_owned' not in remaining


def test_memory_store_is_never_a_host_wiring_target(fake_home):
    _seed_install(fake_home)

    apply_uninstall(build_uninstall_plan(), dry_run=False)

    store = fake_home / '.daecore' / 'projects' / 'default' / 'store.enc'
    assert store.read_bytes() == b'encrypted-store-fixture'


# === `cmd_uninstall` — sequencing, runtime removal, and purge ===


def _uninstall_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        dry_run=False,
        purge=False,
        yes=True,
        confirm_purge=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _never_stop_daemon(monkeypatch, *, stopped: bool = False) -> None:
    """Pin the daemon stop so no test ever touches a real pidfile/process.

    Uninstall resolves `request_daemon_stop` from its module at call time, so
    patching the attribute on the module OBJECT is the seam the live lookup
    reads. A dotted-string target instead depends on sys.modules staying
    populated, which an unrelated cold-start test (test_cli_warmup) — it pops
    `daecore.cli` — does not guarantee.
    """
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: stopped)


def test_cmd_uninstall_removes_runtime_root(fake_home, monkeypatch):
    _never_stop_daemon(monkeypatch)
    runtime_dir = fake_home / '.daecore' / 'runtime' / 'daecore-0.1.0'
    runtime_dir.mkdir(parents=True)
    (runtime_dir / 'sentinel.txt').write_text('venv', encoding='utf-8')
    (fake_home / '.daecore' / 'runtime' / 'current').write_text(
        str(runtime_dir), encoding='utf-8',
    )

    rc = cmd_uninstall(_uninstall_args())

    assert rc == exit_codes.OK
    assert not (fake_home / '.daecore' / 'runtime').exists()


def test_cmd_uninstall_dry_run_does_not_remove_runtime_root(fake_home, monkeypatch):
    _never_stop_daemon(monkeypatch)
    runtime_dir = fake_home / '.daecore' / 'runtime' / 'daecore-0.1.0'
    runtime_dir.mkdir(parents=True)

    rc = cmd_uninstall(_uninstall_args(dry_run=True))

    assert rc == exit_codes.OK
    assert runtime_dir.exists(), 'dry-run must not touch disk'


def test_cmd_uninstall_default_preserves_memory_and_shows_receipt(
    fake_home, monkeypatch, capsys,
):
    _seed_install(fake_home)
    _never_stop_daemon(monkeypatch)

    rc = cmd_uninstall(_uninstall_args())

    assert rc == exit_codes.OK
    store = fake_home / '.daecore' / 'projects' / 'default' / 'store.enc'
    assert store.exists(), 'default uninstall must preserve the memory store'
    out = capsys.readouterr().out
    assert 'Only your encrypted memory remains in this folder' in out
    assert 'pipx uninstall daecore' in out
    assert out.count('Removing Daecore') == 1
    assert sum(v.startswith('Removed from this device —') for v in closing_verdicts(out)) == 1


def test_cmd_uninstall_stops_running_daemon_first(fake_home, monkeypatch):
    calls: list[bool] = []
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: (calls.append(True), True)[1])

    rc = cmd_uninstall(_uninstall_args())

    assert rc == exit_codes.OK
    assert calls == [True]


def test_cmd_uninstall_prompt_window_change_refuses_before_daemon_stop(
    fake_home, monkeypatch,
):
    from daecore.approval import ApprovalDecision, ApprovalStatus

    paths = _seed_install(fake_home)
    mcp = paths['claude_mcp']

    def approve(**_kwargs):
        doc = json.loads(mcp.read_text(encoding='utf-8'))
        doc['operator_note'] = 'changed while confirmation was open'
        mcp.write_text(json.dumps(doc), encoding='utf-8')
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    monkeypatch.setattr('daecore.approval.approve_binary', approve)

    def _boom():
        raise AssertionError('stale-plan refusal must precede daemon stop')

    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _boom)

    rc = cmd_uninstall(_uninstall_args(yes=False))

    assert rc == exit_codes.FAILED
    assert (fake_home / '.daecore').exists()
    assert 'daecore' in json.loads(mcp.read_text(encoding='utf-8'))['mcpServers']


def test_uninstall_accepts_temporary_activity_in_the_approved_home(fake_home, monkeypatch):
    from daecore.approval import ApprovalDecision, ApprovalStatus

    _seed_install(fake_home)
    system_home = fake_home / '.daecore'
    store = system_home / 'projects' / 'default' / 'store.enc'
    original = store.read_bytes()

    def approve(**_kwargs):
        # A running service can replace its state files before the removal lock is held.
        temporary = system_home / 'daemon.pid.tmp'
        temporary.write_bytes(b'pending')
        temporary.unlink()
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    monkeypatch.setattr('daecore.approval.approve_binary', approve)
    _never_stop_daemon(monkeypatch, stopped=True)
    assert cmd_uninstall(_uninstall_args(yes=False)) == exit_codes.OK
    assert store.read_bytes() == original
    assert (system_home / 'orphaned.json').is_file()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX directory permissions')
def test_uninstall_still_refuses_a_change_to_home_permissions(fake_home, monkeypatch, capsys):
    from daecore.approval import ApprovalDecision, ApprovalStatus

    _seed_install(fake_home)
    system_home = fake_home / '.daecore'

    def approve(**_kwargs):
        system_home.chmod((system_home.stat().st_mode & 0o777) ^ 0o010)
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    monkeypatch.setattr('daecore.approval.approve_binary', approve)
    _never_stop_daemon(monkeypatch)
    assert cmd_uninstall(_uninstall_args(yes=False)) == exit_codes.FAILED
    assert 'Approved uninstall home is stale' in capsys.readouterr().err


@pytest.mark.parametrize('has_marker', [False, True])
def test_cmd_uninstall_home_swap_refuses_before_daemon_stop_or_host_unwiring(
    fake_home, monkeypatch, has_marker, capsys,
):
    from daecore.approval import ApprovalDecision, ApprovalStatus

    paths = _seed_install(fake_home)
    system_home = fake_home / '.daecore'
    original_home = fake_home / '.daecore-before-approval'

    def approve(**_kwargs):
        system_home.rename(original_home)
        system_home.mkdir()
        if has_marker:
            (system_home / 'daemon_events.jsonl').touch()
        (system_home / 'operator-owned.txt').write_text('keep', encoding='utf-8')
        return ApprovalDecision(ApprovalStatus.APPROVED, 'test approval')

    monkeypatch.setattr('daecore.approval.approve_binary', approve)
    stopped: list[bool] = []
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', lambda: (stopped.append(True), True)[1])

    rc = cmd_uninstall(_uninstall_args(yes=False))

    assert rc == exit_codes.FAILED
    assert 'Approved uninstall home is stale' in capsys.readouterr().err
    assert stopped == []
    assert (system_home / 'operator-owned.txt').read_text(encoding='utf-8') == 'keep'
    assert 'daecore' in json.loads(
        paths['claude_mcp'].read_text(encoding='utf-8')
    )['mcpServers']


def test_cmd_uninstall_holds_maintenance_lease_through_final_receipt(
    fake_home, monkeypatch,
):
    from daecore.lifecycle_gate import LifecycleMode, read_lifecycle_decision

    observed: list[str] = []

    def _stop() -> bool:
        decision = read_lifecycle_decision()
        assert decision.active is True
        assert decision.mode is LifecycleMode.MAINTENANCE
        assert decision.operation == 'uninstall'
        observed.append('stop')
        return True

    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _stop)
    original_step = __import__('daecore.term', fromlist=['step']).step

    def _step(status, label, **kwargs):
        if label == 'Memory kept':
            decision = read_lifecycle_decision()
            assert decision.active is True
            assert decision.mode is LifecycleMode.MAINTENANCE
            observed.append('receipt')
        return original_step(status, label, **kwargs)

    monkeypatch.setattr('daecore.term.step', _step)

    rc = cmd_uninstall(_uninstall_args())

    assert rc == exit_codes.OK
    assert observed == ['stop', 'receipt']
    assert read_lifecycle_decision().active is False


def test_cmd_uninstall_maintenance_contention_refuses_before_mutation(
    fake_home, monkeypatch, capsys,
):
    from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

    _seed_install(fake_home)

    def _boom() -> bool:
        raise AssertionError('maintenance contention must precede daemon stop')

    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _boom)
    owner = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE, operation='other-maintenance',
    )
    assert owner.lease is not None
    try:
        rc = cmd_uninstall(_uninstall_args())
    finally:
        owner.lease.release()

    assert rc == exit_codes.FAILED
    assert (fake_home / '.daecore').exists()
    assert 'other-maintenance' in capsys.readouterr().err


def test_interrupted_host_lease_acquisition_releases_uninstall_exclusion(
    fake_home, monkeypatch,
):
    from daecore import lifecycle_gate

    _seed_install(fake_home)
    acquired = []
    acquire = lifecycle_gate.acquire_lifecycle_lease

    def record_lease(*args, **kwargs):
        attempt = acquire(*args, **kwargs)
        acquired.append(attempt.lease)
        return attempt

    def interrupt(**_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(lifecycle_gate, 'acquire_lifecycle_lease', record_lease)
    monkeypatch.setattr(lifecycle_gate, 'acquire_host_config_lease', interrupt)
    try:
        with pytest.raises(KeyboardInterrupt):
            cmd_uninstall(_uninstall_args())
        assert acquired and acquired[0] is not None
        assert lifecycle_gate.read_lifecycle_decision().active is False
        assert 'daecore' in json.loads(_targets(fake_home)['claude_mcp'].read_text())['mcpServers']
    finally:
        for lease in acquired:
            if lease is not None:
                lease.release()


def test_cmd_uninstall_dry_run_never_stops_daemon(fake_home, monkeypatch):
    def _boom():
        raise AssertionError('dry-run must not stop the daemon')

    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _boom)

    rc = cmd_uninstall(_uninstall_args(dry_run=True))

    assert rc == exit_codes.OK


def test_uninstall_review_counts_the_agent_files_it_changes_and_names_one_it_leaves(fake_home, monkeypatch, capsys):
    """The review's rows come from the real plan: every seeded agent file with Daecore's entry counts,
    and a whole file without Daecore's ownership line is named, because uninstall leaves it."""
    paths = _seed_install(fake_home)
    paths['cursor_hook'].write_text("'use strict';\n", encoding='utf-8')
    _never_stop_daemon(monkeypatch)

    assert cmd_uninstall(_uninstall_args(dry_run=True)) == exit_codes.OK

    said = ' '.join(capsys.readouterr().out.split())
    assert f"Agents Daecore's connection, from {len(paths) - 1} files" in said
    assert (f"Left in place {paths['cursor_hook']} {term.glyph('·', sys.stdout)} "
            'no Daecore ownership line, so it stays') in said


def test_cmd_uninstall_purge_declined_keeps_home(fake_home, monkeypatch, capsys):
    _seed_install(fake_home)
    _never_stop_daemon(monkeypatch)
    monkeypatch.setattr(
        'daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr('daecore.term.typed_confirm', lambda *a, **kw: False)

    rc = cmd_uninstall(_uninstall_args(purge=True, yes=False))

    assert rc == exit_codes.FAILED
    assert (fake_home / '.daecore').exists()
    # A typed answer that did not match is usually a typo, so the cancellation says why.
    assert closing_verdicts(capsys.readouterr().out) == [
        'Cancelled — The typed text did not match, so nothing was removed']


def test_cmd_uninstall_purge_confirmed_wipes_home(fake_home, monkeypatch):
    _seed_install(fake_home)
    _never_stop_daemon(monkeypatch)
    monkeypatch.setattr(
        'daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr('daecore.term.typed_confirm', lambda *a, **kw: True)

    rc = cmd_uninstall(_uninstall_args(purge=True, yes=False))

    assert rc == exit_codes.OK
    assert not (fake_home / '.daecore').exists()


def test_cmd_uninstall_purge_yes_alone_refuses_before_mutation(
    fake_home, monkeypatch,
):
    _seed_install(fake_home)

    def _boom_stop():
        raise AssertionError('refusal must happen before daemon stop')

    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _boom_stop)

    def _boom_confirm(*_a, **_kw):
        raise AssertionError('typed_confirm must not be called when --yes is passed')

    monkeypatch.setattr('daecore.term.typed_confirm', _boom_confirm)

    rc = cmd_uninstall(_uninstall_args(purge=True, yes=True))

    assert rc == exit_codes.FAILED
    assert (fake_home / '.daecore').exists()


def test_cmd_uninstall_confirm_purge_alone_refuses_noninteractive(
    fake_home, monkeypatch,
):
    _seed_install(fake_home)
    monkeypatch.setattr(
        'daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: False),
    )

    def _boom():
        raise AssertionError('refusal must happen before daemon stop')

    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _boom)

    rc = cmd_uninstall(_uninstall_args(
        purge=True, yes=False, confirm_purge='PURGE',
    ))

    assert rc == exit_codes.FAILED
    assert (fake_home / '.daecore').exists()


def test_cmd_uninstall_purge_wrong_composite_token_refuses_before_mutation(
    fake_home, monkeypatch,
):
    _seed_install(fake_home)

    def _boom():
        raise AssertionError('refusal must happen before daemon stop')

    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _boom)

    rc = cmd_uninstall(_uninstall_args(purge=True, yes=True, confirm_purge='purge'))

    assert rc == exit_codes.FAILED
    assert (fake_home / '.daecore').exists()


def test_cmd_uninstall_purge_composite_confirmation_wipes_home(
    fake_home, monkeypatch,
):
    _seed_install(fake_home)
    _never_stop_daemon(monkeypatch)

    def _boom(*_args, **_kwargs):
        raise AssertionError('valid unattended composite must not prompt')

    monkeypatch.setattr('daecore.term.typed_confirm', _boom)

    rc = cmd_uninstall(_uninstall_args(purge=True, yes=True, confirm_purge='PURGE'))

    assert rc == exit_codes.OK
    assert not (fake_home / '.daecore').exists()


def test_cmd_uninstall_purge_dry_run_needs_no_confirmation(
    fake_home, monkeypatch, capsys,
):
    _seed_install(fake_home)

    def _boom(*_args, **_kwargs):
        raise AssertionError('purge dry-run must neither prompt nor stop the daemon')

    monkeypatch.setattr('daecore.term.typed_confirm', _boom)
    import daecore.daemon.activation as _act
    monkeypatch.setattr(_act, 'request_daemon_stop', _boom)

    rc = cmd_uninstall(_uninstall_args(
        purge=True, dry_run=True, yes=False, confirm_purge=None,
    ))

    assert rc == exit_codes.OK
    assert (fake_home / '.daecore').exists()
    rendered = capsys.readouterr().out
    assert 'approval:' not in rendered
    assert 'Preview only' in rendered and 'Nothing was removed' in rendered
    assert 'artifact(s) unwired' not in rendered
    assert 'system removed' not in rendered
    assert 'purged — store, keys, and manifest removed' not in rendered


@pytest.mark.skipif(os.name != 'nt', reason='only Windows refuses to delete the interpreter of a running process')
def test_cmd_uninstall_self_delete_failure_degrades_to_warning(
    fake_home, monkeypatch, capsys,
):
    """The Windows self-delete case: the running process is executing out of
    the runtime tree being removed, so the busy interpreter survives a
    best-effort rmtree. This must degrade to a warning, never crash, and
    never fail the command."""
    _never_stop_daemon(monkeypatch)
    runtime_dir = fake_home / '.daecore' / 'runtime' / 'daecore-0.1.0'
    runtime_dir.mkdir(parents=True)
    (runtime_dir / 'python.exe').write_text('busy', encoding='utf-8')
    real_unlink = os.unlink

    def busy_interpreter(path, *args, **kwargs):
        # Windows refuses to delete the interpreter of a running process.
        if os.fspath(path).endswith('python.exe'):
            raise PermissionError(13, 'in use', os.fspath(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, 'unlink', busy_interpreter)

    rc = cmd_uninstall(_uninstall_args())

    assert rc == exit_codes.OK, 'a partial self-delete must not crash or fail the command'
    assert runtime_dir.exists()
    assert 'pipx uninstall daecore' in capsys.readouterr().out


def test_parser_maps_uninstall_variants_to_distinct_operations():
    """A dry run is read-only; a real run is the offline destructive variant."""
    from daecore.cli.parser.builder import build_parser
    from daecore.operations.registry import operation_type_for_cli

    parser = build_parser()
    preview = parser.parse_args(['uninstall', '--dry-run'])
    system = parser.parse_args(['uninstall'])

    assert operation_type_for_cli(preview).endswith('uninstall.preview')
    assert operation_type_for_cli(system).endswith('uninstall.system')


@pytest.fixture(autouse=True)
def _ambient_operation_authority(request):
    """Direct handler calls reach guarded host/configuration writers that
    refuse without the registered operation; run under it like dispatch.

    Uninstall is installation-wide, so there is one admitted variant: the
    offline destructive one CLI dispatch admits. `_cmd_uninstall` binds its
    exclusive admission lease to it and the destroy-claim gates open at the
    committed cutover boundary."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.cli.uninstall.system', initiator=Initiator.CLI,
    ):
        yield


@pytest.mark.parametrize('stage', ['lifecycle', 'admission'])
def test_a_lock_fault_before_the_transaction_reaches_the_command_boundary(tmp_path, monkeypatch, stage):
    import errno

    from daecore._exclusive_lock import LifecycleLockError, OperationAdmissionLockError, lock_fault
    from daecore.setup.uninstall_execution import run_approved_uninstall
    from daecore.setup.uninstall_types import ApprovedUninstallPlan

    denial = OSError(errno.EACCES, 'denied')
    denial.winerror = 5
    if stage == 'lifecycle':
        fault, target = LifecycleLockError.from_fault('lifecycle lease', denial), 'daecore.lifecycle_gate.acquire_lifecycle_lease'
    else:
        fault = OperationAdmissionLockError.from_fault('operation admission lock', denial)
        target = 'daecore.operations.lease.acquire_operation_admission_lease'

    def denied(*_args, **_kwargs):
        raise fault

    monkeypatch.setattr(target, denied)
    # Rerunning cannot cure it, so no uninstall result claims a refusal or a recoverable failure.
    with pytest.raises(OSError) as raised:
        run_approved_uninstall(
            ApprovedUninstallPlan(items=(), dry_run=False, purge=False, system_home=tmp_path), {},
            home_safety=None,
        )
    assert lock_fault(raised.value) is fault


@pytest.mark.parametrize('assume_yes', [True, False], ids=['--yes', 'terminal'])
def test_one_blank_line_sets_the_review_apart_from_the_approval(fake_home, monkeypatch, capsys, assume_yes):
    _seed_install(fake_home)
    _never_stop_daemon(monkeypatch)
    monkeypatch.setenv('NO_COLOR', '1')
    if not assume_yes:
        monkeypatch.setattr('daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr('builtins.input', lambda: 'y')

    assert cmd_uninstall(_uninstall_args(yes=assume_yes)) == exit_codes.OK

    # The review and the approval row are on stdout, the question on stderr: the blank line stays with the rows.
    lines = capsys.readouterr().out.splitlines()
    approval = next(index for index, line in enumerate(lines) if '· Approve removal' in line)
    assert lines[approval - 1] == '' and lines[approval - 2].strip(), lines
