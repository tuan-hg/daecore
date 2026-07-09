"""Coverage for `daecore uninstall`.

Verifies the uninstall contract:

- Sentinel-marked install surface is removed.
- Memory store (`~/.daecore/`) is preserved by default.
- `--purge` opt-in wipes `~/.daecore/` end-to-end.
- `daecore.toml` and consumer chain dispatchers are NEVER touched.
- Re-running uninstall on a partially-uninstalled state is a no-op.
- `--dry-run` produces a report without touching disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.cli import exit_codes  # noqa: E402
from daecore.cli.setup_commands import cmd_uninstall  # noqa: E402
from daecore.setup.uninstall import (  # noqa: E402
    apply_uninstall,
    build_uninstall_plan,
    purge_memory_dir,
)


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Redirect `Path.home()` so each test starts with an empty fake home."""
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


def _seed_install(fake_home: Path, project_root: Path) -> None:
    """Drop a minimal Daecore install surface across both scopes.

    Mirrors what `daecore setup --host all` would produce so the
    uninstall round-trip can be tested without invoking setup.
    """
    # User-scope Stop hook with sentinel.
    stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
    stop_hook.parent.mkdir(parents=True)
    stop_hook.write_text(
        '// daecore-setup-template: v1.0.0 sha:abc12345 content_hash:def67890\n'
        '// _daecore_owned: claude.hooks.stop-write-nudge@1\n'
        "'use strict';\nfunction appendLedger() {}\n",
        encoding='utf-8',
    )
    claude_md = fake_home / '.claude' / 'CLAUDE.md'
    claude_md.write_text(
        '# User Claude Rules\n\nUser-authored content above.\n\n'
        '<!-- daecore-setup-template: v1.0.0 sha:abc12345 content_hash:def67890 -->\n'
        '<!-- daecore-setup:begin section=daecore-memory-layer -->\n'
        '## Daecore First\nintent table\n'
        '<!-- daecore-setup:end section=daecore-memory-layer -->\n'
        '\n## Local Claude Conventions\nUser-authored content below.\n',
        encoding='utf-8',
    )

    # User-scope Cursor MDC.
    mdc = fake_home / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc'
    mdc.parent.mkdir(parents=True)
    mdc.write_text(
        '---\n_daecore_owned: cursor.rules.memory-layer@1\n---\n\nbody\n',
        encoding='utf-8',
    )
    cursor_mcp = fake_home / '.cursor' / 'mcp.json'
    cursor_mcp.write_text(json.dumps({
        'mcpServers': {
            'daecore': {
                '_daecore_owned': 'cursor.mcp.daecore@1',
                'command': 'daecore-mcp',
                'args': [],
            },
            'puppeteer': {'command': 'node', 'args': ['puppeteer.js']},
        },
    }, indent=2), encoding='utf-8')

    # User-scope Codex config.toml with daecore block + sibling user table.
    codex = fake_home / '.codex' / 'config.toml'
    codex.parent.mkdir(parents=True)
    codex.write_text(
        '[mcp_servers.other]\n'
        "command = 'other'\n"
        '\n'
        '# daecore-setup-template: v1.0.0 sha:abc12345 content_hash:def67890\n'
        '\n'
        '# _daecore_owned: codex.mcp_servers.daecore@1\n'
        '[mcp_servers.daecore]\n'
        "command = 'daecore-mcp'\n",
        encoding='utf-8',
    )

    # Project-scope `.mcp.json` with daecore + sibling.
    mcp = project_root / '.mcp.json'
    mcp.write_text(json.dumps({
        'mcpServers': {
            'daecore': {
                '_daecore_owned': 'claude.mcp.daecore@1',
                'command': 'daecore-mcp',
                'args': [],
            },
            'brave-search': {
                'command': 'cmd', 'args': ['/c', 'npx', 'brave'],
            },
        },
    }, indent=2), encoding='utf-8')

    # Project-scope Cursor MCP with daecore + sibling.
    project_cursor_mcp = project_root / '.cursor' / 'mcp.json'
    project_cursor_mcp.parent.mkdir(parents=True)
    project_cursor_mcp.write_text(json.dumps({
        'mcpServers': {
            'daecore': {
                '_daecore_owned': 'cursor.mcp.daecore@1',
                'command': 'daecore-mcp',
                'args': [],
            },
            'brave-search': {'command': 'cmd', 'args': ['/c', 'npx', 'brave']},
        },
    }, indent=2), encoding='utf-8')

    # Project-scope AGENTS.md with daecore section.
    agents = project_root / 'AGENTS.md'
    agents.write_text(
        '# Project Rules\n\nUser-authored content above.\n\n'
        '<!-- daecore-setup-template: v1.0.0 sha:abc12345 content_hash:def67890 -->\n'
        '<!-- daecore-setup:begin section=daecore-memory-layer -->\n'
        '## Daecore\nintent table\n'
        '<!-- daecore-setup:end section=daecore-memory-layer -->\n'
        '\n## Local Conventions\nUser-authored content below.\n',
        encoding='utf-8',
    )

    # Memory store with one record.
    records = fake_home / '.daecore' / 'memory' / 'records.jsonl'
    records.parent.mkdir(parents=True)
    records.write_text(
        json.dumps({'id': 'x', 'content': 'durable signal', 'schema_version': 1}) + '\n',
        encoding='utf-8',
    )

    # `daecore.toml` at project root — uninstall must not touch this.
    (project_root / 'daecore.toml').write_text(
        'schema_version = 1\n[[sources]]\nname = "test"\npath = "."\n',
        encoding='utf-8',
    )

    # Consumer-owned chain dispatcher — uninstall MUST NOT touch this.
    chains = project_root / '.claude' / 'hooks' / 'chains' / 'stop-chain.js'
    chains.parent.mkdir(parents=True)
    chains.write_text('// consumer-owned dispatcher\n', encoding='utf-8')


def test_uninstall_preserves_memory_store_by_default(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)

    items = build_uninstall_plan(project, scope='all')
    apply_uninstall(items, dry_run=False)

    # Stop hook gone.
    assert not (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').exists()
    # Memory store intact.
    records = fake_home / '.daecore' / 'memory' / 'records.jsonl'
    assert records.exists()
    assert 'durable signal' in records.read_text(encoding='utf-8')


def test_uninstall_preserves_daecore_toml(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    build_uninstall_plan(project, scope='all')  # smoke-check plan-build doesn't touch toml
    items = build_uninstall_plan(project, scope='all')
    apply_uninstall(items, dry_run=False)
    toml = project / 'daecore.toml'
    assert toml.exists()
    assert 'schema_version = 1' in toml.read_text(encoding='utf-8')


def test_uninstall_never_touches_consumer_chain_dispatcher(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    items = build_uninstall_plan(project, scope='all')
    apply_uninstall(items, dry_run=False)
    chains = project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js'
    assert chains.exists()
    assert 'consumer-owned dispatcher' in chains.read_text(encoding='utf-8')


def test_uninstall_dry_run_does_not_modify_disk(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
    pre = stop_hook.read_text(encoding='utf-8')

    items = build_uninstall_plan(project, scope='all')
    reports = apply_uninstall(items, dry_run=True)

    # File still on disk + bytewise identical.
    assert stop_hook.exists()
    assert stop_hook.read_text(encoding='utf-8') == pre
    # The plan reported intent to remove.
    removed_reports = [r for r in reports if r.status == 'removed']
    assert any('dry-run' in r.detail for r in removed_reports)


def test_uninstall_is_idempotent_on_partial_state(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    items = build_uninstall_plan(project, scope='all')
    # First pass actually removes.
    first = apply_uninstall(items, dry_run=False)
    removed_first = sum(1 for r in first if r.status == 'removed')
    assert removed_first > 0
    # Second pass — every target is gone now, expect all noop.
    items2 = build_uninstall_plan(project, scope='all')
    second = apply_uninstall(items2, dry_run=False)
    removed_second = sum(1 for r in second if r.status == 'removed')
    assert removed_second == 0


def test_purge_memory_dir_wipes_runtime_data(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    # purge_memory_dir is the explicit opt-in path.
    status, detail = purge_memory_dir(daecore_home=fake_home / '.daecore', dry_run=False)
    assert status == 'removed'
    assert not (fake_home / '.daecore').exists()


def test_purge_memory_dir_dry_run_does_not_delete(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    status, detail = purge_memory_dir(daecore_home=fake_home / '.daecore', dry_run=True)
    assert status == 'removed'
    assert 'dry-run' in detail
    assert (fake_home / '.daecore').exists()


def test_uninstall_refuses_to_delete_sentinel_missing_file(fake_home, tmp_path):
    """The 2026-05-14 silent-fail file class — uninstall stays conservative.

    A pre-marker Stop hook (no `_daecore_owned` line) at the install
    target should NOT be unlinked blindly. That's `daecore doctor --fix`
    remediation is handled by ``daecore doctor --fix``.
    """
    project = tmp_path / 'project'
    project.mkdir()
    # Plant a sentinel-missing hook at the user-scope target.
    stale = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
    stale.parent.mkdir(parents=True)
    stale.write_text(
        "#!/usr/bin/env node\n'use strict';\n// pre-marker, no sentinel\n",
        encoding='utf-8',
    )
    items = build_uninstall_plan(project, scope='user')
    reports = apply_uninstall(items, dry_run=False)
    # File should survive.
    assert stale.exists()
    # And the report should reflect a skip with the right reason.
    matching = [
        r for r in reports
        if r.item.target_path == stale and r.status == 'skip'
    ]
    assert matching, 'expected at least one skip report for sentinel-missing file'
    assert 'sentinel' in matching[0].detail


def test_uninstall_unwinds_mcp_server_entry_preserves_siblings(fake_home, tmp_path):
    """`.mcp.json` unwind must keep peer mcpServers entries intact."""
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    items = build_uninstall_plan(project, scope='project')
    apply_uninstall(items, dry_run=False)
    mcp = project / '.mcp.json'
    assert mcp.exists()
    doc = json.loads(mcp.read_text(encoding='utf-8'))
    assert 'daecore' not in doc['mcpServers']
    assert doc['mcpServers']['brave-search']['command'] == 'cmd'

    cursor_mcp = project / '.cursor' / 'mcp.json'
    cursor_doc = json.loads(cursor_mcp.read_text(encoding='utf-8'))
    assert 'daecore' not in cursor_doc['mcpServers']
    assert cursor_doc['mcpServers']['brave-search']['command'] == 'cmd'


def test_uninstall_strips_agents_md_section_preserves_user_prose(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    items = build_uninstall_plan(project, scope='project')
    apply_uninstall(items, dry_run=False)
    agents = project / 'AGENTS.md'
    text = agents.read_text(encoding='utf-8')
    # Daecore block + marker gone.
    assert '<!-- daecore-setup:begin' not in text
    assert '<!-- daecore-setup-template:' not in text
    # User prose intact.
    assert '# Project Rules' in text
    assert 'User-authored content above.' in text
    assert '## Local Conventions' in text


def test_uninstall_strips_user_claude_md_section_preserves_user_prose(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    items = build_uninstall_plan(project, scope='user')
    apply_uninstall(items, dry_run=False)
    claude_md = fake_home / '.claude' / 'CLAUDE.md'
    text = claude_md.read_text(encoding='utf-8')
    assert '<!-- daecore-setup:begin' not in text
    assert '<!-- daecore-setup-template:' not in text
    assert '# User Claude Rules' in text
    assert 'User-authored content above.' in text
    assert '## Local Claude Conventions' in text


def test_scope_user_only_skips_project_targets(fake_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    items = build_uninstall_plan(project, scope='user')
    apply_uninstall(items, dry_run=False)
    # User-scope file gone.
    assert not (fake_home / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc').exists()
    cursor_mcp = fake_home / '.cursor' / 'mcp.json'
    cursor_doc = json.loads(cursor_mcp.read_text(encoding='utf-8'))
    assert 'daecore' not in cursor_doc['mcpServers']
    assert cursor_doc['mcpServers']['puppeteer']['command'] == 'node'
    # Project-scope `.mcp.json` UNTOUCHED.
    mcp = project / '.mcp.json'
    doc = json.loads(mcp.read_text(encoding='utf-8'))
    assert 'daecore' in doc['mcpServers'], 'project scope --scope=user must skip .mcp.json'
    project_cursor_mcp = project / '.cursor' / 'mcp.json'
    project_cursor_doc = json.loads(project_cursor_mcp.read_text(encoding='utf-8'))
    assert 'daecore' in project_cursor_doc['mcpServers'], (
        'project scope --scope=user must skip .cursor/mcp.json'
    )


# --- `cmd_uninstall` -- side-by-side runtime removal + --purge -------------
#
# The tests above drive `apply_uninstall`/`build_uninstall_plan`/
# `purge_memory_dir` directly; the tests below drive `cmd_uninstall` itself
# so the NEW sequencing (stop daemon -> host wiring -> runtime-root removal
# -> optional purge -> receipt) is proven end-to-end, not just its parts in
# isolation.


def _uninstall_args(project_root: Path, **overrides) -> SimpleNamespace:
    defaults = dict(
        project_root=str(project_root),
        scope='all',
        dry_run=False,
        purge=False,
        yes=True,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _never_stop_daemon(monkeypatch, *, stopped: bool = False) -> None:
    """Pin `_stop_daemon` so no test ever touches a real pidfile/process.

    Patch the module OBJECT (fetched from sys.modules), not a dotted-string
    target: an unrelated cold-start test (test_cli_warmup) pops `daecore.cli`
    from sys.modules, which leaves the `update_commands` submodule unresolvable
    through a string path while the module object itself stays importable.
    """
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: stopped)


def test_cmd_uninstall_removes_runtime_root(fake_home, tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    _never_stop_daemon(monkeypatch)
    runtime_dir = fake_home / '.daecore' / 'runtime' / 'daecore-0.1.0'
    runtime_dir.mkdir(parents=True)
    (runtime_dir / 'sentinel.txt').write_text('venv', encoding='utf-8')
    (fake_home / '.daecore' / 'runtime' / 'current').write_text(
        str(runtime_dir), encoding='utf-8',
    )

    rc = cmd_uninstall(_uninstall_args(project))

    assert rc == exit_codes.OK
    assert not (fake_home / '.daecore' / 'runtime').exists()


def test_cmd_uninstall_dry_run_does_not_remove_runtime_root(fake_home, tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    _never_stop_daemon(monkeypatch)
    runtime_dir = fake_home / '.daecore' / 'runtime' / 'daecore-0.1.0'
    runtime_dir.mkdir(parents=True)

    rc = cmd_uninstall(_uninstall_args(project, dry_run=True))

    assert rc == exit_codes.OK
    assert runtime_dir.exists(), 'dry-run must not touch disk'


def test_cmd_uninstall_default_preserves_memory_and_shows_receipt(
    fake_home, tmp_path, monkeypatch, capsys,
):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    _never_stop_daemon(monkeypatch)

    rc = cmd_uninstall(_uninstall_args(project))

    assert rc == exit_codes.OK
    records = fake_home / '.daecore' / 'memory' / 'records.jsonl'
    assert records.exists(), 'default uninstall must preserve the memory store'
    out = capsys.readouterr().out
    assert 'preserved' in out


def test_cmd_uninstall_stops_running_daemon_first(fake_home, tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    calls: list[bool] = []
    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', lambda: (calls.append(True), True)[1])

    rc = cmd_uninstall(_uninstall_args(project))

    assert rc == exit_codes.OK
    assert calls == [True]


def test_cmd_uninstall_dry_run_never_stops_daemon(fake_home, tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()

    def _boom():
        raise AssertionError('dry-run must not stop the daemon')

    import daecore.cli.update_commands as _uc
    monkeypatch.setattr(_uc, '_stop_daemon', _boom)

    rc = cmd_uninstall(_uninstall_args(project, dry_run=True))

    assert rc == exit_codes.OK


def test_cmd_uninstall_purge_declined_keeps_home(fake_home, tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    _never_stop_daemon(monkeypatch)
    monkeypatch.setattr('daecore.term.typed_confirm', lambda *a, **kw: False)

    rc = cmd_uninstall(_uninstall_args(project, purge=True, yes=False))

    assert rc == exit_codes.FAILED
    assert (fake_home / '.daecore').exists()


def test_cmd_uninstall_purge_confirmed_wipes_home(fake_home, tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    _never_stop_daemon(monkeypatch)
    monkeypatch.setattr('daecore.term.typed_confirm', lambda *a, **kw: True)

    rc = cmd_uninstall(_uninstall_args(project, purge=True, yes=False))

    assert rc == exit_codes.OK
    assert not (fake_home / '.daecore').exists()


def test_cmd_uninstall_purge_yes_skips_typed_confirm(fake_home, tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    _seed_install(fake_home, project)
    _never_stop_daemon(monkeypatch)

    def _boom(*a, **kw):
        raise AssertionError('typed_confirm must not be called when --yes is passed')

    monkeypatch.setattr('daecore.term.typed_confirm', _boom)

    rc = cmd_uninstall(_uninstall_args(project, purge=True, yes=True))

    assert rc == exit_codes.OK
    assert not (fake_home / '.daecore').exists()


def test_cmd_uninstall_self_delete_failure_degrades_to_warning(
    fake_home, tmp_path, monkeypatch, capsys,
):
    """The Windows self-delete case: the running process is executing out of
    the runtime tree being removed, so the busy interpreter survives a
    best-effort rmtree. This must degrade to a warning, never crash, and
    never fail the command."""
    project = tmp_path / 'project'
    project.mkdir()
    _never_stop_daemon(monkeypatch)
    runtime_dir = fake_home / '.daecore' / 'runtime' / 'daecore-0.1.0'
    runtime_dir.mkdir(parents=True)
    (runtime_dir / 'python.exe').write_text('busy', encoding='utf-8')
    # Simulate `shutil.rmtree(ignore_errors=True)` silently skipping a
    # locked file -- nothing actually goes away.
    monkeypatch.setattr('daecore.daemon.auto_update._safe_remove_tree', lambda path: None)

    rc = cmd_uninstall(_uninstall_args(project))

    assert rc == exit_codes.OK, 'a partial self-delete must not crash or fail the command'
    assert runtime_dir.exists()
    out = capsys.readouterr().out
    assert 'pipx uninstall daecore' in out
