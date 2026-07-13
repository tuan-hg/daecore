"""Integration coverage for the `daecore setup` CLI surface.

Covers: detection, plan-file parsing, dry-run, full apply, --check
round-trip, and the AGENT(s).md singular/plural disambiguation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def scaffolded(tmp_path, monkeypatch):
    """Create a tempdir with host signatures + an isolated user-home.

    Under user-scope defaults, Claude/Cursor writes land under
    `Path.home()`. Tests must redirect `Path.home()` to a tempdir so
    they don't pollute the developer's real ~/.claude / ~/.cursor.
    """
    (tmp_path / '.claude').mkdir()
    (tmp_path / '.cursor').mkdir()
    (tmp_path / '.github').mkdir()
    (tmp_path / 'AGENTS.md').write_text(
        '# Project\n\nExisting content.\n', encoding='utf-8'
    )
    fake_home = tmp_path / '_home'
    fake_home.mkdir()
    codex_home = fake_home / '.codex'
    codex_home.mkdir()
    monkeypatch.setenv('CODEX_HOME', str(codex_home))
    monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
    # Both env vars are consulted by Path.home() on Windows / POSIX.
    monkeypatch.setenv('HOME', str(fake_home))
    monkeypatch.setenv('USERPROFILE', str(fake_home))
    monkeypatch.chdir(tmp_path)
    from daecore.setup import render as render_mod
    # Force the console-script command so the merge / shadow-repair assertions
    # target a stable path; the non-venv relay invocation has its own dedicated
    # render tests.
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: None)
    monkeypatch.setattr(
        render_mod,
        '_console_script',
        lambda name: f'C:/bin/{name}.exe',
    )
    return tmp_path


@pytest.fixture
def fresh_scaffolded(tmp_path, monkeypatch):
    """Fresh workspace with no pre-existing Claude project config."""
    fake_home = tmp_path / '_home'
    fake_home.mkdir()
    codex_home = fake_home / '.codex'
    codex_home.mkdir()
    monkeypatch.setenv('CODEX_HOME', str(codex_home))
    monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
    monkeypatch.setenv('HOME', str(fake_home))
    monkeypatch.setenv('USERPROFILE', str(fake_home))
    monkeypatch.chdir(tmp_path)
    from daecore.setup import render as render_mod
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: None)
    monkeypatch.setattr(
        render_mod,
        '_console_script',
        lambda name: f'C:/bin/{name}.exe',
    )
    return tmp_path


class DetectionTests:
    """Per-host filesystem probes match setup merge rules."""

    def test_agents_md_singular_and_plural_both_detected(self, tmp_path):
        from daecore.setup.detection import detect_all
        (tmp_path / 'AGENT.md').write_text('singular\n', encoding='utf-8')
        (tmp_path / 'AGENTS.md').write_text('plural\n', encoding='utf-8')
        signals = detect_all(tmp_path)
        names = {p.name for p in signals['agents_md'].project_paths}
        assert names == {'AGENT.md', 'AGENTS.md'}

    def test_agents_md_case_variants_detected(self, tmp_path):
        from daecore.setup.detection import detect_all
        (tmp_path / 'Agents.md').write_text('title-case\n', encoding='utf-8')
        signals = detect_all(tmp_path)
        names = {p.name for p in signals['agents_md'].project_paths}
        assert 'Agents.md' in names

    def test_claude_signal_on_when_no_dot_claude(self, tmp_path):
        from daecore.setup.detection import detect_all
        signals = detect_all(tmp_path)
        assert signals['claude'].detected is True
        assert 'will create' in signals['claude'].notes[0]


class CliTests:
    """End-to-end `daecore setup` invocation against a scaffolded tempdir."""

    def test_emit_plan_writes_yaml(self, capsys):
        from daecore.setup import cli
        rc = cli.main(['--emit-plan'])
        out = capsys.readouterr().out
        assert rc == 0
        assert 'daecore setup plan v1' in out
        assert 'hosts:' in out

    def test_mcp_hosts_refuse_editable_runtime_without_opt_in(self, scaffolded, monkeypatch, capsys):
        from daecore.setup import cli

        monkeypatch.delenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', raising=False)
        monkeypatch.setattr(
            cli,
            'runtime_project_location',
            lambda: ROOT,
        )

        rc = cli.main(['--host', 'codex', '--yes',
                       '--project-root', str(scaffolded)])

        assert rc == 2
        err = capsys.readouterr().err
        assert 'editable/source Daecore runtime' in err
        assert 'source' in err

    def test_allow_editable_runtime_opt_in_allows_dev_setup(self, scaffolded, monkeypatch):
        from daecore.setup import cli

        monkeypatch.delenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', raising=False)
        monkeypatch.setattr(
            cli,
            'runtime_project_location',
            lambda: ROOT,
        )

        rc = cli.main(['--host', 'codex', '--yes', '--allow-editable-runtime',
                       '--project-root', str(scaffolded)])

        assert rc == 0

    def test_dry_run_writes_no_files(self, scaffolded):
        from daecore.setup import cli
        rc = cli.main(['--host', 'all', '--dry-run', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        # No host files were materialised — only the pre-existing
        # AGENTS.md is still around with its original content.
        assert (scaffolded / 'AGENTS.md').read_text(encoding='utf-8').startswith('# Project')
        assert not (scaffolded / '.claude' / 'settings.json').exists()

    def test_apply_then_check_is_idempotent(self, scaffolded, capsys):
        from daecore.setup import cli
        rc1 = cli.main(['--host', 'all', '--yes',
                        '--project-root', str(scaffolded)])
        assert rc1 == 0
        # After apply, --check should report all current.
        rc2 = cli.main(['--host', 'all', '--check',
                        '--project-root', str(scaffolded)])
        assert rc2 == 0
        out = capsys.readouterr().out
        assert 'All Daecore setup artifacts are current.' in out

    def test_check_returns_1_on_fresh_project(self, scaffolded):
        from daecore.setup import cli
        rc = cli.main(['--host', 'all', '--check',
                       '--project-root', str(scaffolded)])
        assert rc == 1

    def test_codex_setup_replaces_existing_non_sentinel_daecore_block(self, scaffolded):
        from daecore.setup import cli

        codex_config = scaffolded / '_home' / '.codex' / 'config.toml'
        codex_config.write_text(
            "[mcp_servers.other]\n"
            "command = 'other'\n"
            "\n"
            "[mcp_servers.daecore]\n"
            "command = 'old-python'\n"
            "args = ['missing-launcher.py']\n"
            "\n"
            "[mcp_servers.daecore.env]\n"
            "DAECORE_EMBED_MODEL = 'old-model'\n",
            encoding='utf-8',
        )

        rc = cli.main(['--host', 'codex', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0

        text = codex_config.read_text(encoding='utf-8')
        assert '# _daecore_owned: codex.mcp_servers.daecore@1' in text
        assert text.count('[mcp_servers.daecore]') == 1
        assert text.count('[mcp_servers.daecore.env]') == 1
        assert "[mcp_servers.other]" in text
        assert "command = 'other'" in text
        assert "old-python" not in text
        assert "missing-launcher.py" not in text
        assert "old-model" not in text

    def test_codex_setup_repairs_existing_project_local_daecore_shadow(self, scaffolded):
        from daecore.setup import cli

        project_codex = scaffolded / '.codex'
        project_codex.mkdir()
        project_config = project_codex / 'config.toml'
        project_config.write_text(
            "# Repo-local Codex config.\n"
            "\n"
            "[mcp_servers.other]\n"
            "command = 'other'\n"
            "\n"
            "[mcp_servers.daecore]\n"
            "command = 'old-python'\n"
            "args = ['missing-project-launcher.py']\n",
            encoding='utf-8',
        )

        rc = cli.main(['--host', 'codex', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0

        text = project_config.read_text(encoding='utf-8')
        assert '# _daecore_owned: codex.mcp_servers.daecore@1' in text
        assert text.count('[mcp_servers.daecore]') == 1
        assert "[mcp_servers.other]" in text
        assert "old-python" not in text
        assert "missing-project-launcher.py" not in text

        home_config = scaffolded / '_home' / '.codex' / 'config.toml'
        assert '# _daecore_owned: codex.mcp_servers.daecore@1' in (
            home_config.read_text(encoding='utf-8')
        )

    def test_cursor_setup_repairs_existing_project_local_mcp_shadow(self, scaffolded):
        from daecore.setup import cli

        project_mcp = scaffolded / '.cursor' / 'mcp.json'
        project_mcp.write_text(json.dumps({
            'mcpServers': {
                'brave-search': {
                    'command': 'cmd',
                    'args': ['/c', 'npx', '@modelcontextprotocol/server-brave-search'],
                },
                'daecore': {
                    'command': 'old-python',
                    'args': ['missing/daecore_mcp_launcher.py'],
                    'env': {'DAECORE_EMBED_MODEL': 'old-model'},
                },
            },
        }, indent=2), encoding='utf-8')

        user_mcp = scaffolded / '_home' / '.cursor' / 'mcp.json'
        user_mcp.parent.mkdir(parents=True)
        user_mcp.write_text(json.dumps({
            'mcpServers': {
                'puppeteer': {'command': 'node', 'args': ['puppeteer.js']},
            },
        }, indent=2), encoding='utf-8')

        rc = cli.main(['--host', 'cursor', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0

        user_doc = json.loads(user_mcp.read_text(encoding='utf-8'))
        assert user_doc['mcpServers']['puppeteer']['command'] == 'node'
        assert user_doc['mcpServers']['daecore']['command'] == 'C:/bin/daecore-mcp.exe'
        assert user_doc['mcpServers']['daecore']['args'] == []
        assert user_doc['mcpServers']['daecore']['_daecore_owned'] == 'cursor.mcp.daecore@1'

        project_doc = json.loads(project_mcp.read_text(encoding='utf-8'))
        assert project_doc['mcpServers']['brave-search']['command'] == 'cmd'
        assert project_doc['mcpServers']['daecore']['command'] == 'C:/bin/daecore-mcp.exe'
        assert project_doc['mcpServers']['daecore']['args'] == []
        project_text = project_mcp.read_text(encoding='utf-8')
        assert 'daecore_mcp_launcher.py' not in project_text
        assert 'old-model' not in project_text

    def test_user_scope_default_places_hooks_in_home(self, scaffolded):
        from daecore.setup import cli
        rc = cli.main(['--host', 'all', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        # Hooks under fake home (the monkeypatched HOME/USERPROFILE).
        fake_home = scaffolded / '_home'
        assert (fake_home / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js').exists()
        assert (fake_home / '.claude' / 'hooks' / 'session' / 'session-start-daecore-daemon.js').exists()
        assert (fake_home / '.claude' / 'hooks' / 'prompt' / 'prompt-salience-relay.js').exists()
        assert (fake_home / '.claude' / 'hooks' / 'lib' / 'daecore-client.js').exists()
        assert (fake_home / '.claude' / 'hooks' / 'lib' / 'daecore-write-outbox.js').exists()
        assert (fake_home / '.claude' / 'hooks' / 'lib' / 'daecore-dedup.js').exists()
        assert (fake_home / '.claude' / 'hooks' / 'lib' / 'daecore-telemetry.js').exists()
        assert (fake_home / '.claude' / 'settings.json').exists()
        user_claude_md = fake_home / '.claude' / 'CLAUDE.md'
        assert user_claude_md.exists()
        assert 'daecore-setup:begin section=daecore-memory-layer' in (
            user_claude_md.read_text(encoding='utf-8')
        )
        assert (fake_home / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc').exists()
        cursor_mcp = fake_home / '.cursor' / 'mcp.json'
        assert cursor_mcp.exists()
        cursor_mcp_doc = json.loads(cursor_mcp.read_text(encoding='utf-8'))
        command = cursor_mcp_doc['mcpServers']['daecore']['command']
        assert command == 'C:/bin/daecore-mcp.exe'
        assert cursor_mcp_doc['mcpServers']['daecore']['args'] == []
        assert cursor_mcp_doc['mcpServers']['daecore']['_daecore_owned'] == 'cursor.mcp.daecore@1'
        # AGENTS.md pre-exists in the fixture (agents_md merges into it). Copilot
        # is NOT auto-created: only `.github/` is present (no copilot-instructions.md),
        # and Daecore never sprinkles that file — it mirrors the CLAUDE.md host and
        # joins one the repo already authors.
        assert (scaffolded / 'AGENTS.md').exists()
        assert not (scaffolded / '.github' / 'copilot-instructions.md').exists()
        assert not (scaffolded / '.claude' / 'hooks' / 'lib' / 'daecore-risk-domains.json').exists()
        # Project Claude dirs should NOT carry hook scripts under user-scope default.
        assert not (scaffolded / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js').exists()
        # With default scope, Claude MCP is registered in user-scope ~/.claude.json
        # (key path mcpServers.daecore). No project-level .mcp.json is written.
        import json as _json
        assert not (scaffolded / '.mcp.json').exists()
        user_claude_json = fake_home / '.claude.json'
        assert user_claude_json.exists()
        mcp_doc = _json.loads(user_claude_json.read_text(encoding='utf-8'))
        mcp_command = mcp_doc['mcpServers']['daecore']['command']
        assert mcp_command == 'C:/bin/daecore-mcp.exe'
        assert mcp_doc['mcpServers']['daecore']['args'] == []
        # No daecore.toml in scaffolded fixture, so DAECORE_CONFIG renders as ''.
        assert mcp_doc['mcpServers']['daecore']['env']['DAECORE_CONFIG'] == ''
        assert mcp_doc['mcpServers']['daecore']['env']['DAECORE_DAEMON_PORT'] == '7424'
        assert 'DAECORE_EMBED_MODEL' not in mcp_doc['mcpServers']['daecore']['env']
        assert 'DAECORE_RERANKER' not in mcp_doc['mcpServers']['daecore']['env']
        assert mcp_doc['mcpServers']['daecore']['_daecore_owned'] == 'claude.mcp.daecore@1'

    def test_all_on_fresh_project_installs_claude_user_hooks_and_instructions(
        self, fresh_scaffolded,
    ):
        from daecore.setup import cli

        rc = cli.main(['--host', 'all', '--yes',
                       '--project-root', str(fresh_scaffolded)])

        assert rc == 0
        fake_home = fresh_scaffolded / '_home'
        hooks_root = fake_home / '.claude' / 'hooks'
        assert (hooks_root / 'session' / 'session-start-daecore-daemon.js').exists()
        assert (hooks_root / 'prompt' / 'prompt-salience-relay.js').exists()
        assert (fake_home / '.claude' / 'settings.json').exists()
        user_claude_md = fake_home / '.claude' / 'CLAUDE.md'
        assert user_claude_md.exists()
        assert 'Daecore First' in user_claude_md.read_text(encoding='utf-8')

    def test_setup_help_hides_legacy_migrate_escape_hatch(self):
        from daecore.setup import cli

        parser = cli.build_parser()

        assert '--migrate' not in parser.format_help()
        assert parser.parse_args(['--migrate']).migrate is True

    def test_user_scope_setup_refuses_foreign_hook_sentinel(self, scaffolded, capsys):
        from daecore.setup import cli
        target = (
            scaffolded / '_home' / '.claude' / 'hooks' / 'stop'
            / 'stop-daecore-write-nudge.js'
        )
        target.parent.mkdir(parents=True)
        existing = (
            '#!/usr/bin/env node\n'
            '// daecore-setup-template: v1.0.0 sha:aa11bb22 content_hash:12345678\n'
            '// _daecore_owned: claude.hooks.session-start-banner@1\n'
            "console.log('foreign hook');\n"
        )
        target.write_text(existing, encoding='utf-8')

        rc = cli.main(['--host', 'claude', '--yes',
                       '--project-root', str(scaffolded)])

        assert rc == 0
        assert target.read_text(encoding='utf-8') == existing
        out = capsys.readouterr().out
        assert '[ORPHAN]' in out
        assert 'claude.hooks.session-start-banner' in out
        assert 'claude.hooks.stop-write-nudge' in out

    def test_project_scope_artefacts_warn_then_migrate(self, scaffolded, capsys):
        """Pre-existing project-scope hooks must be surfaced + cleanable."""
        from daecore.setup import cli
        artefact = scaffolded / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js'
        artefact.parent.mkdir(parents=True, exist_ok=True)
        artefact.write_text('// project-scope\n', encoding='utf-8')
        rc = cli.main(['--host', 'all', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        out = capsys.readouterr().out
        assert 'Project-scope artefacts detected' in out
        assert '--migrate' not in out
        assert artefact.exists(), 'no --migrate, project-scope file should survive'
        rc = cli.main(['--host', 'all', '--yes', '--migrate',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        assert not artefact.exists(), '--migrate should remove project-scope artefact'

    def test_migrate_scrubs_workspace_settings_orphan_blocks(self, scaffolded, capsys):
        """Migrate must also remove _daecore_owned blocks in workspace
        settings.json whose hook command references the just-deleted file.
        Without scrub, the dispatcher fires the missing path on every Stop.
        """
        from daecore.setup import cli
        artefact = scaffolded / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        artefact.parent.mkdir(parents=True, exist_ok=True)
        artefact.write_text('// project-scope\n', encoding='utf-8')
        settings_path = scaffolded / '.claude' / 'settings.json'
        settings_path.write_text(json.dumps({
            'hooks': {
                'Stop': [
                    {
                        'hooks': [
                            {'command': 'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/chains/stop-chain.js"',
                             'timeout': 150, 'type': 'command'},
                        ],
                        'matcher': '*',
                    },
                    {
                        '_daecore_owned': 'claude.hooks.stop-write-nudge@1',
                        'hooks': [
                            {'command': 'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/stop/stop-daecore-write-nudge.js"',
                             'timeout': 10, 'type': 'command'},
                        ],
                        'matcher': '*',
                    },
                ],
            },
        }, indent=2), encoding='utf-8')

        rc = cli.main(['--host', 'all', '--yes', '--migrate',
                       '--project-root', str(scaffolded)])
        assert rc == 0

        out = capsys.readouterr().out
        assert 'scrubbed: 1 orphan settings block' in out

        survivors = json.loads(settings_path.read_text(encoding='utf-8'))
        stop_entries = survivors['hooks']['Stop']
        assert len(stop_entries) == 1, 'orphan _daecore_owned block must be removed'
        assert '_daecore_owned' not in stop_entries[0]
        assert 'stop-chain.js' in stop_entries[0]['hooks'][0]['command']

    def test_migrate_scrubs_dispatcher_orphan_entries(self, scaffolded, capsys):
        """Migrate must remove daecore-targeted entries from chain dispatcher
        arrays so post-migrate dispatchers don't fire ENOENT on each tick.
        """
        from daecore.setup import cli
        artefact = scaffolded / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        artefact.parent.mkdir(parents=True, exist_ok=True)
        artefact.write_text('// project-scope\n', encoding='utf-8')
        chains_dir = scaffolded / '.claude' / 'hooks' / 'chains'
        chains_dir.mkdir(parents=True, exist_ok=True)
        dispatcher = chains_dir / 'stop-chain.js'
        dispatcher.write_text(
            "const HOOKS = [\n"
            "  ['stop-verify-changed', '../stop/stop-verify-changed'],\n"
            "  ['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge'],\n"
            "  ['stop-cost-tracker', '../stop/stop-cost-tracker'],\n"
            "];\n",
            encoding='utf-8',
        )

        rc = cli.main(['--host', 'all', '--yes', '--migrate',
                       '--project-root', str(scaffolded)])
        assert rc == 0

        out = capsys.readouterr().out
        assert 'scrubbed: 1 orphan dispatcher' in out

        survivor = dispatcher.read_text(encoding='utf-8')
        assert 'stop-daecore-write-nudge' not in survivor
        assert 'stop-verify-changed' in survivor
        assert 'stop-cost-tracker' in survivor

    def test_migrate_idempotent_when_no_orphans(self, scaffolded, capsys):
        """Migrate must be safe to re-run: when no project-scope artefacts
        exist (or none reference deleted files), neither settings.json nor
        dispatchers should be touched."""
        from daecore.setup import cli
        chains_dir = scaffolded / '.claude' / 'hooks' / 'chains'
        chains_dir.mkdir(parents=True, exist_ok=True)
        dispatcher = chains_dir / 'stop-chain.js'
        original_content = (
            "const HOOKS = [\n"
            "  ['stop-verify-changed', '../stop/stop-verify-changed'],\n"
            "];\n"
        )
        dispatcher.write_text(original_content, encoding='utf-8')
        settings_path = scaffolded / '.claude' / 'settings.json'
        original_settings = {'hooks': {'Stop': [
            {'hooks': [{'command': 'node x.js', 'type': 'command'}], 'matcher': '*'},
        ]}}
        settings_path.write_text(json.dumps(original_settings, indent=2), encoding='utf-8')

        rc = cli.main(['--host', 'all', '--yes', '--migrate',
                       '--project-root', str(scaffolded)])
        assert rc == 0

        # Files unchanged when no orphans to scrub.
        assert dispatcher.read_text(encoding='utf-8') == original_content
        assert json.loads(settings_path.read_text(encoding='utf-8')) == original_settings

    def test_dry_run_migrate_does_not_delete_project_artefacts(self, scaffolded, capsys):
        """Dry-run must report project-scope auto-repair without mutating disk."""
        from daecore.setup import cli
        artefact = scaffolded / '.claude' / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
        artefact.parent.mkdir(parents=True, exist_ok=True)
        artefact.write_text('// project-scope\n', encoding='utf-8')
        settings_path = scaffolded / '.claude' / 'settings.json'
        original_settings = json.dumps({
            'hooks': {
                'UserPromptSubmit': [
                    {
                        'hooks': [
                            {'command': 'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/prompt/prompt-salience-relay.js"',
                             'timeout': 5, 'type': 'command'},
                        ],
                    },
                ],
            },
        }, indent=2)
        settings_path.write_text(original_settings, encoding='utf-8')

        rc = cli.main(['--host', 'all', '--yes', '--migrate', '--dry-run',
                       '--project-root', str(scaffolded)])
        assert rc == 0

        out = capsys.readouterr().out
        assert 'dry-run: would remove' in out
        assert artefact.exists()
        assert settings_path.read_text(encoding='utf-8') == original_settings

    def test_scope_project_override_writes_everything_in_repo(self, scaffolded, capsys):
        from daecore.setup import cli
        rc = cli.main(['--host', 'all', '--yes', '--scope', 'project',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        # All Claude hooks now in the repo.
        assert (scaffolded / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js').exists()
        assert (scaffolded / '.claude' / 'hooks' / 'lib' / 'daecore-client.js').exists()
        assert (scaffolded / '.claude' / 'hooks' / 'lib' / 'daecore-write-outbox.js').exists()
        assert (scaffolded / '.claude' / 'settings.json').exists()
        assert (scaffolded / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc').exists()
        assert (scaffolded / '.cursor' / 'mcp.json').exists()
        # Fake home should be empty of daecore artefacts under --scope project.
        fake_home = scaffolded / '_home'
        assert not (fake_home / '.claude' / 'hooks').exists()
        assert not (fake_home / '.cursor' / 'rules').exists()
        assert not (fake_home / '.cursor' / 'mcp.json').exists()

        rc = cli.main(['--host', 'all', '--check', '--scope', 'project',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        out = capsys.readouterr().out
        assert 'All Daecore setup artifacts are current.' in out


class PlanFileTests:
    """`--plan setup.yaml` validation rejects typos and accepts valid plans."""

    def test_unknown_top_level_key_rejected(self, tmp_path):
        from daecore.setup.plan_file import load_plan_file
        plan = tmp_path / 'plan.yaml'
        plan.write_text('version: 1\nhostz: {}\n', encoding='utf-8')
        with pytest.raises(ValueError):
            load_plan_file(plan)

    def test_unknown_host_rejected(self, tmp_path):
        from daecore.setup.plan_file import load_plan_file
        plan = tmp_path / 'plan.yaml'
        plan.write_text(
            'version: 1\nhosts:\n  not_a_host:\n    enabled: true\n',
            encoding='utf-8',
        )
        with pytest.raises(ValueError):
            load_plan_file(plan)

    def test_valid_plan_loads(self, tmp_path):
        from daecore.setup.plan_file import load_plan_file
        plan = tmp_path / 'plan.yaml'
        plan.write_text(
            'version: 1\nhosts:\n  claude:\n    enabled: true\n    scope: project\n',
            encoding='utf-8',
        )
        parsed = load_plan_file(plan)
        assert parsed.enabled_hosts.get('claude') is True

    def test_daemon_section_now_rejected(self, tmp_path):
        # Daemon address is owned solely by `daecore.toml [setup.daemon]`; a
        # plan-file `daemon:` block was parsed then ignored, so it is no longer
        # a known key and must fail loud rather than silently do nothing.
        from daecore.setup.plan_file import load_plan_file
        plan = tmp_path / 'plan.yaml'
        plan.write_text('version: 1\ndaemon:\n  port: 9999\n', encoding='utf-8')
        with pytest.raises(ValueError):
            load_plan_file(plan)

    def test_agents_md_all_strategy_loads(self, tmp_path):
        # `all` is implemented as a multi-target strategy (writes the managed
        # section to every existing AGENT(s).md file), so it must parse.
        from daecore.setup.plan_file import load_plan_file
        plan = tmp_path / 'plan.yaml'
        plan.write_text(
            'version: 1\nagents_md:\n  on_singular_conflict: all\n',
            encoding='utf-8',
        )
        parsed = load_plan_file(plan)
        assert parsed.agents_md_strategy == 'all'

    def test_agents_md_mtime_strategy_loads(self, tmp_path):
        # mtime IS implemented, so it must still parse.
        from daecore.setup.plan_file import load_plan_file
        plan = tmp_path / 'plan.yaml'
        plan.write_text(
            'version: 1\nagents_md:\n  on_singular_conflict: mtime\n',
            encoding='utf-8',
        )
        parsed = load_plan_file(plan)
        assert parsed.agents_md_strategy == 'mtime'

    def test_plan_agents_md_block_enables_planning(self, tmp_path):
        # The block enables agents_md (parity with `hosts:`), so the strategy
        # is reachable end-to-end; `enabled: false` opts out.
        from daecore.setup.plan_file import load_plan_file
        plan = tmp_path / 'plan.yaml'
        plan.write_text(
            'version: 1\nagents_md:\n  on_singular_conflict: all\n', encoding='utf-8'
        )
        assert load_plan_file(plan).enabled_hosts.get('agents_md') is True

        plan.write_text(
            'version: 1\nagents_md:\n  enabled: false\n  on_singular_conflict: all\n',
            encoding='utf-8',
        )
        assert load_plan_file(plan).enabled_hosts.get('agents_md') is False

    def test_emitted_sample_plan_round_trips(self, tmp_path):
        # The plan `--emit-plan` prints MUST itself parse cleanly: emit and parse
        # are one contract. A reshaped v1 schema is fine (no external plan corpus
        # to preserve), but the emitted sample and the strict parser must never
        # disagree -- otherwise the documented `--emit-plan > setup.yaml` workflow
        # hands the operator a file their own `--plan` rejects. This guards the
        # sample against drifting away from the known-key set (e.g. re-growing a
        # since-removed `daemon:`/`post_install:` block the parser now refuses).
        from daecore.setup.plan_file import SAMPLE_PLAN_YAML, load_plan_file
        plan = tmp_path / 'setup.yaml'
        plan.write_text(SAMPLE_PLAN_YAML, encoding='utf-8')
        parsed = load_plan_file(plan)  # would raise if the sample carried a stale key
        assert parsed.enabled_hosts.get('claude') is True
        assert parsed.enabled_hosts.get('agents_md') is True
        assert parsed.agents_md_strategy == 'prefer-plural'


class ScopeAndDelegationRegressionTests:
    """Pin behaviours that regressed under the user-scope flip + install rollup.

    Each test pins one of the scope/regression defects surfaced 2026-05-12:
    scope-aware settings paths, TTY-decoupled refresh prompt, plan-file scope
    honoring, and package-data launcher resolution.
    """

    def test_user_scope_settings_invoke_absolute_hook_paths(self, scaffolded):
        import json

        from daecore.setup import cli
        rc = cli.main(['--host', 'claude', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        fake_home = scaffolded / '_home'
        settings_path = fake_home / '.claude' / 'settings.json'
        assert settings_path.exists()
        text = settings_path.read_text(encoding='utf-8')
        # User-scope install must not leak ${CLAUDE_PROJECT_DIR}.
        assert '${CLAUDE_PROJECT_DIR}' not in text
        data = json.loads(text)
        for event_arr in (data.get('hooks') or {}).values():
            for entry in event_arr:
                if not isinstance(entry, dict):
                    continue
                if not str(entry.get('_daecore_owned', '')).startswith('claude.'):
                    continue
                for hook in entry.get('hooks', []):
                    cmd = hook.get('command', '')
                    if '"' in cmd:
                        path_str = cmd.split('"')[1]
                        from pathlib import Path as _P
                        assert _P(path_str).exists(), (
                            f'hook target does not exist: {path_str}'
                        )

    def test_project_scope_settings_keep_project_dir_marker(self, scaffolded):
        from daecore.setup import cli
        rc = cli.main(['--host', 'claude', '--yes', '--scope', 'project',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        settings_path = scaffolded / '.claude' / 'settings.json'
        assert settings_path.exists()
        text = settings_path.read_text(encoding='utf-8')
        assert '${CLAUDE_PROJECT_DIR}/.claude/hooks' in text

    def test_claude_setup_installs_rich_salience_relay_and_autostart(self, scaffolded):
        from daecore.setup import cli

        rc = cli.main(['--host', 'claude', '--yes',
                       '--project-root', str(scaffolded)])

        assert rc == 0
        fake_home = scaffolded / '_home'
        hooks_root = fake_home / '.claude' / 'hooks'
        expected_files = [
            hooks_root / 'prompt' / 'prompt-salience-relay.js',
            hooks_root / 'session' / 'session-start-daecore-daemon.js',
            hooks_root / 'lib' / 'daecore-dedup.js',
            hooks_root / 'lib' / 'daecore-telemetry.js',
        ]
        for path in expected_files:
            assert path.exists(), f'missing rich-install template file: {path}'

        settings = json.loads(
            (fake_home / '.claude' / 'settings.json').read_text(encoding='utf-8'),
        )
        prompt_entries = settings['hooks']['UserPromptSubmit']
        prompt_commands = [
            hook['command']
            for entry in prompt_entries
            for hook in entry.get('hooks', [])
            if entry.get('_daecore_owned') == 'claude.hooks.user-prompt-salience@1'
        ]
        assert len(prompt_commands) == 1
        assert Path(prompt_commands[0].split('"')[1]) == (
            hooks_root / 'prompt' / 'prompt-salience-relay.js'
        )

        session_entries = settings['hooks']['SessionStart']
        session_sentinels = {entry.get('_daecore_owned') for entry in session_entries}
        assert 'claude.hooks.session-daemon-autostart@1' in session_sentinels
        session_commands = [
            hook['command']
            for entry in session_entries
            if entry.get('_daecore_owned') == 'claude.hooks.session-daemon-autostart@1'
            for hook in entry.get('hooks', [])
        ]
        assert len(session_commands) == 1
        assert Path(session_commands[0].split('"')[1]) == (
            hooks_root / 'session' / 'session-start-daecore-daemon.js'
        )

    def test_user_scope_autostart_uses_current_project_config(
        self, tmp_path, monkeypatch,
    ):
        """Global Claude autostart hook must not stay pinned to the first project."""
        from daecore.setup import cli

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')

        project_a = tmp_path / 'project-a'
        project_b = tmp_path / 'project-b'
        project_a.mkdir()
        project_b.mkdir()
        (project_a / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')
        (project_b / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')

        assert cli.main(['--host', 'claude', '--yes', '--project-root', str(project_a)]) == 0
        assert cli.main(['--host', 'claude', '--yes', '--project-root', str(project_b)]) == 0

        hook_path = (
            fake_home / '.claude' / 'hooks' / 'session' / 'session-start-daecore-daemon.js'
        )
        hook_text = hook_path.read_text(encoding='utf-8')
        assert str(project_a).replace('\\', '/') not in hook_text
        assert str(project_b).replace('\\', '/') not in hook_text

        import subprocess

        script = (
            "const assert = require('node:assert/strict');"
            f"const hook = require({json.dumps(str(hook_path))});"
            f"const expected = {json.dumps(str(project_b / 'daecore.toml'))};"
            f"process.env.CLAUDE_PROJECT_DIR = {json.dumps(str(project_b))};"
            "delete process.env.DAECORE_CONFIG;"
            "assert.equal(hook.daemonEnv().DAECORE_CONFIG, expected);"
        )
        proc = subprocess.run(
            ['node', '-e', script],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode == 0, proc.stderr

    def test_explicit_host_refresh_templates_does_not_clobber_customized(self, scaffolded):
        import json

        from daecore.setup import cli
        rc1 = cli.main(['--host', 'claude', '--yes',
                        '--project-root', str(scaffolded)])
        assert rc1 == 0
        fake_home = scaffolded / '_home'
        settings_path = fake_home / '.claude' / 'settings.json'
        data = json.loads(settings_path.read_text(encoding='utf-8'))
        for entry in data['hooks']['SessionStart']:
            if entry.get('_daecore_owned') == 'claude.hooks.session-start-banner@1':
                entry['hooks'][0]['command'] = 'node "/USER/EDITED/path.js"'
        settings_path.write_text(json.dumps(data, indent=2), encoding='utf-8')
        rc2 = cli.main(['--host', 'claude', '--refresh-templates',
                        '--project-root', str(scaffolded)])
        assert rc2 == 2, f'expected exit 2, got {rc2}'
        post = json.loads(settings_path.read_text(encoding='utf-8'))
        cmd = post['hooks']['SessionStart'][0]['hooks'][0]['command']
        assert '/USER/EDITED/path.js' in cmd, 'refresh-templates clobbered user edit'

    def test_interactive_refresh_overwrites_approved_customized(self, scaffolded, monkeypatch):
        import json

        from daecore.setup import cli
        assert cli.main(['--host', 'claude', '--yes',
                         '--project-root', str(scaffolded)]) == 0
        fake_home = scaffolded / '_home'
        settings_path = fake_home / '.claude' / 'settings.json'
        data = json.loads(settings_path.read_text(encoding='utf-8'))
        for entry in data['hooks']['SessionStart']:
            if entry.get('_daecore_owned') == 'claude.hooks.session-start-banner@1':
                entry['hooks'][0]['command'] = 'node "/USER/EDITED/path.js"'
        settings_path.write_text(json.dumps(data, indent=2), encoding='utf-8')

        # A real interactive TTY answering [a]ll is informed per-file consent, so
        # refresh overwrites the approved file in place (no sidecar) and drift clears.
        monkeypatch.setattr(cli.sys, 'stdin',
                            type('S', (), {'isatty': lambda self: True})())
        monkeypatch.setattr('builtins.input', lambda *a, **k: 'a')
        rc = cli.main(['--host', 'claude', '--refresh-templates',
                       '--project-root', str(scaffolded)])
        assert rc == 0, f'expected 0, got {rc}'
        post = json.loads(settings_path.read_text(encoding='utf-8'))
        cmd = post['hooks']['SessionStart'][0]['hooks'][0]['command']
        assert '/USER/EDITED/path.js' not in cmd  # overwritten back to the template
        assert not (settings_path.parent / 'settings.json.new').exists()  # no sidecar

    def test_setup_upgrade_flag_is_removed(self):
        from daecore.setup import cli

        with pytest.raises(SystemExit) as exc:
            cli.build_parser().parse_args(['--upgrade'])

        assert exc.value.code == 2

    def test_plan_file_scope_project_routes_writes_to_repo(self, scaffolded):
        from daecore.setup import cli
        plan = scaffolded / 'plan.yaml'
        plan.write_text(
            'version: 1\n'
            'hosts:\n'
            '  claude:\n'
            '    enabled: true\n'
            '    scope: project\n'
            '  cursor:\n'
            '    enabled: true\n'
            '    scope: project\n',
            encoding='utf-8',
        )
        rc = cli.main(['--plan', str(plan), '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0
        fake_home = scaffolded / '_home'
        assert not (fake_home / '.claude' / 'hooks').exists()
        assert not (fake_home / '.cursor' / 'rules').exists()
        assert (scaffolded / '.claude' / 'hooks' / 'session'
                / 'session-daecore-first-banner.js').exists()
        assert (scaffolded / '.cursor' / 'rules'
                / '00-daecore-memory-layer.mdc').exists()
        assert (scaffolded / '.cursor' / 'mcp.json').exists()

    def test_install_plan_excludes_retired_risk_domain_artefacts(self, scaffolded):
        """Composition-seam regression: plan must not emit retired keyword-injector files."""
        import daecore
        from daecore.setup.config import SetupConfig
        from daecore.setup.detection import detect_all
        from daecore.setup.plan import build_plan
        from daecore.setup.render import build_render_params

        signals = detect_all(scaffolded)
        params = build_render_params(daecore_version=daecore.__version__)
        plans = build_plan(
            signals=signals,
            enabled_hosts={'claude': True, 'agents_md': False, 'claude_md': False,
                           'codex': False, 'cursor': False, 'copilot': False},
            setup_config=SetupConfig(),
            render_params=params,
            project_root=scaffolded,
        )
        target_paths = [
            str(item.target_path).replace('\\', '/')
            for host_plan in plans
            if host_plan.enabled
            for item in host_plan.items
        ]
        assert not any('daecore-risk-domains.json' in p for p in target_paths)
        assert not any('prompt-daecore-intent-hint.js' in p for p in target_paths)

        from daecore.setup import cli
        rc = cli.main(['--dry-run', '--host', 'claude', '--yes',
                       '--project-root', str(scaffolded)])
        assert rc == 0

    def test_agents_md_all_strategy_plans_every_existing_file(self, scaffolded):
        # `on_singular_conflict: all` writes the managed section to BOTH
        # AGENT.md and AGENTS.md when both exist — one PlanItem per file.
        import daecore
        from daecore.setup.config import SetupConfig
        from daecore.setup.detection import detect_all
        from daecore.setup.plan import build_plan
        from daecore.setup.render import build_render_params

        (scaffolded / 'AGENT.md').write_text('singular\n', encoding='utf-8')
        # AGENTS.md is already created by the `scaffolded` fixture.
        signals = detect_all(scaffolded)
        params = build_render_params(daecore_version=daecore.__version__)
        plans = build_plan(
            signals=signals,
            enabled_hosts={'agents_md': True, 'claude': False, 'claude_md': False,
                           'codex': False, 'cursor': False, 'copilot': False},
            setup_config=SetupConfig(),
            render_params=params,
            project_root=scaffolded,
            agents_md_strategy='all',
        )
        agents = next(p for p in plans if p.host == 'agents_md')
        names = {Path(item.target_path).name for item in agents.items}
        assert names == {'AGENT.md', 'AGENTS.md'}

    def test_disabled_agents_md_appears_as_skipped_plan(self, scaffolded):
        # build_plan's contract: a disabled host still appears in the list so
        # the CLI can render its "skipping" line. agents_md previously lacked
        # the disabled placeholder its sibling hosts have.
        import daecore
        from daecore.setup.config import SetupConfig
        from daecore.setup.detection import detect_all
        from daecore.setup.plan import build_plan
        from daecore.setup.render import build_render_params

        signals = detect_all(scaffolded)
        params = build_render_params(daecore_version=daecore.__version__)
        plans = build_plan(
            signals=signals,
            enabled_hosts={'agents_md': False, 'claude': False, 'claude_md': False,
                           'codex': False, 'cursor': False, 'copilot': False},
            setup_config=SetupConfig(),
            render_params=params,
            project_root=scaffolded,
        )
        agents = next((p for p in plans if p.host == 'agents_md'), None)
        assert agents is not None
        assert agents.enabled is False

    def test_plan_all_strategy_writes_section_to_every_agents_md(self, scaffolded):
        # End-to-end: a plan enabling agents_md with `all` writes the managed
        # section into BOTH AGENT.md and AGENTS.md.
        from daecore.setup import cli
        (scaffolded / 'AGENT.md').write_text('# singular\n', encoding='utf-8')
        # AGENTS.md exists from the scaffolded fixture.
        plan = scaffolded / 'plan.yaml'
        plan.write_text(
            'version: 1\nagents_md:\n  enabled: true\n  on_singular_conflict: all\n',
            encoding='utf-8',
        )
        rc = cli.main(['--plan', str(plan), '--yes', '--project-root', str(scaffolded)])
        assert rc == 0
        for name in ('AGENT.md', 'AGENTS.md'):
            body = (scaffolded / name).read_text(encoding='utf-8')
            assert 'daecore-memory-layer' in body, f'{name} missing managed section'

    def test_launcher_resolves_from_package_data(self):
        from importlib import resources
        ref = resources.files('daecore.scripts').joinpath('mcp_launcher.py')
        assert ref.is_file(), 'launcher missing from daecore.scripts package data'
        from daecore.setup.render import _resolve_launcher_path
        path = _resolve_launcher_path()
        assert 'mcp_launcher.py' in path
