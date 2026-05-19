"""Coverage for `daecore install` — the one-shot bootstrap orchestrator."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class CliParserTests:
    """Argparse surface stays stable across releases."""

    def test_help_lists_all_step_skip_choices(self, capsys):
        from daecore.install import build_parser
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(['--help'])
        out = capsys.readouterr().out
        for step in ('init', 'warm', 'setup', 'refresh', 'doctor'):
            assert step in out

    def test_repeated_skip_flags_aggregate(self):
        from daecore.install import build_parser
        args = build_parser().parse_args(['--skip', 'warm', '--skip', 'refresh'])
        assert set(args.skip) == {'warm', 'refresh'}


class OrchestratorTests:
    """`run_install` walks steps in order, honours `--skip`, summarises results."""

    def test_skip_set_short_circuits_runners(self, tmp_path, capsys, monkeypatch):
        from daecore import install
        # Redirect Path.home() so user-scope hook writes land in tempdir.
        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        codex_home = fake_home / '.codex'
        codex_home.mkdir()
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        (tmp_path / 'AGENTS.md').write_text('# Project\n', encoding='utf-8')

        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'refresh', 'doctor'}),
            yes=True,
            upgrade=False,
            project_root=tmp_path,
            config_path=None,
            host=('all',),
            scope=None,
        )
        rc = install.run_install(opts)
        out = capsys.readouterr().out
        assert rc == 0
        assert '[SKIPPED] init' in out
        assert '[SKIPPED] warm' in out
        assert '[OK     ] setup' in out
        assert '[SKIPPED] refresh' in out
        assert '[SKIPPED] doctor' in out

    def test_run_install_returns_1_when_step_fails(self, tmp_path, monkeypatch):
        from daecore import install
        # Force setup to fail by pointing project-root at a file (not dir),
        # which makes detect_all raise.
        bogus = tmp_path / 'not-a-dir.txt'
        bogus.write_text('', encoding='utf-8')
        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'refresh', 'doctor'}),
            yes=True,
            upgrade=False,
            project_root=bogus,
            config_path=None,
            host=('all',),
            scope=None,
        )
        rc = install.run_install(opts)
        assert rc == 1


class DriftAuditTests:
    """Pre-install drift audit removes orphan refs from settings.json +
    chain dispatchers and logs to `~/.daecore/install_audit.jsonl`."""

    @pytest.fixture
    def fake_home(self, tmp_path, monkeypatch):
        home = tmp_path / '_home'
        home.mkdir()
        monkeypatch.setenv('HOME', str(home))
        monkeypatch.setenv('USERPROFILE', str(home))
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
        return home

    def test_orphan_target_filenames_finds_settings_block_with_missing_target(
        self, fake_home, tmp_path,
    ):
        from daecore.install import _orphan_target_filenames
        import json
        project = tmp_path / 'project'
        (project / '.claude').mkdir(parents=True)
        (project / '.claude' / 'settings.json').write_text(json.dumps({
            'hooks': {'Stop': [{
                '_daecore_owned': 'claude.hooks.stop-write-nudge@1',
                'hooks': [{
                    'command': 'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/stop/stop-daecore-write-nudge.js"',
                    'type': 'command',
                }],
                'matcher': '*',
            }]},
        }), encoding='utf-8')

        orphans = _orphan_target_filenames(project)
        assert 'stop-daecore-write-nudge.js' in orphans

    def test_orphan_target_filenames_detects_when_only_user_scope_present(
        self, fake_home, tmp_path,
    ):
        # Regression: settings.json + chain dispatchers reference
        # project-anchored paths (`${CLAUDE_PROJECT_DIR}/...`, `../stop/...`).
        # A same-named user-scope file at `~/.claude/hooks/...` does not
        # satisfy those references, so the orphan detector must still
        # report the missing project-scope target.
        from daecore.install import _orphan_target_filenames
        import json
        project = tmp_path / 'project'
        (project / '.claude').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// user-scope present\n', encoding='utf-8',
        )
        (project / '.claude' / 'settings.json').write_text(json.dumps({
            'hooks': {'Stop': [{
                '_daecore_owned': 'claude.hooks.stop-write-nudge@1',
                'hooks': [{
                    'command': 'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/stop/stop-daecore-write-nudge.js"',
                    'type': 'command',
                }],
                'matcher': '*',
            }]},
        }), encoding='utf-8')

        orphans = _orphan_target_filenames(project)
        assert 'stop-daecore-write-nudge.js' in orphans

    def test_orphan_target_filenames_ignores_when_project_target_present(
        self, fake_home, tmp_path,
    ):
        # Project-scope file exists at the path settings.json references →
        # not an orphan. User-scope absent.
        from daecore.install import _orphan_target_filenames
        import json
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (project / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// project-scope present\n', encoding='utf-8',
        )
        (project / '.claude' / 'settings.json').write_text(json.dumps({
            'hooks': {'Stop': [{
                '_daecore_owned': 'claude.hooks.stop-write-nudge@1',
                'hooks': [{
                    'command': 'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/stop/stop-daecore-write-nudge.js"',
                    'type': 'command',
                }],
                'matcher': '*',
            }]},
        }), encoding='utf-8')

        orphans = _orphan_target_filenames(project)
        assert orphans == []

    def test_drift_audit_scrubs_and_logs(self, fake_home, tmp_path, capsys):
        from daecore.install import _drift_audit
        import json
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "const HOOKS = [\n"
            "  ['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge'],\n"
            "  ['stop-verify-changed', '../stop/stop-verify-changed'],\n"
            "];\n",
            encoding='utf-8',
        )
        (project / '.claude' / 'settings.json').write_text(json.dumps({
            'hooks': {'Stop': [{
                '_daecore_owned': 'claude.hooks.stop-write-nudge@1',
                'hooks': [{
                    'command': 'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/stop/stop-daecore-write-nudge.js"',
                    'type': 'command',
                }],
                'matcher': '*',
            }]},
        }), encoding='utf-8')

        _drift_audit(project)

        out = capsys.readouterr().out
        assert 'auto-fixed' in out

        dispatcher_after = (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').read_text(
            encoding='utf-8'
        )
        assert 'stop-daecore-write-nudge' not in dispatcher_after
        assert 'stop-verify-changed' in dispatcher_after

        settings_after = json.loads(
            (project / '.claude' / 'settings.json').read_text(encoding='utf-8')
        )
        assert settings_after['hooks']['Stop'] == []

        audit_log = fake_home / '.daecore' / 'install_audit.jsonl'
        assert audit_log.is_file()
        log_entries = [
            json.loads(line) for line in audit_log.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        assert len(log_entries) == 1
        assert log_entries[0]['scrubbed_settings_blocks']
        assert log_entries[0]['scrubbed_dispatcher_lines']
        assert log_entries[0]['errors'] == []

    def test_drift_audit_noop_when_no_orphans(self, fake_home, tmp_path, capsys):
        from daecore.install import _drift_audit
        project = tmp_path / 'project'
        project.mkdir()

        _drift_audit(project)

        out = capsys.readouterr().out
        assert 'auto-fixed' not in out
        audit_log = fake_home / '.daecore' / 'install_audit.jsonl'
        # No log file when no orphans (clean install = silent audit).
        assert not audit_log.exists()


class CheckRecordsTests:
    """--check-records flag scans records.jsonl for flagged entries."""

    def test_check_records_zero_flagged_exits_0(self, tmp_path, monkeypatch, capsys):
        """Zero flagged records → exit 0, OK message printed."""
        import json
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', 'content': 'clean'}) + '\n'
            + json.dumps({'id': 'b', 'content': 'also clean'}) + '\n',
            encoding='utf-8',
        )

        from daecore.install import cmd_check_records
        rc = cmd_check_records()
        assert rc == 0
        out = capsys.readouterr().out
        assert '0 flagged' in out

    def test_check_records_nonzero_exits_1(self, tmp_path, monkeypatch, capsys):
        """Flagged records present → exit 1, count surfaced."""
        import json
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', 'content': 'clean'}) + '\n'
            + json.dumps({'id': 'b', 'content': 'bad',
                          '_daecore_scanner_flagged': True}) + '\n',
            encoding='utf-8',
        )

        from daecore.install import cmd_check_records
        rc = cmd_check_records()
        assert rc == 1
        out = capsys.readouterr().out
        assert '1 flagged' in out
