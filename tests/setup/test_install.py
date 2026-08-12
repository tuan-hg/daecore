"""Coverage for `daecore install` — the one-shot bootstrap orchestrator."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest


def _public_mcp_tool_names() -> frozenset[str]:
    """Load the server-owned inventory without making setup import server eagerly."""
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    return PUBLIC_MCP_TOOL_NAMES

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class CliParserTests:
    """Argparse surface stays stable across releases."""

    def test_help_lists_all_step_skip_choices(self, capsys):
        from daecore.setup.install import build_parser
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(['--help'])
        out = capsys.readouterr().out
        for step in ('init', 'warm', 'setup', 'refresh', 'doctor'):
            assert step in out

    def test_help_documents_readiness_exit_classes(self, capsys):
        from daecore.setup.install import build_parser

        with pytest.raises(SystemExit):
            build_parser().parse_args(['--help'])

        out = capsys.readouterr().out
        assert 'ready or memory-ready' in out
        assert 'partial' in out
        assert 'partial exits 4' in out
        assert 'required-stage failure' in out

    def test_repeated_skip_flags_aggregate(self):
        from daecore.setup.install import build_parser
        args = build_parser().parse_args(['--skip', 'warm', '--skip', 'refresh'])
        assert set(args.skip) == {'warm', 'refresh'}

    def test_allow_editable_runtime_flag_is_exposed(self):
        from daecore.setup.install import build_parser
        args = build_parser().parse_args(['--allow-editable-runtime'])
        assert args.allow_editable_runtime is True

    def test_force_virtualized_fs_flag_is_exposed(self):
        from daecore.setup.install import build_parser
        args = build_parser().parse_args(['--force-virtualized-fs'])
        assert args.force_virtualized_fs is True

    def test_force_virtualized_fs_help_limits_override_to_name_advisory(
            self, capsys):
        from daecore.setup.install import build_parser
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(['--help'])
        out = capsys.readouterr().out
        assert 'name-based' in out
        assert 'does not override network' in out

    def test_confirm_detected_flag_is_exposed(self):
        from daecore.setup.install import build_parser
        args = build_parser().parse_args(['--confirm-detected'])
        assert args.confirm_detected is True

    def test_refresh_templates_flag_is_exposed(self):
        from daecore.setup.install import build_parser
        args = build_parser().parse_args(['--refresh-templates'])
        assert args.refresh_templates is True

    def test_upgrade_flag_is_removed(self):
        from daecore.setup.install import build_parser
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(['--upgrade'])
        assert exc.value.code == 2

    def test_host_detected_and_plan_are_explicit_mutually_exclusive_strategies(
        self, tmp_path,
    ):
        from daecore.setup.install import build_parser

        parser = build_parser()
        detected = parser.parse_args(['--host', 'detected'])
        planned = parser.parse_args(['--plan', str(tmp_path / 'setup.yaml')])
        assert detected.host == ['detected']
        assert planned.plan == tmp_path / 'setup.yaml'
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(['--host', 'codex', '--plan', str(tmp_path / 'setup.yaml')])
        assert exc.value.code == 2

    def test_retired_all_host_strategy_is_rejected(self):
        from daecore.setup.install import build_parser

        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(['--host', 'all'])
        assert exc.value.code == 2

    def test_yes_without_host_strategy_refuses_before_orchestrator(
        self, monkeypatch, capsys,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            'run_install',
            lambda _opts: pytest.fail('usage refusal must precede install planning'),
        )
        assert install.main(['--yes']) == 2
        assert '--host detected' in capsys.readouterr().err


class OrchestratorTests:
    """`run_install` walks steps in order, honours `--skip`, summarises results."""

    def test_skip_set_short_circuits_runners(self, tmp_path, capsys, monkeypatch):
        from daecore.setup import install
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
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )
        rc = install.run_install(opts)
        out = capsys.readouterr().out
        assert rc == 4
        assert out.count('lifecycle: daecore install') == 1
        terminal_verdicts = re.findall(
            r'(?m)^  (Ready|Memory ready|Needs attention|Failed|Success!)(?: —| --|$)',
            out,
        )
        assert terminal_verdicts == ['Needs attention'], out
        assert 'APPLY summary:' not in out
        # Requested skips remain durable exceptions even though routine success
        # receipts are folded into the live row.
        for step_name in ('init', 'warm', 'refresh', 'doctor'):
            # '—' on a UTF-8 stream, '--' on the ASCII tier.
            assert re.search(rf'{step_name} (—|--) --skip flag', out), step_name
        assert 'live readiness withheld by requested skip:' in out
        assert 'blocked by prerequisite: doctor' not in out

    def test_embedded_setup_staleness_refuses_before_first_install_mutation(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        (fake_home / '.codex').mkdir(parents=True)
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('CODEX_HOME', str(fake_home / '.codex'))
        monkeypatch.setenv('DAECORE_HOME', str(fake_home / '.daecore'))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        target = tmp_path / 'AGENTS.md'
        target.write_text('# Original\n', encoding='utf-8')
        applied: list[str] = []

        def approve_and_race(_plan):
            target.write_text('# Operator edit after approval\n', encoding='utf-8')
            return True, 0

        monkeypatch.setattr(install, '_approve_install_plan', approve_and_race)
        monkeypatch.setattr(
            install,
            '_apply_accelerator_install_plan',
            lambda *_args, **_kwargs: applied.append('accelerator')
            or install.AcceleratorApplyOutcome(True),
        )
        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'absorb', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('agents_md',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        assert rc == 1
        assert applied == []
        assert target.read_text(encoding='utf-8') == '# Operator edit after approval\n'

    def test_install_refuses_selected_host_planning_error_before_approval(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        (fake_home / '.codex').mkdir(parents=True)
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('CODEX_HOME', str(fake_home / '.codex'))
        monkeypatch.setenv('DAECORE_HOME', str(fake_home / '.daecore'))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        (tmp_path / 'AGENTS.md').write_bytes(b'\xff\xfe')
        monkeypatch.setattr(
            install,
            '_approve_install_plan',
            lambda _plan: pytest.fail('planning failure must precede approval'),
        )
        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'absorb', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('agents_md',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        assert install.run_install(opts) == 1

    def test_install_confirm_detected_imports_native_codex_memory(
        self, tmp_path, monkeypatch,
    ):
        from daecore.memory.store import MemoryStore
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_HOME', str(fake_home / '.daecore'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(fake_home / '.daecore' / 'memory'))
        codex_home = fake_home / '.codex'
        codex_memory = codex_home / 'memories'
        codex_memory.mkdir(parents=True)
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        (codex_memory / 'memory_summary.md').write_text('Persisted Codex profile.', encoding='utf-8')

        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'setup', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
            confirm_detected=True,
        )

        rc = install.run_install(opts)

        records = MemoryStore(SimpleNamespace(
            repo_root=tmp_path,
            memory_root=fake_home / '.daecore' / 'memory',
        )).list_records(include_inactive=True)
        assert rc == 4
        assert len(records) == 1
        assert records[0].origin.value == 'imported'
        assert records[0].origin_subtype == 'codex'
        assert records[0].content == 'Persisted Codex profile.'

    @pytest.mark.parametrize('ci_value', [None, 'true'])
    def test_yes_without_confirm_detected_never_selects_native_memory_import(
        self, tmp_path, capsys, monkeypatch,
        ci_value,
    ):
        from daecore.memory.store import MemoryStore
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_HOME', str(fake_home / '.daecore'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(fake_home / '.daecore' / 'memory'))
        if ci_value is None:
            monkeypatch.delenv('CI', raising=False)
        else:
            monkeypatch.setenv('CI', ci_value)
        codex_home = fake_home / '.codex'
        codex_memory = codex_home / 'memories'
        codex_memory.mkdir(parents=True)
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        (codex_memory / 'memory_summary.md').write_text(
            '--yes must not select this source.',
            encoding='utf-8',
        )

        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'setup', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)
        out = capsys.readouterr().out

        records = MemoryStore(SimpleNamespace(
            repo_root=tmp_path,
            memory_root=fake_home / '.daecore' / 'memory',
        )).list_records(include_inactive=True)
        assert rc == 4
        assert records == []
        assert '--yes does not select among detected sources' in out
        assert '--confirm-detected' in out
    def test_default_install_setup_wires_claude_on_fresh_project(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        codex_home = fake_home / '.codex'
        codex_home.mkdir()
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        mem_home = fake_home / '.daecore' / 'memory'
        mem_home.mkdir(parents=True)
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(mem_home))

        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        assert rc == 4
        assert (
            fake_home / '.claude' / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
        ).exists()
        assert (
            fake_home / '.claude' / 'hooks' / 'session' / 'session-start-daecore-daemon.js'
        ).exists()
        user_claude_md = fake_home / '.claude' / 'CLAUDE.md'
        assert user_claude_md.exists()
        assert (
            'Daecore agent-use policy (agent-use.v3)'
            in user_claude_md.read_text(encoding='utf-8')
        )

    def test_run_install_returns_1_when_step_fails(self, tmp_path, monkeypatch):
        from daecore.setup import install
        # Force setup to fail by pointing project-root at a file (not dir),
        # which makes detect_all raise.
        bogus = tmp_path / 'not-a-dir.txt'
        bogus.write_text('', encoding='utf-8')
        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=bogus,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )
        rc = install.run_install(opts)
        assert rc == 1

    def test_run_install_is_idempotent(self, tmp_path, capsys, monkeypatch):
        """Second call on an already-configured workspace returns rc=0 and
        setup reports 'nothing to do' (no file writes)."""
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        codex_home = fake_home / '.codex'
        codex_home.mkdir()
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        # Keep records.jsonl reads hermetic — no flagged-records noise.
        mem_home = fake_home / '.daecore' / 'memory'
        mem_home.mkdir(parents=True)
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(mem_home))
        (tmp_path / 'AGENTS.md').write_text('# Project\n', encoding='utf-8')

        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        # First call — wires the workspace.
        rc1 = install.run_install(opts)
        capsys.readouterr()  # discard first-call output
        assert rc1 == 4
        first_state = {
            path.relative_to(tmp_path): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in tmp_path.rglob('*')
            if path.is_file()
        }

        # Second call — workspace already configured; setup should be a no-op.
        rc2 = install.run_install(opts)
        out2 = capsys.readouterr().out
        assert rc2 == 4
        second_state = {
            path.relative_to(tmp_path): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in tmp_path.rglob('*')
            if path.is_file()
        }
        assert second_state == first_state
        assert 'nothing to do' in out2

    def test_partial_install_recovery_scrubs_orphan_block(
        self, tmp_path, capsys, monkeypatch,
    ):
        """Seeding an orphan _daecore_owned block (hook file absent) and
        running run_install triggers the pre-step drift-audit, which scrubs
        the block from settings.json and logs the action. The requested skips
        make the otherwise-successful run partial (rc=4).

        Drift-audit only scrubs; it does NOT re-create missing hook files.
        """
        import json
        from pathlib import Path

        from daecore.setup import install

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))
        # Keep records scan hermetic.
        mem_home = fake_home / '.daecore' / 'memory'
        mem_home.mkdir(parents=True)
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(mem_home))

        project = tmp_path / 'project'
        project.mkdir()

        # Seed settings.json with an orphan daecore-owned block.
        # The hook file it references does NOT exist on disk.
        claude_dir = project / '.claude'
        claude_dir.mkdir()
        (claude_dir / 'settings.json').write_text(json.dumps({
            'hooks': {'Stop': [{
                '_daecore_owned': 'claude.hooks.stop-write-nudge@1',
                'hooks': [{
                    'command': (
                        'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/stop'
                        '/stop-daecore-write-nudge.js"'
                    ),
                    'type': 'command',
                }],
                'matcher': '*',
            }]},
        }), encoding='utf-8')
        # Confirm: hook file does NOT exist.
        assert not (claude_dir / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').exists()

        # Skip all five named steps — only drift-audit (which is unconditional
        # and runs before the step loop) will do any work.
        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'setup', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=project,
            config_path=None,
            host=('detected',),
            scope=None,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)
        assert rc == 4

        # Drift-audit must have scrubbed the orphan block from settings.json.
        settings_after = json.loads(
            (claude_dir / 'settings.json').read_text(encoding='utf-8')
        )
        assert settings_after['hooks']['Stop'] == []

        # Drift-audit logs the action to ~/.daecore/install_audit.jsonl.
        audit_log = fake_home / '.daecore' / 'install_audit.jsonl'
        assert audit_log.is_file(), 'audit log must be written when orphans are scrubbed'
        entries = [
            json.loads(line)
            for line in audit_log.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        assert len(entries) >= 1
        assert entries[-1]['scrubbed_settings_blocks'], (
            'audit entry must list the scrubbed block name(s)'
        )
        assert entries[-1]['errors'] == []

        # Drift-audit does NOT re-create the hook file — scrub-only semantics.
        assert not (claude_dir / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').exists()

    def test_run_init_keeps_valid_daecore_toml_as_override(self, tmp_path, capsys):
        """A valid daecore.toml is kept as the power-user override; never rewritten."""
        from daecore.setup import install

        workspace = tmp_path / 'ws_valid_toml'
        workspace.mkdir()
        original = '[sources]\n[sources.foo]\npath = "x"\n'
        (workspace / 'daecore.toml').write_text(original, encoding='utf-8')
        opts = install.InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=workspace,
            config_path=None,
            host=('detected',),
            scope=None,
        )
        rc = install._run_init(opts)
        out = capsys.readouterr().out
        assert rc == 0
        assert 'power-user override' in out
        # The override file is left untouched -- install never rewrites it.
        assert (workspace / 'daecore.toml').read_text(encoding='utf-8') == original

    def test_run_init_no_toml_uses_convention_discovery(self, tmp_path, capsys):
        """No daecore.toml -> nothing written; convention discovery governs."""
        from daecore.setup import install

        workspace = tmp_path / 'ws_no_toml'
        workspace.mkdir()
        (workspace / 'README.md').write_text('# Project\n', encoding='utf-8')
        opts = install.InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=workspace,
            config_path=None,
            host=('detected',),
            scope=None,
        )
        rc = install._run_init(opts)
        out = capsys.readouterr().out
        assert rc == 0
        assert 'convention discovery' in out
        # No daecore.toml is ever written.
        assert not (workspace / 'daecore.toml').exists()

    def test_run_init_backs_up_malformed_toml_without_rewriting(
        self, tmp_path, capsys,
    ):
        """A malformed daecore.toml is backed up (renamed) and NOT regenerated.

        Daecore no longer emits a daecore.toml: the malformed file is moved out
        of the way so it stops shadowing convention discovery, and the operator
        recovers the original from the backup. No replacement file is written.
        """
        from daecore.setup import install

        workspace = tmp_path / 'ws_corrupt_toml'
        workspace.mkdir()
        config_path = workspace / 'daecore.toml'
        config_path.write_text('not valid toml [[[ \n', encoding='utf-8')

        opts = install.InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=workspace,
            config_path=None,
            host=('detected',),
            scope=None,
        )
        rc = install._run_init(opts)
        out = capsys.readouterr().out
        assert rc == 0
        assert 'malformed' in out
        # The malformed file is renamed to a backup; no daecore.toml is rewritten.
        assert not config_path.exists(), 'malformed file must be moved out of the way'
        backups = list(workspace.glob('*.malformed.*'))
        assert len(backups) == 1, f'expected one backup file, found: {backups}'

    def test_run_init_fails_closed_when_approved_backup_cannot_land(
        self, tmp_path, capsys, monkeypatch,
    ):
        """A failed approved backup is a failed init action, not success."""
        from daecore.setup import install

        workspace = tmp_path / 'ws_rename_fail'
        workspace.mkdir()
        config_path = workspace / 'daecore.toml'
        config_path.write_text('not valid toml [[[ \n', encoding='utf-8')

        original_rename = Path.rename

        def patched_rename(self, target):
            if self.name == 'daecore.toml':
                raise OSError('locked')
            return original_rename(self, target)

        monkeypatch.setattr(Path, 'rename', patched_rename)

        opts = install.InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=workspace,
            config_path=None,
            host=('detected',),
            scope=None,
        )
        rc = install._run_init(opts)
        captured = capsys.readouterr()

        assert rc == 1
        assert 'could not apply approved config backup' in captured.err
        # Rename failed -> the malformed file stays put; no backup, no rewrite.
        assert config_path.exists()
        assert not list(workspace.glob('*.malformed.*'))


class InstallReadinessTests:
    """Completion labels are evidence-backed and never overstate skipped work."""

    @staticmethod
    def _opts(tmp_path):
        from daecore.setup import install

        return install.InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
        )

    @staticmethod
    def _results(*, skipped: bool = False):
        from daecore.setup import install

        return [
            install.StepResult(
                name=name,
                status='skipped' if skipped and name == 'warm' else 'ok',
                note='--skip flag' if skipped and name == 'warm' else '',
            )
            for name in install.STEP_NAMES
        ]

    def test_skipped_install_is_partial_without_starting_daemon(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            '_ensure_install_daemon',
            lambda: pytest.fail('partial install must not claim or probe live readiness'),
        )

        readiness = install._verify_install_readiness(
            self._opts(tmp_path),
            self._results(skipped=True),
        )

        assert readiness.status == 'partial'
        assert readiness.exit_code == 4
        assert readiness.verified is False
        assert readiness.retry_command is not None

    @pytest.mark.parametrize(
        ('health_text', 'expected'),
        [
            (
                'daecore health\n  chunk_count:   7\n  index_status:  ready\n'
                '  memory_path:   C:/tmp/memory\n  memories:      0 records (0 active)',
                'ready',
            ),
            (
                'index missing at C:/tmp/index.db\ncall refresh_archive() to build it\n'
                '  memory_path:   C:/tmp/memory\n  memories:      0 records (0 active)',
                'memory-ready',
            ),
        ],
    )
    def test_full_install_classifies_live_mcp_health(
        self, tmp_path, monkeypatch, health_text, expected,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            '_ensure_install_daemon',
            lambda: ('http://127.0.0.1:7424/mcp', None),
        )
        monkeypatch.setattr(
            install,
            '_probe_mcp_readiness',
            lambda _url: install.McpReadinessProbe(
                initialized=True,
                tool_names=tuple(sorted(_public_mcp_tool_names())),
                health_ok=True,
                health_text=health_text,
                memory_ok=True,
            ),
        )

        readiness = install._verify_install_readiness(
            self._opts(tmp_path),
            self._results(),
        )

        assert readiness.status == expected
        assert readiness.exit_code == 0
        assert readiness.verified is True

    def test_completed_uninstall_token_is_scoped_to_readiness_daemon(
        self,
        tmp_path,
        monkeypatch,
    ):
        from daecore.setup import install

        observed: list[str | None] = []

        def ensure(*, install_transaction_id=None):
            observed.append(install_transaction_id)
            return 'http://127.0.0.1:7424/mcp', None

        monkeypatch.setattr(install, '_ensure_install_daemon', ensure)
        monkeypatch.setattr(
            install,
            '_probe_mcp_readiness',
            lambda _url: install.McpReadinessProbe(
                initialized=True,
                tool_names=tuple(sorted(_public_mcp_tool_names())),
                health_ok=True,
                health_text=(
                    'index missing\n  chunk_count: 0\n'
                    '  memory_path: C:/tmp/memory\n'
                    '  memories: 0 records (0 active)'
                ),
                memory_ok=True,
            ),
        )

        readiness = install._verify_install_readiness(
            self._opts(tmp_path),
            self._results(),
            install_transaction_id='approved-transaction',
        )

        assert readiness.status == 'memory-ready'
        assert observed == ['approved-transaction']

    def test_readiness_waits_for_daemon_owned_cheap_convergence(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        config = object()
        pending = iter([
            (SimpleNamespace(name='classifier', cost='cheap'),),
            (),
        ])
        sleeps: list[float] = []
        monkeypatch.setattr(
            install,
            '_pending_install_reconciliations',
            lambda observed: (
                next(pending)
                if observed is config
                else pytest.fail('readiness inspected a different config')
            ),
        )
        monkeypatch.setattr(install.time, 'sleep', sleeps.append)

        converged, detail = install._wait_for_install_convergence(
            config,
            timeout_sec=1.0,
            poll_sec=0.01,
        )

        assert converged is True
        assert detail == 'stored fingerprints match the installed package'
        assert sleeps == [0.01]

    def test_readiness_never_waits_for_operator_only_expensive_reconcile(
        self, monkeypatch,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            '_pending_install_reconciliations',
            lambda _config: (SimpleNamespace(
                name='embedder', cost='expensive', command=('refresh', '--all'),
            ),),
        )
        monkeypatch.setattr(
            install.time,
            'sleep',
            lambda _seconds: pytest.fail('operator-only drift must fail immediately'),
        )

        converged, detail = install._wait_for_install_convergence(object())

        assert converged is False
        assert 'operator data migration required: embedder' in detail
        assert '`daecore refresh --all`' in detail

    def test_applicable_corpus_without_ready_index_cannot_claim_memory_ready(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            '_ensure_install_daemon',
            lambda: ('http://127.0.0.1:7424/mcp', None),
        )
        monkeypatch.setattr(
            install,
            '_probe_mcp_readiness',
            lambda _url: install.McpReadinessProbe(
                initialized=True,
                tool_names=tuple(sorted(_public_mcp_tool_names())),
                health_ok=True,
                health_text='index missing\n  chunk_count: 0\n',
                memory_ok=True,
            ),
        )

        readiness = install._verify_install_readiness(
            self._opts(tmp_path),
            self._results(),
            corpus_applicable=True,
        )

        assert readiness.status == 'failed'
        assert readiness.exit_code == 1
        assert readiness.verified is False
        assert 'applicable workspace corpus' in readiness.detail

    def test_mcp_probe_failure_is_failed_and_blocks_success(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            '_ensure_install_daemon',
            lambda: ('http://127.0.0.1:7424/mcp', None),
        )
        monkeypatch.setattr(
            install,
            '_probe_mcp_readiness',
            lambda _url: install.McpReadinessProbe(error='initialize timed out'),
        )

        readiness = install._verify_install_readiness(
            self._opts(tmp_path),
            self._results(),
        )

        assert readiness.status == 'failed'
        assert readiness.exit_code == 1
        assert readiness.verified is False
        assert readiness.retry_command is not None
        assert readiness.retry_command.startswith(
            'daecore install --host detected --yes'
        )

        install._print_summary(self._opts(tmp_path), self._results(), readiness)
        assert f'fix: {readiness.retry_command}' in capsys.readouterr().out

    def test_plan_file_retry_does_not_emit_mutually_exclusive_hosts(self, tmp_path):
        import shlex

        from daecore.setup import install

        plan_file = tmp_path / 'setup.yaml'
        opts = replace(
            self._opts(tmp_path),
            host=('codex', 'claude'),
            plan_file=plan_file,
        )

        retry = install._install_retry_command(opts)

        assert '--plan' in retry
        assert '--host' not in retry
        parsed = install.build_parser().parse_args(
            shlex.split(retry.replace('\\', '/'))[2:],
        )
        assert parsed.plan == Path(plan_file.as_posix())

    @pytest.mark.parametrize(
        'probe',
        [
            lambda install: install.McpReadinessProbe(
                initialized=True,
                tool_names=('health',),
                missing_tools=('brief',),
                health_ok=True,
                memory_ok=True,
                error='MCP tools/list is missing required tools: brief',
            ),
            lambda install: install.McpReadinessProbe(
                initialized=True,
                tool_names=tuple(sorted(_public_mcp_tool_names())),
                health_ok=True,
                memory_ok=False,
                error='health did not prove a usable memory plane',
            ),
            lambda install: install.McpReadinessProbe(
                initialized=True,
                tool_names=tuple(sorted((*_public_mcp_tool_names(), 'foreign_tool'))),
                unexpected_tools=('foreign_tool',),
                health_ok=True,
                memory_ok=True,
                error='MCP tools/list contains unexpected tools: foreign_tool',
            ),
        ],
    )
    def test_inventory_or_memory_proof_failure_blocks_ready(
        self, tmp_path, monkeypatch, probe,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            '_ensure_install_daemon',
            lambda: ('http://127.0.0.1:7424/mcp', None),
        )
        monkeypatch.setattr(install, '_probe_mcp_readiness', lambda _url: probe(install))

        readiness = install._verify_install_readiness(
            self._opts(tmp_path),
            self._results(),
        )

        assert readiness.status == 'failed'
        assert readiness.exit_code == 1
        assert readiness.verified is False

    def test_mcp_readiness_probe_suppresses_sdk_info_and_restores_loggers(
        self, monkeypatch,
    ):
        import logging

        import anyio

        from daecore.setup import install

        loggers = [
            logging.getLogger('httpx'),
            logging.getLogger('mcp.client.streamable_http'),
        ]
        for logger in loggers:
            monkeypatch.setattr(logger, 'level', logging.INFO)

        sentinel = install.McpReadinessProbe(initialized=True)

        def fake_run(_callable):
            assert all(logger.level == logging.WARNING for logger in loggers)
            return sentinel

        monkeypatch.setattr(anyio, 'run', fake_run)

        assert install._probe_mcp_readiness('http://127.0.0.1:7424/mcp') is sentinel
        assert all(logger.level == logging.INFO for logger in loggers)

    def test_explicit_daemon_off_mode_is_not_silently_overridden(
        self, monkeypatch,
    ):
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_DAEMON_MODE', 'off')

        url, error = install._ensure_install_daemon()

        assert url is None
        assert 'DAECORE_DAEMON_MODE=off' in error

    def test_install_setup_subplan_is_authorized_to_rebuild_host_wiring(
        self, monkeypatch,
    ):
        """The tombstone stays active while install rewires its approved hosts."""
        from daecore.setup import cli, install

        plan = SimpleNamespace(has_actions=True)
        calls: list[tuple[object, bool, bool]] = []
        monkeypatch.setattr(
            cli,
            'apply_setup_plan',
            lambda value, *, connected, allow_completed_uninstall: calls.append(
                (value, connected, allow_completed_uninstall),
            ) or 0,
        )

        assert install._apply_resolved_setup_plan(
            plan,
            allow_completed_uninstall=True,
        ) == 0
        assert calls == [(plan, True, True)]

    def test_repeat_install_replaces_a_stale_installed_daemon(
        self, monkeypatch,
    ):
        """An in-place wheel/pipx refresh must converge the live daemon too."""
        from daecore.scripts import mcp_launcher
        from daecore.setup import install

        calls: list[tuple] = []
        monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
        monkeypatch.setattr(
            mcp_launcher,
            '_resolve_daemon_url',
            lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
        )
        monkeypatch.setattr(
            mcp_launcher,
            '_daemon_alive_and_trusted',
            lambda *_args, **_kwargs: False,
        )
        monkeypatch.setattr(mcp_launcher, '_tcp_alive', lambda *_args: True)
        monkeypatch.setattr(
            mcp_launcher,
            '_recover_untrusted_daemon',
            lambda host, port: calls.append(('replace', host, port)) or True,
        )
        monkeypatch.setattr(
            mcp_launcher,
            '_spawn_and_wait_with_backoff',
            lambda host, port, explicit: calls.append(
                ('spawn', host, port, explicit),
            ) or True,
        )

        url, error = install._ensure_install_daemon()

        assert error is None
        assert url == 'http://127.0.0.1:7424/mcp'
        assert calls == [
            ('replace', '127.0.0.1', 7424),
            ('spawn', '127.0.0.1', 7424, False),
        ]

    def test_repeat_install_never_spawns_over_an_unreplaceable_listener(
        self, monkeypatch,
    ):
        from daecore.scripts import mcp_launcher
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
        monkeypatch.setattr(
            mcp_launcher,
            '_resolve_daemon_url',
            lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
        )
        monkeypatch.setattr(
            mcp_launcher,
            '_daemon_alive_and_trusted',
            lambda *_args, **_kwargs: False,
        )
        monkeypatch.setattr(mcp_launcher, '_tcp_alive', lambda *_args: True)
        monkeypatch.setattr(
            mcp_launcher,
            '_recover_untrusted_daemon',
            lambda *_args: False,
        )
        monkeypatch.setattr(
            mcp_launcher,
            '_spawn_and_wait_with_backoff',
            lambda *_args: pytest.fail('an occupied untrusted port must not be spawned over'),
        )

        url, error = install._ensure_install_daemon()

        assert url is None
        assert 'could not be replaced safely' in error

    def test_orphan_manifest_finalized_only_after_verified_readiness(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        deleted: list[object] = []
        monkeypatch.setattr(
            'daecore.setup.uninstall.delete_orphaned_manifest',
            lambda: deleted.append(object()),
        )

        install._finalize_orphaned_bundle(
            {'record_count': 3},
            install.InstallReadiness('partial', False, 0, 'warm skipped'),
        )
        assert deleted == []

        install._finalize_orphaned_bundle(
            {'record_count': 3},
            install.InstallReadiness('ready', True, 0, 'verified'),
        )
        assert len(deleted) == 1

    def test_orphan_manifest_cleanup_failure_is_reported(self, monkeypatch):
        from daecore.setup import install

        def fail_delete():
            raise OSError('marker is locked')

        monkeypatch.setattr(
            'daecore.setup.uninstall.delete_orphaned_manifest',
            fail_delete,
        )

        outcome = install._finalize_orphaned_bundle(
            {'record_count': 3},
            install.InstallReadiness('ready', True, 0, 'verified'),
        )

        assert outcome is not None
        assert outcome.ok is False
        assert 'marker is locked' in outcome.detail


class HostActivationReceiptTests:
    """Install reports host-session activation separately from system readiness."""

    @staticmethod
    def _setup_plan(*, action, host='codex'):
        from types import SimpleNamespace

        return SimpleNamespace(
            options=SimpleNamespace(
                refresh_templates=False,
                force=False,
            ),
            host_plans=(
                SimpleNamespace(
                    host=host,
                    enabled=True,
                    items=(
                        SimpleNamespace(
                            merge_plan=SimpleNamespace(action=action),
                        ),
                    ),
                ),
            ),
        )

    @staticmethod
    def _setup_result(status='ok'):
        from daecore.setup import install

        return install.StepResult(name='setup', status=status)

    def test_changed_startup_configuration_requires_a_new_host_session(self):
        from daecore.setup import install
        from daecore.setup.merge import MergeAction

        receipts = install._build_host_activation_receipts(
            self._setup_plan(action=MergeAction.MERGE_KEYS),
            [self._setup_result()],
        )

        assert [receipt.as_dict() for receipt in receipts] == [
            {
                'host': 'codex',
                'activation': 'restart_required',
                'evidence_class': 'configuration_changed',
                'next_action': 'start a new Codex CLI session',
            },
        ]

    def test_current_configuration_remains_unknown_without_host_session_proof(self):
        from daecore.setup import install
        from daecore.setup.merge import MergeAction

        receipts = install._build_host_activation_receipts(
            self._setup_plan(action=MergeAction.NOOP),
            [self._setup_result()],
        )

        assert receipts[0].activation == 'unknown'
        assert receipts[0].evidence_class == 'host_session_unobserved'
        assert 'verify Daecore tools' in receipts[0].next_action

    def test_direct_mcp_readiness_is_not_host_session_evidence(self):
        from daecore.setup import install
        from daecore.setup.merge import MergeAction

        receipts = install._build_host_activation_receipts(
            self._setup_plan(action=MergeAction.NOOP),
            [self._setup_result()],
            host_evidence={'codex': install.HostActivationEvidence(
                evidence_class='system_mcp_probe',
                detail='initialize, tools/list, and health succeeded',
            )},
        )

        assert receipts[0].activation == 'unknown'
        assert receipts[0].evidence_class == 'host_session_unobserved'

    def test_host_specific_positive_evidence_can_report_active(self):
        from daecore.setup import install
        from daecore.setup.merge import MergeAction

        receipts = install._build_host_activation_receipts(
            self._setup_plan(action=MergeAction.NOOP, host='claude'),
            [self._setup_result()],
            host_evidence={'claude': install.HostActivationEvidence(
                evidence_class='host_session_probe',
                detail='Claude Code reports the configured Daecore MCP server active',
            )},
        )

        assert receipts[0].activation == 'active'
        assert receipts[0].evidence_class == 'host_session_probe'
        assert receipts[0].next_action == 'none'

    def test_failed_setup_receipt_never_claims_restart_will_finish_install(self):
        from daecore.setup import install
        from daecore.setup.merge import MergeAction

        receipts = install._build_host_activation_receipts(
            self._setup_plan(action=MergeAction.CREATE, host='cursor'),
            [self._setup_result('failed')],
        )

        assert receipts[0].activation == 'unknown'
        assert receipts[0].evidence_class == 'setup_failed'
        assert receipts[0].next_action == 'rerun `daecore install --host cursor`'

    def test_summary_renders_one_truthful_activation_row_per_host(
        self, tmp_path, capsys,
    ):
        from daecore.setup import install

        opts = InstallReadinessTests._opts(tmp_path)
        receipts = (
            install.HostActivationReceipt(
                host='codex',
                activation='restart_required',
                evidence_class='configuration_changed',
                next_action='start a new Codex CLI session',
            ),
            install.HostActivationReceipt(
                host='cursor',
                activation='unknown',
                evidence_class='host_session_unobserved',
                next_action='start a new Cursor session and verify Daecore tools',
            ),
        )

        install._print_summary(
            opts,
            InstallReadinessTests._results(),
            install.InstallReadiness('ready', True, 0, 'verified'),
            host_activations=receipts,
        )

        output = capsys.readouterr().out
        assert 'host activation' in output
        assert 'Codex CLI' in output
        assert 'restart_required' in output
        assert 'Cursor' in output
        assert 'host_session_unobserved' in output

    def test_composed_summary_keeps_host_receipts_and_memory_ready_next_action(
        self, tmp_path, capsys,
    ):
        from daecore import term
        from daecore.setup import install

        opts = InstallReadinessTests._opts(tmp_path)
        receipts = (
            install.HostActivationReceipt(
                host='codex',
                activation='active',
                evidence_class='host_session_probe',
                next_action='none',
            ),
            install.HostActivationReceipt(
                host='cursor',
                activation='unknown',
                evidence_class='host_session_unobserved',
                next_action='start a new Cursor session and verify Daecore tools',
            ),
        )
        readiness = install.InstallReadiness(
            'memory-ready', True, 0, 'memory available; workspace index empty',
        )

        with term.lifecycle('daecore install') as flow:
            install._print_summary(
                opts,
                InstallReadinessTests._results(),
                readiness,
                render_verdict=False,
                host_activations=receipts,
            )
            flow.finish(readiness.status, detail=readiness.detail)

        output = capsys.readouterr().out
        assert 'Codex CLI — active · host_session_probe · none' in output
        assert 'Cursor — unknown · host_session_unobserved' in output
        assert 'add indexable workspace docs, then run `daecore refresh`' in output
        assert output.count('  Memory ready —') == 1


def test_convention_discovery_exception_is_failure_not_empty_corpus(
    tmp_path, monkeypatch,
):
    from daecore.setup import install
    from daecore.workspace import identity as identity_module

    monkeypatch.setattr(
        identity_module,
        'identify_workspace',
        lambda _root: SimpleNamespace(
            workspace_id='ws',
            display_name='workspace',
            root_path=str(tmp_path),
            git_remote=None,
        ),
    )
    monkeypatch.setattr(
        'daecore.admission.cascade.classify_workspace',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('discovery unavailable')),
    )
    opts = InstallReadinessTests._opts(tmp_path)

    intake = install._resolve_workspace_intake_plan(opts)

    assert intake.status == 'error'
    assert 'discovery unavailable' in intake.detail
    assert install._apply_workspace_intake_plan(intake, opts) == 1
    assert install._install_corpus_applicability(
        SimpleNamespace(workspace_intake=intake, options=opts),
    ) is None
    monkeypatch.setattr(
        install,
        '_ensure_install_daemon',
        lambda: pytest.fail('failed intake must block daemon readiness'),
    )
    readiness = install._verify_install_readiness(
        opts,
        [install.StepResult(name='absorb', status='failed', rc=1)],
        corpus_applicable=None,
    )
    assert readiness.status == 'failed'
    assert readiness.exit_code == 1


class InstallPlanApprovalTests:
    """The install mutation boundary consumes one unchanged resolved intent."""

    @staticmethod
    def _opts(tmp_path, *, yes: bool):
        from daecore.setup import install

        return install.InstallOptions(
            skip=frozenset(install.STEP_NAMES),
            yes=yes,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            force_virtualized_fs=True,
        )

    @staticmethod
    def _isolate_resolution(monkeypatch, tmp_path):
        from daecore.setup import install

        finding = SimpleNamespace(kind='dropbox-fs')
        source = SimpleNamespace(path=tmp_path / 'memory.md')
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        monkeypatch.setattr(
            install,
            '_resolve_fs_install_plan',
            lambda _opts: install.FsInstallPlan(finding=finding),
        )
        monkeypatch.setattr(install, '_adopt_orphaned_bundle', lambda: None)
        monkeypatch.setattr(install, '_detect_and_report_memory_store', lambda **_kw: None)
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts: install.NativeMemoryPlan(
                discovered=(source,),
                selected=(source,),
                newly_selected=(source,),
            ),
        )
        monkeypatch.setattr(
            install,
            '_resolve_drift_audit_plan',
            lambda _root: install.DriftAuditPlan(('orphan-hook.js',)),
        )

    def test_decline_applies_no_resolved_mutation(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        self._isolate_resolution(monkeypatch, tmp_path)
        applied: list[str] = []
        monkeypatch.setattr(
            install,
            '_apply_fs_install_plan',
            lambda _plan: applied.append('filesystem'),
        )
        monkeypatch.setattr(
            install,
            '_apply_native_memory_plan',
            lambda _plan, *, project_root: applied.append('native-memory'),
        )
        monkeypatch.setattr(
            install,
            '_apply_drift_audit_plan',
            lambda _root, _plan: applied.append('drift-audit'),
        )

        class Tty:
            def isatty(self):
                return True

        monkeypatch.setattr(sys, 'stdin', Tty())
        monkeypatch.setattr('builtins.input', lambda: 'n')

        rc = install.run_install(self._opts(tmp_path, yes=False))

        assert rc == 1
        assert applied == []

    def test_interactive_yes_and_flag_apply_identical_frozen_plan(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        self._isolate_resolution(monkeypatch, tmp_path)
        applied: list[str] = []
        monkeypatch.setattr(
            install,
            '_apply_fs_install_plan',
            lambda _plan: applied.append('filesystem'),
        )
        monkeypatch.setattr(
            install,
            '_apply_native_memory_plan',
            lambda _plan, *, project_root: applied.append('native-memory'),
        )
        monkeypatch.setattr(
            install,
            '_apply_drift_audit_plan',
            lambda _root, _plan: applied.append('drift-audit'),
        )

        assert install.run_install(self._opts(tmp_path, yes=True)) == 4
        unattended = tuple(applied)
        applied.clear()

        class Tty:
            def isatty(self):
                return True

        monkeypatch.setattr(sys, 'stdin', Tty())
        monkeypatch.setattr('builtins.input', lambda: 'y')
        assert install.run_install(self._opts(tmp_path, yes=False)) == 4

        assert tuple(applied) == unattended == (
            'filesystem',
            'native-memory',
            'drift-audit',
        )

    def test_runtime_config_change_after_approval_precedes_init_and_accelerator(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install

        (tmp_path / 'doc.md').write_text('# indexed\n', encoding='utf-8')
        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n',
            encoding='utf-8',
        )
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_drift_audit_plan',
            lambda _root: install.DriftAuditPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'not-indexable', tmp_path, 'test workspace',
            ),
        )
        applied: list[str] = []

        def approve_then_change_config(_plan):
            (tmp_path / 'daecore.toml').write_text(
                '[[sources]]\nname = "changed"\npath = "."\nglob = "*.md"\n',
                encoding='utf-8',
            )
            return True, 0

        monkeypatch.setattr(
            install,
            '_approve_install_plan',
            approve_then_change_config,
        )
        monkeypatch.setattr(
            install,
            '_apply_init_install_plan',
            lambda _plan: applied.append('init') or 0,
        )
        monkeypatch.setattr(
            install,
            '_apply_accelerator_install_plan',
            lambda *_args: applied.append('accelerator')
            or install.AcceleratorApplyOutcome(True),
        )
        opts = install.InstallOptions(
            skip=frozenset({'setup', 'absorb', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            force_virtualized_fs=True,
        )

        assert install.run_install(opts) == 1
        assert applied == []
        rendered = capsys.readouterr().out
        assert '--yes approval recorded' in rendered
        assert 'approved install plan no longer matches disk' in rendered

    def test_refresh_plan_freezes_exact_source_bytes_before_approval(
        self, tmp_path, monkeypatch,
    ):
        """Install approval covers the bytes refresh may later publish."""
        from daecore.setup import install
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import WorkspaceEntry, register_workspace

        source = tmp_path / 'approved.md'
        source.write_text('# approved content\n', encoding='utf-8')
        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\n'
            'name = "docs"\n'
            'path = "."\n'
            'glob = "*.md"\n'
            '\n[discovery]\n'
            'cascade = false\n',
            encoding='utf-8',
        )
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        identity = identify_workspace(tmp_path)
        register_workspace(WorkspaceEntry(
            workspace_id=identity.workspace_id,
            display_name=identity.display_name,
            root_path=identity.root_path,
            git_remote=identity.git_remote,
            sources_origin='toml',
        ))
        monkeypatch.setattr(
            install,
            '_resolve_fs_install_plan',
            lambda _opts: install.FsInstallPlan(),
        )
        monkeypatch.setattr(install, '_adopt_orphaned_bundle', lambda: None)
        monkeypatch.setattr(install, '_detect_and_report_memory_store', lambda **_kw: None)
        monkeypatch.setattr(
            install,
            '_resolve_accelerator_install_plan',
            lambda _opts: install.AcceleratorInstallPlan(),
        )
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_drift_audit_plan',
            lambda _root: install.DriftAuditPlan(),
        )

        frozen_roots = []

        def inspect_then_decline(plan):
            refresh = plan.refresh
            assert refresh is not None
            frozen_roots.append(refresh.frozen_inputs.root)
            frozen = dict(getattr(refresh, 'workspace_configs', ()))
            assert set(frozen) == {identity.workspace_id}
            store = frozen[identity.workspace_id].discovery_content_snapshot_store
            assert store is not None
            copy = store.snapshot_for(tmp_path, source)
            assert copy is not None
            assert copy.read_text(encoding='utf-8') == '# approved content\n'
            source.write_text('# changed while approval was open\n', encoding='utf-8')
            return False, 1

        monkeypatch.setattr(install, '_approve_install_plan', inspect_then_decline)
        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'setup', 'absorb', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            force_virtualized_fs=True,
        )

        assert install.run_install(opts) == 1
        assert frozen_roots and not frozen_roots[0].exists()

    def test_refresh_apply_rejects_post_approval_source_change_before_build(
        self, tmp_path, monkeypatch, capsys,
    ):
        """Apply preflight and final publication share the same frozen plan."""
        from daecore.setup import install
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import (
            Registry,
            WorkspaceEntry,
        )

        source = tmp_path / 'approved.md'
        source.write_text('# approved content\n', encoding='utf-8')
        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\n'
            'name = "docs"\n'
            'path = "."\n'
            'glob = "*.md"\n'
            '\n[discovery]\n'
            'cascade = false\n',
            encoding='utf-8',
        )
        identity = identify_workspace(tmp_path)
        entry = WorkspaceEntry(
            workspace_id=identity.workspace_id,
            display_name=identity.display_name,
            root_path=identity.root_path,
            git_remote=identity.git_remote,
            sources_origin='toml',
        )
        registry = Registry(workspaces=(entry,))
        frozen = resolve_frozen_refresh_inputs(
            registry,
            (identity.workspace_id,),
            embedder_model='test-embedder',
        )
        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id=identity.workspace_id,
            runtime_config=install.RuntimeConfigPlan(
                config=SimpleNamespace(is_global=False),
            ),
            action='refresh',
            detail='refresh required',
            registry=registry,
            workspace_configs=tuple(frozen.workspace_configs.items()),
            frozen_inputs=frozen,
        )
        monkeypatch.setattr(install, '_validate_runtime_config_plan', lambda _plan: None)
        monkeypatch.setattr(
            'daecore.workspace.identity.identify_workspace',
            lambda _root: identity,
        )
        monkeypatch.setattr(
            'daecore.workspace.registry.load_registry',
            lambda: registry,
        )
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda *_args, **_kwargs: pytest.fail(
                'changed approved inputs must fail before index construction'
            ),
        )
        source.write_text('# changed after approval\n', encoding='utf-8')

        rc = install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
            fresh_runtime=False,
        )

        assert rc == 1
        assert 'refresh inputs changed after install approval' in capsys.readouterr().err
        assert not frozen.root.exists()

    def test_frozen_refresh_bundle_detects_config_and_private_copy_tampering(
        self, tmp_path,
    ):
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import Registry, WorkspaceEntry

        source = tmp_path / 'approved.md'
        source.write_text('# approved content\n', encoding='utf-8')
        config_path = tmp_path / 'daecore.toml'
        config_text = (
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n'
            '\n[discovery]\ncascade = false\n'
        )
        config_path.write_text(config_text, encoding='utf-8')
        identity = identify_workspace(tmp_path)
        registry = Registry(workspaces=(WorkspaceEntry(
            workspace_id=identity.workspace_id,
            display_name=identity.display_name,
            root_path=identity.root_path,
            git_remote=identity.git_remote,
            sources_origin='toml',
        ),))
        frozen = resolve_frozen_refresh_inputs(
            registry,
            (identity.workspace_id,),
            embedder_model='test-embedder',
        )
        try:
            store = frozen.workspace_configs[
                identity.workspace_id
            ].discovery_content_snapshot_store
            private_copy = store.snapshot_for(tmp_path, source)
            assert private_copy is not None
            approved_copy = private_copy.read_bytes()
            private_copy.write_bytes(b'tampered')
            with pytest.raises(ValueError, match='approved source snapshot changed'):
                frozen.validate()

            private_copy.write_bytes(approved_copy)
            config_path.write_text(config_text + '# changed\n', encoding='utf-8')
            with pytest.raises(ValueError, match='workspace config changed'):
                frozen.validate()
        finally:
            frozen.cleanup()

    def test_frozen_refresh_bundle_keeps_absolute_source_paths_across_cwd(
        self, tmp_path, monkeypatch,
    ):
        """A fresh child must not reinterpret approved files relative to its cwd."""
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import Registry, WorkspaceEntry

        workspace = tmp_path / 'workspace'
        workspace.mkdir()
        source = workspace / 'approved.md'
        source.write_text('# approved content\n', encoding='utf-8')
        (workspace / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n'
            '\n[discovery]\ncascade = false\n',
            encoding='utf-8',
        )
        identity = identify_workspace(workspace)
        registry = Registry(workspaces=(WorkspaceEntry(
            workspace_id=identity.workspace_id,
            display_name=identity.display_name,
            root_path=identity.root_path,
            git_remote=identity.git_remote,
            sources_origin='toml',
        ),))
        frozen = resolve_frozen_refresh_inputs(
            registry,
            (identity.workspace_id,),
            embedder_model='test-embedder',
        )
        try:
            elsewhere = tmp_path / 'elsewhere'
            elsewhere.mkdir()
            monkeypatch.chdir(elsewhere)
            config = frozen.workspace_configs[identity.workspace_id]
            store = config.discovery_content_snapshot_store

            assert store.planned_source_paths(workspace, 'docs') == (
                source.resolve(),
            )
            assert source.resolve() in store.source_mapping(workspace)
        finally:
            frozen.cleanup()

    def test_unreadable_memory_detector_refuses_before_plan_or_mutation(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setattr(
            install,
            '_detect_and_report_memory_store',
            lambda **_kwargs: (_ for _ in ()).throw(OSError('store unreadable')),
        )
        monkeypatch.setattr(
            install,
            '_resolve_init_install_plan',
            lambda _opts: pytest.fail('planning must stop at detector failure'),
        )
        monkeypatch.setattr(
            install,
            '_apply_fs_install_plan',
            lambda _plan: pytest.fail('mutation must not start'),
        )

        assert install.run_install(self._opts(tmp_path, yes=True)) == 1
        captured = capsys.readouterr()
        assert 'memory-store detection failed' in captured.err
        assert 'store unreadable' in captured.err

    def test_selected_native_import_failure_is_a_failed_plan_node(
        self, tmp_path, monkeypatch,
    ):
        from daecore.memory import native_import
        from daecore.setup import install

        source = SimpleNamespace(path=tmp_path / 'memory.md')
        monkeypatch.setattr(native_import, 'record_consent', lambda *_a, **_kw: None)
        monkeypatch.setattr(
            native_import,
            'import_native_memory_sources',
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError('store unavailable')),
        )

        outcome = install._apply_native_memory_plan(
            install.NativeMemoryPlan(
                discovered=(source,),
                selected=(source,),
                newly_selected=(source,),
            ),
            project_root=tmp_path,
        )

        assert outcome.ok is False
        assert 'store unavailable' in outcome.detail

    def test_install_native_import_does_not_touch_unchanged_scan_receipts(
        self, tmp_path, monkeypatch,
    ):
        from daecore.memory import native_import
        from daecore.setup import install

        source = SimpleNamespace(path=tmp_path / 'memory.md')
        seen = []
        monkeypatch.setattr(
            native_import,
            'import_native_memory_sources',
            lambda root, sources, **kwargs: seen.append((root, sources, kwargs))
            or SimpleNamespace(
                records_imported=0,
                records_updated=0,
                records_withdrawn=0,
                records_pending_removal=0,
                transient_unavailable_sources=0,
                skipped_unchanged=1,
                skipped_tombstoned=0,
                scanner_flagged=0,
                scanner_unavailable=0,
                errors=[],
            ),
        )

        outcome = install._apply_native_memory_plan(
            install.NativeMemoryPlan(selected=(source,)),
            project_root=tmp_path,
        )

        assert outcome.ok is True
        assert seen == [(tmp_path, [source], {'touch_unchanged': False})]

    def test_native_source_picker_cancellation_aborts_resolution(
        self, tmp_path, monkeypatch,
    ):
        import questionary

        from daecore.setup import install

        source = SimpleNamespace(
            kind='codex',
            files=(tmp_path / 'memory.md',),
            path=tmp_path,
        )
        monkeypatch.setattr(
            questionary,
            'checkbox',
            lambda *_a, **_kw: SimpleNamespace(ask=lambda: None),
        )

        with pytest.raises(KeyboardInterrupt):
            install._prompt_native_memory_sources([source])

    def test_native_source_picker_uses_shared_columnar_checklist(
        self, tmp_path, monkeypatch,
    ):
        import questionary

        from daecore.setup import install

        captured: dict[str, object] = {}
        source = SimpleNamespace(
            kind='codex',
            files=(tmp_path / 'memory.md',),
            path=tmp_path,
        )

        def checkbox(message, **kwargs):
            captured.update(message=message, **kwargs)
            return SimpleNamespace(ask=lambda: [source])

        monkeypatch.setattr(questionary, 'checkbox', checkbox)

        assert install._prompt_native_memory_sources([source]) == [source]
        assert captured['message'] == 'Select native memory sources:'
        assert captured['instruction'] == '↑↓ move  ·  space toggle  ·  enter confirm'
        choice = captured['choices'][0]
        assert isinstance(choice.title, list)
        assert [style for style, _text in choice.title] == [
            'class:choice-name',
            'class:choice-meta',
            'class:choice-detail',
        ]
        rules = dict(captured['style'].style_rules)
        assert 'bg:' not in rules['selected']
        assert 'noreverse' in rules['selected']


class AbsorbStepTests:
    """`daecore install` runs a confirm-gated absorb that registers the current
    workspace as #1 before refresh builds its index."""

    def _opts(self, project, *, yes, config_path=None):
        from daecore.setup import install
        return install.InstallOptions(
            skip=frozenset(),
            yes=yes,
            refresh_templates=False,
            project_root=project,
            config_path=config_path,
            host=('detected',),
            scope=None,
        )

    def _seed_toml(self, root):
        # Seed a genuinely-indexable workspace: a [[sources]] declaration AND a
        # real doc under it, because absorb now gates on RESOLVED files (not the
        # declared source count). exist_ok so callers that pre-create docs/ are fine.
        docs = root / 'docs'
        docs.mkdir(parents=True, exist_ok=True)
        (docs / 'note.md').write_text(
            '# Note\n\nDurable seed content so the [[sources]] resolve to a real '
            'indexable file.\n',
            encoding='utf-8',
        )
        (root / 'daecore.toml').write_text(
            'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
            'recursive = true\nglob = "*.md"\n',
            encoding='utf-8',
        )

    def test_absorb_step_skips_empty_dir_without_daecore_toml(self, tmp_path, capsys, monkeypatch):
        # An empty directory has no daecore.toml and no admitted convention files.
        # The autodetect gate must skip gracefully rather than register an empty
        # workspace or crash.
        from daecore.setup import install
        from daecore.workspace.registry import load_registry

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        project.mkdir()

        rc = install._run_absorb(self._opts(project, yes=True))
        out = capsys.readouterr().out

        assert rc == 0
        assert 'skipping workspace intake' in out
        assert load_registry().workspaces == ()

    def test_absorb_step_autodetects_convention_only_workspace(self, tmp_path, capsys, monkeypatch):
        # Core regression guard: a workspace with docs/*.md but NO daecore.toml
        # must be admitted via convention discovery and registered with
        # sources_origin='autodetect'. Before the fix, _run_absorb skipped these
        # on the "no daecore.toml" early-return, so nothing got indexed.
        from daecore.setup import install
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import load_registry

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws_convention'
        docs = project / 'docs'
        docs.mkdir(parents=True)
        (docs / 'guide.md').write_text(
            '# Guide\n\nEnough prose for the admission cascade to admit this file '
            'as an indexable document.\n',
            encoding='utf-8',
        )
        # Deliberately no daecore.toml — pure convention-only workspace.

        rc = install._run_absorb(self._opts(project, yes=True))
        out = capsys.readouterr().out

        assert rc == 0, f'expected rc=0 but got {rc}; output: {out}'
        assert 'registered workspace' in out
        reg = load_registry()
        assert reg is not None and len(reg.workspaces) == 1
        entry = reg.get(identify_workspace(project).workspace_id)
        assert entry is not None
        assert entry.sources_origin == 'autodetect'

    def test_absorb_step_skips_when_sources_resolve_to_no_files(
        self, tmp_path, capsys, monkeypatch
    ):
        # Parity with cmd_absorb: a daecore.toml declaring [[sources]] over an
        # existing-but-empty dir resolves to zero files -> install must NOT
        # register a dead workspace (which would build a 0-chunk global index).
        from daecore.setup import install
        from daecore.workspace.registry import load_registry

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        (project / 'docs').mkdir(parents=True)  # source dir exists but is EMPTY
        (project / 'daecore.toml').write_text(
            'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
            'recursive = true\nglob = "*.md"\n',
            encoding='utf-8',
        )

        rc = install._run_absorb(self._opts(project, yes=True))
        out = capsys.readouterr().out

        assert rc == 0
        assert 'no indexable files' in out
        assert load_registry().workspaces == ()

    def test_absorb_step_yes_registers_workspace(self, tmp_path, capsys, monkeypatch):
        from daecore import term
        from daecore.setup import install
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import load_registry

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        project.mkdir()
        self._seed_toml(project)

        with term.lifecycle('daecore install') as flow:
            rc = install._run_absorb(self._opts(project, yes=True))
            flow.finish('ready', detail='workspace intake verified')
        out = capsys.readouterr().out

        assert rc == 0
        assert 'workspace intake approved — --yes' in out
        assert 'registered workspace' in out
        reg = load_registry()
        assert reg is not None and len(reg.workspaces) == 1
        assert reg.get(identify_workspace(project).workspace_id) is not None

    def test_absorb_step_non_interactive_without_yes_skips(
        self, tmp_path, capsys, monkeypatch
    ):
        from daecore.setup import install
        from daecore.workspace.registry import load_registry

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        project.mkdir()
        self._seed_toml(project)

        # Non-interactive stdin (not a TTY) + no --yes -> skip with a hint, never
        # hang, never register.
        class _NoTTY:
            def isatty(self):
                return False

        monkeypatch.setattr(sys, 'stdin', _NoTTY())

        rc = install._run_absorb(self._opts(project, yes=False))
        out = capsys.readouterr().out

        assert rc == 0
        assert 'non-interactive terminal' in out
        assert load_registry().workspaces == ()

    def test_absorb_step_is_idempotent_on_already_registered(
        self, tmp_path, capsys, monkeypatch
    ):
        from daecore.setup import install
        from daecore.workspace.registry import load_registry

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        project.mkdir()
        self._seed_toml(project)

        assert install._run_absorb(self._opts(project, yes=True)) == 0
        capsys.readouterr()
        # Second run: already registered -> no re-prompt, no duplicate row.
        rc = install._run_absorb(self._opts(project, yes=True))
        out = capsys.readouterr().out

        assert rc == 0
        assert 'already registered' in out
        reg = load_registry()
        assert reg is not None and len(reg.workspaces) == 1

    def test_refresh_step_skips_gracefully_when_absorb_declined(
        self, tmp_path, capsys, monkeypatch
    ):
        # The coupling: absorb declined -> empty registry -> refresh must skip
        # with rc 0 (not fail the install). The new cmd_refresh gate would reject
        # an empty-registry --all rebuild, so _run_refresh must pre-check and
        # return 0 before delegating.
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        project.mkdir()
        self._seed_toml(project)

        def _boom(_args):
            raise AssertionError('cmd_refresh must not run with an empty registry')

        from daecore.cli.retrieval_commands import refresh as refresh_commands
        monkeypatch.setattr(refresh_commands, 'cmd_refresh', _boom)

        rc = install._run_refresh(self._opts(project, yes=True))
        out = capsys.readouterr().out

        assert rc == 0
        assert 'approved workspace is not registered' in out.lower()

    def test_absorb_then_refresh_chain_registers_and_builds(
        self, tmp_path, capsys, monkeypatch
    ):
        # --yes absorb registers before refresh resolves global build scope.
        from daecore.retrieval import indexer
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        (project / 'docs').mkdir(parents=True)
        self._seed_toml(project)
        (project / 'docs' / 'a.md').write_text(
            '# Alpha\n\nEnough body content for the parser to index a real chunk.\n',
            encoding='utf-8',
        )
        monkeypatch.setattr(
            'daecore.inference.accelerator.accelerator_notice', lambda: None
        )
        calls: list[str] = []
        monkeypatch.setattr(
            indexer,
            'build_global_index',
            lambda _cfg, _reg: calls.append('global')
            or {'chunk_count': 1, 'cached': 0, 'embedded': 1, 'workspaces': 1},
            raising=False,
        )

        opts = self._opts(project, yes=True)
        assert install._run_absorb(opts) == 0
        assert install._run_refresh(opts) == 0
        assert calls == ['global']

    def test_refresh_step_convention_only_passes_config_none(
        self, tmp_path, capsys, monkeypatch
    ):
        # Regression guard for _run_refresh: when no daecore.toml exists the
        # refresh args must carry config=None so that load_config resolves to
        # global/registry mode. Passing str(config_path) on a missing file raises
        # ConfigError, breaking every convention-only install.
        from daecore.retrieval import indexer
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws_refresh_no_toml'
        docs = project / 'docs'
        docs.mkdir(parents=True)
        (docs / 'note.md').write_text(
            '# Note\n\nSeed content for the convention-only refresh path.\n',
            encoding='utf-8',
        )
        monkeypatch.setattr(
            'daecore.inference.accelerator.accelerator_notice', lambda: None
        )

        captured_args: list = []

        def _capture_refresh(args):
            captured_args.append(args)
            return {'chunk_count': 1, 'cached': 0, 'embedded': 1, 'workspaces': 1}

        monkeypatch.setattr(
            indexer,
            'build_global_index',
            lambda _cfg, _reg: _capture_refresh(
                type('A', (), {'config': _cfg, 'rebuild_global': True})()
            ) or {'chunk_count': 1, 'cached': 0, 'embedded': 1, 'workspaces': 1},
            raising=False,
        )

        from daecore.cli.retrieval_commands import refresh as refresh_commands

        refresh_namespaces: list = []

        def _stub_refresh(args, **_kwargs):
            refresh_namespaces.append(args)
            return 0

        monkeypatch.setattr(refresh_commands, 'cmd_refresh', _stub_refresh)

        opts = self._opts(project, yes=True)
        assert install._run_absorb(opts) == 0
        assert install._run_refresh(opts) == 0

        assert len(refresh_namespaces) == 1, 'cmd_refresh must be called once'
        assert refresh_namespaces[0].config is None, (
            'config must be None for convention-only workspace so load_config '
            'resolves to global/registry mode rather than raising ConfigError'
        )
        assert refresh_namespaces[0].rebuild_global is False
        assert refresh_namespaces[0].workspace_root == project


class AcceleratorPreflightTests:
    """`daecore install` refuses or repairs CPU-only refresh on GPU hosts."""

    def _opts(self, project: Path, *, yes: bool) -> object:
        from daecore.setup import install

        return install.InstallOptions(
            skip=frozenset(),
            yes=yes,
            refresh_templates=False,
            project_root=project,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=False,
        )

    def _patch_cpu_only_gpu(self, monkeypatch) -> object:
        from daecore.inference import accelerator

        plan = object()
        monkeypatch.setattr(accelerator, 'detect_accelerator_status', lambda: object())
        monkeypatch.setattr(accelerator, 'accelerator_notice', lambda _status: 'cpu-only gpu')
        monkeypatch.setattr(accelerator, 'choose_runtime_install', lambda _status: plan)
        monkeypatch.setattr(
            accelerator,
            'format_runtime_install_hint',
            lambda _plan, *, python_executable=None: 'install gpu runtime',
        )
        return plan

    def test_accelerator_resolution_runs_on_a_clean_project_without_config(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        runtime_plan = self._patch_cpu_only_gpu(monkeypatch)

        resolved = install._resolve_accelerator_install_plan(
            self._opts(tmp_path, yes=True),
        )

        assert not (tmp_path / 'daecore.toml').exists()
        assert resolved.runtime_plan is runtime_plan
        assert resolved.refusal is None

    def test_approved_accelerator_change_keeps_parent_plan_and_marks_cold_steps(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.doctor import remediation
        from daecore.setup import install

        contexts = []
        runtime_plan = object()

        def fake_apply(ctx, plan):
            contexts.append((ctx, plan))
            return remediation.RemediationOutcome(
                status='fixed',
                detail='installed onnxruntime-directml',
            )

        monkeypatch.setattr(remediation, '_apply_gpu_runtime_plan', fake_apply)
        outcome = install._apply_accelerator_install_plan(
            install.AcceleratorInstallPlan(
                runtime_plan=runtime_plan,
                notice='cpu-only gpu',
            ),
            self._opts(tmp_path, yes=True),
        )

        assert outcome.ok is True
        assert outcome.fresh_runtime_required is True
        assert contexts and contexts[0][0].yes is True
        assert contexts[0][1] is runtime_plan
        assert 'fresh interpreter' in capsys.readouterr().out

    def test_no_accelerator_change_keeps_steps_in_process(self, tmp_path):
        from daecore.setup import install

        outcome = install._apply_accelerator_install_plan(
            install.AcceleratorInstallPlan(),
            self._opts(tmp_path, yes=True),
        )

        assert outcome == install.AcceleratorApplyOutcome(True)

    @pytest.mark.parametrize(
        ('name', 'tail'),
        [
            ('warm', ['runtime', 'warm']),
            ('refresh', ['refresh']),
        ],
    )
    def test_cold_step_uses_explicit_fresh_runtime_command(
        self, tmp_path, monkeypatch, name, tail,
    ):
        from daecore.setup import install

        calls = []
        monkeypatch.setattr(
            install.subprocess,
            'run',
            lambda argv, **kwargs: calls.append((argv, kwargs))
            or type('Completed', (), {'returncode': 0})(),
        )

        refresh_inputs = (
            SimpleNamespace(
                manifest_path=tmp_path / 'approved-refresh.json',
                manifest_sha256='approved-refresh-sha256',
            )
            if name == 'refresh'
            else None
        )

        assert install._run_step_in_fresh_runtime(
            name,
            self._opts(tmp_path, yes=True),
            runtime_config=install.RuntimeConfigPlan(
                fingerprint='approved-config-fingerprint',
            ),
            refresh_inputs=refresh_inputs,
        ) == 0
        assert calls[0][0][:3] == [sys.executable, '-m', 'daecore']
        assert calls[0][0][-len(tail):] == tail
        assert calls[0][1]['cwd'] == tmp_path
        assert calls[0][1]['env']['DAECORE_INSTALL_CONFIG_FINGERPRINT'] == (
            'approved-config-fingerprint'
        )
        if name == 'refresh':
            assert calls[0][1]['env']['DAECORE_INSTALL_REFRESH_SNAPSHOT'] == str(
                refresh_inputs.manifest_path
            )
            assert calls[0][1]['env'][
                'DAECORE_INSTALL_REFRESH_SNAPSHOT_SHA256'
            ] == 'approved-refresh-sha256'

    def test_warm_and_doctor_receive_the_exact_frozen_config_object(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.daemon_commands import doctor as doctor_commands
        from daecore.cli.retrieval_commands import warm as warm_commands
        from daecore.setup import install

        for name in (
            'DAECORE_CONFIG',
            'DAECORE_EMBED_MODEL',
            'DAECORE_RERANKER',
        ):
            monkeypatch.delenv(name, raising=False)
        frozen = object()
        plan = install.RuntimeConfigPlan(config=frozen)
        seen = []
        monkeypatch.setattr(
            warm_commands,
            'cmd_warm',
            lambda _args, **kwargs: seen.append(('warm', kwargs)) or 0,
        )
        monkeypatch.setattr(
            doctor_commands,
            'cmd_doctor',
            lambda _args, **kwargs: seen.append(('doctor', kwargs)) or 0,
        )

        assert install._apply_warm_install_plan(plan) == 0
        assert install._apply_doctor_install_plan(
            self._opts(tmp_path, yes=True),
            plan,
        ) == 0

        assert seen == [
            ('warm', {'config_override': frozen, 'connected': True}),
            ('doctor', {'config_override': frozen, 'connected': True}),
        ]

    def test_doctor_recomputes_only_registry_signature_after_intake(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.daemon_commands import doctor as doctor_commands
        from daecore.config import loader
        from daecore.setup import install
        from daecore.workspace import registry as registry_module

        @dataclass(frozen=True)
        class _Config:
            is_global: bool = True
            registry_signature: str = 'before-intake'
            embedder_model: str = 'embedder'

        frozen = _Config()
        registry = object()
        monkeypatch.setattr(registry_module, 'load_registry', lambda: registry)
        monkeypatch.setattr(
            loader,
            '_compute_registry_signature',
            lambda observed, model, reranker: (
                'after-intake'
                if observed is registry and model == 'embedder' and reranker == 'daecore/gte-reranker-modernbert'
                else pytest.fail('unexpected registry-signature inputs')
            ),
        )
        seen = []
        monkeypatch.setattr(
            doctor_commands,
            'cmd_doctor',
            lambda _args, **kwargs: seen.append(kwargs['config_override']) or 0,
        )

        assert install._apply_doctor_install_plan(
            self._opts(tmp_path, yes=True),
            install.RuntimeConfigPlan(config=frozen),
        ) == 0

        assert seen[0].registry_signature == 'after-intake'
        assert frozen.registry_signature == 'before-intake'

    def test_refresh_receives_the_exact_frozen_config_object(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install
        from daecore.workspace import identity as identity_module
        from daecore.workspace import registry as registry_module

        for name in (
            'DAECORE_CONFIG',
            'DAECORE_EMBED_MODEL',
            'DAECORE_RERANKER',
        ):
            monkeypatch.delenv(name, raising=False)
        frozen = object()
        runtime = install.RuntimeConfigPlan(config=frozen)
        workspace_id = 'ws-approved'
        monkeypatch.setattr(
            identity_module,
            'identify_workspace',
            lambda _root: SimpleNamespace(workspace_id=workspace_id),
        )
        monkeypatch.setattr(
            registry_module,
            'load_registry',
            lambda: SimpleNamespace(get=lambda _workspace_id: object()),
        )
        seen = []
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda _opts, **kwargs: seen.append(kwargs) or 0,
        )
        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id=workspace_id,
            runtime_config=runtime,
        )

        assert install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
            fresh_runtime=False,
        ) == 0
        assert seen == [{
            'expected_workspace_id': workspace_id,
            'config_override': frozen,
            'connected': True,
        }]

    def test_already_current_refresh_plan_is_a_true_noop(
        self, tmp_path, capsys, monkeypatch,
    ):
        from daecore.setup import install
        from daecore.workspace import identity as identity_module
        from daecore.workspace import registry as registry_module

        runtime = install.RuntimeConfigPlan(config=object())
        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id='ws-approved',
            runtime_config=runtime,
            action='skip-current',
            detail='serving index already matches sources and config',
        )
        monkeypatch.setattr(
            install,
            '_refresh_install_plan_currentness',
            lambda _plan: (True, 'serving index already matches sources and config'),
        )
        monkeypatch.setattr(
            identity_module,
            'identify_workspace',
            lambda _root: SimpleNamespace(workspace_id='ws-approved'),
        )
        monkeypatch.setattr(
            registry_module,
            'load_registry',
            lambda: SimpleNamespace(get=lambda _workspace_id: object()),
        )
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda *_args, **_kwargs: pytest.fail('current install must not rebuild'),
        )

        assert install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
            fresh_runtime=False,
        ) == 0
        assert 'already current' in capsys.readouterr().out

    def test_current_refresh_plan_fails_closed_if_sources_change_after_approval(
        self, tmp_path, capsys, monkeypatch,
    ):
        from daecore.setup import install
        from daecore.workspace import identity as identity_module
        from daecore.workspace import registry as registry_module

        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id='ws-approved',
            runtime_config=install.RuntimeConfigPlan(config=object()),
            action='skip-current',
            detail='serving index already matches sources and config',
        )
        monkeypatch.setattr(
            install,
            '_refresh_install_plan_currentness',
            lambda _plan: (False, 'one source changed after approval'),
        )
        monkeypatch.setattr(
            identity_module,
            'identify_workspace',
            lambda _root: SimpleNamespace(workspace_id='ws-approved'),
        )
        monkeypatch.setattr(
            registry_module,
            'load_registry',
            lambda: SimpleNamespace(get=lambda _workspace_id: object()),
        )
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda *_args, **_kwargs: pytest.fail('stale approved no-op must not widen'),
        )

        assert install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
            fresh_runtime=False,
        ) == 1
        assert 'changed after install approval' in capsys.readouterr().err

    def test_refresh_currentness_requires_exact_workspace_source_set(
        self, tmp_path, monkeypatch,
    ):
        from daecore import storage
        from daecore.retrieval import indexer, workspace_resolution
        from daecore.setup import install
        from daecore.storage import index_generations
        from daecore.workspace import registry as registry_module

        serving = tmp_path / 'index.generation.db'
        serving.touch()
        current_path = tmp_path / 'docs' / 'current.md'
        current_path.parent.mkdir()
        current_path.write_text('current', encoding='utf-8')
        monkeypatch.setattr(index_generations, 'resolve_index_path', lambda _path: serving)
        monkeypatch.setattr(indexer, '_index_is_stale', lambda _config: False)
        monkeypatch.setattr(indexer, '_indexed_at_threshold', lambda _conn: float('inf'))
        entry = SimpleNamespace(workspace_id='ws-approved')
        monkeypatch.setattr(
            registry_module,
            'load_registry',
            lambda: SimpleNamespace(get=lambda _workspace_id: entry),
        )
        monkeypatch.setattr(
            workspace_resolution,
            '_resolve_workspace_config',
            lambda _entry, **_kwargs: object(),
        )
        monkeypatch.setattr(
            indexer,
            '_current_source_file_map',
            lambda _config: {'docs/current.md': current_path},
        )

        class _Connection:
            def __init__(self, paths):
                self.paths = paths

            def execute(self, _query, params):
                assert params == ('ws-approved',)
                return self

            def fetchall(self):
                return [{'source_path': path} for path in self.paths]

            def close(self):
                return None

        indexed = ['docs/current.md']
        monkeypatch.setattr(
            storage,
            'open_db_readonly',
            lambda _path: _Connection(indexed),
        )
        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id='ws-approved',
            runtime_config=install.RuntimeConfigPlan(
                config=SimpleNamespace(
                    index_path=tmp_path / 'index.db',
                    embedder_model='embedder',
                ),
            ),
        )

        assert install._refresh_install_plan_currentness(plan)[0] is True
        indexed[:] = ['docs/deleted.md']
        current, detail = install._refresh_install_plan_currentness(plan)
        assert current is False
        assert 'added=1, removed=1' in detail

    def test_refresh_currentness_reads_build_pinned_discovery_sources_without_live_admission(
        self, tmp_path, monkeypatch,
    ):
        from daecore import storage
        from daecore.retrieval import indexer, workspace_resolution
        from daecore.setup import install
        from daecore.storage import index_generations
        from daecore.workspace import registry as registry_module

        serving = tmp_path / 'index.generation.db'
        serving.touch()
        current_path = tmp_path / 'docs' / 'current.md'
        current_path.parent.mkdir()
        current_path.write_text('current', encoding='utf-8')
        readme_path = tmp_path / 'README.md'
        readme_path.write_text('readme', encoding='utf-8')
        global_config = SimpleNamespace(
            index_path=tmp_path / 'index.db',
            embedder_model='embedder',
        )
        workspace_config = SimpleNamespace(
            discovery=SimpleNamespace(cascade=False),
        )
        entry = SimpleNamespace(workspace_id='ws-approved')
        registry = SimpleNamespace(
            workspaces=(entry,),
            get=lambda workspace_id: entry if workspace_id == 'ws-approved' else None,
        )
        monkeypatch.setattr(index_generations, 'resolve_index_path', lambda _path: serving)
        monkeypatch.setattr(indexer, '_index_is_stale', lambda _config: False)
        monkeypatch.setattr(indexer, '_indexed_at_threshold', lambda _conn: float('inf'))
        monkeypatch.setattr(registry_module, 'load_registry', lambda: registry)
        monkeypatch.setattr(
            workspace_resolution,
            '_resolve_workspace_config',
            lambda resolved_entry, **kwargs: (
                workspace_config
                if resolved_entry is entry
                and kwargs == {
                    'embedder_model': 'embedder',
                    'embed_for_admission': False,
                    'manifest_index_path': serving,
                }
                else pytest.fail(
                    'currentness must read the build-pinned source manifest '
                    'without running live admission'
                )
            ),
        )
        monkeypatch.setattr(
            indexer,
            '_current_source_file_map',
            lambda config: (
                {
                    'docs/current.md': current_path,
                    'README.md': readme_path,
                }
                if config is workspace_config
                else pytest.fail('declared-only config drops discovery-cascade sources')
            ),
        )

        class _Connection:
            def execute(self, _query, params):
                assert params == ('ws-approved',)
                return self

            def fetchall(self):
                return [
                    {'source_path': 'docs/current.md'},
                    {'source_path': 'README.md'},
                ]

            def close(self):
                return None

        monkeypatch.setattr(storage, 'open_db_readonly', lambda _path: _Connection())
        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id='ws-approved',
            runtime_config=install.RuntimeConfigPlan(config=global_config),
        )

        assert install._refresh_install_plan_currentness(plan) == (
            True,
            'serving index already matches sources and config',
        )

    def test_refresh_currentness_detects_new_old_mtime_discovery_input_without_embedding(
        self, tmp_path, monkeypatch,
    ):
        from daecore import storage
        from daecore.retrieval import indexer, workspace_resolution
        from daecore.setup import install
        from daecore.storage import index_generations
        from daecore.workspace import registry as registry_module

        serving = tmp_path / 'index.generation.db'
        serving.touch()
        docs = tmp_path / 'docs'
        docs.mkdir()
        current_path = docs / 'current.md'
        current_path.write_text('current', encoding='utf-8')
        new_path = docs / 'new.md'
        new_path.write_text('new knowledge', encoding='utf-8')
        indexed_at = new_path.stat().st_mtime + 100.0
        os.utime(current_path, (indexed_at - 10.0, indexed_at - 10.0))
        os.utime(new_path, (indexed_at - 20.0, indexed_at - 20.0))
        workspace_config = SimpleNamespace(
            repo_root=tmp_path,
            discovery=SimpleNamespace(cascade=True),
        )
        global_config = SimpleNamespace(
            index_path=tmp_path / 'index.db',
            embedder_model='embedder',
        )
        entry = SimpleNamespace(workspace_id='ws-approved')
        monkeypatch.setattr(index_generations, 'resolve_index_path', lambda _path: serving)
        monkeypatch.setattr(indexer, '_index_is_stale', lambda _config: False)
        monkeypatch.setattr(indexer, '_indexed_at_threshold', lambda _conn: indexed_at)
        monkeypatch.setattr(
            registry_module,
            'load_registry',
            lambda: SimpleNamespace(get=lambda _workspace_id: entry),
        )
        monkeypatch.setattr(
            workspace_resolution,
            '_resolve_workspace_config',
            lambda _entry, **kwargs: (
                workspace_config
                if kwargs == {
                    'embedder_model': 'embedder',
                    'embed_for_admission': False,
                    'manifest_index_path': serving,
                }
                else pytest.fail('currentness must not invoke embed-gated admission')
            ),
        )
        monkeypatch.setattr(
            indexer,
            '_current_source_file_map',
            lambda _config: {'docs/current.md': current_path},
        )

        class _Connection:
            def execute(self, _query, params):
                assert params == ('ws-approved',)
                return self

            def fetchall(self):
                return [{'source_path': 'docs/current.md'}]

            def close(self):
                return None

        monkeypatch.setattr(storage, 'open_db_readonly', lambda _path: _Connection())
        monkeypatch.setattr(
            storage,
            'get_meta',
            lambda _conn, _key: json.dumps({
                'schema_version': 2,
                'complete': True,
                'candidates': [{
                    'path': 'docs/current.md',
                    'sha256': hashlib.sha256(current_path.read_bytes()).hexdigest(),
                }],
                'ignore_sha256': None,
            }),
        )
        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id='ws-approved',
            runtime_config=install.RuntimeConfigPlan(config=global_config),
        )

        current, detail = install._refresh_install_plan_currentness(plan)

        assert current is False
        assert detail == (
            'workspace discovery candidate inventory changed (added=1, removed=0)'
        )

    def test_refresh_currentness_detects_rewritten_rejected_candidate_with_same_mtime(
        self, tmp_path,
    ):
        """Path equality and mtimes cannot prove the admission inputs are stable."""
        from daecore.setup import install

        workspace_config = SimpleNamespace(
            repo_root=tmp_path,
            discovery=SimpleNamespace(cascade=True),
        )
        stored = json.dumps({
            'schema_version': 2,
            'complete': True,
            'candidates': [
                {'path': 'events.jsonl', 'sha256': 'machine-dump-hash'},
            ],
            'ignore_sha256': None,
        })

        changed, detail = install._new_discovery_inputs_since_indexed(
            workspace_config,
            stored_inventory=stored,
            inventory_fn=lambda _cfg: {
                'schema_version': 2,
                'complete': True,
                'candidates': [
                    {'path': 'events.jsonl', 'sha256': 'operator-prose-hash'},
                ],
                'ignore_sha256': None,
            },
        )

        assert changed is True
        assert detail == (
            'workspace discovery candidate inventory changed '
            '(added=0, removed=0, content=1)'
        )

    def test_refresh_recomputes_only_registry_signature_after_intake(
        self, tmp_path, monkeypatch,
    ):
        from daecore.config import loader
        from daecore.setup import install
        from daecore.workspace import identity as identity_module
        from daecore.workspace import registry as registry_module

        @dataclass(frozen=True)
        class _Config:
            is_global: bool = True
            registry_signature: str = 'before-intake'
            embedder_model: str = 'embedder'

        frozen = _Config()
        registry = SimpleNamespace(get=lambda _workspace_id: object())
        monkeypatch.setattr(
            identity_module,
            'identify_workspace',
            lambda _root: SimpleNamespace(workspace_id='ws-approved'),
        )
        monkeypatch.setattr(registry_module, 'load_registry', lambda: registry)
        monkeypatch.setattr(
            loader,
            '_compute_registry_signature',
            lambda observed, model, reranker: (
                'after-intake'
                if observed is registry and model == 'embedder' and reranker == 'daecore/gte-reranker-modernbert'
                else pytest.fail('unexpected registry-signature inputs')
            ),
        )
        seen = []
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda _opts, **kwargs: seen.append(kwargs['config_override']) or 0,
        )
        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id='ws-approved',
            runtime_config=install.RuntimeConfigPlan(config=frozen),
        )

        assert install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
            fresh_runtime=False,
        ) == 0
        assert seen[0].registry_signature == 'after-intake'
        assert frozen.registry_signature == 'before-intake'

    def test_whole_plan_decline_precedes_accelerator_mutation(
        self, tmp_path, monkeypatch,
    ):
        """Runtime replacement is an apply node, never an early preflight write."""
        from daecore.doctor import remediation
        from daecore.setup import install

        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n',
            encoding='utf-8',
        )
        self._patch_cpu_only_gpu(monkeypatch)
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_drift_audit_plan',
            lambda _root: install.DriftAuditPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'not-indexable', tmp_path, 'test workspace',
            ),
        )
        applied: list[str] = []
        monkeypatch.setattr(
            remediation,
            '_apply_gpu_runtime_plan',
            lambda _ctx, _plan: applied.append('accelerator')
            or remediation.RemediationOutcome(
                status='fixed',
                detail='installed onnxruntime-directml',
            ),
        )
        monkeypatch.setattr(
            install,
            '_approve_install_plan',
            lambda _plan: (False, 1),
        )

        rc = install.run_install(self._opts(tmp_path, yes=False))

        assert rc == 1
        assert applied == []

    def test_accelerator_apply_follows_whole_plan_approval(
        self, tmp_path, monkeypatch,
    ):
        from daecore.doctor import remediation
        from daecore.setup import install

        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n',
            encoding='utf-8',
        )
        self._patch_cpu_only_gpu(monkeypatch)
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_drift_audit_plan',
            lambda _root: install.DriftAuditPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'not-indexable', tmp_path, 'test workspace',
            ),
        )
        order: list[str] = []
        monkeypatch.setattr(
            install,
            '_approve_install_plan',
            lambda _plan: order.append('approval') or (True, 0),
        )
        monkeypatch.setattr(
            remediation,
            '_apply_gpu_runtime_plan',
            lambda _ctx, _plan: order.append('accelerator')
            or remediation.RemediationOutcome(
                status='fixed',
                detail='installed onnxruntime-directml',
            ),
        )
        monkeypatch.setattr(
            install,
            '_run_step_in_fresh_runtime',
            lambda name, _opts, **_kwargs: order.append(f'cold:{name}') or 0,
        )
        monkeypatch.setattr(
            install,
            '_apply_refresh_install_plan',
            lambda _plan, _opts, *, fresh_runtime: (
                order.append('cold:refresh' if fresh_runtime else 'refresh') or 0
            ),
        )
        for name in ('init', 'setup', 'absorb', 'doctor'):
            monkeypatch.setitem(install._STEP_RUNNERS, name, lambda _opts: 0)
        monkeypatch.setattr(
            install,
            '_apply_workspace_intake_plan',
            lambda _plan, _opts=None: 0,
        )
        monkeypatch.setattr(
            install,
            '_verify_install_readiness',
            lambda _opts, _results, **_kwargs: install.InstallReadiness(
                'ready', True, 0, 'verified',
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_doctor_install_plan',
            lambda _opts, _config: 0,
        )

        rc = install.run_install(self._opts(tmp_path, yes=True))

        assert rc == 0
        assert order[:2] == ['approval', 'accelerator']
        assert order.count('cold:warm') == 1
        assert order.count('cold:refresh') == 1

    def test_runtime_change_colds_only_onnx_steps_without_replanning_install(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        (tmp_path / 'memory').mkdir()
        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n',
            encoding='utf-8',
        )
        fired: list[str] = []
        for name in ('doctor',):
            monkeypatch.setitem(
                install._STEP_RUNNERS,
                name,
                lambda _opts, _n=name: fired.append(_n) or 0,
            )
        monkeypatch.setattr(
            install,
            '_apply_init_install_plan',
            lambda _plan: fired.append('init') or 0,
        )
        for name in ('warm', 'refresh'):
            monkeypatch.setitem(
                install._STEP_RUNNERS,
                name,
                lambda _opts, _n=name: pytest.fail(
                    f'{_n} must run in a fresh process after provider replacement'
                ),
            )
        monkeypatch.setattr(
            install,
            '_resolve_accelerator_install_plan',
            lambda _opts: install.AcceleratorInstallPlan(runtime_plan=object()),
        )
        monkeypatch.setattr(
            install,
            '_apply_accelerator_install_plan',
            lambda _plan, _opts: install.AcceleratorApplyOutcome(
                True, fresh_runtime_required=True,
            ),
        )
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_drift_audit_plan',
            lambda _root: install.DriftAuditPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'not-indexable', tmp_path, 'test workspace',
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_workspace_intake_plan',
            lambda _plan, _opts=None: fired.append('absorb') or 0,
        )
        monkeypatch.setattr(
            install,
            '_run_step_in_fresh_runtime',
            lambda name, _opts, **_kwargs: fired.append(f'cold:{name}') or 0,
        )
        monkeypatch.setattr(
            install,
            '_apply_refresh_install_plan',
            lambda _plan, _opts, *, fresh_runtime: (
                fired.append('cold:refresh' if fresh_runtime else 'refresh') or 0
            ),
        )
        monkeypatch.setattr(
            install,
            '_verify_install_readiness',
            lambda _opts, _results, **_kwargs: install.InstallReadiness(
                'ready', True, 0, 'verified',
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_doctor_install_plan',
            lambda _opts, _config: fired.append('doctor') or 0,
        )

        rc = install.run_install(self._opts(tmp_path, yes=True))

        assert rc == 0
        assert fired == ['init', 'cold:warm', 'absorb', 'cold:refresh', 'doctor']

    def test_runtime_change_colds_refresh_but_partial_skip_blocks_doctor(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        (tmp_path / 'memory').mkdir()
        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n',
            encoding='utf-8',
        )
        fired: list[str] = []
        for name in ('doctor',):
            monkeypatch.setitem(
                install._STEP_RUNNERS,
                name,
                lambda _opts, _n=name: fired.append(_n) or 0,
            )
        monkeypatch.setattr(
            install,
            '_apply_init_install_plan',
            lambda _plan: fired.append('init') or 0,
        )
        monkeypatch.setitem(
            install._STEP_RUNNERS,
            'refresh',
            lambda _opts: pytest.fail('refresh must not run after preflight exit'),
        )
        monkeypatch.setattr(
            install,
            '_resolve_accelerator_install_plan',
            lambda _opts: install.AcceleratorInstallPlan(runtime_plan=object()),
        )
        monkeypatch.setattr(
            install,
            '_apply_accelerator_install_plan',
            lambda _plan, _opts: install.AcceleratorApplyOutcome(
                True, fresh_runtime_required=True,
            ),
        )
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_drift_audit_plan',
            lambda _root: install.DriftAuditPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'not-indexable', tmp_path, 'test workspace',
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_workspace_intake_plan',
            lambda _plan, _opts=None: fired.append('absorb') or 0,
        )
        monkeypatch.setattr(
            install,
            '_run_step_in_fresh_runtime',
            lambda name, _opts, **_kwargs: fired.append(f'cold:{name}') or 0,
        )
        monkeypatch.setattr(
            install,
            '_apply_refresh_install_plan',
            lambda _plan, _opts, *, fresh_runtime: (
                fired.append('cold:refresh' if fresh_runtime else 'refresh') or 0
            ),
        )
        monkeypatch.setattr(
            install,
            '_verify_install_readiness',
            lambda _opts, _results, **_kwargs: install.InstallReadiness(
                'partial', False, 4, 'requested skips: warm',
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_doctor_install_plan',
            lambda _opts, _config: fired.append('doctor') or 0,
        )

        opts = install.InstallOptions(
            skip=frozenset({'warm'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=False,
        )
        rc = install.run_install(opts)

        assert rc == 4
        assert fired == ['init', 'absorb', 'cold:refresh']


class InstallDependencyGraphTests:
    """Failed prerequisites block dependants without hiding independent work."""

    @staticmethod
    def _run(
        tmp_path,
        monkeypatch,
        *,
        failures=frozenset(),
        readiness_failure: bool = False,
        readiness_success: bool = False,
        drift_advisory: bool = False,
        setup_action=None,
        orphan_manifest=None,
        recovery_result=None,
        completed_uninstall: bool = False,
    ):
        from daecore.setup import install
        from daecore.workspace import identity as identity_module

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        if recovery_result is not None:
            monkeypatch.setattr(
                'daecore.daemon.uninstall_transaction.recover_uninstall_transaction',
                lambda: recovery_result,
            )
        runtime_config = install.RuntimeConfigPlan(config=SimpleNamespace(
            embedder_model='embedder',
            reranker_model='reranker',
            sources=(),
            index_path=tmp_path / 'index.db',
        ))
        setup_item = (
            SimpleNamespace(
                target_path=tmp_path / 'host-config',
                merge_plan=SimpleNamespace(action=setup_action),
            )
            if setup_action is not None
            else None
        )
        setup_plan = SimpleNamespace(
            selected_hosts=('codex',),
            write_count=1,
            options=SimpleNamespace(refresh_templates=False, force=False),
            host_plans=(SimpleNamespace(
                host='codex',
                enabled=True,
                items=(setup_item,) if setup_item is not None else (),
            ),),
        )
        monkeypatch.setattr(install, '_resolve_fs_install_plan', lambda _opts: install.FsInstallPlan())
        if orphan_manifest is None:
            monkeypatch.setattr(install, '_adopt_orphaned_bundle', lambda: None)
        else:
            monkeypatch.setattr(
                'daecore.setup.uninstall.read_orphaned_manifest',
                lambda: orphan_manifest,
            )
            monkeypatch.setattr(
                'daecore.setup.uninstall.delete_orphaned_manifest',
                lambda: None,
            )
        monkeypatch.setattr(install, '_detect_and_report_memory_store', lambda **_kw: None)
        monkeypatch.setattr(
            install,
            '_resolve_init_install_plan',
            lambda _opts: install.InitInstallPlan(
                path=tmp_path / 'daecore.toml',
                action='acknowledge-absent',
                expected_exists=False,
                expected_hash=None,
            ),
        )
        monkeypatch.setattr(install, '_resolve_runtime_config_plan', lambda *_args: runtime_config)
        monkeypatch.setattr(install, '_resolve_accelerator_install_plan', lambda _opts: install.AcceleratorInstallPlan())
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (setup_plan, None))
        monkeypatch.setattr(install, '_resolve_native_memory_plan', lambda _opts: install.NativeMemoryPlan())
        monkeypatch.setattr(install, '_resolve_drift_audit_plan', lambda _root: install.DriftAuditPlan())
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan('indexable', tmp_path, 'workspace'),
        )
        monkeypatch.setattr(install, '_refresh_install_plan_currentness', lambda _plan: (False, 'refresh required'))
        monkeypatch.setattr(identity_module, 'identify_workspace', lambda _root: SimpleNamespace(workspace_id='ws'))
        captured = {}

        def approve(plan):
            captured['plan'] = plan
            return True, 0

        monkeypatch.setattr(install, '_approve_install_plan', approve)
        monkeypatch.setattr(install, '_validate_init_install_plan', lambda *_args, **_kwargs: None)
        monkeypatch.setattr(install, '_validate_runtime_config_plan', lambda _plan: None)
        monkeypatch.setattr('daecore.setup.cli.validate_setup_plan', lambda _plan: None)
        monkeypatch.setattr(install, '_apply_init_install_plan', lambda _plan: 0)
        monkeypatch.setattr(
            install,
            '_apply_accelerator_install_plan',
            lambda *_args: install.AcceleratorApplyOutcome(True),
        )
        monkeypatch.setattr(install, '_apply_fs_install_plan', lambda _plan: None)
        monkeypatch.setattr(
            install,
            '_apply_native_memory_plan',
            lambda *_args, **_kwargs: install.PlanApplyOutcome(
                'native-memory' not in failures,
                'native import failed' if 'native-memory' in failures else 'none selected',
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_drift_audit_plan',
            lambda *_args: install.PlanApplyOutcome(
                not drift_advisory,
                'drift audit aborted' if drift_advisory else 'no drift',
            ),
        )
        calls: list[str] = []

        def result(name):
            calls.append(name)
            return 1 if name in failures else 0

        monkeypatch.setattr(install, '_apply_warm_install_plan', lambda _plan: result('warm'))
        monkeypatch.setattr(install, '_apply_resolved_setup_plan', lambda *_args, **_kwargs: result('setup'))
        monkeypatch.setattr(install, '_apply_workspace_intake_plan', lambda *_args, **_kwargs: result('absorb'))
        monkeypatch.setattr(install, '_apply_refresh_install_plan', lambda *_args, **_kwargs: result('refresh'))
        monkeypatch.setattr(install, '_apply_doctor_install_plan', lambda *_args, **_kwargs: result('doctor'))
        if readiness_success:
            monkeypatch.setattr(
                install,
                '_verify_install_readiness',
                lambda *_args, **_kwargs: install.InstallReadiness(
                    'ready', True, 0, 'live readiness verified',
                ),
            )
        else:
            monkeypatch.setattr(
                install,
                '_ensure_install_daemon',
                (
                    lambda **_kwargs: (None, 'daemon startup failed')
                    if readiness_failure
                    else pytest.fail(
                        'failed dependency must block readiness startup'
                    )
                ),
            )
        monkeypatch.setattr(
            install,
            '_install_tombstone_for_readiness',
            lambda: ('tx-rebuild', None) if completed_uninstall else (None, None),
        )
        if completed_uninstall:
            monkeypatch.setattr(
                'daecore.daemon.uninstall_transaction.clear_completed_uninstall',
                lambda **_kwargs: True,
            )
        monkeypatch.setattr(
            install,
            '_print_summary',
            lambda _opts, results, readiness, **_kwargs: captured.update(
                results=tuple(results),
                readiness=readiness,
                host_activations=_kwargs.get('host_activations', ()),
            ),
        )
        opts = install.InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('detected',),
            scope=None,
        )

        rc = install.run_install(opts)
        return rc, calls, captured

    def test_recovery_mutation_receipts_survive_the_real_install_rail(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.daemon.uninstall_transaction import (
            RecoveryResult,
            RecoveryStatus,
        )

        recovery = RecoveryResult(
            RecoveryStatus.ROLLED_BACK,
            True,
            'prepared uninstall staging was rolled back before mutation',
            transaction_id='tx-prior',
            applied=True,
        )
        rc, _calls, _captured = self._run(
            tmp_path,
            monkeypatch,
            readiness_success=True,
            orphan_manifest={
                'record_count': 7,
                'created_at': '2026-07-09T08:00:00+00:00',
            },
            recovery_result=recovery,
            completed_uninstall=True,
        )

        rendered = capsys.readouterr().out
        assert rc == 0
        assert 'prior uninstall recovery applied' in rendered
        assert 'restored memory store' in rendered
        assert '7 records, saved 2026-07-09' in rendered
        assert 'restored memory store finalized' in rendered
        assert 'uninstall recovery fence' in rendered
        assert rendered.count('  Ready —') == 1

    def test_failed_install_verdict_names_work_without_repeating_failed(
        self, tmp_path, monkeypatch, capsys,
    ):
        rc, _calls, _captured = self._run(
            tmp_path,
            monkeypatch,
            failures=frozenset({'warm'}),
        )

        rendered = capsys.readouterr().out
        assert rc == 1
        assert 'Failed — steps requiring attention: warm' in rendered
        assert 'Failed — failed' not in rendered

    @pytest.mark.parametrize('failed_node', ['warm', 'absorb'])
    def test_failed_corpus_dependency_blocks_refresh_and_live_readiness(
        self, tmp_path, monkeypatch, failed_node,
    ):
        rc, calls, captured = self._run(
            tmp_path,
            monkeypatch,
            failures=frozenset({failed_node}),
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 1
        assert 'refresh' not in calls
        assert results['refresh'].status == 'blocked'
        assert failed_node in results['refresh'].note
        assert results['doctor'].status == 'blocked'
        assert captured['readiness'].status == 'failed'
        assert set(captured['plan'].nodes) == set(results)

    def test_failed_setup_blocks_host_readiness_but_not_independent_refresh(
        self, tmp_path, monkeypatch,
    ):
        rc, calls, captured = self._run(
            tmp_path,
            monkeypatch,
            failures=frozenset({'setup'}),
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 1
        assert 'refresh' in calls
        assert results['setup'].status == 'failed'
        assert results['doctor'].status == 'blocked'
        assert captured['readiness'].status == 'failed'

    def test_native_import_failure_blocks_readiness_not_independent_corpus_work(
        self, tmp_path, monkeypatch,
    ):
        rc, calls, captured = self._run(
            tmp_path,
            monkeypatch,
            failures=frozenset({'native-memory'}),
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 1
        assert 'refresh' in calls
        assert results['native-memory'].status == 'failed'
        assert results['doctor'].status == 'blocked'
        assert captured['readiness'].status == 'failed'

    def test_daemon_or_mcp_failure_blocks_doctor_completion(
        self, tmp_path, monkeypatch,
    ):
        rc, calls, captured = self._run(
            tmp_path,
            monkeypatch,
            readiness_failure=True,
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 1
        assert 'refresh' in calls
        assert 'doctor' not in calls
        assert results['doctor'].status == 'blocked'
        assert results['doctor'].note == 'blocked by live readiness: failed'
        assert captured['readiness'].status == 'failed'

    def test_preserved_customized_host_config_is_partial_not_ready(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup.merge import MergeAction

        rc, _calls, captured = self._run(
            tmp_path,
            monkeypatch,
            setup_action=MergeAction.CUSTOMIZED,
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 4
        assert results['setup'].status == 'skipped'
        assert '--refresh-templates' in results['setup'].note
        assert results['doctor'].status == 'blocked'
        assert captured['readiness'].status == 'partial'
        assert captured['host_activations'][0].evidence_class == (
            'customized_content_preserved'
        )
        assert '--refresh-templates' in captured['host_activations'][0].next_action

    def test_success_records_every_selected_node_and_honest_advisory(
        self, tmp_path, monkeypatch,
    ):
        rc, calls, captured = self._run(
            tmp_path,
            monkeypatch,
            readiness_success=True,
            drift_advisory=True,
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 0
        assert set(captured['plan'].nodes) == set(results)
        assert results['drift-audit'].status == 'advisory'
        assert results['drift-audit'].note == 'drift audit aborted'
        assert results['daemon+mcp'].status == 'ok'
        assert results['doctor'].status == 'ok'
        assert calls[-1] == 'doctor'


class FsVirtualizationInstallTests:
    """`daecore install` refuses virtualized Daecore homes unless forced."""

    def _opts(self, project: Path, *, force: bool = False) -> object:
        from daecore.setup import install

        return install.InstallOptions(
            skip=frozenset(install.STEP_NAMES),
            yes=True,
            refresh_templates=False,
            project_root=project,
            config_path=None,
            host=('detected',),
            scope=None,
            allow_editable_runtime=False,
            force_virtualized_fs=force,
        )

    def test_install_refuses_virtualized_home_before_side_effects(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install
        from daecore.storage.fs_safety import FsSafetyVerdict

        virtualized_home = tmp_path / 'OneDrive' / '.daecore'
        verdict = FsSafetyVerdict(
            'unsafe',
            'name-advisory',
            'OneDrive-backed path',
            virtualized_home,
            True,
        )
        monkeypatch.setattr(install, 'probe_path_safety', lambda _path: verdict)
        monkeypatch.setattr(
            install,
            '_detect_and_report_memory_store',
            lambda **_kw: pytest.fail('memory-store detection must not run after hard refuse'),
        )
        monkeypatch.setattr(
            install,
            '_drift_audit',
            lambda _project_root: pytest.fail('drift audit must not run after hard refuse'),
        )

        rc = install.run_install(self._opts(tmp_path))

        captured = capsys.readouterr()
        assert rc == 1
        assert 'virtualized filesystem' in captured.err
        assert '--force-virtualized-fs' in captured.err
        assert 'Move DAECORE_HOME' in captured.err

    def test_force_virtualized_fs_writes_acknowledgement_and_continues(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install
        from daecore.setup.fs_probe import FsVirtualizationFinding
        from daecore.storage.fs_safety import FsSafetyVerdict

        virtualized_home = tmp_path / 'Dropbox' / '.daecore'
        verdict = FsSafetyVerdict(
            'unsafe',
            'name-advisory',
            'Dropbox-backed path',
            virtualized_home,
            True,
        )
        acknowledgements: list[FsVirtualizationFinding] = []
        monkeypatch.setattr(install, 'probe_path_safety', lambda _path: verdict)
        monkeypatch.setattr(
            install,
            'write_virtualization_ack',
            lambda found: acknowledgements.append(found) or (found.path / 'fs_virtualization_acknowledged.json'),
        )
        monkeypatch.setattr(install, '_detect_and_report_memory_store', lambda **_kw: None)
        monkeypatch.setattr(install, '_drift_audit', lambda _project_root: None)

        rc = install.run_install(self._opts(tmp_path, force=True))

        captured = capsys.readouterr()
        assert rc == 4
        assert len(acknowledgements) == 1
        assert acknowledgements[0].kind == 'dropbox-fs'
        assert acknowledgements[0].path == virtualized_home
        assert 'virtualized filesystem risk acknowledged' in captured.out

    def test_hard_rule_refusal_ignores_force_virtualized_fs(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install
        from daecore.storage.fs_safety import FsSafetyVerdict

        verdict = FsSafetyVerdict(
            'unsafe',
            'drive-remote',
            'injected remote drive',
            tmp_path / '.daecore',
            False,
        )
        monkeypatch.setattr(install, 'probe_path_safety', lambda _path: verdict)
        monkeypatch.setattr(
            install,
            'write_virtualization_ack',
            lambda _finding: pytest.fail('hard rules must never write an acknowledgement'),
        )
        monkeypatch.setattr(
            install,
            '_detect_and_report_memory_store',
            lambda **_kw: pytest.fail('install work must not run after hard refusal'),
        )

        rc = install.run_install(self._opts(tmp_path, force=True))

        captured = capsys.readouterr()
        assert rc == 1
        assert 'drive-remote' in captured.err
        assert 'override does not apply' in captured.err
        assert 'network/cloud-backed' in captured.err

    def test_indeterminate_filesystem_refuses_without_override(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install
        from daecore.storage.fs_safety import FsSafetyVerdict

        verdict = FsSafetyVerdict(
            'indeterminate',
            'resolve-failed',
            'injected probe failure',
            tmp_path / '.daecore',
            False,
        )
        monkeypatch.setattr(install, 'probe_path_safety', lambda _path: verdict)

        rc = install.run_install(self._opts(tmp_path, force=True))

        captured = capsys.readouterr()
        assert rc == 1
        assert 'could not verify' in captured.err
        assert 'resolve-failed' in captured.err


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
        import json

        from daecore.setup.install import _orphan_target_filenames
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
        import json

        from daecore.setup.install import _orphan_target_filenames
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
        import json

        from daecore.setup.install import _orphan_target_filenames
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
        import json

        from daecore.setup.install import _drift_audit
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

        outcome = _drift_audit(project)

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
        assert outcome.ok
        assert 'auto-fixed' in outcome.detail

    def test_drift_audit_noop_when_no_orphans(self, fake_home, tmp_path, capsys):
        from daecore.setup.install import _drift_audit
        project = tmp_path / 'project'
        project.mkdir()

        outcome = _drift_audit(project)

        out = capsys.readouterr().out
        assert 'auto-fixed' not in out
        audit_log = fake_home / '.daecore' / 'install_audit.jsonl'
        # No log file when no orphans (clean install = silent audit).
        assert not audit_log.exists()
        assert outcome.ok
        assert outcome.detail == 'no orphan host wiring found'

    def test_drift_audit_apply_failure_returns_advisory_evidence(
        self, fake_home, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install

        project = tmp_path / 'project'
        project.mkdir()
        monkeypatch.setattr(
            install,
            '_autofix_orphans',
            lambda *_args: (_ for _ in ()).throw(OSError('locked settings')),
        )

        outcome = install._apply_drift_audit_plan(
            project,
            install.DriftAuditPlan(('orphan-hook.js',)),
        )

        assert not outcome.ok
        assert 'OSError: locked settings' in outcome.detail
        assert 'drift-audit aborted' in capsys.readouterr().err


class CheckRecordsTests:
    """--check-records scans the encrypted canonical store for safety markers."""

    @staticmethod
    def _seed_store(tmp_path, monkeypatch, *, flagged=0):
        from types import SimpleNamespace

        from daecore.memory.store import MemoryStore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        home = tmp_path / 'home'
        home.mkdir(exist_ok=True)
        config = SimpleNamespace(
            repo_root=tmp_path / 'repo',
            memory_root=home / 'memory',
        )
        monkeypatch.delenv('DAECORE_MEMORY_HOME', raising=False)
        monkeypatch.setenv('DAECORE_HOME', str(home))
        monkeypatch.setattr('daecore.config.load_config', lambda: config)
        monkeypatch.setattr(
            'daecore.security.sqlcipher_keystore.resolve_key',
            lambda **_kwargs: KeystoreVerdict(
                backend=KeystoreBackend.OS_KEYCHAIN,
                key=b'c' * 32,
            ),
        )
        store = MemoryStore(config)
        try:
            store.remember('one clean record to anchor the store')
            for n in range(flagged):
                store.remember(f'flagged record {n}', scanner_flagged=True)
        finally:
            store.backend.close()

    def test_check_records_zero_flagged_exits_0(self, tmp_path, monkeypatch, capsys):
        """Zero flagged records → exit 0, OK message printed."""
        self._seed_store(tmp_path, monkeypatch)

        from daecore.setup.install import cmd_check_records
        rc = cmd_check_records()
        assert rc == 0
        out = capsys.readouterr().out
        assert '0 flagged' in out

    def test_check_records_nonzero_exits_1(self, tmp_path, monkeypatch, capsys):
        """Flagged records present → exit 1, count surfaced."""
        self._seed_store(tmp_path, monkeypatch, flagged=1)

        from daecore.setup.install import cmd_check_records
        rc = cmd_check_records()
        assert rc == 1
        out = capsys.readouterr().out
        assert '1 flagged' in out


import unittest  # noqa: E402


class SafeCallTests(unittest.TestCase):
    """Strict int-coercion contract for `_safe_call`."""

    def setUp(self):
        from daecore.setup.install import _safe_call
        self._safe_call = _safe_call

    def test_none_returns_zero(self):
        self.assertEqual(self._safe_call(lambda _ns: None, None), 0)

    def test_int_returns_as_is(self):
        self.assertEqual(self._safe_call(lambda _ns: 5, None), 5)

    def test_zero_returns_zero(self):
        self.assertEqual(self._safe_call(lambda _ns: 0, None), 0)

    def test_negative_int_returns_as_is(self):
        self.assertEqual(self._safe_call(lambda _ns: -2, None), -2)

    def test_dict_return_treated_as_failure(self):
        self.assertEqual(self._safe_call(lambda _ns: {'ok': True}, None), 1)

    def test_list_return_treated_as_failure(self):
        self.assertEqual(self._safe_call(lambda _ns: ['a'], None), 1)

    def test_string_return_treated_as_failure(self):
        self.assertEqual(self._safe_call(lambda _ns: 'ok', None), 1)

    def test_bool_true_does_not_silently_pass(self):
        # bool is int subclass; explicit reject prevents True→1 false-pass
        self.assertEqual(self._safe_call(lambda _ns: True, None), 1)

    def test_bool_false_does_not_silently_succeed(self):
        # False would coerce to int(0)=success silently; reject
        self.assertEqual(self._safe_call(lambda _ns: False, None), 1)

    def test_warn_includes_step_name_on_unexpected_type(self):
        # Capture stderr via redirect_stderr; assert function name and type appear
        import contextlib
        import io

        def named_step(_ns):
            return {'bogus': 1}

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self._safe_call(named_step, None)
        err = buf.getvalue()
        self.assertIn('named_step', err)
        self.assertIn('dict', err)

    def test_required_attrs_missing_returns_failure_without_calling_step(self):
        import contextlib
        import io

        calls: list = []

        def named_step(_ns):
            calls.append(_ns)
            return 0

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rc = self._safe_call(
                named_step,
                SimpleNamespace(config=None),
                required_attrs=('config', 'dry_run'),
            )

        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])
        err = buf.getvalue()
        self.assertIn('named_step', err)
        self.assertIn('dry_run', err)

    def test_required_attrs_present_allows_none_values(self):
        ns = SimpleNamespace(config=None, dry_run=False)
        self.assertEqual(
            self._safe_call(
                lambda received: 0 if received is ns else 9,
                ns,
                required_attrs=('config', 'dry_run'),
            ),
            0,
        )

    def test_attribute_error_from_step_is_reported_as_shape_failure(self):
        import contextlib
        import io

        def named_step(ns):
            return ns.missing_attr

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rc = self._safe_call(named_step, SimpleNamespace())

        self.assertEqual(rc, 1)
        err = buf.getvalue()
        self.assertIn('named_step', err)
        self.assertIn('AttributeError', err)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    """Direct handler calls reach guarded host/configuration writers that
    refuse without the registered operation; run under it like dispatch."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.install', initiator=Initiator.CLI):
        yield
