"""Coverage for `daecore install` — the one-shot bootstrap orchestrator."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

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
            host=('all',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )
        rc = install.run_install(opts)
        out = capsys.readouterr().out
        assert rc == 0
        assert 'language: English-focused retrieval by default' in out
        # _print_summary emits one term.step line per step (B′ register):
        # skipped steps carry the glyph + a dim `— --skip flag` reason; the
        # step that ran (setup) renders as quiet plain text, no glyph.
        import re
        for step_name in ('init', 'warm', 'refresh', 'doctor'):
            # '—' on a UTF-8 stream, '--' on the ASCII tier.
            assert re.search(rf'{step_name} (—|--) --skip flag', out), step_name
        assert re.search(r'(^|\n)  setup(\n|$)', out), out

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
            host=('all',),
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
        assert rc == 0
        assert len(records) == 1
        assert records[0].source == 'imported:codex'
        assert records[0].content == 'Persisted Codex profile.'

    def test_ci_yes_without_confirm_detected_skips_native_memory_import(
        self, tmp_path, capsys, monkeypatch,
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
        monkeypatch.setenv('CI', 'true')
        codex_home = fake_home / '.codex'
        codex_memory = codex_home / 'memories'
        codex_memory.mkdir(parents=True)
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        (codex_memory / 'memory_summary.md').write_text('CI should not import this.', encoding='utf-8')

        opts = install.InstallOptions(
            skip=frozenset({'init', 'warm', 'setup', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('all',),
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
        assert rc == 0
        assert records == []
        assert 'CI + --yes detected' in out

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
            host=('all',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        assert rc == 0
        assert (
            fake_home / '.claude' / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
        ).exists()
        assert (
            fake_home / '.claude' / 'hooks' / 'session' / 'session-start-daecore-daemon.js'
        ).exists()
        user_claude_md = fake_home / '.claude' / 'CLAUDE.md'
        assert user_claude_md.exists()
        assert 'Daecore First' in user_claude_md.read_text(encoding='utf-8')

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
            host=('all',),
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
            host=('all',),
            scope=None,
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        # First call — wires the workspace.
        rc1 = install.run_install(opts)
        capsys.readouterr()  # discard first-call output
        assert rc1 == 0

        # Second call — workspace already configured; setup should be a no-op.
        rc2 = install.run_install(opts)
        out2 = capsys.readouterr().out
        assert rc2 == 0
        # _print_summary emits a term.step line for the step that returned 0;
        # `setup` is not skipped so it carries no `--skip flag` detail (B′:
        # a quiet plain-text line, no glyph).
        import re
        assert re.search(r'(^|\n)  setup(\n|$)', out2), out2
        # setup/cli.py emits this line when it detects no pending writes.
        assert 'nothing to do' in out2

    def test_partial_install_recovery_scrubs_orphan_block(
        self, tmp_path, capsys, monkeypatch,
    ):
        """Seeding an orphan _daecore_owned block (hook file absent) and
        running run_install triggers the pre-step drift-audit, which scrubs
        the block from settings.json and logs the action. rc=0.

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
            host=('all',),
            scope=None,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)
        assert rc == 0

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
            host=('all',),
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
            host=('all',),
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
            host=('all',),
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

    def test_run_init_leaves_malformed_in_place_when_rename_fails(
        self, tmp_path, capsys, monkeypatch,
    ):
        """If the malformed-file rename fails, it is left in place (no crash, rc=0).

        The indexer's own bad-toml -> autodetect fallback handles it on refresh.
        """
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
            host=('all',),
            scope=None,
        )
        rc = install._run_init(opts)
        out = capsys.readouterr().out

        assert rc == 0
        assert 'malformed' in out
        # Rename failed -> the malformed file stays put; no backup, no rewrite.
        assert config_path.exists()
        assert not list(workspace.glob('*.malformed.*'))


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
            host=('all',),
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
        from daecore.setup import install
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import load_registry

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        project.mkdir()
        self._seed_toml(project)

        rc = install._run_absorb(self._opts(project, yes=True))
        out = capsys.readouterr().out

        assert rc == 0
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
        # an empty-registry --rebuild-global, so _run_refresh must pre-check and
        # return 0 before delegating.
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        project = tmp_path / 'ws'
        project.mkdir()
        self._seed_toml(project)

        def _boom(_args):
            raise AssertionError('cmd_refresh must not run with an empty registry')

        import daecore.cli as topcli
        monkeypatch.setattr(topcli, 'cmd_refresh', _boom)

        rc = install._run_refresh(self._opts(project, yes=True))
        out = capsys.readouterr().out

        assert rc == 0
        assert 'no workspace registered' in out.lower()

    def test_absorb_then_refresh_chain_registers_and_builds(
        self, tmp_path, capsys, monkeypatch
    ):
        # End-to-end coupling: --yes absorb registers, then refresh routes through
        # the global build (registry non-empty -> is_global True). Stub the actual
        # index build to keep the test fast + hermetic, but exercise the real
        # registry-state hand-off between the two steps.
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

        import daecore.cli as topcli

        refresh_namespaces: list = []

        def _stub_refresh(args):
            refresh_namespaces.append(args)
            return 0

        monkeypatch.setattr(topcli, 'cmd_refresh', _stub_refresh)

        opts = self._opts(project, yes=True)
        assert install._run_absorb(opts) == 0
        assert install._run_refresh(opts) == 0

        assert len(refresh_namespaces) == 1, 'cmd_refresh must be called once'
        assert refresh_namespaces[0].config is None, (
            'config must be None for convention-only workspace so load_config '
            'resolves to global/registry mode rather than raising ConfigError'
        )
        assert refresh_namespaces[0].rebuild_global is True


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
            host=('all',),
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

    def test_preflight_requires_yes_before_cpu_only_refresh(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.doctor import remediation
        from daecore.setup import install

        (tmp_path / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')
        self._patch_cpu_only_gpu(monkeypatch)
        monkeypatch.setattr(
            remediation,
            '_remediate_gpu_runtime',
            lambda _ctx: pytest.fail('must not mutate runtime without --yes'),
        )

        rc = install._run_accelerator_preflight(self._opts(tmp_path, yes=False))

        captured = capsys.readouterr()
        assert rc == 1
        assert 'cpu-only gpu' in captured.out
        assert 'Refusing CPU-only refresh' in captured.err

    def test_preflight_prompts_on_tty_before_cpu_only_refresh(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.doctor import remediation
        from daecore.setup import install

        (tmp_path / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')
        self._patch_cpu_only_gpu(monkeypatch)
        contexts = []

        class FakeStdin:
            def isatty(self):
                return True

        def fake_remediate(ctx):
            contexts.append(ctx)
            return remediation.RemediationOutcome(
                status='fixed',
                detail='installed onnxruntime-directml',
            )

        monkeypatch.setattr(sys, 'stdin', FakeStdin())
        monkeypatch.setattr('builtins.input', lambda _prompt: 'yes')
        monkeypatch.setattr(remediation, '_remediate_gpu_runtime', fake_remediate)
        monkeypatch.setattr(install, '_rerun_install_after_accelerator_fix', lambda _opts: 0)

        rc = install._run_accelerator_preflight(self._opts(tmp_path, yes=False))

        assert rc == 0
        assert contexts and contexts[0].yes is True
        assert 'restarting install before refresh' in capsys.readouterr().out

    def test_preflight_yes_remediates_then_restarts_install(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.doctor import remediation
        from daecore.setup import install

        (tmp_path / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')
        self._patch_cpu_only_gpu(monkeypatch)
        contexts = []

        def fake_remediate(ctx):
            contexts.append(ctx)
            return remediation.RemediationOutcome(
                status='fixed',
                detail='installed onnxruntime-directml',
            )

        monkeypatch.setattr(remediation, '_remediate_gpu_runtime', fake_remediate)
        monkeypatch.setattr(install, '_rerun_install_after_accelerator_fix', lambda _opts: 17)

        rc = install._run_accelerator_preflight(self._opts(tmp_path, yes=True))

        out = capsys.readouterr().out
        assert rc == 17
        assert contexts and contexts[0].yes is True
        assert 'installed onnxruntime-directml' in out
        assert 'restarting install before refresh' in out

    def test_preflight_refuses_loop_when_restart_still_cpu_only(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.doctor import remediation
        from daecore.setup import install

        (tmp_path / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')
        self._patch_cpu_only_gpu(monkeypatch)
        monkeypatch.setenv(install._ACCELERATOR_PREFLIGHT_ENV, '1')
        monkeypatch.setattr(
            remediation,
            '_remediate_gpu_runtime',
            lambda _ctx: pytest.fail('restart sentinel must prevent remediation loop'),
        )

        rc = install._run_accelerator_preflight(self._opts(tmp_path, yes=True))

        assert rc == 1
        assert 'already ran' in capsys.readouterr().err

    def test_run_install_invokes_preflight_before_warm(
        self, tmp_path, monkeypatch,
    ):
        """Preflight precedes the FIRST onnxruntime-loading step (warm):
        once those DLLs are loaded, Windows cannot replace them and the GPU
        runtime switch is impossible from this process."""
        from daecore.setup import install

        # Isolate DAECORE_HOME defensively: the preflight short-circuits at warm
        # (before absorb) here, but pin it anyway so no run can reach real home.
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        (tmp_path / 'memory').mkdir()
        (tmp_path / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')
        fired: list[str] = []
        for name in ('init', 'setup', 'doctor'):
            monkeypatch.setitem(
                install._STEP_RUNNERS,
                name,
                lambda _opts, _n=name: fired.append(_n) or 0,
            )
        for name in ('warm', 'refresh'):
            monkeypatch.setitem(
                install._STEP_RUNNERS,
                name,
                lambda _opts, _n=name: pytest.fail(
                    f'{_n} must not run after preflight exit'
                ),
            )
        monkeypatch.setattr(install, '_run_accelerator_preflight', lambda _opts: 23)

        rc = install.run_install(self._opts(tmp_path, yes=True))

        assert rc == 23
        assert fired == ['init']

    def test_run_install_preflight_falls_back_to_refresh_when_warm_skipped(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        # `absorb` runs BEFORE refresh (where the preflight short-circuits), so a
        # daecore.toml + yes=True would register a workspace. Isolate DAECORE_HOME
        # so that write can never reach the operator's real ~/.daecore.
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        (tmp_path / 'memory').mkdir()
        (tmp_path / 'daecore.toml').write_text('[sources]\n', encoding='utf-8')
        fired: list[str] = []
        for name in ('init', 'setup', 'doctor'):
            monkeypatch.setitem(
                install._STEP_RUNNERS,
                name,
                lambda _opts, _n=name: fired.append(_n) or 0,
            )
        monkeypatch.setitem(
            install._STEP_RUNNERS,
            'refresh',
            lambda _opts: pytest.fail('refresh must not run after preflight exit'),
        )
        monkeypatch.setattr(install, '_run_accelerator_preflight', lambda _opts: 23)

        opts = install.InstallOptions(
            skip=frozenset({'warm'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            config_path=None,
            host=('all',),
            scope=None,
            allow_editable_runtime=False,
        )
        rc = install.run_install(opts)

        assert rc == 23
        assert fired == ['init', 'setup']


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
            host=('all',),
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
        assert rc == 0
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
        from daecore.setup.install import _drift_audit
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

        from daecore.setup.install import cmd_check_records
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
