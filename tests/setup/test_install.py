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


def _registered_at(root, workspace_id='ws-approved', name='workspace'):
    """A one-workspace registry whose only entry lives at ``root``.

    Install resolves the workspace by ROOT, so a stub that answers `get()` is
    no longer enough — the tests hand it the real registry value production
    reads.
    """
    from daecore.workspace.registry import Registry, WorkspaceEntry

    return Registry(workspaces=(WorkspaceEntry(
        workspace_id=workspace_id, display_name=name, root_path=str(root),
        added_at='2026-06-20T00:00:00Z',
    ),))


def _register_root(root, workspace_id=None, *, name=None):
    """Register ``root`` the way intake does and return the entry."""
    from daecore.workspace import identity as ident
    from daecore.workspace import registry as reg

    resolved = ident.normalize_root(root)
    taken = {w.workspace_id for w in reg.load_registry().workspaces}
    entry = reg.WorkspaceEntry(
        workspace_id=workspace_id or ident.mint_workspace_id(taken),
        display_name=name or ident.default_display_name(resolved),
        root_path=str(resolved),
        git_remote=ident.describe_root(resolved).git_remote,
    )
    reg.register_workspace(entry)
    return entry


def _public_mcp_tool_names() -> frozenset[str]:
    """Load the server-owned inventory without making setup import server eagerly."""
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    return PUBLIC_MCP_TOOL_NAMES


def _probe(*, memory='ready', index='ready', chunk_count=0, health_text='health'):
    """A verified MCP probe carrying one typed readiness posture.

    Install decides from these three facts; ``health_text`` is carried only so
    a failure message can quote what the operator saw.
    """
    from daecore.health_readiness import HealthReadiness
    from daecore.setup import install

    return install.McpReadinessProbe(
        initialized=True,
        tool_names=tuple(sorted(_public_mcp_tool_names())),
        health_ok=True,
        health_text=health_text,
        readiness=HealthReadiness(
            memory=memory, index=index, chunk_count=chunk_count,
        ),
    )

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
        for step in ('models', 'setup', 'refresh', 'doctor'):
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
        args = build_parser().parse_args(['--skip', 'models', '--skip', 'refresh'])
        assert set(args.skip) == {'models', 'refresh'}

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

    def test_scope_flag_is_removed(self):
        """Every managed target is user-scoped; a scope selector cannot return."""
        from daecore.setup.install import build_parser
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(['--scope', 'user'])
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
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        (tmp_path / 'AGENTS.md').write_text('# Project\n', encoding='utf-8')

        opts = install.InstallOptions(
            skip=frozenset({'models', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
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
        for step_name in ('models', 'refresh', 'doctor'):
            # '—' on a UTF-8 stream, '--' on the ASCII tier.
            assert re.search(rf'{step_name} (—|--) --skip flag', out), step_name
        assert 'live readiness withheld by requested skip:' in out
        assert 'blocked by prerequisite: doctor' not in out

    def test_embedded_setup_staleness_refuses_before_first_install_mutation(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        codex_home = fake_home / '.codex'
        codex_home.mkdir(parents=True)
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('DAECORE_HOME', str(fake_home / '.daecore'))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        target = codex_home / 'AGENTS.md'
        target.write_text('# Original\n', encoding='utf-8')

        def approve_and_race(_plan):
            target.write_text('# Operator edit after approval\n', encoding='utf-8')
            return True, 0

        monkeypatch.setattr(install, '_approve_install_plan', approve_and_race)
        opts = install.InstallOptions(
            skip=frozenset({'models', 'absorb', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('codex',),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        assert rc == 1
        assert not (fake_home / '.daecore' / 'daecore.toml').exists()
        assert target.read_text(encoding='utf-8') == '# Operator edit after approval\n'

    def test_install_refuses_selected_host_planning_error_before_approval(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        codex_home = fake_home / '.codex'
        codex_home.mkdir(parents=True)
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('DAECORE_HOME', str(fake_home / '.daecore'))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        # A selected host whose own target cannot be decoded: the refusal must
        # come from that host's plan, not from rejecting the host name.
        (codex_home / 'AGENTS.md').write_bytes(b'\xff\xfe')
        monkeypatch.setattr(
            install,
            '_approve_install_plan',
            lambda _plan: pytest.fail('planning failure must precede approval'),
        )
        opts = install.InstallOptions(
            skip=frozenset({'models', 'absorb', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('codex',),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        assert install.run_install(opts) == 1
        # Names the failing host's plan — a rejected host *selector* would
        # refuse with a ValueError before any host plan is resolved.
        assert 'codex planning failed' in capsys.readouterr().err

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
            skip=frozenset({'models', 'setup', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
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
            skip=frozenset({'models', 'setup', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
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
        """Detection-backed setup installs both user-scoped Claude artifacts.

        Every managed target is user-scoped: the continuity rule and the MCP
        registration. Nothing lands in the project tree, and the retired
        `~/.claude` hook/settings wiring must not come back.
        """
        from daecore.agent_use.constitution import constitution_identity
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        (fake_home / '.claude').mkdir()
        codex_home = fake_home / '.codex'
        codex_home.mkdir()
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        mem_home = fake_home / '.daecore' / 'memory'
        mem_home.mkdir(parents=True)
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(mem_home))

        opts = install.InstallOptions(
            skip=frozenset({'models', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        assert rc == 4
        continuity_rule = fake_home / '.claude' / 'rules' / 'daecore-continuity.md'
        assert continuity_rule.exists()
        assert constitution_identity() in continuity_rule.read_text(encoding='utf-8')
        assert (fake_home / '.claude.json').exists()
        # Retired surfaces: no hooks and no settings.json under ~/.claude, and
        # no project-scoped host file anywhere under the workspace root.
        assert not (fake_home / '.claude' / 'hooks').exists()
        assert not (fake_home / '.claude' / 'settings.json').exists()
        assert not (tmp_path / '.claude').exists()
        assert not (tmp_path / 'CLAUDE.md').exists()

    def test_run_install_returns_1_when_step_fails(
        self, tmp_path, capsys, monkeypatch,
    ):
        """A step that fails during apply — not at preflight — exits 1.

        The host's own rules directory is occupied by a file, so planning
        resolves a clean CREATE and only the write fails. That keeps the
        failure inside the step rail, where the verdict must name the step
        rather than report a preflight refusal.
        """
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        (fake_home / '.claude').mkdir(parents=True)
        (fake_home / '.claude' / 'rules').write_text('not a dir\n', encoding='utf-8')
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('CODEX_HOME', str(fake_home / '.codex'))
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('DAECORE_HOME', str(fake_home / '.daecore'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(fake_home / '.daecore' / 'memory'))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')

        opts = install.InstallOptions(
            skip=frozenset({'models', 'absorb', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('claude',),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        captured = capsys.readouterr()
        assert rc == 1
        assert 'steps requiring attention: setup' in captured.out
        # A preflight refusal reports on stderr and never reaches the step
        # rail; reading the wrong stream here would hide that regression.
        assert 'preflight failed' not in captured.err

    def test_run_install_is_idempotent(self, tmp_path, capsys, monkeypatch):
        """Second call on an already-configured workspace returns rc=0 and
        setup reports 'nothing to do' (no file writes)."""
        from daecore.setup import install

        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        codex_home = fake_home / '.codex'
        codex_home.mkdir()
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        # Keep records.jsonl reads hermetic — no external memory records.
        mem_home = fake_home / '.daecore' / 'memory'
        mem_home.mkdir(parents=True)
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(mem_home))
        (tmp_path / 'AGENTS.md').write_text('# Project\n', encoding='utf-8')

        opts = install.InstallOptions(
            skip=frozenset({'models', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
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


    def test_invalid_legacy_workspace_config_is_refused_without_mutation(
        self, tmp_path,
    ):
        """Install never reads, repairs, or moves leftover repository files."""
        from daecore.setup import install

        workspace = tmp_path / 'ws_corrupt_toml'
        workspace.mkdir()
        config_path = workspace / 'daecore.toml'
        original = b'not valid toml [[[ \n'
        config_path.write_bytes(original)
        opts = install.InstallOptions(
            skip=frozenset(),
            yes=True,
            refresh_templates=False,
            project_root=workspace,
            host=('detected',),
        )

        plan = install._resolve_workspace_intake_plan(opts)

        assert plan.status == 'error'
        assert 'repository-local source configuration is no longer read' in plan.detail
        assert config_path.read_bytes() == original
        assert not list(workspace.glob('*.malformed.*'))


    def test_registered_workspace_never_reimports_repository_policy(
        self, tmp_path, monkeypatch,
    ):
        """After intake, repository policy files are inert even for install."""
        from daecore.setup import install
        from tests._authority_fixtures import write_stanzas

        workspace = tmp_path / 'registered'
        workspace.mkdir()
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        identity = _register_root(workspace)
        write_stanzas({identity.workspace_id: ''})
        (workspace / 'daecore.toml').write_text('{ not toml', encoding='utf-8')
        (workspace / '.daecoreignore').write_bytes(b'\xff')

        plan = install._resolve_workspace_intake_plan(
            install.InstallOptions(
                skip=frozenset(),
                yes=True,
                refresh_templates=False,
                project_root=workspace,
                host=('detected',),
            )
        )

        assert plan.status == 'already-registered'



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
            host=('detected',),
        )

    @staticmethod
    def _results(*, skipped: bool = False):
        from daecore.setup import install

        return [
            install.StepResult(
                name=name,
                status='skipped' if skipped and name == 'models' else 'ok',
                note='--skip flag' if skipped and name == 'models' else '',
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
        ('memory', 'index', 'chunk_count', 'expected'),
        [
            ('ready', 'ready', 7, 'ready'),
            ('ready', 'missing', 0, 'memory-ready'),
            ('ready', 'building', 0, 'memory-ready'),
            # A published generation holding nothing is not a populated corpus.
            ('ready', 'ready', 0, 'memory-ready'),
        ],
    )
    def test_full_install_classifies_live_mcp_health(
        self, tmp_path, monkeypatch, memory, index, chunk_count, expected,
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
            lambda _url: _probe(memory=memory, index=index, chunk_count=chunk_count),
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
            lambda _url: _probe(memory='ready', index='missing', chunk_count=0),
        )

        readiness = install._verify_install_readiness(
            self._opts(tmp_path),
            self._results(),
            install_transaction_id='approved-transaction',
        )

        assert readiness.status == 'memory-ready'
        assert observed == ['approved-transaction']

    def test_readiness_accepts_converged_fingerprints_in_one_read(
        self, monkeypatch,
    ):
        from daecore.setup import install

        config = object()
        monkeypatch.setattr(
            install,
            '_pending_install_reconciliations',
            lambda observed: (
                ()
                if observed is config
                else pytest.fail('readiness inspected a different config')
            ),
        )

        converged, detail = install._wait_for_install_convergence(config)

        assert converged is True
        assert detail == 'stored fingerprints match the installed package'

    def test_readiness_never_waits_for_operator_owned_reconcile(
        self, monkeypatch,
    ):
        # Every registered rule is operator-owned, so pending drift fails
        # readiness immediately with the exact owning command — install never
        # turns readiness into an implicit rebuild approval or a poll loop.
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            '_pending_install_reconciliations',
            lambda _config: (SimpleNamespace(
                name='embedder', command=('refresh', '--all'),
            ),),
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
            lambda _url: _probe(memory='ready', index='missing', chunk_count=0),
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
                error='MCP tools/list is missing required tools: brief',
            ),
            lambda _install: _probe(
                memory='unavailable', index='unavailable', chunk_count=0,
            ),
            lambda install: install.McpReadinessProbe(
                initialized=True,
                tool_names=tuple(sorted((*_public_mcp_tool_names(), 'foreign_tool'))),
                unexpected_tools=('foreign_tool',),
                health_ok=True,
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
        from daecore import relay
        from daecore.daemon import process_control as control
        from daecore.setup import install

        calls: list[tuple] = []
        monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
        monkeypatch.setattr(
            control,
            'resolve_endpoint',
            lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
        )
        monkeypatch.setattr(
            control,
            'daemon_trusted',
            lambda *_args, **_kwargs: False,
        )
        monkeypatch.setattr(relay, 'tcp_alive', lambda *_args, **_kwargs: True)
        monkeypatch.setattr(
            control,
            'recover_untrusted_daemon',
            lambda host, port: calls.append(('replace', host, port)) or True,
        )
        monkeypatch.setattr(
            control,
            'spawn_and_wait',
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
        from daecore import relay
        from daecore.daemon import process_control as control
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
        monkeypatch.setattr(
            control,
            'resolve_endpoint',
            lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
        )
        monkeypatch.setattr(
            control,
            'daemon_trusted',
            lambda *_args, **_kwargs: False,
        )
        monkeypatch.setattr(relay, 'tcp_alive', lambda *_args, **_kwargs: True)
        monkeypatch.setattr(
            control,
            'recover_untrusted_daemon',
            lambda *_args: False,
        )
        monkeypatch.setattr(
            control,
            'spawn_and_wait',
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
            install.InstallReadiness('partial', False, 0, 'models skipped'),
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

    monkeypatch.setattr(
        'daecore.admission.cascade.classify_workspace',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('discovery unavailable')),
    )
    opts = InstallReadinessTests._opts(tmp_path)

    intake = install._resolve_workspace_intake_plan(opts)

    assert intake.status == 'error'
    assert 'discovery unavailable' in intake.detail
    assert install._apply_workspace_intake_plan(intake) == 1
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


def _install_docs_stanza(workspace_id: str) -> str:
    """Stanza mirroring the legacy repo toml these tests stage (docs/. *.md)."""
    return (
        f'[workspace."{workspace_id}".discovery]\ncascade = false\n\n'
        f'[[workspace."{workspace_id}".sources]]\n'
        'name = "docs"\npath = "."\nglob = "*.md"\n'
    )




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
            host=('detected',),
            force_virtualized_fs=True,
        )

    @staticmethod
    def _isolate_resolution(monkeypatch, tmp_path):
        from daecore.setup import install

        finding = SimpleNamespace(kind='dropbox-fs')
        source = SimpleNamespace(
            path=tmp_path / 'memory.md',
            consent_key='imported:codex',
            kind='codex',
            workspace_id=None,
            files=(),
            segment_key='',
            readable=True,
            scan_complete=True,
        )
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
            lambda _opts, **_kwargs: install.NativeMemoryPlan(
                discovered=(source,),
                selected=(source,),
                newly_selected=(source,),
            ),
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
            lambda _plan, *, project_root: (
                applied.append('native-memory'),
                install.PlanApplyOutcome(True),
            )[1],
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
            lambda _plan, *, project_root: (
                applied.append('native-memory'),
                install.PlanApplyOutcome(True),
            )[1],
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
        )

    def test_authority_change_after_approval_precedes_accelerator(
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
            lambda _opts, **_kwargs: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'already-registered',
                tmp_path,
                'test workspace',
                indexable=False,
            ),
        )
        applied: list[str] = []

        def approve_then_change_config(_plan):
            authority = tmp_path / 'home' / 'daecore.toml'
            from daecore.config.authority import packaged_authority_template_bytes

            authority.parent.mkdir(parents=True, exist_ok=True)
            authority.write_text(
                packaged_authority_template_bytes().decode('utf-8')
                + '\n[mcp]\nrate_limit_per_min = 17\n',
                encoding='utf-8',
            )
            return True, 0

        monkeypatch.setattr(
            install,
            '_approve_install_plan',
            approve_then_change_config,
        )
        opts = install.InstallOptions(
            skip=frozenset({'setup', 'absorb', 'refresh', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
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
        identity = _register_root(tmp_path)
        from tests._authority_fixtures import write_stanzas
        write_stanzas({identity.workspace_id: _install_docs_stanza(identity.workspace_id)})
        monkeypatch.setattr(
            install,
            '_resolve_fs_install_plan',
            lambda _opts: install.FsInstallPlan(),
        )
        monkeypatch.setattr(install, '_adopt_orphaned_bundle', lambda: None)
        monkeypatch.setattr(install, '_detect_and_report_memory_store', lambda **_kw: None)
        monkeypatch.setattr(
            install,
            '_resolve_acceleration_plan',
            lambda _opts: install.AcceleratorInstallPlan(),
        )
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts, **_kwargs: install.NativeMemoryPlan(),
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
            skip=frozenset({'models', 'setup', 'absorb', 'doctor'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
            force_virtualized_fs=True,
        )

        assert install.run_install(opts) == 1
        assert frozen_roots and not frozen_roots[0].exists()

    def test_refresh_apply_rejects_post_approval_source_change_before_build(
        self, tmp_path, monkeypatch, capsys,
    ):
        """Approved inputs that moved must not reach the index build.

        The build revalidates the same evidence at its own entry, so letting
        this through only trades a message that names install for one that
        does not. Rerunning install repeats the sequence that caused it, so
        the next action offered is the refresh instead.
        """
        from daecore.setup import install
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.registry import (
            Registry,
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
        identity = _register_root(tmp_path)
        registry = Registry(workspaces=(identity,))
        from tests._authority_fixtures import write_stanzas
        write_stanzas({identity.workspace_id: _install_docs_stanza(identity.workspace_id)})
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
        )

        assert rc == 1
        rendered = capsys.readouterr().err
        assert 'workspace sources changed after install approval' in rendered
        assert 'fix: daecore refresh' in rendered
        assert 'rerun install' not in rendered
        assert not frozen.root.exists()

    def test_frozen_refresh_bundle_detects_config_and_private_copy_tampering(
        self, tmp_path,
    ):
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.registry import Registry

        source = tmp_path / 'approved.md'
        source.write_text('# approved content\n', encoding='utf-8')
        config_path = tmp_path / 'daecore.toml'
        config_text = (
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n'
            '\n[discovery]\ncascade = false\n'
        )
        config_path.write_text(config_text, encoding='utf-8')
        identity = _register_root(tmp_path)
        registry = Registry(workspaces=(identity,))
        from tests._authority_fixtures import write_stanzas
        write_stanzas({identity.workspace_id: _install_docs_stanza(identity.workspace_id)})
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
            # Repository-local daecore.toml is inert configuration: tampering
            # it cannot invalidate the approved plan.
            config_path.write_text(config_text + '# changed\n', encoding='utf-8')
            frozen.validate()

            # The workspace's corpus policy lives in the configuration
            # authority; editing ITS stanza is what invalidates approval.
            from daecore.paths import home

            authority = home() / 'daecore.toml'
            authority.write_text(
                authority.read_text(encoding='utf-8').replace(
                    'cascade = false', 'cascade = true',
                ),
                encoding='utf-8',
            )
            with pytest.raises(ValueError, match='workspace config changed'):
                frozen.validate()
        finally:
            frozen.cleanup()

    def test_frozen_refresh_bundle_keeps_absolute_source_paths_across_cwd(
        self, tmp_path, monkeypatch,
    ):
        """A fresh child must not reinterpret approved files relative to its cwd."""
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.registry import Registry

        workspace = tmp_path / 'workspace'
        workspace.mkdir()
        source = workspace / 'approved.md'
        source.write_text('# approved content\n', encoding='utf-8')
        (workspace / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n'
            '\n[discovery]\ncascade = false\n',
            encoding='utf-8',
        )
        identity = _register_root(workspace)
        registry = Registry(workspaces=(identity,))
        from tests._authority_fixtures import write_stanzas
        write_stanzas({identity.workspace_id: _install_docs_stanza(identity.workspace_id)})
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
            '_resolve_runtime_config_plan',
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

        source = SimpleNamespace(
            path=tmp_path / 'memory.md',
            consent_key='imported:codex',
            kind='codex',
            workspace_id=None,
            files=(),
            segment_key='',
            readable=True,
            scan_complete=True,
        )
        monkeypatch.setattr(
            'daecore.sync.consent.grant_install_sources',
            lambda *_a, **_kw: None,
        )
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
                errors=[],
            ),
        )

        outcome = install._apply_native_memory_plan(
            install.NativeMemoryPlan(selected=(source,)),
            project_root=tmp_path,
        )

        assert outcome.ok is True
        assert seen == [(
            tmp_path,
            [source],
            {'touch_unchanged': False, 'complete_source_set': False},
        )]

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


class AcceleratorPreflightTests:
    """`daecore install` establishes the resolved execution profile.

    Resolution is deterministic and plan-time pure; establishing it runs in
    the models step, and a failed accelerated setup finishes the core
    installation on the CPU floor with one exact repair command.
    """

    def _opts(self, project: Path, *, yes: bool) -> object:
        from daecore.setup import install

        return install.InstallOptions(
            skip=frozenset(),
            yes=yes,
            refresh_templates=False,
            project_root=project,
            host=('detected',),
            allow_editable_runtime=False,
        )

    @staticmethod
    def _patch_resolution(monkeypatch, profile_id: str) -> None:
        from daecore.inference import profile as execution_profile

        resolution = execution_profile.Resolution(
            profile=execution_profile.get_profile(profile_id),
            reason='release rule matched for this machine',
        )
        monkeypatch.setattr(
            'daecore.inference.profile.resolve_requested',
            lambda _mode, hardware=None: resolution,
        )

    def test_models_and_doctor_receive_the_exact_frozen_config_object(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli import models_commands
        from daecore.cli.daemon_commands import doctor as doctor_commands
        from daecore.doctor.standard.contracts import DoctorVerdict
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
            models_commands,
            'cmd_models_prepare',
            lambda _args, **kwargs: seen.append(('models', kwargs)) or 0,
        )
        monkeypatch.setattr(
            doctor_commands, 'cmd_doctor',
            lambda args, **kw: seen.append(('doctor', kw, args.project_root)) or 0,
        )
        monkeypatch.setattr(
            'daecore.doctor.deep.run_deep_doctor',
            lambda **kwargs: seen.append(('deep', kwargs)) or SimpleNamespace(
                completed=True,
                evidence_persisted=True,
                verdict=DoctorVerdict.PASS,
            ),
        )

        assert install._apply_models_install_plan(plan) == 0
        assert install._apply_doctor_install_plan(
            self._opts(tmp_path, yes=True),
            plan,
        ) == 0

        assert seen == [
            ('models', {'config_override': frozen, 'connected': True}),
            ('deep', {'config_override': frozen, 'show_progress': False}),
            ('doctor', {'config_override': frozen, 'connected': True}, tmp_path),
        ]

    def test_doctor_recomputes_only_registry_signature_after_intake(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.daemon_commands import doctor as doctor_commands
        from daecore.config import loader
        from daecore.doctor.standard.contracts import DoctorVerdict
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
            lambda observed, model, reranker, **_kwargs: (
                'after-intake'
                if observed is registry and model == 'embedder' and reranker == 'daecore/ettin-150m-memory-reranker-ft-v1'
                else pytest.fail('unexpected registry-signature inputs')
            ),
        )
        seen = []
        monkeypatch.setattr(
            doctor_commands,
            'cmd_doctor',
            lambda _args, **kwargs: seen.append(kwargs['config_override']) or 0,
        )
        monkeypatch.setattr(
            'daecore.doctor.deep.run_deep_doctor',
            lambda **kwargs: seen.append(kwargs['config_override']) or SimpleNamespace(
                completed=True,
                evidence_persisted=True,
                verdict=DoctorVerdict.PASS,
            ),
        )

        assert install._apply_doctor_install_plan(
            self._opts(tmp_path, yes=True),
            install.RuntimeConfigPlan(config=frozen),
        ) == 0

        assert all(item.registry_signature == 'after-intake' for item in seen)
        assert frozen.registry_signature == 'before-intake'

    def test_doctor_refuses_when_deep_evidence_is_incomplete(
        self, tmp_path, monkeypatch, capsys,
    ):
        from daecore.cli.daemon_commands import doctor as doctor_commands
        from daecore.doctor.standard.contracts import DoctorVerdict
        from daecore.setup import install

        monkeypatch.setattr(
            'daecore.doctor.deep.run_deep_doctor',
            lambda **_kwargs: SimpleNamespace(
                completed=False,
                evidence_persisted=False,
                verdict=DoctorVerdict.FAILED,
            ),
        )
        monkeypatch.setattr(
            doctor_commands,
            'cmd_doctor',
            lambda *_args, **_kwargs: pytest.fail(
                'standard Doctor must not report success after incomplete Deep'
            ),
        )

        rc = install._apply_doctor_install_plan(
            self._opts(tmp_path, yes=True),
            install.RuntimeConfigPlan(config=object()),
        )

        assert rc == 1
        assert 'doctor evidence did not complete' in capsys.readouterr().out

    def test_install_gives_deep_doctor_its_exclusive_operation_posture(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.daemon_commands import doctor as doctor_commands
        from daecore.doctor.standard.contracts import DoctorVerdict
        from daecore.operations.context import current_operation_context
        from daecore.operations.contract import Posture
        from daecore.setup import install

        observed = []

        def run_deep(**_kwargs):
            context = current_operation_context()
            assert context is not None
            observed.append(
                (context.descriptor.operation_type, context.effective_posture)
            )
            return SimpleNamespace(
                completed=True,
                evidence_persisted=True,
                verdict=DoctorVerdict.PASS,
            )

        def run_standard(_args, **_kwargs):
            context = current_operation_context()
            assert context is not None
            observed.append(
                (context.descriptor.operation_type, context.effective_posture)
            )
            return 0

        monkeypatch.setattr(
            'daecore.doctor.deep.run_deep_doctor',
            run_deep,
        )
        monkeypatch.setattr(doctor_commands, 'cmd_doctor', run_standard)

        assert install._apply_doctor_install_plan(
            self._opts(tmp_path, yes=True),
            install.RuntimeConfigPlan(config=object()),
        ) == 0
        assert observed == [
            ('daecore.cli.doctor.deep', Posture.RESTRICTED_READ),
            ('daecore.cli.install', Posture.LIVE),
        ]

    def test_refresh_receives_the_exact_frozen_config_object(
        self, tmp_path, monkeypatch,
    ):
        from daecore.setup import install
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
            registry_module, 'load_registry',
            lambda: _registered_at(tmp_path, workspace_id),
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
            registry_module, 'load_registry', lambda: _registered_at(tmp_path),
        )
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda *_args, **_kwargs: pytest.fail('current install must not rebuild'),
        )

        assert install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
        ) == 0
        assert 'already current' in capsys.readouterr().out

    def test_a_plan_without_a_workspace_skips_the_refresh_leg(
        self, tmp_path, capsys, monkeypatch,
    ):
        # Intake yielded no workspace (declined, or nothing indexable):
        # workspace_id is None, never an empty string a guard would then
        # compare as a real identity.
        from daecore.setup import install

        plan = install.RefreshInstallPlan(
            root=tmp_path,
            workspace_id=None,
            runtime_config=install.RuntimeConfigPlan(config=object()),
        )
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda *_args, **_kwargs: pytest.fail(
                'no approved workspace, no rebuild',
            ),
        )

        assert install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
        ) == 0
        assert 'workspace refresh not needed' in capsys.readouterr().out

    def test_run_refresh_skips_when_no_workspace_was_approved(
        self, tmp_path, capsys, monkeypatch,
    ):
        from daecore.setup import install
        from daecore.workspace import registry as registry_module

        monkeypatch.setattr(
            registry_module, 'load_registry',
            lambda: pytest.fail(
                'a refresh with no approved workspace must not consult '
                'the registry',
            ),
        )
        assert install._run_refresh(
            self._opts(tmp_path, yes=True), expected_workspace_id=None,
        ) == 0
        assert 'approved workspace is not registered' in capsys.readouterr().out

    def test_current_refresh_plan_fails_closed_if_sources_change_after_approval(
        self, tmp_path, capsys, monkeypatch,
    ):
        from daecore.setup import install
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
            registry_module, 'load_registry', lambda: _registered_at(tmp_path),
        )
        monkeypatch.setattr(
            install,
            '_run_refresh',
            lambda *_args, **_kwargs: pytest.fail('stale approved no-op must not widen'),
        )

        assert install._apply_refresh_install_plan(
            plan,
            self._opts(tmp_path, yes=True),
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
            lambda _path, **_kwargs: _Connection(indexed),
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

    def test_refresh_currentness_reads_the_served_index_past_a_live_wal(
        self, tmp_path, monkeypatch,
    ):
        """Install runs beside a serving daemon, so the index has a live WAL.

        The proof must read the committed WAL snapshot. With the forensic
        default it raised and the except turned that into "could not be
        proven", so install could never skip a rebuild while a daemon ran, and
        apply re-proves the same thing after approval.
        """
        import sqlite3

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
            def execute(self, _query, params):
                assert params == ('ws-approved',)
                return self

            def fetchall(self):
                return [{'source_path': 'docs/current.md'}]

            def close(self):
                return None

        def _open_refusing_the_forensic_default(_path, *, allow_wal=False):
            if not allow_wal:
                raise sqlite3.OperationalError(
                    'read-only evidence probe refused an index with '
                    'uncheckpointed WAL data'
                )
            return _Connection()

        monkeypatch.setattr(
            storage, 'open_db_readonly', _open_refusing_the_forensic_default,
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

        assert install._refresh_install_plan_currentness(plan) == (
            True,
            'serving index already matches sources and config',
        )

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

        monkeypatch.setattr(
            storage, 'open_db_readonly', lambda _path, **_kwargs: _Connection(),
        )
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

        monkeypatch.setattr(
            storage, 'open_db_readonly', lambda _path, **_kwargs: _Connection(),
        )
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
        from daecore.workspace import registry as registry_module

        @dataclass(frozen=True)
        class _Config:
            is_global: bool = True
            registry_signature: str = 'before-intake'
            embedder_model: str = 'embedder'

        frozen = _Config()
        registry = _registered_at(tmp_path)
        monkeypatch.setattr(registry_module, 'load_registry', lambda: registry)
        monkeypatch.setattr(
            loader,
            '_compute_registry_signature',
            lambda observed, model, reranker, **_kwargs: (
                'after-intake'
                if observed is registry and model == 'embedder' and reranker == 'daecore/ettin-150m-memory-reranker-ft-v1'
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
        ) == 0
        assert seen[0].registry_signature == 'after-intake'
        assert frozen.registry_signature == 'before-intake'

    @staticmethod
    def _activate_plan():
        from daecore.setup import install

        return install.AcceleratorInstallPlan(
            action='activate',
            requested_mode='auto',
            requested_source='auto',
            profile_id='dml.r2',
            mode='dml',
            label='DirectML',
            selection_reason='release rule matched for this machine',
            notice='DirectML profile; an accelerated runtime will be installed',
        )

    def test_whole_plan_decline_precedes_accelerator_mutation(
        self, tmp_path, monkeypatch,
    ):
        """Runtime replacement is an apply node, never an early preflight write."""
        from daecore.setup import install

        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n',
            encoding='utf-8',
        )
        monkeypatch.setattr(
            install, '_resolve_acceleration_plan',
            lambda _opts: self._activate_plan(),
        )
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts, **_kwargs: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'already-registered',
                tmp_path,
                'test workspace',
                indexable=False,
            ),
        )
        applied: list[str] = []
        monkeypatch.setattr(
            install,
            '_apply_acceleration_install_plan',
            lambda _plan, _config: applied.append('accelerator') or None,
        )
        monkeypatch.setattr(
            install,
            '_approve_install_plan',
            lambda _plan: (False, 1),
        )

        rc = install.run_install(self._opts(tmp_path, yes=False))

        assert rc == 1
        assert applied == []

    def _run_full_flow(self, tmp_path, monkeypatch, *, acceleration_note):
        """Approved full install with every apply patched; returns evidence."""
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        (tmp_path / 'memory').mkdir()
        (tmp_path / 'daecore.toml').write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n',
            encoding='utf-8',
        )
        fired: list[str] = []
        step_results: list[object] = []
        monkeypatch.setattr(
            install, '_resolve_acceleration_plan',
            lambda _opts: self._activate_plan(),
        )
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts, **_kwargs: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'already-registered',
                tmp_path,
                'test workspace',
                indexable=False,
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_acceleration_install_plan',
            lambda _plan, _config: fired.append('acceleration')
            or acceleration_note,
        )
        monkeypatch.setattr(
            install,
            '_apply_models_install_plan',
            lambda _config: fired.append('models') or 0,
        )
        monkeypatch.setattr(
            install,
            '_apply_workspace_intake_plan',
            lambda _plan, _opts=None: fired.append('absorb') or 0,
        )
        monkeypatch.setattr(
            install,
            '_apply_refresh_install_plan',
            lambda _plan, _opts: fired.append('refresh') or 0,
        )

        def readiness(opts_, results, **kwargs):
            step_results.extend(results)
            if any(r.status == 'unfinished' for r in results):
                # Mirror the real composition (unit-pinned in
                # InstallReadinessTests): the daemon proof runs and passes,
                # then the verdict downgrades to a VERIFIED partial.
                note = '; '.join(
                    r.note for r in results if r.status == 'unfinished'
                )
                return install.InstallReadiness(
                    'partial', True, 4,
                    f'daemon + MCP verified; {note}',
                    'daecore update --accelerator auto',
                )
            return install.InstallReadiness('ready', True, 0, 'verified')

        monkeypatch.setattr(install, '_verify_install_readiness', readiness)
        monkeypatch.setattr(
            install,
            '_apply_doctor_install_plan',
            lambda _opts, _config: fired.append('doctor') or 0,
        )

        rc = install.run_install(self._opts(tmp_path, yes=True))
        return rc, fired, step_results

    def test_install_establishes_acceleration_after_base_work(
        self, tmp_path, monkeypatch,
    ):
        """The old process finishes base work before replacing its runtime."""
        from daecore.setup import install

        rc, fired, step_results = self._run_full_flow(
            tmp_path, monkeypatch, acceleration_note=None,
        )

        assert rc == 0
        assert fired == ['models', 'absorb', 'refresh', 'acceleration', 'doctor']
        models = next(r for r in step_results if r.name == 'models')
        assert models.status == 'ok'
        assert 'accelerator' not in install._INSTALL_NODE_DEPENDENCIES

    def test_unfinished_acceleration_downgrades_the_models_step(
        self, tmp_path, monkeypatch,
    ):
        note = (
            'acceleration unfinished: update exited 3; the installation '
            'completed on CPU. Repair: `daecore update --accelerator auto`'
        )

        rc, fired, step_results = self._run_full_flow(
            tmp_path, monkeypatch, acceleration_note=note,
        )

        # Core install completed on the floor and dependants ran; the whole
        # install reports partial (4) — never ready, and never the exit-1
        # required-stage failure. Doctor stays blocked behind live readiness.
        assert rc == 4
        assert fired == ['models', 'absorb', 'refresh', 'acceleration']
        models = next(r for r in step_results if r.name == 'models')
        assert models.status == 'unfinished'
        assert models.note == note

    def test_a_requested_skip_reports_partial_and_blocks_doctor(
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
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts, **_kwargs: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan(
                'already-registered',
                tmp_path,
                'test workspace',
                indexable=False,
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_workspace_intake_plan',
            lambda _plan, _opts=None: fired.append('absorb') or 0,
        )
        monkeypatch.setattr(
            install,
            '_apply_refresh_install_plan',
            lambda _plan, _opts: fired.append('refresh') or 0,
        )
        monkeypatch.setattr(
            install,
            '_verify_install_readiness',
            lambda _opts, _results, **_kwargs: install.InstallReadiness(
                'partial', False, 4, 'requested skips: models',
            ),
        )
        monkeypatch.setattr(
            install,
            '_apply_doctor_install_plan',
            lambda _opts, _config: fired.append('doctor') or 0,
        )

        opts = install.InstallOptions(
            skip=frozenset({'models'}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=('detected',),
            allow_editable_runtime=False,
        )
        rc = install.run_install(opts)

        assert rc == 4
        assert fired == ['absorb', 'refresh']


class InstallDependencyGraphTests:
    """Failed prerequisites block dependants without hiding independent work."""

    @staticmethod
    def _run(
        tmp_path,
        monkeypatch,
        *,
        failures=frozenset(),
        step_rcs=None,
        readiness_failure: bool = False,
        readiness_success: bool = False,
        setup_action=None,
        orphan_manifest=None,
        recovery_result=None,
        completed_uninstall: bool = False,
    ):
        from daecore.setup import install

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
        if recovery_result is not None:
            monkeypatch.setattr(
                'daecore.daemon.uninstall_transaction.recover_uninstall_transaction',
                lambda: recovery_result,
            )
        runtime_config = install.RuntimeConfigPlan(
            config=SimpleNamespace(
                embedder_model='embedder',
                reranker_model='reranker',
                sources=(),
                index_path=tmp_path / 'index.db',
            ),
            source_exists=True,
        )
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
            migration=None,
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
        monkeypatch.setattr(install, '_resolve_runtime_config_plan', lambda *_args: runtime_config)
        monkeypatch.setattr(install, '_resolve_acceleration_plan', lambda _opts: install.AcceleratorInstallPlan())
        monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (setup_plan, None))
        monkeypatch.setattr(
            install,
            '_resolve_native_memory_plan',
            lambda _opts, **_kwargs: install.NativeMemoryPlan(),
        )
        monkeypatch.setattr(
            install,
            '_resolve_workspace_intake_plan',
            lambda _opts: install.WorkspaceIntakePlan('indexable', tmp_path, 'workspace'),
        )
        monkeypatch.setattr(install, '_refresh_install_plan_currentness', lambda _plan: (False, 'refresh required'))
        captured = {}

        def approve(plan):
            captured['plan'] = plan
            return True, 0

        monkeypatch.setattr(install, '_approve_install_plan', approve)
        monkeypatch.setattr(install, '_validate_runtime_config_plan', lambda _plan: None)
        monkeypatch.setattr('daecore.setup.cli.validate_setup_plan', lambda _plan: None)
        monkeypatch.setattr(install, '_apply_fs_install_plan', lambda _plan: None)
        monkeypatch.setattr(
            install,
            '_apply_native_memory_plan',
            lambda *_args, **_kwargs: install.PlanApplyOutcome(
                'native-memory' not in failures,
                'native import failed' if 'native-memory' in failures else 'none selected',
            ),
        )
        calls: list[str] = []

        def result(name):
            calls.append(name)
            if step_rcs and name in step_rcs:
                return step_rcs[name]
            return 1 if name in failures else 0

        monkeypatch.setattr(install, '_apply_models_install_plan', lambda _plan: result('models'))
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
            host=('detected',),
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
            failures=frozenset({'models'}),
        )

        rendered = capsys.readouterr().out
        assert rc == 1
        assert 'Failed — steps requiring attention: models' in rendered
        assert 'Failed — failed' not in rendered

    def test_degraded_models_step_warns_and_unblocks_dependants(
        self, tmp_path, monkeypatch,
    ):
        # `models prepare` exits 4 for its documented supported degradation
        # (no reranker accelerator, classifier unstageable) — the embedder,
        # the only bundle later steps require, verified. A CPU-only install
        # must map that to a non-blocking warning, never a green false-success
        # or a failure that blocks refresh and live readiness.
        from daecore.cli import exit_codes

        rc, calls, captured = self._run(
            tmp_path,
            monkeypatch,
            readiness_success=True,
            step_rcs={'models': exit_codes.PARTIAL},
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 0
        assert 'refresh' in calls and 'doctor' in calls
        assert results['models'].status == 'advisory'
        assert 'degraded' in results['models'].note
        assert captured['readiness'].status == 'ready'

    @pytest.mark.parametrize('failed_node', ['models', 'absorb'])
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

    def test_success_records_every_selected_node(
        self, tmp_path, monkeypatch,
    ):
        rc, calls, captured = self._run(
            tmp_path,
            monkeypatch,
            readiness_success=True,
        )

        results = {result.name: result for result in captured['results']}
        assert rc == 0
        assert set(captured['plan'].nodes) == set(results)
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
            host=('detected',),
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


def test_interactive_install_closes_with_one_wordmark(monkeypatch, tmp_path):
    from daecore.setup import install
    from tests.cli.test_update_progress_composition import _InteractiveStream

    output = _InteractiveStream()
    monkeypatch.setattr(install.sys, 'stdout', output)

    def apply(opts, *, flow):
        assert opts.project_root == tmp_path
        flow.finish('ready', detail='ready for agent sessions')
        return 0

    monkeypatch.setattr(install, '_run_install', apply)
    opts = install.InstallOptions(skip=frozenset(), yes=True, refresh_templates=False,
                                  project_root=tmp_path, host=())
    assert install.run_install(opts) == 0
    rendered = output.getvalue()
    assert rendered.count('D A E C') == 1
    assert rendered.index('daecore install') < rendered.index('ready for agent sessions') < rendered.index('D A E C')
