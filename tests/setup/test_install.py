"""Coverage for `daecore install` — the one-shot bootstrap orchestrator."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.setup.install import types as install_types
from daecore.storage import database
from tests._helpers.install_commands import unreachable_install_commands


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


class CliParserTests:
    """Argparse surface stays stable across releases."""

    def test_help_lists_all_step_skip_choices(self, capsys):
        from daecore.setup.install import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--help"])
        out = capsys.readouterr().out
        for step in ("models", "setup", "refresh", "doctor"):
            assert step in out

    @pytest.mark.parametrize('width', [40, 80, 100, 140])
    def test_help_documents_readiness_exit_classes(self, capsys, monkeypatch, width):
        from daecore.setup.install import build_parser

        monkeypatch.setenv('COLUMNS', str(width))
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--help"])

        out = ' '.join(capsys.readouterr().out.split())
        assert (
            'ready or memory-ready exits 0; operator-selected partial exits 4; '
            'required-stage failure exits 1; invalid usage exits 2.'
        ) in out

    def test_repeated_skip_flags_aggregate(self):
        from daecore.setup.install import build_parser

        args = build_parser().parse_args(["--skip", "models", "--skip", "refresh"])
        assert set(args.skip) == {"models", "refresh"}

    def test_allow_editable_runtime_flag_is_exposed(self):
        from daecore.setup.install import build_parser

        args = build_parser().parse_args(["--allow-editable-runtime"])
        assert args.allow_editable_runtime is True

    def test_force_virtualized_fs_flag_is_exposed(self):
        from daecore.setup.install import build_parser

        args = build_parser().parse_args(["--force-virtualized-fs"])
        assert args.force_virtualized_fs is True

    def test_force_virtualized_fs_help_limits_override_to_name_advisory(self, capsys):
        from daecore.setup.install import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--help"])
        out = ' '.join(capsys.readouterr().out.split())
        assert "name-based" in out
        assert "does not override network" in out

    def test_confirm_detected_flag_is_exposed(self):
        from daecore.setup.install import build_parser

        args = build_parser().parse_args(["--confirm-detected"])
        assert args.confirm_detected is True

    def test_refresh_templates_flag_is_exposed(self):
        from daecore.setup.install import build_parser

        args = build_parser().parse_args(["--refresh-templates"])
        assert args.refresh_templates is True

    def test_upgrade_flag_is_removed(self):
        from daecore.setup.install import build_parser

        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["--upgrade"])
        assert exc.value.code == 2

    def test_scope_flag_is_removed(self):
        """Every managed target is user-scoped; a scope selector cannot return."""
        from daecore.setup.install import build_parser

        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["--scope", "user"])
        assert exc.value.code == 2

    def test_host_detected_and_plan_are_explicit_mutually_exclusive_strategies(
        self,
        tmp_path,
    ):
        from daecore.setup.install import build_parser

        parser = build_parser()
        detected = parser.parse_args(["--host", "detected"])
        planned = parser.parse_args(["--plan", str(tmp_path / "setup.yaml")])
        assert detected.host == ["detected"]
        assert planned.plan == tmp_path / "setup.yaml"
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--host", "codex", "--plan", str(tmp_path / "setup.yaml")])
        assert exc.value.code == 2

    def test_retired_all_host_strategy_is_rejected(self):
        from daecore.setup.install import build_parser

        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["--host", "all"])
        assert exc.value.code == 2

    def test_yes_without_host_strategy_refuses_before_orchestrator(
        self,
        monkeypatch,
        capsys,
    ):
        from daecore.setup import install

        monkeypatch.setattr(
            install,
            "run_install",
            lambda _opts: pytest.fail("usage refusal must precede install planning"),
        )
        assert install.main(["--yes"], commands=unreachable_install_commands()) == 2
        assert "--host detected" in capsys.readouterr().err


class OrchestratorTests:
    """`run_install` walks steps in order, honours `--skip`, summarises results."""

    def test_skip_set_short_circuits_runners(self, tmp_path, capsys, monkeypatch):
        from daecore.setup import install

        # Redirect Path.home() so user-scope hook writes land in tempdir.
        fake_home = tmp_path / "_home"
        fake_home.mkdir()
        codex_home = fake_home / ".codex"
        codex_home.mkdir()
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        monkeypatch.setenv("COPILOT_HOME", str(fake_home / ".copilot"))
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        (tmp_path / "AGENTS.md").write_text("# Project\n", encoding="utf-8")

        opts = install_types.InstallOptions(
            skip=frozenset({"models", "refresh", "doctor"}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=("detected",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )
        rc = install.run_install(opts)
        out = capsys.readouterr().out
        assert rc == 4
        assert out.count("lifecycle: daecore install") == 1
        terminal_verdicts = re.findall(
            r"(?m)^  (Ready|Memory ready|Needs attention|Failed|Success!)(?: —| --|$)",
            out,
        )
        assert terminal_verdicts == ["Needs attention"], out
        assert "APPLY summary:" not in out
        # Requested skips remain durable exceptions even though routine success
        # receipts are folded into the live row.
        for step_name in ("models", "refresh", "doctor"):
            # '—' on a UTF-8 stream, '--' on the ASCII tier.
            assert re.search(rf"{step_name} (—|--) --skip flag", out), step_name
        assert "live readiness withheld by requested skip:" in out
        assert "blocked by prerequisite: doctor" not in out

    def test_install_refuses_selected_host_planning_error_before_approval(
        self,
        tmp_path,
        monkeypatch,
        capsys,
    ):
        from daecore.setup import install

        fake_home = tmp_path / "_home"
        codex_home = fake_home / ".codex"
        codex_home.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        monkeypatch.setenv("COPILOT_HOME", str(fake_home / ".copilot"))
        monkeypatch.setenv("DAECORE_HOME", str(fake_home / ".daecore"))
        monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")
        # A selected host whose own target cannot be decoded: the refusal must
        # come from that host's plan, not from rejecting the host name.
        (codex_home / "AGENTS.md").write_bytes(b"\xff\xfe")
        monkeypatch.setattr(
            install,
            "apply_install",
            lambda *_a, **_kw: pytest.fail("planning failure must precede application"),
        )
        opts = install_types.InstallOptions(
            skip=frozenset({"models", "add", "refresh", "doctor"}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=("codex",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        assert install.run_install(opts) == 1
        # Names the failing host's plan — a rejected host *selector* would
        # refuse with a ValueError before any host plan is resolved.
        assert "codex planning failed" in capsys.readouterr().err

    def test_install_confirm_detected_imports_native_codex_memory(
        self,
        tmp_path,
        monkeypatch,
    ):
        from daecore.memory.store import MemoryStore
        from daecore.setup import install

        fake_home = tmp_path / "_home"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        monkeypatch.setenv("DAECORE_HOME", str(fake_home / ".daecore"))
        monkeypatch.setenv("DAECORE_MEMORY_HOME", str(fake_home / ".daecore" / "memory"))
        codex_home = fake_home / ".codex"
        codex_memory = codex_home / "memories"
        codex_memory.mkdir(parents=True)
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        (codex_memory / "memory_summary.md").write_text(
            "Persisted Codex profile.", encoding="utf-8"
        )

        opts = install_types.InstallOptions(
            skip=frozenset({"models", "setup", "refresh", "doctor"}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=("detected",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
            confirm_detected=True,
        )

        rc = install.run_install(opts)

        records = MemoryStore(
            SimpleNamespace(
                repo_root=tmp_path,
                memory_root=fake_home / ".daecore" / "memory",
            )
        ).list_records(include_inactive=True)
        assert rc == 4
        assert len(records) == 1
        assert records[0].origin.value == "imported"
        assert records[0].origin_subtype == "codex"
        assert records[0].content == "memory_summary\n\nPersisted Codex profile."

    @pytest.mark.parametrize("ci_value", [None, "true"])
    def test_yes_without_confirm_detected_never_selects_native_memory_import(
        self,
        tmp_path,
        capsys,
        monkeypatch,
        ci_value,
    ):
        from daecore.memory.store import MemoryStore
        from daecore.setup import install

        fake_home = tmp_path / "_home"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        monkeypatch.setenv("DAECORE_HOME", str(fake_home / ".daecore"))
        monkeypatch.setenv("DAECORE_MEMORY_HOME", str(fake_home / ".daecore" / "memory"))
        if ci_value is None:
            monkeypatch.delenv("CI", raising=False)
        else:
            monkeypatch.setenv("CI", ci_value)
        codex_home = fake_home / ".codex"
        codex_memory = codex_home / "memories"
        codex_memory.mkdir(parents=True)
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        (codex_memory / "memory_summary.md").write_text(
            "--yes must not select this source.",
            encoding="utf-8",
        )

        opts = install_types.InstallOptions(
            skip=frozenset({"models", "setup", "refresh", "doctor"}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=("detected",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)
        out = capsys.readouterr().out

        records = MemoryStore(
            SimpleNamespace(
                repo_root=tmp_path,
                memory_root=fake_home / ".daecore" / "memory",
            )
        ).list_records(include_inactive=True)
        assert rc == 4
        assert records == []
        assert "--yes does not select among detected sources" in out
        assert "--confirm-detected" in out

    def test_default_install_setup_wires_claude_on_fresh_project(
        self,
        tmp_path,
        monkeypatch,
    ):
        """Detection-backed setup installs user-scoped Claude artifacts.

        Every managed target is user-scoped: the continuity rule and the MCP
        registration plus per-call attribution. Nothing lands in the project
        tree; retired automatic session-context hooks must not come back.
        """
        from daecore.agent_use.constitution import constitution_identity
        from daecore.setup import install

        fake_home = tmp_path / "_home"
        fake_home.mkdir()
        (fake_home / ".claude").mkdir()
        codex_home = fake_home / ".codex"
        codex_home.mkdir()
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        monkeypatch.setenv("COPILOT_HOME", str(fake_home / ".copilot"))
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")
        mem_home = fake_home / ".daecore" / "memory"
        mem_home.mkdir(parents=True)
        monkeypatch.setenv("DAECORE_MEMORY_HOME", str(mem_home))

        opts = install_types.InstallOptions(
            skip=frozenset({"models", "refresh", "doctor"}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=("detected",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        assert rc == 4
        continuity_rule = fake_home / ".claude" / "rules" / "daecore-continuity.md"
        assert continuity_rule.exists()
        assert constitution_identity() in continuity_rule.read_text(encoding="utf-8")
        assert (fake_home / ".claude.json").exists()
        # No helper scripts or automatic session hooks under ~/.claude, and
        # no project-scoped host file anywhere under the workspace root.
        assert not (fake_home / ".claude" / "hooks").exists()
        assert not (fake_home / ".claude" / "settings.json").exists()
        assert not (tmp_path / ".claude").exists()
        assert not (tmp_path / "CLAUDE.md").exists()

    def test_run_install_returns_1_when_step_fails(
        self,
        tmp_path,
        capsys,
        monkeypatch,
    ):
        """A step that fails during apply — not at preflight — exits 1.

        The host's own rules directory is occupied by a file, so planning
        resolves a clean CREATE and only the write fails. That keeps the
        failure inside the step rail, where the verdict must name the step
        rather than report a preflight refusal.
        """
        from daecore.setup import install

        fake_home = tmp_path / "_home"
        (fake_home / ".claude").mkdir(parents=True)
        (fake_home / ".claude" / "rules").write_text("not a dir\n", encoding="utf-8")
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        monkeypatch.setenv("CODEX_HOME", str(fake_home / ".codex"))
        monkeypatch.setenv("COPILOT_HOME", str(fake_home / ".copilot"))
        monkeypatch.setenv("DAECORE_HOME", str(fake_home / ".daecore"))
        monkeypatch.setenv("DAECORE_MEMORY_HOME", str(fake_home / ".daecore" / "memory"))
        monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")

        opts = install_types.InstallOptions(
            skip=frozenset({"models", "add", "refresh", "doctor"}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=("claude",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        rc = install.run_install(opts)

        captured = capsys.readouterr()
        assert rc == 1
        assert "steps requiring attention: setup" in captured.out
        # A preflight refusal reports on stderr and never reaches the step
        # rail; reading the wrong stream here would hide that regression.
        assert "preflight failed" not in captured.err

    def test_run_install_is_idempotent(self, tmp_path, capsys, monkeypatch):
        """Second call on an already-configured workspace returns rc=0 and
        setup reports 'nothing to do' (no file writes)."""
        from daecore.setup import install

        fake_home = tmp_path / "_home"
        fake_home.mkdir()
        codex_home = fake_home / ".codex"
        codex_home.mkdir()
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        monkeypatch.setenv("COPILOT_HOME", str(fake_home / ".copilot"))
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        # Keep records.jsonl reads hermetic — no external memory records.
        mem_home = fake_home / ".daecore" / "memory"
        mem_home.mkdir(parents=True)
        monkeypatch.setenv("DAECORE_MEMORY_HOME", str(mem_home))
        (tmp_path / "AGENTS.md").write_text("# Project\n", encoding="utf-8")

        opts = install_types.InstallOptions(
            skip=frozenset({"models", "refresh", "doctor"}),
            yes=True,
            refresh_templates=False,
            project_root=tmp_path,
            host=("detected",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=True,
            force_virtualized_fs=True,
        )

        # First call — wires the workspace.
        rc1 = install.run_install(opts)
        capsys.readouterr()  # discard first-call output
        assert rc1 == 4
        first_state = {
            path.relative_to(tmp_path): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in tmp_path.rglob("*")
            if path.is_file()
        }

        # Second call — workspace already configured; setup should be a no-op.
        rc2 = install.run_install(opts)
        out2 = capsys.readouterr().out
        assert rc2 == 4
        second_state = {
            path.relative_to(tmp_path): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in tmp_path.rglob("*")
            if path.is_file()
        }
        assert second_state == first_state
        assert "nothing to do" in out2


def test_convention_discovery_exception_is_failure_not_empty_corpus(
    apply_install_plan,
    install_project,
    install_commands,
    monkeypatch,
):
    docs = install_project / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("# Guide\n\nDocument admission must fail visibly.\n")

    def failure(*_args, **_kwargs):
        raise OSError("document discovery failed")

    monkeypatch.setattr("daecore.admission.cascade.classify_workspace", failure)
    plan, result = apply_install_plan()
    assert plan.workspace_intake.status == "error"
    assert plan.workspace_intake.indexable is None
    assert result.exit_code == 1
    assert result.readiness.status == "failed"
    assert "connect" not in [call[0] for call in install_commands["calls"]]


def _install_docs_stanza(workspace_id: str) -> str:
    """Stanza mirroring the legacy repo toml these tests stage (docs/. *.md)."""
    return (
        f'[workspace."{workspace_id}".discovery]\ncascade = false\n\n'
        f'[[workspace."{workspace_id}".sources]]\n'
        'name = "docs"\npath = "."\nglob = "*.md"\n'
    )


class InstallPlanApprovalTests:
    """The install mutation boundary consumes one unchanged resolved intent."""

    def test_frozen_refresh_bundle_detects_config_and_private_copy_tampering(
        self,
        tmp_path,
    ):
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.registry import Registry

        source = tmp_path / "approved.md"
        source.write_text("# approved content\n", encoding="utf-8")
        config_path = tmp_path / "daecore.toml"
        config_text = (
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n'
            "\n[discovery]\ncascade = false\n"
        )
        config_path.write_text(config_text, encoding="utf-8")
        identity = _register_root(tmp_path)
        registry = Registry(workspaces=(identity,))
        from tests._authority_fixtures import write_stanzas

        write_stanzas({identity.workspace_id: _install_docs_stanza(identity.workspace_id)})
        frozen = resolve_frozen_refresh_inputs(
            registry,
            (identity.workspace_id,),
            embedder_model="test-embedder",
        )
        try:
            store = frozen.workspace_configs[identity.workspace_id].discovery_content_snapshot_store
            private_copy = store.snapshot_for(tmp_path, source)
            assert private_copy is not None
            approved_copy = private_copy.read_bytes()
            private_copy.write_bytes(b"tampered")
            with pytest.raises(ValueError, match="approved source snapshot changed"):
                frozen.validate()

            private_copy.write_bytes(approved_copy)
            # Repository-local daecore.toml is inert configuration: tampering
            # it cannot invalidate the approved plan.
            config_path.write_text(config_text + "# changed\n", encoding="utf-8")
            frozen.validate()

            # The workspace's corpus policy lives in the configuration
            # authority; editing ITS stanza is what invalidates approval.
            from daecore.paths import home

            authority = home() / "daecore.toml"
            authority.write_text(
                authority.read_text(encoding="utf-8").replace(
                    "cascade = false",
                    "cascade = true",
                ),
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="workspace config changed"):
                frozen.validate()
        finally:
            frozen.cleanup()

    def test_frozen_refresh_bundle_keeps_absolute_source_paths_across_cwd(
        self,
        tmp_path,
        monkeypatch,
    ):
        """A fresh child must not reinterpret approved files relative to its cwd."""
        from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
        from daecore.workspace.registry import Registry

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        source = workspace / "approved.md"
        source.write_text("# approved content\n", encoding="utf-8")
        (workspace / "daecore.toml").write_text(
            '[[sources]]\nname = "docs"\npath = "."\nglob = "*.md"\n'
            "\n[discovery]\ncascade = false\n",
            encoding="utf-8",
        )
        identity = _register_root(workspace)
        registry = Registry(workspaces=(identity,))
        from tests._authority_fixtures import write_stanzas

        write_stanzas({identity.workspace_id: _install_docs_stanza(identity.workspace_id)})
        frozen = resolve_frozen_refresh_inputs(
            registry,
            (identity.workspace_id,),
            embedder_model="test-embedder",
        )
        try:
            elsewhere = tmp_path / "elsewhere"
            elsewhere.mkdir()
            monkeypatch.chdir(elsewhere)
            config = frozen.workspace_configs[identity.workspace_id]
            store = config.discovery_content_snapshot_store

            assert store.planned_source_paths(workspace, "docs") == (source.resolve(),)
            assert source.resolve() in store.source_mapping(workspace)
        finally:
            frozen.cleanup()


class FsVirtualizationInstallTests:
    """`daecore install` refuses virtualized Daecore homes unless forced."""

    def _opts(self, project: Path, *, force: bool = False) -> object:
        from daecore.setup import install

        return install_types.InstallOptions(
            skip=frozenset(install.STEP_NAMES),
            yes=True,
            refresh_templates=False,
            project_root=project,
            host=("detected",),
            commands=unreachable_install_commands(),
            allow_editable_runtime=False,
            force_virtualized_fs=force,
        )

    def test_install_refuses_virtualized_home_before_side_effects(
        self,
        tmp_path,
        monkeypatch,
        capsys,
    ):
        from daecore.setup import install
        from daecore.storage.database import FsSafetyVerdict

        virtualized_home = tmp_path / "OneDrive" / ".daecore"
        verdict = FsSafetyVerdict(
            "unsafe",
            "name-advisory",
            "OneDrive-backed path",
            virtualized_home,
            True,
        )
        monkeypatch.setattr("daecore.storage.database.probe_path_safety", lambda _path: verdict)
        monkeypatch.setattr(
            "daecore.paths.store_presence",
            lambda: pytest.fail("memory-store detection must not run after hard refuse"),
        )

        rc = install.run_install(self._opts(tmp_path))

        captured = capsys.readouterr()
        assert rc == 1
        assert "virtualized filesystem" in captured.err
        assert "--force-virtualized-fs" in captured.err
        assert "Move DAECORE_HOME" in captured.err

    def test_force_virtualized_fs_writes_acknowledgement_and_continues(
        self,
        tmp_path,
        monkeypatch,
        capsys,
    ):
        from daecore.setup import install
        from daecore.storage.database import FsSafetyVerdict, FsVirtualizationFinding

        virtualized_home = tmp_path / "Dropbox" / ".daecore"
        verdict = FsSafetyVerdict(
            "unsafe",
            "name-advisory",
            "Dropbox-backed path",
            virtualized_home,
            True,
        )
        acknowledgements: list[FsVirtualizationFinding] = []
        monkeypatch.setattr("daecore.storage.database.probe_path_safety", lambda _path: verdict)
        monkeypatch.setattr(
            database,
            "write_virtualization_ack",
            lambda found: acknowledgements.append(found)
            or (found.path / "fs_virtualization_acknowledged.json"),
        )

        rc = install.run_install(self._opts(tmp_path, force=True))

        captured = capsys.readouterr()
        assert rc == 4
        assert len(acknowledgements) == 1
        assert acknowledgements[0].kind == "dropbox-fs"
        assert acknowledgements[0].path == virtualized_home
        assert "virtualized filesystem risk acknowledged" in captured.out

    def test_hard_rule_refusal_ignores_force_virtualized_fs(
        self,
        tmp_path,
        monkeypatch,
        capsys,
    ):
        from daecore.setup import install
        from daecore.storage.database import FsSafetyVerdict

        verdict = FsSafetyVerdict(
            "unsafe",
            "drive-remote",
            "injected remote drive",
            tmp_path / ".daecore",
            False,
        )
        monkeypatch.setattr("daecore.storage.database.probe_path_safety", lambda _path: verdict)
        monkeypatch.setattr(
            database,
            "write_virtualization_ack",
            lambda _finding: pytest.fail("hard rules must never write an acknowledgement"),
        )
        monkeypatch.setattr(
            "daecore.paths.store_presence",
            lambda: pytest.fail("install work must not run after hard refusal"),
        )

        rc = install.run_install(self._opts(tmp_path, force=True))

        captured = capsys.readouterr()
        assert rc == 1
        assert "drive-remote" in captured.err
        assert "override does not apply" in captured.err
        assert "network/cloud-backed" in captured.err

    def test_indeterminate_filesystem_refuses_without_override(
        self,
        tmp_path,
        monkeypatch,
        capsys,
    ):
        from daecore.setup import install
        from daecore.storage.database import FsSafetyVerdict

        verdict = FsSafetyVerdict(
            "indeterminate",
            "resolve-failed",
            "injected probe failure",
            tmp_path / ".daecore",
            False,
        )
        monkeypatch.setattr("daecore.storage.database.probe_path_safety", lambda _path: verdict)

        rc = install.run_install(self._opts(tmp_path, force=True))

        captured = capsys.readouterr()
        assert rc == 1
        assert "could not verify" in captured.err
        assert "resolve-failed" in captured.err


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    """Direct handler calls reach guarded host/configuration writers that
    refuse without the registered operation; run under it like dispatch."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope("daecore.cli.install", initiator=Initiator.CLI):
        yield


def test_interactive_install_closes_with_one_wordmark(monkeypatch, install_project):
    from daecore.setup import install
    from tests.cli.test_update_progress_composition import _InteractiveStream

    output = _InteractiveStream()
    monkeypatch.setattr(install.sys, "stdout", output)

    def apply(plan, *, flow):
        assert plan.options.project_root == install_project
        flow.finish("ready", detail="ready for agent sessions")
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(install, "apply_install", apply)
    opts = install_types.InstallOptions(
        skip=frozenset({'models', 'setup', 'refresh', 'doctor', 'add'}),
        yes=True, refresh_templates=False, project_root=install_project, host=(),
        commands=unreachable_install_commands(), allow_editable_runtime=True,
    )
    assert install.run_install(opts) == 0
    rendered = output.getvalue()
    assert rendered.count("D A E C") == 1
    assert (
        rendered.index("daecore install")
        < rendered.index("ready for agent sessions")
        < rendered.index("D A E C")
    )
