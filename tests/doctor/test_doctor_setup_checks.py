"""Unit coverage for the setup-layer doctor probes and their composites.

The static host-wiring probes (`_split_scope_finding`, the template-drift
scan, sentinel classification) report drift-or-nothing; `_check_host_templates`
composes them into scope-partitioned rows and `_check_host_runtime` composes
the behavioral probes. The tests construct realistic on-disk + memory-store
scenarios in `tmp_path` and verify the right findings are emitted for each.
Companion to `test_setup_merge.py`; same fixture style.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import (  # noqa: E402,I001
    WorkspaceTarget,
    _check_host_runtime,
    _check_host_templates,
)
from daecore.doctor.checks.setup_drift import (  # noqa: E402
    _TemplateDriftScan,
    _split_scope_finding,
)
from daecore.doctor.signals import DoctorFinding  # noqa: E402


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Redirect `Path.home()` so each test starts with an empty fake home."""
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


class SplitScopeTests:
    def test_nothing_when_no_chain_dispatcher(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        project.mkdir()
        # User-scope hooks but no chain dispatcher → not a split-scope risk.
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        assert _split_scope_finding(project) is None

    def test_warn_when_dispatcher_references_daecore_hook(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        # Dispatcher entry names a daecore hook by stem — same pattern the
        # operator's stop-chain.js used pre-migrate.
        (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "const HOOKS = [\n"
            "  ['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge'],\n"
            "];\n",
            encoding='utf-8',
        )
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        finding = _split_scope_finding(project)
        assert finding.name == 'host-templates'
        assert finding.status == 'WARN'
        assert 'stop-chain.js' in finding.message
        assert 'stop-daecore-write-nudge' in finding.message
        assert 'daecore setup --scope project' in finding.message
        assert '--migrate' not in finding.message

    def test_nothing_when_dispatcher_has_no_daecore_refs(self, fake_home, tmp_path):
        """Post-migrate state: dispatcher exists but no daecore stems remain.

        Closes the predicate gap surfaced 2026-05-18 when an operator scrubs
        every daecore-targeted entry from the chain dispatcher — the WARN
        previously fired anyway because the check was structural.
        """
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "const HOOKS = [\n"
            "  ['stop-verify-changed', '../stop/stop-verify-changed'],\n"
            "  ['stop-cost-tracker', '../stop/stop-cost-tracker'],\n"
            "];\n",
            encoding='utf-8',
        )
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        assert _split_scope_finding(project) is None

    def test_nothing_when_user_hooks_absent(self, fake_home, tmp_path):
        """Project-scope-only install: no user-scope hooks exist → not split."""
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge']\n",
            encoding='utf-8',
        )
        # No user-scope hook files created.
        assert _split_scope_finding(project) is None


def _empty_scan(*_a, **_k):
    return _TemplateDriftScan(owned_hosts=('claude',))


@pytest.fixture
def no_template_drift(monkeypatch):
    """Pin the plan-engine scan empty so composite tests isolate other arms."""
    from daecore.doctor.checks import setup_drift as checks_mod

    monkeypatch.setattr(checks_mod, '_template_drift_scan', _empty_scan)


class HostTemplatesComposeTests:
    """`_check_host_templates` — scope partitioning + arm payloads."""

    @staticmethod
    def _targets(tmp_path, *names):
        targets = []
        for name in names:
            root = tmp_path / name
            root.mkdir(exist_ok=True)
            targets.append(WorkspaceTarget(root=root, label=name, workspace_id=f'ws-{name}'))
        return targets

    def test_healthy_install_renders_one_ok_row(
        self, fake_home, tmp_path, no_template_drift,
    ):
        rows = _check_host_templates(self._targets(tmp_path, 'a', 'b'))
        assert len(rows) == 1
        assert rows[0].status == 'OK'
        assert rows[0].workspace is None
        assert 'claude' in rows[0].message
        assert 'current' in rows[0].message

    def test_no_owned_hosts_is_skip(self, fake_home, tmp_path, monkeypatch):
        from daecore.doctor.checks import setup_drift as checks_mod

        monkeypatch.setattr(
            checks_mod, '_template_drift_scan', lambda root: _TemplateDriftScan(),
        )
        rows = _check_host_templates(self._targets(tmp_path, 'a'))
        assert len(rows) == 1
        assert rows[0].status == 'SKIP'
        assert 'no Daecore-owned host files installed' in rows[0].message

    def test_setup_layer_unimportable_is_one_skip_row(
        self, fake_home, tmp_path, monkeypatch,
    ):
        from daecore.doctor.checks import setup_drift as checks_mod

        monkeypatch.setattr(
            checks_mod, '_template_drift_scan',
            lambda root: _TemplateDriftScan(unavailable='ImportError: setup gone'),
        )
        rows = _check_host_templates(self._targets(tmp_path, 'a', 'b'))
        assert len(rows) == 1
        assert rows[0].status == 'SKIP'
        assert 'not importable' in rows[0].message

    def test_user_scope_drift_reports_once_across_workspaces(
        self, fake_home, tmp_path, monkeypatch,
    ):
        from daecore.doctor.checks import setup_drift as checks_mod

        monkeypatch.setattr(
            checks_mod, '_template_drift_scan',
            lambda root: _TemplateDriftScan(
                user_stale=('[claude] ~/.claude/settings.json',),
                owned_hosts=('claude',),
            ),
        )
        rows = _check_host_templates(self._targets(tmp_path, 'a', 'b'))
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'WARN'
        assert row.workspace is None and row.workspace_id is None
        assert row.message.count('settings.json') == 1
        assert row.payload == {'arms': ['template-drift']}
        assert '--refresh-templates' in row.message

    def test_project_scope_drift_reports_per_workspace(
        self, fake_home, tmp_path, monkeypatch,
    ):
        from daecore.doctor.checks import setup_drift as checks_mod

        def scan(root):
            if root.name == 'b':
                return _TemplateDriftScan(
                    project_stale=('[codex] .codex/config.toml',),
                    owned_hosts=('codex',),
                )
            return _TemplateDriftScan(owned_hosts=('claude',))

        monkeypatch.setattr(checks_mod, '_template_drift_scan', scan)
        rows = _check_host_templates(self._targets(tmp_path, 'a', 'b'))
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'WARN'
        assert row.workspace == 'b'
        assert row.workspace_id == 'ws-b'
        assert '.codex/config.toml' in row.message
        assert row.payload == {'arms': ['template-drift']}

    def test_user_scope_orphan_reports_once_with_auto_arm(
        self, fake_home, tmp_path, no_template_drift,
    ):
        """The 2026-05-14 silent-fail class — pre-marker install lingering."""
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            "#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n",
            encoding='utf-8',
        )
        rows = _check_host_templates(self._targets(tmp_path, 'a', 'b'))
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'WARN'
        assert row.workspace is None
        assert row.message.count('stop-daecore-write-nudge.js') == 1
        assert 'daecore setup' in row.message
        assert row.payload == {'arms': ['sentinel-orphans']}

    def test_retired_sentinel_surfaces_as_orphan_arm(
        self, fake_home, tmp_path, no_template_drift,
    ):
        from daecore.sentinel import SentinelKey, render_owned_block

        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        assert key is not None
        stop_hook.write_text(
            render_owned_block(
                key,
                '1',
                "'use strict';\nconsole.log('ok');\n",
                comment_prefix='//',
            ),
            encoding='utf-8',
        )
        rows = _check_host_templates(self._targets(tmp_path, 'a'))
        assert len(rows) == 1
        assert rows[0].status == 'WARN'
        assert 'retired sentinel' in rows[0].message

    def test_wrong_sentinel_key_surfaces_detail(
        self, fake_home, tmp_path, no_template_drift,
    ):
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            '// _daecore_owned: claude.hooks.session-start-banner@1\n'
            "'use strict';\nconsole.log('wrong owner');\n",
            encoding='utf-8',
        )
        rows = _check_host_templates(self._targets(tmp_path, 'a'))
        assert len(rows) == 1
        assert 'expected claude.hooks.stop-write-nudge' in rows[0].message

    def test_project_mcp_json_fail_is_a_labeled_fail_row(
        self, fake_home, tmp_path, no_template_drift,
    ):
        targets = self._targets(tmp_path, 'a', 'b')
        (targets[1].root / '.mcp.json').write_text('{bad json', encoding='utf-8')
        rows = _check_host_templates(targets)
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'FAIL'
        assert row.workspace == 'b'
        assert 'unparseable' in row.message
        assert row.payload == {'arms': ['mcp-json']}

    def test_mixed_arms_partition_user_and_workspace_rows(
        self, fake_home, tmp_path, no_template_drift,
    ):
        """One fixture, two scopes: the marker-less user hook is a user-scope
        sentinel issue (one unlabeled row), while the broken .mcp.json and the
        unresolvable dispatcher ref are workspace facts (one labeled row whose
        status is the worst arm and whose payload names every arm)."""
        targets = self._targets(tmp_path, 'a')
        root = targets[0].root
        (root / '.mcp.json').write_text('{bad json', encoding='utf-8')
        (root / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        (root / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge']\n",
            encoding='utf-8',
        )
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        rows = _check_host_templates(targets)
        assert len(rows) == 2
        user_row, ws_row = rows
        assert user_row.workspace is None
        assert user_row.status == 'WARN'
        assert user_row.payload == {'arms': ['sentinel-orphans']}
        assert ws_row.workspace == 'a'
        assert ws_row.status == 'FAIL'
        assert ws_row.payload == {'arms': ['mcp-json', 'split-scope']}

    def test_unlabeled_single_target_rows_carry_no_workspace(
        self, fake_home, tmp_path, no_template_drift,
    ):
        root = tmp_path / 'solo'
        root.mkdir()
        (root / '.mcp.json').write_text('{bad json', encoding='utf-8')
        rows = _check_host_templates([WorkspaceTarget(root=root)])
        assert len(rows) == 1
        assert rows[0].workspace is None
        assert rows[0].workspace_id is None


class HostRuntimeComposeTests:
    """`_check_host_runtime` — receipts arm + live codex arm composition."""

    def _run(self, monkeypatch, binding: DoctorFinding, codex: DoctorFinding | None):
        from daecore.doctor.checks import mcp_surface
        from daecore.doctor.checks import setup_drift as checks_mod

        monkeypatch.setattr(checks_mod, '_context_binding_finding', lambda: binding)
        monkeypatch.setattr(mcp_surface, '_codex_runtime_finding', lambda roots: codex)
        return _check_host_runtime()

    def test_binding_only_passes_through(self, monkeypatch):
        binding = DoctorFinding('host-runtime', 'OK', 'validated: claude-code (today)')
        assert self._run(monkeypatch, binding, None) is binding

    def test_skip_binding_with_wired_codex_uses_codex_arm(self, monkeypatch):
        binding = DoctorFinding('host-runtime', 'SKIP', 'no AgentUse V3 context-binding hook is installed')
        codex = DoctorFinding('host-runtime', 'OK', 'codex: `codex mcp list` shows Daecore')
        assert self._run(monkeypatch, binding, codex) is codex

    def test_codex_warn_decides_the_row(self, monkeypatch):
        binding = DoctorFinding('host-runtime', 'OK', 'validated: claude-code (today)')
        codex = DoctorFinding('host-runtime', 'WARN', 'codex: Set CODEX_HOME=...')
        finding = self._run(monkeypatch, binding, codex)
        assert finding.status == 'WARN'
        assert 'validated: claude-code' in finding.message
        assert 'Set CODEX_HOME' in finding.message

    def test_binding_warn_outranks_codex_ok(self, monkeypatch):
        binding = DoctorFinding('host-runtime', 'WARN', 'latest session: codex-cli (handoff failed)')
        codex = DoctorFinding('host-runtime', 'OK', 'codex: `codex mcp list` shows Daecore')
        finding = self._run(monkeypatch, binding, codex)
        assert finding.status == 'WARN'
        assert 'handoff failed' in finding.message
