"""B7 coverage — ``_check_setup_split_scope`` dispatcher-resolution predicate.

The check raises WARN only when a chain dispatcher in the project tree
names a Daecore-owned hook stem *and* the project-scope hook file is
absent — i.e., the dispatcher reference would not resolve. When the
project-scope file is present alongside a user-scope install, the layout
is a dual-install (intentional) and the WARN must stay off.

These cases pin the predicate against silent regressions to a structural
"any-project-chain-with-user-hook" rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Pin ``Path.home()`` so each test starts with an empty fake home.

    The split-scope check reads ``Path.home() / .claude / hooks`` to
    decide whether a user-scope install is present, so tests must
    redirect that lookup; the env-isolation autouse fixture handles
    HOME/USERPROFILE but not the cached ``Path.home`` classmethod.
    """
    home = tmp_path / '_user_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


def _seed_user_scope_hook(home: Path, sub: str, filename: str) -> Path:
    """Drop the user-scope hook file `~/.claude/hooks/<sub>/<filename>`."""
    hook_dir = home / '.claude' / 'hooks' / sub
    hook_dir.mkdir(parents=True, exist_ok=True)
    hook = hook_dir / filename
    hook.write_text(
        '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
        encoding='utf-8',
    )
    return hook


def _seed_dispatcher(project: Path, dispatcher_name: str, body: str) -> Path:
    """Drop `<project>/.claude/hooks/chains/<dispatcher_name>`."""
    chains = project / '.claude' / 'hooks' / 'chains'
    chains.mkdir(parents=True, exist_ok=True)
    dispatcher = chains / dispatcher_name
    dispatcher.write_text(body, encoding='utf-8')
    return dispatcher


class SplitScopePredicateTests:
    def test_warn_when_dispatcher_names_stem_with_no_project_hook(
        self, fake_home, tmp_path,
    ):
        """User-scope install + dispatcher references stem + project file ABSENT → WARN.

        This is the canonical silent-fail surface: 'everything installed,
        nothing fires'. The dispatcher names ``stop-daecore-write-nudge``
        but cannot resolve it because the project-scope file doesn't
        exist, so the user-scope hook never runs through this dispatcher.
        """
        from daecore.doctor.checks import _check_setup_split_scope

        _seed_user_scope_hook(fake_home, 'stop', 'stop-daecore-write-nudge.js')
        project = tmp_path / 'project'
        _seed_dispatcher(
            project,
            'stop-chain.js',
            "const HOOKS = [\n"
            "  ['stop-daecore-write-nudge', "
            "'../stop/stop-daecore-write-nudge'],\n"
            "];\n",
        )

        _finding = _check_setup_split_scope(project)
        name, status, msg = _finding.name, _finding.status, _finding.message
        assert name == 'setup-split-scope'
        assert status == 'WARN'
        assert 'stop-daecore-write-nudge' in msg
        assert 'stop-chain.js' in msg

    def test_no_warn_when_project_hook_present_alongside_user_hook(
        self, fake_home, tmp_path,
    ):
        """Dual-install case: dispatcher reference RESOLVES at project scope → OK.

        Operator chose user-scope by default but also kept a project
        copy. The dispatcher in ``.claude/hooks/chains/`` finds the
        project-scope hook, so there's no silent-fail; WARN must stay
        off.
        """
        from daecore.doctor.checks import _check_setup_split_scope

        _seed_user_scope_hook(fake_home, 'stop', 'stop-daecore-write-nudge.js')
        project = tmp_path / 'project'
        # Project-scope hook file present at the resolvable path.
        project_hook = project / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        project_hook.parent.mkdir(parents=True, exist_ok=True)
        project_hook.write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        _seed_dispatcher(
            project,
            'stop-chain.js',
            "const HOOKS = [\n"
            "  ['stop-daecore-write-nudge', "
            "'../stop/stop-daecore-write-nudge'],\n"
            "];\n",
        )

        _finding = _check_setup_split_scope(project)
        name, status, msg = _finding.name, _finding.status, _finding.message
        assert name == 'setup-split-scope'
        assert status == 'OK'
        assert 'no scope mismatch detected' in msg

    def test_no_warn_when_dispatcher_has_no_daecore_stems(
        self, fake_home, tmp_path,
    ):
        """Dispatcher with only non-daecore entries doesn't trip the WARN.

        Post-migrate state: operator scrubbed every Daecore stem from
        the dispatcher. The check should not flag based on the layout
        alone — only on dispatcher refs that name a Daecore hook stem.
        """
        from daecore.doctor.checks import _check_setup_split_scope

        _seed_user_scope_hook(fake_home, 'stop', 'stop-daecore-write-nudge.js')
        project = tmp_path / 'project'
        _seed_dispatcher(
            project,
            'stop-chain.js',
            "const HOOKS = [\n"
            "  ['stop-verify-changed', '../stop/stop-verify-changed'],\n"
            "  ['stop-cost-tracker', '../stop/stop-cost-tracker'],\n"
            "];\n",
        )

        _finding = _check_setup_split_scope(project)
        status, msg = _finding.status, _finding.message
        assert status == 'OK'
        assert 'no scope mismatch detected' in msg

    def test_no_warn_when_user_scope_install_absent(self, fake_home, tmp_path):
        """No user-scope hooks installed → check has nothing to flag.

        Even with a dispatcher that names a daecore stem, the check
        intentionally short-circuits when there is no user-scope install
        to disagree with the project-scope hooks.
        """
        from daecore.doctor.checks import _check_setup_split_scope

        # NOTE: no _seed_user_scope_hook call — fake_home has no hooks.
        project = tmp_path / 'project'
        _seed_dispatcher(
            project,
            'stop-chain.js',
            "['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge']\n",
        )

        _finding_4 = _check_setup_split_scope(project)
        _name, status, _msg = _finding_4.name, _finding_4.status, _finding_4.message
        assert status == 'OK'

    def test_warn_message_includes_remediation_hint(self, fake_home, tmp_path):
        """The WARN message must guide operators to the fix."""
        from daecore.doctor.checks import _check_setup_split_scope

        _seed_user_scope_hook(fake_home, 'stop', 'stop-daecore-write-nudge.js')
        project = tmp_path / 'project'
        _seed_dispatcher(
            project,
            'stop-chain.js',
            "['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge']\n",
        )

        _finding_5 = _check_setup_split_scope(project)
        _name, status, msg = _finding_5.name, _finding_5.status, _finding_5.message
        assert status == 'WARN'
        assert 'daecore setup --scope project' in msg
        assert 'Remove stale dispatcher refs' in msg


__all__ = []
