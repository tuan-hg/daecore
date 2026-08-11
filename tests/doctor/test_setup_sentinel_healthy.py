"""A correctly-installed hook must not be classified as an orphan.

`sentinel-orphans` is in ``HOST_TEMPLATE_AUTO_ARMS``, so a `host-templates`
row whose only arm is that one is downgraded from PROMPT to AUTO — an
approval-free repair. `_remediate_host_templates` then backs the file up to
`*.daecore-orphan-backup` and re-renders it. A false positive in the sentinel
classifier therefore rewrites correctly-installed hooks on a HEALTHY install,
with no operator confirmation.

The classifier is the single guard against that, and it had no direct test in
the repo: the consolidation's `test_healthy_install_renders_one_ok_row` uses a
home with zero hook files, so it never reaches the healthy branch, and the
`test_setup_merge.py` coverage exercises `WholeFileSentinelEngine.plan`, which
is the writing side rather than the reading side.

Sibling of `test_doctor_setup_checks.py`, which sits at its recorded size
baseline.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.doctor.setup_drift import collect_setup_sentinel_issues
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine

_TEMPLATE = (
    '#!/usr/bin/env node\n'
    '// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} '
    'content_hash:{{installed_hash}}\n'
    '// _daecore_owned: claude.hooks.session-start-banner@1\n'
    "console.log('ok');\n"
)


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


@pytest.fixture
def project(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    return root


def _install_engine_rendered_hook(home: Path) -> Path:
    """Write the exact bytes the setup engine would install."""
    hook = home / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js'
    hook.parent.mkdir(parents=True, exist_ok=True)
    plan = WholeFileSentinelEngine('.js').plan(
        None, _TEMPLATE, '0.1.0', template_hash='1234abcd',
    )
    assert plan.payload is not None, 'the engine produced no payload to install'
    hook.write_text(plan.payload, encoding='utf-8')
    return hook


def test_an_engine_rendered_hook_reports_no_sentinel_issue(fake_home, project):
    """The guard: a healthy install must produce nothing to repair.

    If this goes red, `doctor --fix` backs up and rewrites a correct hook
    without asking, because the arm is on the AUTO tier.
    """
    _install_engine_rendered_hook(fake_home)

    assert collect_setup_sentinel_issues(project) == []


def test_the_repair_arm_stays_dormant_on_a_healthy_install(fake_home, project):
    """Same property, stated where the consequence lives.

    `_check_host_templates` must not raise a `sentinel-orphans` arm for a
    correctly-installed hook — that arm is what grants the approval-free tier.
    """
    from daecore.doctor.checks._common import WorkspaceTarget
    from daecore.doctor.checks.setup_drift import _check_host_templates

    _install_engine_rendered_hook(fake_home)

    rows = _check_host_templates([WorkspaceTarget(root=project)])

    for row in rows:
        arms = (row.payload or {}).get('arms', ()) if isinstance(row.payload, dict) else ()
        assert 'sentinel-orphans' not in arms, (
            f'a healthy install raised the approval-free repair arm: {row.message}'
        )


def test_a_genuinely_orphaned_hook_is_still_caught(fake_home, project):
    """The negative half: the guard must not be vacuous.

    A file at a Daecore-owned path carrying no parseable ownership line is the
    silent-fail surface the check exists for — the install engine cannot
    recognise it as Daecore-owned, so it can never upgrade it.
    """
    hook = fake_home / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js'
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text("console.log('hand-written, no sentinel');\n", encoding='utf-8')

    issues = collect_setup_sentinel_issues(project)

    # Pinned to THIS file, so the healthy test above cannot be passing merely
    # because the classifier returns nothing for everything.
    assert issues, 'an unsentinelled file at an owned path was not flagged'
    assert any(issue.path == hook for issue in issues)
