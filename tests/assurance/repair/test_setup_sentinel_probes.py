"""A correctly installed script must not be classified as an orphan.

The sentinel-orphan assurance recipe is automatic-safe: it backs the file up
to `*.daecore-orphan-backup` and re-renders it. A false positive in the sentinel
classifier therefore rewrites correctly-installed scripts on a HEALTHY install,
with no operator confirmation.

These tests pin both sides of that boundary: setup renders the owned file, then
the read-only sentinel probe must accept the exact installed bytes. The target
path, its packaged template, and its ownership key all come from the host
inventory rather than being restated here, so a renamed artifact cannot leave
the probe guarding a path nothing installs.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.setup import template_root
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine
from daecore.setup.sentinel_drift import (
    collect_setup_sentinel_issues,
    iter_whole_file_targets,
)


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Point every user-scoped host root at an empty fake home.

    Patching `Path.home()` alone is not enough: the Codex and Copilot roots
    honour `CODEX_HOME` / `COPILOT_HOME`, so on a machine that sets either the
    composed probe would read the operator's real configuration instead.
    """
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    monkeypatch.delenv('CODEX_HOME', raising=False)
    monkeypatch.delenv('COPILOT_HOME', raising=False)
    return home


def _managed_script_target():
    """The single managed whole-file script target, from the live inventory."""
    targets = iter_whole_file_targets()
    assert len(targets) == 1, f'unexpected whole-file inventory: {targets}'
    return targets[0]


def _install_engine_rendered_script() -> Path:
    """Write the exact bytes the setup engine would install."""
    path, artifact = _managed_script_target()
    template = (template_root() / artifact.template).read_text(encoding='utf-8')
    plan = WholeFileSentinelEngine(path.suffix).plan(
        None, template, '0.1.0', template_hash='1234abcd',
    )
    assert plan.payload is not None, 'the engine produced no payload to install'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.payload, encoding='utf-8')
    return path


def test_an_engine_rendered_script_reports_no_sentinel_issue(fake_home):
    """The guard: a healthy install must produce nothing to repair.

    If this goes red, `doctor --fix` backs up and rewrites a correct file
    through an automatic-safe repair.
    """
    _install_engine_rendered_script()

    assert collect_setup_sentinel_issues() == []


def test_the_repair_arm_stays_dormant_on_a_healthy_install(fake_home, tmp_path):
    """Same property, stated where the consequence lives.

    `_check_host_templates` must not raise a `sentinel-orphans` arm for a
    correctly-installed script — that arm selects the automatic-safe recipe.
    """
    from daecore.assurance.repair.probes.setup import _check_host_templates

    _install_engine_rendered_script()

    rows = _check_host_templates()

    for row in rows:
        arms = (row.payload or {}).get('arms', ()) if isinstance(row.payload, dict) else ()
        assert 'sentinel-orphans' not in arms, (
            f'a healthy install raised the approval-free repair arm: {row.message}'
        )


def test_a_genuinely_orphaned_script_is_still_caught(fake_home):
    """The negative half: the guard must not be vacuous.

    A file at a Daecore-owned path carrying no parseable ownership line is the
    silent-fail surface the check exists for — the install engine cannot
    recognise it as Daecore-owned, so it can never upgrade it.
    """
    path, _artifact = _managed_script_target()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("console.log('hand-written, no sentinel');\n", encoding='utf-8')

    issues = collect_setup_sentinel_issues()

    # Pinned to THIS file, so the healthy test above cannot be passing merely
    # because the classifier returns nothing for everything.
    assert issues, 'an unsentinelled file at an owned path was not flagged'
    assert any(issue.path == path for issue in issues)
