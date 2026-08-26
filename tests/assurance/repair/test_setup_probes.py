"""Static setup-layer repair probes.

The static host-wiring probes (the plan-engine template-drift scan, the static
Codex transport check, sentinel classification) report drift-or-nothing;
`_check_host_templates` composes them into a single user-scope row. All
supported host integration is user-scoped, so the managed surface is one
bucket no matter how many workspaces are registered. The tests construct
realistic on-disk scenarios in `tmp_path` and verify the right findings are
emitted. Companion to `test_setup_merge.py`; same fixture style.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.assurance.repair.probes.setup import (  # noqa: E402,I001
    _check_host_templates,
    _TemplateDriftScan,
)


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Redirect every user-scoped host root to an empty fake home.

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


def _empty_scan() -> _TemplateDriftScan:
    return _TemplateDriftScan(owned_hosts=('claude',))


@pytest.fixture
def no_template_drift(monkeypatch):
    """Pin the plan-engine scan empty so composite tests isolate other arms."""
    from daecore.assurance.repair.probes import setup as checks_mod

    monkeypatch.setattr(checks_mod, '_template_drift_scan', _empty_scan)


def _pin_scan(monkeypatch, scan: _TemplateDriftScan) -> None:
    """Replace the plan-engine scan with a fixed verdict (it takes no args)."""
    from daecore.assurance.repair.probes import setup as checks_mod

    monkeypatch.setattr(checks_mod, '_template_drift_scan', lambda: scan)


def _managed_script(fake_home: Path) -> Path:
    """The one managed whole-file script path under the fake home."""
    from daecore.setup.sentinel_drift import iter_whole_file_targets

    targets = iter_whole_file_targets()
    assert len(targets) == 1, f'unexpected whole-file inventory: {targets}'
    path = targets[0][0]
    assert path.is_relative_to(fake_home), path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _break_codex_transport(fake_home: Path) -> None:
    """Leave a Codex config the Codex CLI cannot launch the server from."""
    config = fake_home / '.codex' / 'config.toml'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        '[mcp_servers.daecore.env]\n'
        "DAECORE_DAEMON_PORT = '7424'\n",
        encoding='utf-8',
    )


class HostTemplatesComposeTests:
    """`_check_host_templates` — one composed row + arm payloads."""

    def test_healthy_install_renders_one_ok_row(
        self, fake_home, tmp_path, no_template_drift,
    ):
        rows = _check_host_templates()
        assert len(rows) == 1
        assert rows[0].status == 'OK'
        assert 'claude' in rows[0].message
        assert 'current' in rows[0].message

    def test_no_owned_hosts_is_skip(self, fake_home, tmp_path, monkeypatch):
        _pin_scan(monkeypatch, _TemplateDriftScan())
        rows = _check_host_templates()
        assert len(rows) == 1
        assert rows[0].status == 'SKIP'
        assert 'no Daecore-owned host files installed' in rows[0].message

    def test_setup_layer_unimportable_is_one_skip_row(
        self, fake_home, tmp_path, monkeypatch,
    ):
        _pin_scan(
            monkeypatch, _TemplateDriftScan(unavailable='ImportError: setup gone'),
        )
        rows = _check_host_templates()
        assert len(rows) == 1
        assert rows[0].status == 'SKIP'
        assert 'not importable' in rows[0].message

    def test_a_plan_build_failure_is_a_warn_not_a_crash(
        self, fake_home, tmp_path, monkeypatch,
    ):
        """A broken plan is unknown drift, not proven health: it must be loud."""
        _pin_scan(monkeypatch, _TemplateDriftScan(error='ValueError: bad config'))
        rows = _check_host_templates()
        assert len(rows) == 1
        assert rows[0].status == 'WARN'
        assert 'could not compute setup plan' in rows[0].message
        assert 'ValueError: bad config' in rows[0].message
        assert rows[0].payload == {'arms': ['template-drift']}

    def test_stale_drift_reports_once_across_workspaces(
        self, fake_home, tmp_path, monkeypatch,
    ):
        """The managed surface is user-scoped: the row does not scale with
        registered workspaces, and `targets` only gates applicability."""
        _pin_scan(monkeypatch, _TemplateDriftScan(
            stale=('[claude] ~/.claude/rules/daecore-continuity.md',),
            owned_hosts=('claude',),
        ))
        rows = _check_host_templates()
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'WARN'
        assert row.workspace is None and row.workspace_id is None
        assert row.message.count('daecore-continuity.md') == 1
        assert row.payload == {'arms': ['template-drift']}
        assert '--refresh-templates' in row.message

    def test_customized_only_drift_is_info_with_an_acknowledgement_path(
        self, fake_home, tmp_path, monkeypatch,
    ):
        """A hand-edited daecore region is a legitimate operator state.

        Rendering it WARN would demand a convergence only discarding the
        operator's edits could deliver, so it renders INFO and points at
        `setup --check` rather than at a refresh.
        """
        _pin_scan(monkeypatch, _TemplateDriftScan(
            customized=('[codex] ~/.codex/AGENTS.md',),
            owned_hosts=('codex',),
        ))
        rows = _check_host_templates()
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'INFO'
        assert 'operator-customized' in row.message
        assert 'daecore setup --check' in row.message
        assert '--refresh-templates' not in row.message
        assert row.payload == {'arms': ['template-customized']}

    def test_customized_beside_stale_folds_into_the_refresh_warn(
        self, fake_home, tmp_path, monkeypatch,
    ):
        """The INFO shortcut applies only when nothing else is wrong."""
        _pin_scan(monkeypatch, _TemplateDriftScan(
            stale=('[claude] ~/.claude.json',),
            customized=('[codex] ~/.codex/AGENTS.md',),
            owned_hosts=('claude', 'codex'),
        ))
        rows = _check_host_templates()
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'WARN'
        assert 'AGENTS.md (customized)' in row.message
        assert '--refresh-templates' in row.message
        assert row.payload == {'arms': ['template-customized', 'template-drift']}

    def test_orphaned_script_reports_once_with_the_auto_arm(
        self, fake_home, tmp_path, no_template_drift,
    ):
        """The 2026-05-14 silent-fail class — pre-marker install lingering."""
        script = _managed_script(fake_home)
        script.write_text(
            "#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n",
            encoding='utf-8',
        )
        rows = _check_host_templates()
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'WARN'
        assert row.message.count(script.name) == 1
        assert 'daecore setup' in row.message
        assert row.payload == {'arms': ['sentinel-orphans']}

    def test_wrong_sentinel_key_surfaces_detail(
        self, fake_home, tmp_path, no_template_drift,
    ):
        script = _managed_script(fake_home)
        script.write_text(
            '// _daecore_owned: cursor.hooks.session-daemon-autostart@1\n'
            "'use strict';\nconsole.log('wrong owner');\n",
            encoding='utf-8',
        )
        rows = _check_host_templates()
        assert len(rows) == 1
        assert 'expected cursor.hooks.continuity' in rows[0].message

    def test_a_transportless_codex_config_is_a_fail_row(
        self, fake_home, tmp_path, no_template_drift,
    ):
        """Codex refuses to launch a server whose base table has no transport,
        so this is operationally broken, not merely drifted."""
        _break_codex_transport(fake_home)
        rows = _check_host_templates()
        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'FAIL'
        assert 'no transport' in row.message
        assert row.payload == {'arms': ['codex-config']}

    def test_mixed_arms_fold_into_one_row_at_the_worst_status(
        self, fake_home, tmp_path, no_template_drift,
    ):
        """One fixture, two arms: the marker-less owned script is a sentinel
        issue and the transportless Codex config is a hard failure. Both are
        user-scope facts, so they compose into a single row whose status is
        the worst arm and whose payload names every arm."""
        _break_codex_transport(fake_home)
        script = _managed_script(fake_home)
        script.write_text('// marker intentionally absent\n', encoding='utf-8')

        rows = _check_host_templates()

        assert len(rows) == 1
        row = rows[0]
        assert row.status == 'FAIL'
        assert row.payload == {'arms': ['codex-config', 'sentinel-orphans']}
        assert 'no transport' in (row.detail or row.message)
        assert script.name in (row.detail or row.message)
