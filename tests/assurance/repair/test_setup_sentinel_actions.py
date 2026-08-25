"""Setup-orphan actions preserve operator bytes and deterministic backups."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from daecore.assurance.repair.actions.contracts import RemediationContext
from daecore.assurance.repair.actions.setup import (
    _remediate_setup_sentinel_orphans,
)


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    yield


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    home = tmp_path / "_home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


def _backup_path(path: Path, content: bytes) -> Path:
    digest = hashlib.sha256(content).hexdigest()[:12]
    return path.with_name(f"{path.name}.daecore-orphan-backup.{digest}")


def _write_current_banner_hook(path: Path) -> None:
    from daecore.sentinel import SentinelKey, render_owned_block

    key = SentinelKey.parse("claude.hooks.session-start-banner")
    assert key is not None
    path.parent.mkdir(parents=True)
    path.write_text(
        render_owned_block(
            key,
            "1",
            "'use strict';\nconsole.log('current');\n",
            comment_prefix="//",
        ),
        encoding="utf-8",
    )


def test_dry_run_reports_backup_and_setup(fake_home, tmp_path):
    banner_hook = fake_home / ".claude/hooks/session/session-daecore-first-banner.js"
    banner_hook.parent.mkdir(parents=True)
    banner_hook.write_text(
        "#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n",
        encoding="utf-8",
    )

    outcome = _remediate_setup_sentinel_orphans(
        RemediationContext(project_root=tmp_path, dry_run=True),
    )

    assert outcome.status == "fixed"
    assert "would back up 1 orphan hook file" in outcome.detail
    assert banner_hook.exists()


def test_backups_orphan_then_reruns_setup(fake_home, monkeypatch, tmp_path):
    banner_hook = fake_home / ".claude/hooks/session/session-daecore-first-banner.js"
    banner_hook.parent.mkdir(parents=True)
    original = b"#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n"
    banner_hook.write_bytes(original)
    monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")

    outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

    assert outcome.status == "fixed"
    assert "backed up 1 orphan hook file" in outcome.detail
    assert banner_hook.exists()
    assert 'claude.hooks.session-start-banner@1' in banner_hook.read_text(encoding='utf-8')
    assert _backup_path(banner_hook, original).read_bytes().startswith(b"#!/usr/bin/env node")


def test_valid_current_sentinel_is_a_noop(fake_home, tmp_path):
    banner_hook = fake_home / ".claude/hooks/session/session-daecore-first-banner.js"
    _write_current_banner_hook(banner_hook)

    outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

    assert outcome.status == "noop"
    assert banner_hook.exists()


def test_blocks_modified_current_sentinel(fake_home, tmp_path):
    banner_hook = fake_home / ".claude/hooks/session/session-daecore-first-banner.js"
    _write_current_banner_hook(banner_hook)
    banner_hook.write_text(
        banner_hook.read_text(encoding="utf-8").replace("current", "modified"),
        encoding="utf-8",
    )

    outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

    assert outcome.status == "prompt-required"
    assert "content_hash_mismatch" in outcome.detail
    assert banner_hook.exists()


def test_restores_orphan_when_setup_fails(fake_home, monkeypatch, tmp_path):
    banner_hook = fake_home / ".claude/hooks/session/session-daecore-first-banner.js"
    banner_hook.parent.mkdir(parents=True)
    original = b"#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n"
    banner_hook.write_bytes(original)
    monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")
    monkeypatch.setattr("daecore.setup.cli.apply_setup_plan", lambda _plan: 7)

    outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

    assert outcome.status == "error"
    assert "setup re-render exited with code 7" in outcome.detail
    assert banner_hook.read_bytes() == original
    assert _backup_path(banner_hook, original).read_bytes() == original


def test_reuses_identical_backup_after_interrupted_setup(fake_home, monkeypatch, tmp_path):
    banner_hook = fake_home / ".claude/hooks/session/session-daecore-first-banner.js"
    banner_hook.parent.mkdir(parents=True)
    original = b"#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n"
    banner_hook.write_bytes(original)
    backup = _backup_path(banner_hook, original)
    backup.write_bytes(original)
    monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")

    outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

    assert outcome.status == "fixed"
    assert backup.read_bytes() == original


def test_blocks_wrong_owner_without_running_setup(fake_home, monkeypatch, tmp_path):
    from daecore.setup import cli as setup_cli

    banner_hook = fake_home / ".claude/hooks/session/session-daecore-first-banner.js"
    banner_hook.parent.mkdir(parents=True)
    banner_hook.write_text(
        "// _daecore_owned: claude.hooks.session-daemon-autostart@1\n'use strict';\n",
        encoding="utf-8",
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(setup_cli, "main", lambda argv: calls.append(argv) or 0)

    outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

    assert outcome.status == "prompt-required"
    assert "expected claude.hooks.session-start-banner" in outcome.detail
    assert calls == []
