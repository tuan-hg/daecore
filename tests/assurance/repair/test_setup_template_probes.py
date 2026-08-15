"""Template-drift behavior used by host repair preconditions."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from daecore.assurance.repair.probes.setup import _template_drift_scan


def _patch_plan(monkeypatch, plans) -> None:
    from daecore.setup.cli import HOST_NAMES

    monkeypatch.setattr(
        "daecore.setup.config.load_setup_config",
        lambda *args, **kwargs: SimpleNamespace(
            daemon_port=7424,
            daemon_bind_host="127.0.0.1",
            codex_approval_mode="approve",
        ),
    )
    monkeypatch.setattr(
        "daecore.setup.detection.detect_all",
        lambda *args, **kwargs: {
            host: SimpleNamespace(detected=True) for host in HOST_NAMES
        },
    )
    monkeypatch.setattr(
        "daecore.setup.render.build_render_params", lambda **kwargs: object()
    )
    monkeypatch.setattr("daecore.setup.plan.build_plan", lambda **kwargs: plans)


def _plan(host, name, action):
    return SimpleNamespace(
        host=host,
        enabled=True,
        items=[
            SimpleNamespace(
                target_path=Path.home() / name,
                merge_plan=SimpleNamespace(action=action),
            )
        ],
    )


def test_claude_owned_hash_churn_is_exempt(monkeypatch, tmp_path) -> None:
    from daecore.setup.merge import MergeAction

    _patch_plan(
        monkeypatch,
        [
            _plan("claude", ".claude.json", MergeAction.CUSTOMIZED),
            _plan("codex", ".codex/config.toml", MergeAction.CUSTOMIZED),
        ],
    )
    scan = _template_drift_scan(tmp_path)

    assert scan.error is None
    assert scan.user_stale == ()
    assert any("config.toml" in label for label in scan.user_customized)
    assert not any(
        ".claude.json" in label
        for label in scan.user_customized + scan.user_stale
    )


def test_missing_claude_entry_is_real_drift(monkeypatch, tmp_path) -> None:
    from daecore.setup.merge import MergeAction

    _patch_plan(
        monkeypatch,
        [
            SimpleNamespace(
                host="claude",
                enabled=True,
                items=[
                    SimpleNamespace(
                        target_path=Path.home() / ".claude.json",
                        merge_plan=SimpleNamespace(action=MergeAction.MERGE_KEYS),
                    ),
                    SimpleNamespace(
                        target_path=Path.home() / ".claude/CLAUDE.md",
                        merge_plan=SimpleNamespace(action=MergeAction.NOOP),
                    ),
                ],
            )
        ],
    )

    assert any(
        ".claude.json" in label for label in _template_drift_scan(tmp_path).user_stale
    )


def test_detected_but_unowned_host_is_out_of_scope(monkeypatch, tmp_path) -> None:
    from daecore.setup.merge import MergeAction

    _patch_plan(
        monkeypatch,
        [_plan("cursor", ".cursor/rules/daecore.mdc", MergeAction.CREATE)],
    )
    scan = _template_drift_scan(tmp_path)

    assert scan.error is None
    assert scan.user_stale == ()
    assert scan.project_stale == ()
