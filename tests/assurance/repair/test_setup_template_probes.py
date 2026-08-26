"""Template-drift behavior used by host repair preconditions."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from daecore.assurance.repair.probes.setup import _template_drift_scan


def _patch_plan(monkeypatch, plans) -> None:
    monkeypatch.setattr(
        "daecore.setup.config.load_setup_config",
        lambda *args, **kwargs: SimpleNamespace(
            daemon_port=7424,
            daemon_bind_host="127.0.0.1",
            codex_approval_mode="approve",
        ),
    )
    monkeypatch.setattr(
        "daecore.setup.render.build_render_params", lambda **kwargs: object()
    )
    monkeypatch.setattr("daecore.setup.plan.build_plan", lambda **kwargs: plans)


def _plan(host, name, action):
    return SimpleNamespace(
        host=host,
        enabled=True,
        planning_error=None,
        items=[
            SimpleNamespace(
                target_path=Path.home() / name,
                merge_plan=SimpleNamespace(action=action),
            )
        ],
    )


def test_claude_owned_hash_churn_is_exempt(monkeypatch) -> None:
    from daecore.setup.merge import MergeAction

    _patch_plan(
        monkeypatch,
        [
            _plan("claude", ".claude.json", MergeAction.CUSTOMIZED),
            _plan("codex", ".codex/config.toml", MergeAction.CUSTOMIZED),
        ],
    )
    scan = _template_drift_scan()

    assert scan.error is None
    assert scan.stale == ()
    assert any("config.toml" in label for label in scan.customized)
    assert not any(
        ".claude.json" in label for label in scan.customized + scan.stale
    )


def test_missing_claude_entry_is_real_drift(monkeypatch) -> None:
    from daecore.setup.merge import MergeAction

    _patch_plan(
        monkeypatch,
        [
            SimpleNamespace(
                host="claude",
                enabled=True,
                planning_error=None,
                items=[
                    SimpleNamespace(
                        target_path=Path.home() / ".claude.json",
                        merge_plan=SimpleNamespace(action=MergeAction.MERGE_KEYS),
                    ),
                    SimpleNamespace(
                        target_path=Path.home() / ".claude/rules/daecore-continuity.md",
                        merge_plan=SimpleNamespace(action=MergeAction.NOOP),
                    ),
                ],
            )
        ],
    )

    assert any(
        ".claude.json" in label for label in _template_drift_scan().stale
    )


def test_detected_but_unowned_host_is_out_of_scope(monkeypatch) -> None:
    """CREATE proves only that an adapter COULD install — not ownership."""
    from daecore.setup.merge import MergeAction

    _patch_plan(
        monkeypatch,
        [_plan("cursor", ".cursor/hooks/daecore-continuity.js", MergeAction.CREATE)],
    )
    scan = _template_drift_scan()

    assert scan.error is None
    assert scan.stale == ()
    assert scan.owned_hosts == ()
