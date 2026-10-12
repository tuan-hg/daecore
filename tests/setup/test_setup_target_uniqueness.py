"""No two managed rows may claim the same file.

Two plan items pointing at one target make the last write win silently, so
the planner's inputs must be unique and the executor must refuse a plan that
is not — before it writes anything.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.setup.cli import (
    ResolvedSetupPlan,
    StableRelayPlan,
    apply_setup_plan,
)
from daecore.setup.hosts import HOST_KEYS, MANAGED_INTEGRATIONS
from daecore.setup.merge.types import MergeAction, MergePlan
from daecore.setup.plan import HostPlan, PlanItem, build_plan
from daecore.setup.render import build_render_params

pytestmark = pytest.mark.usefixtures('host_configuration_authority')


@dataclass
class _WritingEngine:
    name: str = 'writing-engine'

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        path.write_text(plan.payload or '', encoding='utf-8')


def _replacement(target: Path, payload: str) -> PlanItem:
    return PlanItem(
        target_path=target,
        engine=_WritingEngine(),
        template_text=payload,
        template_hash='test',
        merge_plan=MergePlan(
            action=MergeAction.CUSTOMIZED,
            target_path=target,
            payload=payload,
        ),
        expected_exists=True,
        expected_content_hash=hashlib.sha256(target.read_bytes()).hexdigest(),
    )


def _normalised(paths) -> list[str]:
    return [os.path.normcase(str(path.resolve(strict=False))) for path in paths]


def test_duplicate_target_plan_is_refused_before_first_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / 'config.json'
    target.write_text('original', encoding='utf-8')
    plan = ResolvedSetupPlan(
        options=SimpleNamespace(refresh_templates=True, force=True),
        host_plans=(HostPlan(
            host='test',
            enabled=True,
            items=[
                _replacement(target, 'first replacement'),
                _replacement(target, 'second replacement'),
            ],
        ),),
        relay=StableRelayPlan(
            source=None,
            destination=tmp_path / 'relay.py',
            needs_write=False,
            applicable=False,
        ),
    )

    assert apply_setup_plan(plan) == 1
    # The duplicate is the refusal, not an unrelated lease or uninstall gate.
    assert 'targets the same file more than once' in capsys.readouterr().err
    assert target.read_text(encoding='utf-8') == 'original'


def test_every_managed_target_is_claimed_by_exactly_one_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hosts share a user home, and two of them ship a markdown surface, so
    overlap is a live possibility rather than a theoretical one."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex'))
    monkeypatch.setenv('COPILOT_HOME', str(tmp_path / 'copilot'))

    declared = _normalised(
        path
        for integration in MANAGED_INTEGRATIONS
        for artifact in integration.artifacts
        for path in integration.artifact_paths(artifact)
    )
    planned = _normalised(
        item.target_path
        for host_plan in build_plan(
            enabled_hosts=dict.fromkeys(HOST_KEYS, True),
            render_params=build_render_params(daecore_version='test'),
        )
        if host_plan.enabled
        for item in host_plan.items
    )

    assert len(declared) == len(set(declared))
    assert sorted(planned) == sorted(declared)
