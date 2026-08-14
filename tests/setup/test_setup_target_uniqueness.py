"""Setup target ownership and plan-uniqueness regression coverage."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.setup.cli import (
    ResolvedSetupPlan,
    StableRelayPlan,
    _apply_setup_plan_locked,
)
from daecore.setup.config import SetupConfig
from daecore.setup.detection import detect_all
from daecore.setup.merge import MergeAction, MergePlan
from daecore.setup.plan import HostPlan, PlanItem, build_plan
from daecore.setup.render import build_render_params

pytestmark = pytest.mark.usefixtures('host_configuration_authority')


@dataclass
class _WritingEngine:
    name: str = 'writing-engine'

    def apply(self, path: Path, plan: MergePlan) -> None:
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


def test_duplicate_target_plan_is_refused_before_first_write(tmp_path: Path) -> None:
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

    assert _apply_setup_plan_locked(plan) == 1
    assert target.read_text(encoding='utf-8') == 'original'


def test_user_host_files_are_not_replanned_as_project_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / 'home'
    claude_instructions = fake_home / '.claude' / 'CLAUDE.md'
    claude_instructions.parent.mkdir(parents=True)
    claude_instructions.write_text('user instructions\n', encoding='utf-8')
    codex_config = fake_home / '.codex' / 'config.toml'
    codex_config.parent.mkdir(parents=True)
    codex_config.write_text(
        "[mcp_servers.daecore]\ncommand = 'daecore'\n",
        encoding='utf-8',
    )
    cursor_mcp = fake_home / '.cursor' / 'mcp.json'
    cursor_mcp.parent.mkdir(parents=True)
    cursor_mcp.write_text(
        json.dumps({'mcpServers': {'daecore': {'command': 'daecore'}}}),
        encoding='utf-8',
    )
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))
    monkeypatch.setenv('CODEX_HOME', str(fake_home / '.codex'))

    plans = build_plan(
        signals=detect_all(fake_home),
        enabled_hosts={
            'agents_md': True,
            'claude_md': True,
            'claude': True,
            'codex': True,
            'cursor': True,
            'copilot': True,
        },
        setup_config=SetupConfig(),
        render_params=build_render_params(daecore_version='test'),
        project_root=fake_home,
    )
    targets = [
        os.path.normcase(str(item.target_path.resolve(strict=False)))
        for host_plan in plans if host_plan.enabled
        for item in host_plan.items
    ]

    assert len(targets) == len(set(targets))
