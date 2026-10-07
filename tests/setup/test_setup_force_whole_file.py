"""Explicit replacement reaches engines that refuse unapproved edits.

The whole-file engine now owns exactly one managed target — the Cursor
continuity hook script — so its ownership judgements are what stands between
an operator's edited or foreign script and a blind overwrite.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pytest

from daecore.setup.execute import apply_plans
from daecore.setup.merge.types import MergeAction
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine
from tests._helpers.setup_targets import on_disk

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

_TEMPLATE = (
    '// _daecore_owned: cursor.hooks.continuity@1\n'
    "'use strict';\n"
    'const CONSTITUTION = "managed";\n'
)


@dataclass
class _Item:
    target_path: Path
    merge_plan: object
    engine: object
    expected_exists: bool = True
    expected_content_hash: str | None = None
    preimage_error: str | None = None


@dataclass
class _Host:
    items: list
    enabled: bool = True


def test_force_authorizes_a_real_whole_file_engine_replacement(tmp_path):
    """Executor approval must not weaken the engine's direct-call guard."""
    engine = WholeFileSentinelEngine('.js')
    target = tmp_path / 'daecore-continuity.js'
    engine.apply(target, engine.plan(None, _TEMPLATE, '1.0.0', template_hash='aa11bb22'), preimage=on_disk(target))
    edited = target.read_text(encoding='utf-8').replace('"managed"', '"operator edit"')
    target.write_text(edited, encoding='utf-8', newline='\n')
    customized = engine.plan(edited, _TEMPLATE, '1.0.0', template_hash='aa11bb22')
    assert customized.action is MergeAction.CUSTOMIZED
    item = _Item(
        target_path=target,
        merge_plan=customized,
        engine=engine,
        expected_content_hash=hashlib.sha256(target.read_bytes()).hexdigest(),
    )

    report = apply_plans(
        [_Host([item])], skip_customized=False, sidecar_customized=False,
    )

    landed = target.read_text(encoding='utf-8')
    assert report.failed == 0
    assert report.outcomes[0].status == 'written'
    assert 'const CONSTITUTION = "managed";' in landed
    assert 'operator edit' not in landed


def test_a_file_owned_by_another_sentinel_is_never_force_replaced(tmp_path):
    """`--force` widens approval for Daecore's own edited files; it must not
    hand the engine somebody else's owned script."""
    engine = WholeFileSentinelEngine('.js')
    target = tmp_path / 'daecore-continuity.js'
    foreign = "// _daecore_owned: someone.else@1\nrun();\n"
    target.write_text(foreign, encoding='utf-8', newline='\n')

    plan = engine.plan(foreign, _TEMPLATE, '1.0.0', template_hash='aa11bb22')

    assert plan.action is MergeAction.ORPHAN_FILE_NO_MARKER
    assert plan.payload is None
    report = apply_plans(
        [_Host([_Item(target_path=target, merge_plan=plan, engine=engine)])],
        skip_customized=False,
        sidecar_customized=False,
    )
    assert report.outcomes[0].status == 'skipped'
    assert target.read_text(encoding='utf-8') == foreign
