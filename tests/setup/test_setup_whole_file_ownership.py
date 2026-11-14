"""Daecore restores its own whole-file content, and only its own.

The whole-file engine now owns exactly one managed target — the Cursor
continuity hook script — so its ownership judgements are what stands between
an operator's edited or foreign script and a blind overwrite.
"""
from __future__ import annotations

import hashlib

import pytest

from daecore.setup.execute import apply_plans
from daecore.setup.merge.types import MergeAction
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine
from daecore.setup.plan import HostPlan, PlanItem
from tests._helpers.setup_targets import on_disk

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

_TEMPLATE = (
    '// _daecore_owned: cursor.hooks.continuity@1\n'
    "'use strict';\n"
    'const CONSTITUTION = "managed";\n'
)


def test_an_ordinary_apply_restores_an_edited_owned_script(tmp_path):
    """An edit inside a file Daecore's header owns is put back without any flag."""
    engine = WholeFileSentinelEngine('.js')
    target = tmp_path / 'daecore-continuity.js'
    engine.apply(target, engine.plan(None, _TEMPLATE, '1.0.0', template_hash='aa11bb22'), preimage=on_disk(target))
    edited = target.read_text(encoding='utf-8').replace('"managed"', '"operator edit"')
    target.write_text(edited, encoding='utf-8', newline='\n')
    restored = engine.plan(edited, _TEMPLATE, '1.0.0', template_hash='aa11bb22')
    assert restored.action is MergeAction.STALE_REFRESH
    item = PlanItem(
        target_path=target,
        merge_plan=restored,
        engine=engine,
        template_text=_TEMPLATE,
        template_hash='aa11bb22',
        expected_exists=True,
        expected_content_hash=hashlib.sha256(target.read_bytes()).hexdigest(),
    )

    report = apply_plans([HostPlan('cursor', True, [item])])

    landed = target.read_text(encoding='utf-8')
    assert report.failed == 0
    assert report.outcomes[0].status == 'written'
    assert 'const CONSTITUTION = "managed";' in landed
    assert 'operator edit' not in landed


def test_a_file_owned_by_another_sentinel_is_never_replaced(tmp_path):
    """Restoring Daecore's own files must not hand the engine somebody else's
    owned script, even under an approved refresh."""
    engine = WholeFileSentinelEngine('.js')
    target = tmp_path / 'daecore-continuity.js'
    foreign = "// _daecore_owned: someone.else@1\nrun();\n"
    target.write_text(foreign, encoding='utf-8', newline='\n')

    plan = engine.plan(foreign, _TEMPLATE, '1.0.0', template_hash='aa11bb22')

    assert plan.action is MergeAction.ORPHAN_FILE_NO_MARKER
    assert plan.payload is None
    report = apply_plans(
        [HostPlan('cursor', True, [PlanItem(
            target_path=target, merge_plan=plan, engine=engine,
            template_text=_TEMPLATE, template_hash='aa11bb22',
        )])],
        skip_customized=False,
        sidecar_customized=False,
    )
    assert report.outcomes[0].status == 'skipped'
    assert target.read_text(encoding='utf-8') == foreign
