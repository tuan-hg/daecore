"""Explicit replacement reaches engines that refuse unapproved edits."""
from dataclasses import dataclass
from pathlib import Path

import pytest

from daecore.setup.execute import apply_plans
from daecore.setup.merge import MergeAction
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine

pytestmark = pytest.mark.usefixtures('host_configuration_authority')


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
    import hashlib

    template = (
        '// _daecore_owned: claude.hooks.stop@1\n'
        "'use strict';\n"
        'console.log("managed");\n'
    )
    engine = WholeFileSentinelEngine('.js')
    created = engine.plan(None, template, '1.0.0', template_hash='aa11bb22')
    target = tmp_path / 'stop-daecore.js'
    engine.apply(target, created)
    edited = target.read_text(encoding='utf-8').replace(
        'console.log("managed");', 'console.log("operator edit");',
    )
    target.write_text(edited, encoding='utf-8', newline='\n')
    customized = engine.plan(
        edited, template, '1.0.0', template_hash='aa11bb22',
    )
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
    assert 'console.log("managed");' in landed
    assert 'operator edit' not in landed
