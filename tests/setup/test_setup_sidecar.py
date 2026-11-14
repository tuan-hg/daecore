"""CUSTOMIZED .new sidecar regression coverage.

Covers the apply_plans sidecar contract:
  - sidecar_customized=False, skip_customized=True → CUSTOMIZED skipped (legacy)
  - sidecar_customized=False, skip_customized=False → CUSTOMIZED overwritten
    (`--force` convergence — the path `daecore update` uses)
  - sidecar_customized=True → CUSTOMIZED writes <target>.new, target untouched
  - sidecar overrides skip when both flags set
  - missing payload on CUSTOMIZED plan → failed outcome (defensive)
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup.execute import apply_plans  # noqa: E402
from daecore.setup.interaction import print_apply_report  # noqa: E402
from daecore.setup.merge.types import MergeAction, MergePlan  # noqa: E402
from daecore.setup.plan import HostPlan, PlanItem  # noqa: E402


@dataclass
class _FakeEngine:
    name: str = 'fake-engine'

    def apply(self, path, plan, *, preimage):
        # The sidecar path must intercept CUSTOMIZED plans before the
        # merge engine writes to the target path.
        path.write_text(plan.payload or '', encoding='utf-8')


def _item(target: Path, plan: MergePlan) -> PlanItem:
    exists = target.exists()
    return PlanItem(
        target_path=target, merge_plan=plan, engine=_FakeEngine(),
        template_text=plan.payload or '', template_hash='aa11bb22',
        expected_exists=exists,
        expected_content_hash=hashlib.sha256(target.read_bytes()).hexdigest() if exists else None,
    )


def _customized_item(target: Path, payload: str) -> PlanItem:
    plan = MergePlan(
        action=MergeAction.CUSTOMIZED,
        target_path=target,
        payload=payload,
        rationale='customised since install',
    )
    return _item(target, plan)


def _orphan_item(target: Path) -> PlanItem:
    plan = MergePlan(
        action=MergeAction.ORPHAN_FILE_NO_MARKER,
        target_path=target,
        payload='would overwrite',
        rationale='refusing to overwrite',
    )
    return _item(target, plan)


def _host_plan(items: list[PlanItem]) -> list[HostPlan]:
    return [HostPlan('cursor', True, items)]


class SidecarBehaviorTests:
    @pytest.mark.parametrize('kind', ['file', 'hardlink', 'symlink'])
    def test_existing_sidecar_is_never_followed_or_overwritten(self, tmp_path, kind):
        target = tmp_path / 'config.json'
        target.write_text('customized')
        protected = tmp_path / 'private'
        protected.write_text('keep private bytes')
        sidecar = target.with_name(target.name + '.new')
        if kind == 'file':
            sidecar.write_text('earlier review')
        elif kind == 'hardlink':
            sidecar.hardlink_to(protected)
        else:
            try:
                sidecar.symlink_to(protected)
            except OSError as exc:
                pytest.skip(f'symlink unavailable: {exc}')
        before = sidecar.read_bytes()
        report = apply_plans(_host_plan([_customized_item(target, 'new private config')]), sidecar_customized=True)
        assert report.failed == 1 and report.sidecars == 0
        assert sidecar.read_bytes() == before
        assert target.read_text() == 'customized'
        assert protected.read_text() == 'keep private bytes'

    def test_sidecar_writes_new_file_alongside_customized(self, tmp_path):
        target = tmp_path / 'config.json'
        target.write_text('{"user_edits": true}', encoding='utf-8')
        item = _customized_item(target, '{"daecore_template": true}')

        report = apply_plans(
            _host_plan([item]),
            sidecar_customized=True,
        )
        assert report.failed == 0
        assert report.sidecars == 1
        # Customized file is untouched.
        assert target.read_text(encoding='utf-8') == '{"user_edits": true}'
        # Sidecar landed with the template payload.
        sidecar = target.with_name(target.name + '.new')
        assert sidecar.exists()
        assert sidecar.read_text(encoding='utf-8') == '{"daecore_template": true}'

    def test_sidecar_overrides_skip_when_both_flags_set(self, tmp_path):
        target = tmp_path / 'config.json'
        target.write_text('old', encoding='utf-8')
        item = _customized_item(target, 'new')

        report = apply_plans(
            _host_plan([item]),
            skip_customized=True,
            sidecar_customized=True,
        )
        assert report.sidecars == 1
        assert (target.with_name(target.name + '.new')).exists()

    def test_skip_customized_legacy_behavior_preserved(self, tmp_path):
        target = tmp_path / 'config.json'
        target.write_text('old', encoding='utf-8')
        item = _customized_item(target, 'new')

        report = apply_plans(
            _host_plan([item]),
            skip_customized=True,
            sidecar_customized=False,
        )
        # No sidecar; CUSTOMIZED is skipped with a status message.
        assert report.sidecars == 0
        assert not (target.with_name(target.name + '.new')).exists()
        outcome = report.outcomes[0]
        assert outcome.status == 'skipped'
        assert '--refresh-templates' in (outcome.error or '')

    def test_an_approved_refresh_overwrites_customized_when_skip_disabled(self, tmp_path):
        # `daecore update` passes exact ownership-derived hosts with
        # `--refresh-templates --yes`, which sets
        # skip_customized=False + sidecar_customized=False so a CUSTOMIZED
        # (unmarked, colliding) block is CONVERGED (overwritten to the template) rather
        # than skipped or sidecar'd. This is the apply-layer behavior that makes
        # `update` self-heal template drift instead of deferring to a manual
        # `--refresh-templates`.
        target = tmp_path / 'config.json'
        target.write_text('old user-diverged block', encoding='utf-8')
        item = _customized_item(target, 'daecore template block')

        report = apply_plans(
            _host_plan([item]),
            skip_customized=False,
            sidecar_customized=False,
        )
        assert report.failed == 0
        assert report.sidecars == 0
        # No sidecar; the target itself is converged to the template payload.
        assert not (target.with_name(target.name + '.new')).exists()
        assert target.read_text(encoding='utf-8') == 'daecore template block'
        assert report.outcomes[0].status == 'written'

    def test_missing_payload_yields_failed_outcome(self, tmp_path):
        target = tmp_path / 'config.json'
        target.write_text('old', encoding='utf-8')
        plan = MergePlan(
            action=MergeAction.CUSTOMIZED,
            target_path=target,
            payload=None,
        )
        item = _item(target, plan)

        report = apply_plans(
            _host_plan([item]),
            sidecar_customized=True,
        )
        assert report.failed == 1
        assert 'no payload' in (report.outcomes[0].error or '').lower()
        assert not (target.with_name(target.name + '.new')).exists()

    def test_orphan_file_no_marker_is_skipped_not_written(self, tmp_path):
        target = tmp_path / 'hook.js'
        target.write_text('user-owned', encoding='utf-8')
        report = apply_plans(_host_plan([_orphan_item(target)]))

        assert report.written == 0
        assert report.failed == 0
        outcome = report.outcomes[0]
        assert outcome.status == 'skipped'
        assert 'refusing to overwrite' in (outcome.error or '')
        assert target.read_text(encoding='utf-8') == 'user-owned'


class ApplyReportSidecarsAccessorTests:
    def test_sidecars_property_counts_only_sidecar_outcomes(self, tmp_path):
        # Two CUSTOMIZED items with payload → two sidecars.
        targets = [tmp_path / f'config-{i}.json' for i in range(2)]
        for target in targets:
            target.write_text('user', encoding='utf-8')
        items = [
            _customized_item(target, f'payload-{i}')
            for i, target in enumerate(targets)
        ]
        report = apply_plans(_host_plan(items), sidecar_customized=True)
        assert report.sidecars == 2

    def test_apply_report_prints_sidecar_count(self, tmp_path, capsys):
        target = tmp_path / 'config.json'
        target.write_text('user', encoding='utf-8')
        report = apply_plans(
            _host_plan([_customized_item(target, 'template')]),
            sidecar_customized=True,
        )

        print_apply_report(report)

        out = capsys.readouterr().out
        assert 'APPLY summary:' in out
        assert 'sidecars=1' in out
