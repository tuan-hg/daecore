"""CUSTOMIZED .new sidecar regression coverage.

Covers the apply_plans sidecar contract:
  - sidecar_customized=False, skip_customized=True → CUSTOMIZED skipped (legacy)
  - sidecar_customized=False, skip_customized=False → CUSTOMIZED overwritten
    (`--force` convergence — the path `daecore update` uses)
  - sidecar_customized=True → CUSTOMIZED writes <target>.new, target untouched
  - sidecar overrides skip when both flags set
  - missing payload on CUSTOMIZED plan → failed outcome (defensive)
  - dry_run path records 'sidecar' status without touching disk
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

from daecore.setup.cli import _print_apply_report  # noqa: E402
from daecore.setup.execute import apply_plans  # noqa: E402
from daecore.setup.merge import MergeAction, MergePlan  # noqa: E402


@dataclass
class _FakeEngine:
    name: str = 'fake-engine'

    def apply(self, path, plan):
        # The sidecar path must intercept CUSTOMIZED plans before the
        # merge engine writes to the target path.
        path.write_text(plan.payload or '', encoding='utf-8')


@dataclass
class _FakePlanItem:
    target_path: Path
    merge_plan: MergePlan
    engine: object
    expected_exists: bool | None = None
    expected_content_hash: str | None = None
    preimage_error: str | None = None

    def __post_init__(self):
        self.expected_exists = self.target_path.exists()
        self.expected_content_hash = (
            hashlib.sha256(self.target_path.read_bytes()).hexdigest()
            if self.expected_exists
            else None
        )


@dataclass
class _FakeHostPlan:
    enabled: bool
    items: list


def _customized_item(target: Path, payload: str) -> _FakePlanItem:
    plan = MergePlan(
        action=MergeAction.CUSTOMIZED,
        target_path=target,
        payload=payload,
        rationale='customised since install',
    )
    return _FakePlanItem(target_path=target, merge_plan=plan, engine=_FakeEngine())


def _orphan_item(target: Path) -> _FakePlanItem:
    plan = MergePlan(
        action=MergeAction.ORPHAN_FILE_NO_MARKER,
        target_path=target,
        payload='would overwrite',
        rationale='refusing to overwrite',
    )
    return _FakePlanItem(target_path=target, merge_plan=plan, engine=_FakeEngine())


def _host_plan(items: list) -> list:
    return [_FakeHostPlan(enabled=True, items=items)]


class SidecarBehaviorTests:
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
        assert 'customised' in (outcome.error or '').lower()

    def test_force_overwrites_customized_when_skip_disabled(self, tmp_path):
        # `daecore update` passes exact ownership-derived hosts with
        # `--yes --force`, which sets
        # skip_customized=False + sidecar_customized=False so a CUSTOMIZED
        # Daecore-owned block is CONVERGED (overwritten to the template) rather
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

    def test_dry_run_records_sidecar_without_touching_disk(self, tmp_path):
        target = tmp_path / 'config.json'
        target.write_text('old', encoding='utf-8')
        item = _customized_item(target, 'new')

        report = apply_plans(
            _host_plan([item]),
            sidecar_customized=True,
            dry_run=True,
        )
        assert report.sidecars == 1
        # Dry-run must NOT touch the filesystem.
        assert not (target.with_name(target.name + '.new')).exists()
        assert target.read_text(encoding='utf-8') == 'old'

    def test_missing_payload_yields_failed_outcome(self, tmp_path):
        target = tmp_path / 'config.json'
        target.write_text('old', encoding='utf-8')
        plan = MergePlan(
            action=MergeAction.CUSTOMIZED,
            target_path=target,
            payload=None,
        )
        item = _FakePlanItem(target_path=target, merge_plan=plan, engine=_FakeEngine())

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
            dry_run=True,
        )

        _print_apply_report(report, dry_run=True)

        out = capsys.readouterr().out
        assert 'DRY-RUN summary:' in out
        assert 'would_sidecar=1' in out
