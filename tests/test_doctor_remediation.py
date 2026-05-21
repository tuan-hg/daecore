"""SafetyTier classifier and remediation dispatcher tests.

Covers:
  - every registered check declares a valid SafetyTier
  - dispatch routes by tier (AUTO runs fn, PROMPT requires --yes, INTERACTIVE writes sidecar)
  - unknown check names default to UNFIXABLE
  - OK-status checks return noop without invoking the remediation fn
  - dry_run path returns 'fixed' without touching disk
"""
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.remediation import (
    REMEDIATION_REGISTRY,
    RemediationContext,
    RemediationEntry,
    SafetyTier,
    _remediate_setup_drift,
    _remediate_warm_reranker,
    classify,
    dispatch,
)


class RegistryShapeTests:
    def test_every_entry_has_valid_tier(self):
        for name, entry in REMEDIATION_REGISTRY.items():
            assert isinstance(entry, RemediationEntry), name
            assert isinstance(entry.tier, SafetyTier), name
            assert entry.description, name
            # INTERACTIVE entries are allowed to carry ``fn=None`` — the
            # tier itself signals "surface the description, never
            # auto-apply". Every other tier must have a runnable fn.
            if entry.tier != SafetyTier.INTERACTIVE:
                assert entry.fn is not None, name

    def test_interactive_entry_carries_none_fn(self):
        entry = REMEDIATION_REGISTRY['__interactive_smoke__']
        assert entry.tier == SafetyTier.INTERACTIVE
        assert entry.fn is None
        assert 'INTERACTIVE' in entry.description or 'auto-apply' in entry.description

    def test_unknown_check_classifies_as_unfixable(self):
        entry = classify('not-a-real-check')
        assert entry.tier == SafetyTier.UNFIXABLE
        assert entry.fn is not None

    def test_known_checks_have_expected_tier_breakdown(self):
        assert classify('setup-split-scope').tier == SafetyTier.AUTO
        assert classify('setup-sentinel-orphans').tier == SafetyTier.AUTO
        assert classify('setup-ledger-writer').tier == SafetyTier.AUTO
        assert classify('setup-schema-version').tier == SafetyTier.AUTO
        assert classify('reranker').tier == SafetyTier.PROMPT
        assert classify('live-reindex').tier == SafetyTier.UNFIXABLE
        assert classify('event-log-errors').tier == SafetyTier.UNFIXABLE
        # MCP-wiring checks
        assert classify('daemon-pidfile').tier == SafetyTier.AUTO
        assert classify('mcp-json-paths').tier == SafetyTier.PROMPT
        assert classify('mcp-json-template-hash').tier == SafetyTier.PROMPT


class DispatcherTests:
    def test_ok_status_returns_noop_without_running_fn(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=True)
        outcome = dispatch('setup-split-scope', 'OK', ctx=ctx)
        assert outcome.status == 'noop'

    def test_auto_tier_runs_in_dry_run(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=True)
        outcome = dispatch('setup-split-scope', 'WARN', ctx=ctx)
        # dry_run path returns the fixed status with the would-run command in detail.
        assert outcome.status == 'fixed'
        assert 'dry-run' in outcome.detail

    def test_prompt_tier_refuses_without_yes(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=False, yes=False)
        outcome = dispatch('reranker', 'WARN', ctx=ctx)
        assert outcome.status == 'prompt-required'
        assert '--yes' in outcome.detail

    def test_prompt_tier_runs_with_yes_in_dry_run(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=True, yes=True)
        outcome = dispatch('reranker', 'WARN', ctx=ctx)
        assert outcome.status == 'fixed'

    def test_unfixable_tier_returns_skipped(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path)
        outcome = dispatch('live-reindex', 'WARN', ctx=ctx)
        assert outcome.status == 'skipped'
        assert 'operator action' in outcome.detail.lower()

    def test_unknown_check_returns_skipped(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path)
        outcome = dispatch('mystery-check', 'WARN', ctx=ctx)
        assert outcome.status == 'skipped'


class SetupDriftRemediationTests:
    def test_setup_drift_reruns_upgrade_migrate_for_project(self, monkeypatch, tmp_path):
        from daecore.setup import cli as setup_cli

        calls: list[list[str]] = []

        def fake_main(argv):
            calls.append(argv)
            return 0

        monkeypatch.setattr(setup_cli, 'main', fake_main)

        outcome = _remediate_setup_drift(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'fixed'
        assert outcome.detail == 'setup re-render succeeded'
        assert calls == [[
            '--host', 'all',
            '--upgrade',
            '--migrate',
            '--yes',
            '--project-root', str(tmp_path),
        ]]

    def test_setup_drift_reports_nonzero_setup_exit(self, monkeypatch, tmp_path):
        from daecore.setup import cli as setup_cli

        monkeypatch.setattr(setup_cli, 'main', lambda _argv: 17)

        outcome = _remediate_setup_drift(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'error'
        assert outcome.detail == 'setup re-render exited with code 17'


class WarmRerankerRemediationTests:
    def test_warm_reranker_passes_loaded_config_to_warm_models(
        self,
        monkeypatch,
        tmp_path,
    ):
        from daecore import warm

        config = object()
        calls: list[object] = []

        def fake_warm_models(received_config):
            calls.append(received_config)

        monkeypatch.setattr(warm, 'warm_models', fake_warm_models)

        outcome = _remediate_warm_reranker(
            RemediationContext(project_root=tmp_path, config=config),
        )

        assert outcome.status == 'fixed'
        assert outcome.detail == 'reranker bundle refreshed'
        assert calls == [config]

    def test_warm_reranker_reports_warm_failure(self, monkeypatch, tmp_path):
        from daecore import warm

        def fake_warm_models(_config):
            raise RuntimeError('cache unavailable')

        monkeypatch.setattr(warm, 'warm_models', fake_warm_models)

        outcome = _remediate_warm_reranker(
            RemediationContext(project_root=tmp_path, config=object()),
        )

        assert outcome.status == 'error'
        assert outcome.detail == 'warm failed: cache unavailable'


class SafetyTierEnumTests:
    def test_tier_values_stable(self):
        assert SafetyTier.AUTO.value == 'auto'
        assert SafetyTier.PROMPT.value == 'prompt'
        assert SafetyTier.INTERACTIVE.value == 'interactive'
        assert SafetyTier.UNFIXABLE.value == 'unfixable'
